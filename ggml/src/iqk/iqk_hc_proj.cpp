//
// The norm, the projection and the collapse of the DeepSeek-V4 hyper-connections for a batch of tokens
// (ggml_hc_proj_tokens), each thread on tokens of its own.
//
// With separate nodes the normalized streams of a batch are written to memory for one product with a matrix of 24
// rows, and read back: 168 MB for 2048 tokens. Here a value is normalized in the register it is multiplied from.
// The sums are those of the separate nodes (rms_norm, mul_mat in iqk_gemm_floats.cpp, iqk_mul_multi_add), in their
// order: 16 lanes over the columns for a product, 4 x 8 doubles for the sum of the squares. So the results are the
// same bit for bit.
//
// The streams of a batch are what ggml_hc_post() has just written, 160 MB for 2048 tokens, more than the caches hold. When it
// is the node right before, each thread writes the streams of a few tokens and reads them while they are at hand.
//

#include "iqk_hc_proj.h"
#include "iqk_config.h"

#include "ggml.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {

constexpr int k_rows   = 24;     // rows of the matrix: S*S + 2*S with S = 4 streams, their sums fit in registers
constexpr int k_cols   = 256;    // columns at a time: k_rows runs of them, side by side, take half the L1 cache
constexpr int k_tokens = 16;     // tokens at a time: their streams (80 kB each) stay in the L2 cache
// With the streams written on the way: their sums of squares are done while they are in the L2 cache, and the products read
// them from the L3 cache at worst. The matrix, 2 MB, is gone through half as often.
constexpr int k_tokens_made = 32;
constexpr int k_tokens_max  = 256;

std::atomic<int> g_batch{0};

[[maybe_unused]] int block_tokens(bool made) {
    static const int env_n = [] {
        const char * env = getenv("GGML_HC_BATCH");
        const int want = env && *env ? atoi(env) : 1;
        return want <= 0 ? 0 : want == 1 ? -1 : std::min(want, k_tokens_max);
    }();
    const int n = g_batch.load(std::memory_order_relaxed);
    return n > 0 ? n : env_n >= 0 ? env_n : made ? k_tokens_made : k_tokens;
}

}

static std::atomic<int> g_parts{-1};

void iqk_hc_parts(int on) {
    g_parts = on;
}

[[maybe_unused]] static bool parts_wanted() {
    static const bool env_on = [] {
        const char * env = getenv("GGML_HC_PARTS");
        return !(env && env[0] == '0');
    }();
    const int on = g_parts.load(std::memory_order_relaxed);
    return on >= 0 ? on != 0 : env_on;
}

void iqk_hc_batch(int n_tokens) {
    g_batch = std::min(std::max(n_tokens, 0), k_tokens_max);
}

#if defined(__AVX512F__) && defined(__AVX512DQ__)

#include <immintrin.h>

namespace {

// ggml_vec_sum_sq_f32, for a multiple of 32 values
inline double sum_sq(int n, const float * x) {
    __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd(), a2 = _mm512_setzero_pd(), a3 = _mm512_setzero_pd();
    for (int i = 0; i < n; i += 32) {
        __m512 v0 = _mm512_loadu_ps(x + i);
        __m512 v1 = _mm512_loadu_ps(x + i + 16);
        v0 = _mm512_mul_ps(v0, v0);
        v1 = _mm512_mul_ps(v1, v1);
        a0 = _mm512_add_pd(a0, _mm512_cvtps_pd(_mm512_castps512_ps256(v0)));
        a1 = _mm512_add_pd(a1, _mm512_cvtps_pd(_mm512_extractf32x8_ps(v0, 1)));
        a2 = _mm512_add_pd(a2, _mm512_cvtps_pd(_mm512_castps512_ps256(v1)));
        a3 = _mm512_add_pd(a3, _mm512_cvtps_pd(_mm512_extractf32x8_ps(v1, 1)));
    }
    return _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(a0, a1), _mm512_add_pd(a2, a3)));
}

// The products of one token with k_cols columns of the matrix, w[16 columns][row], added to acc
inline void add_products(const float * x, float scale, const float * w, float * acc) {
    const __m512 vs = _mm512_set1_ps(scale);
    __m512 a[k_rows];
    _Pragma("GCC unroll 24")
    for (int m = 0; m < k_rows; ++m) a[m] = _mm512_load_ps(acc + 16*m);
    for (int i = 0; i < k_cols/16; ++i) {
        const __m512 v = _mm512_mul_ps(_mm512_loadu_ps(x + 16*i), vs);
        _Pragma("GCC unroll 24")
        for (int m = 0; m < k_rows; ++m) a[m] = _mm512_fmadd_ps(v, _mm512_load_ps(w + 16*m), a[m]);
        _mm_prefetch((const char *)(x + 16*i + k_cols), _MM_HINT_T1);   // for the next columns of this token
        w += 16*k_rows;
    }
    _Pragma("GCC unroll 24")
    for (int m = 0; m < k_rows; ++m) _mm512_store_ps(acc + 16*m, a[m]);
}

// y = the sum over the streams s of p[s]*x[s], as iqk_mul_multi_add
inline void collapse(int ne0, int first, int last, int S, const float * x, const float * p, float * y) {
    const __m512 p0 = _mm512_set1_ps(p[0]);
    for (int k = first; k < last; k += 16) {
        __m512 v = _mm512_mul_ps(_mm512_loadu_ps(x + k), p0);
        for (int s = 1; s < S; ++s) v = _mm512_fmadd_ps(_mm512_loadu_ps(x + (size_t)s*ne0 + k), _mm512_set1_ps(p[s]), v);
        _mm512_storeu_ps(y + k, v);
    }
}

// The 4 streams of a token as ggml_hc_post_token_f32() in ggml.c writes them, and their collapse into y if there is a p: the
// elements [first, last) of each. The values of a column are all read before one is written, so res can be x.
inline void make_streams(int ne0, int first, int last, const float * in, const float * post, const float * comb, const char * res, size_t res_nb1,
        float * x, const float * p, float * y) {
    constexpr int S = 4;
    const float * r0 = (const float *)res, * r1 = (const float *)(res + res_nb1);
    const float * r2 = (const float *)(res + 2*res_nb1), * r3 = (const float *)(res + 3*res_nb1);
    for (int k = first; k < last; k += 16) {
        const __m512 v  = _mm512_loadu_ps(in + k);
        const __m512 a0 = _mm512_loadu_ps(r0 + k), a1 = _mm512_loadu_ps(r1 + k), a2 = _mm512_loadu_ps(r2 + k), a3 = _mm512_loadu_ps(r3 + k);
        __m512 d[S];
        _Pragma("GCC unroll 4")
        for (int i = 0; i < S; ++i) {
            d[i] = _mm512_mul_ps(v, _mm512_set1_ps(post[i]));
            d[i] = _mm512_fmadd_ps(_mm512_set1_ps(comb[i + 0*S]), a0, d[i]);
            d[i] = _mm512_fmadd_ps(_mm512_set1_ps(comb[i + 1*S]), a1, d[i]);
            d[i] = _mm512_fmadd_ps(_mm512_set1_ps(comb[i + 2*S]), a2, d[i]);
            d[i] = _mm512_fmadd_ps(_mm512_set1_ps(comb[i + 3*S]), a3, d[i]);
            _mm512_storeu_ps(x + (size_t)i*ne0 + k, d[i]);
        }
        if (y) {
            __m512 c = _mm512_mul_ps(d[0], _mm512_set1_ps(p[0]));
            _Pragma("GCC unroll 4")
            for (int i = 1; i < S; ++i) c = _mm512_fmadd_ps(d[i], _mm512_set1_ps(p[i]), c);
            _mm512_storeu_ps(y + k, c);
        }
    }
}

}

bool iqk_hc_proj_tokens_fits(int64_t ne0, int64_t S, int64_t M) {
    return S == 4 && M == k_rows && ne0%16 == 0 && ne0*S%k_cols == 0 && ne0*S <= INT32_MAX && block_tokens(false) > 0;
}

size_t iqk_hc_proj_tokens_work_size(void) {
    const int B = std::max(block_tokens(false), block_tokens(true));
    return ((size_t)k_cols + (size_t)16*B)*k_rows*sizeof(float);   // a multiple of 64 bytes
}

void iqk_hc_proj_tokens(int ne0, int S, int64_t T, const char * fn, size_t fn_nb1, float * x, const char * pre, size_t pre_nb1,
        float eps, float * mixes, float * sum, void * work, int ith, int nth, const struct iqk_hc_streams * make) {
    const int n = ne0*S, B = block_tokens(make != nullptr);
    float * w   = (float *)work;                       // the columns at hand, [16 columns][row]
    float * acc = w + (size_t)k_cols*k_rows;           // the sums of the tokens at hand, [token][row][16]
    float scale[k_tokens_max];
    const int64_t t0 = T*ith/nth, t1 = T*(ith + 1)/nth;
    for (int64_t b0 = t0; b0 < t1; b0 += B) {
        const int nt = (int)std::min<int64_t>(B, t1 - b0);
        for (int t = 0; t < nt; ++t) {
            const size_t  i  = b0 + t;
            float       * xt = x + i*n;
            const float * pt = sum ? (const float *)(pre + i*pre_nb1) : nullptr;
            float       * st = sum ? sum + i*ne0 : nullptr;
            if (make) {
                make_streams(ne0, 0, ne0, (const float *)(make->in + i*make->in_nb1), (const float *)(make->post + i*make->post_nb1),
                        (const float *)(make->comb + i*make->comb_nb2), make->res + i*make->res_nb2, make->res_nb1, xt, pt, st);
            }
            const float mean = sum_sq(n, xt)/(int64_t)n;
            scale[t] = 1.0f/sqrtf(mean + eps);
            if (sum && !make) collapse(ne0, 0, ne0, S, xt, pt, st);
        }
        // -0.0f is what the first product can be added to and stay as it is, a zero with its sign too
        for (size_t i = 0; i < (size_t)16*k_rows*nt; i += 16) _mm512_store_ps(acc + i, _mm512_set1_ps(-0.0f));
        for (int c = 0; c < n; c += k_cols) {
            // The rows of the matrix are a multiple of 4 kB apart: side by side they do not push each other out of
            // the L1 cache. The next columns are asked for meanwhile.
            for (int m = 0; m < k_rows; ++m) {
                const float * r = (const float *)(fn + m*fn_nb1) + c;
                for (int i = 0; i < k_cols; i += 16) {
                    _mm512_store_ps(w + (size_t)i*k_rows + 16*m, _mm512_loadu_ps(r + i));
                    _mm_prefetch((const char *)(r + i + k_cols), _MM_HINT_T1);
                }
            }
            for (int t = 0; t < nt; ++t) {
                add_products(x + (size_t)(b0 + t)*n + c, scale[t], w, acc + (size_t)16*k_rows*t);
            }
        }
        for (int t = 0; t < nt; ++t) {
            for (int m = 0; m < k_rows; ++m) mixes[(b0 + t)*k_rows + m] = _mm512_reduce_add_ps(_mm512_load_ps(acc + 16*((size_t)k_rows*t + m)));
        }
    }
}

namespace {

// ggml_vec_sum_sq_f32, for a multiple of 16 values
inline double sum_sq_16(int n, const float * x) {
    double s = sum_sq(n & ~31, x);
    for (int i = n & ~31; i < n; ++i) s += (double)(x[i]*x[i]);
    return s;
}

// 16 values of 16 rows, stride bytes apart, turned into 16 columns
inline void transpose_16(const char * p, size_t stride, __m512 * c) {
    __m512 r[16], t[16];
    for (int i = 0; i < 16; ++i) r[i] = _mm512_loadu_ps((const float *)(p + i*stride));
    for (int i = 0; i < 16; i += 2) {
        t[i + 0] = _mm512_unpacklo_ps(r[i], r[i + 1]);
        t[i + 1] = _mm512_unpackhi_ps(r[i], r[i + 1]);
    }
    for (int i = 0; i < 16; i += 4) {
        r[i + 0] = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(t[i + 0]), _mm512_castps_pd(t[i + 2])));
        r[i + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(t[i + 0]), _mm512_castps_pd(t[i + 2])));
        r[i + 2] = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(t[i + 1]), _mm512_castps_pd(t[i + 3])));
        r[i + 3] = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(t[i + 1]), _mm512_castps_pd(t[i + 3])));
    }
    // r[4*g + k]: the columns k, k + 4, k + 8 and k + 12 of the rows 4*g to 4*g + 3
    for (int k = 0; k < 4; ++k) {
        const __m512 a = _mm512_shuffle_f32x4(r[k], r[4 + k], 0x88), b = _mm512_shuffle_f32x4(r[8 + k], r[12 + k], 0x88);
        const __m512 d = _mm512_shuffle_f32x4(r[k], r[4 + k], 0xdd), e = _mm512_shuffle_f32x4(r[8 + k], r[12 + k], 0xdd);
        c[k +  0] = _mm512_shuffle_f32x4(a, b, 0x88);
        c[k +  8] = _mm512_shuffle_f32x4(a, b, 0xdd);
        c[k +  4] = _mm512_shuffle_f32x4(d, e, 0x88);
        c[k + 12] = _mm512_shuffle_f32x4(d, e, 0xdd);
    }
}

// d[r] = the sum of the first n columns of rows m[0..6), 64 at a time in 4 registers each, as ggml_vec_dot_f32
inline void dots_6(int n, const char * w, size_t nb1, const float * x, float * d) {
    constexpr int R = 6;
    __m512 a[R][4];
    for (int r = 0; r < R; ++r) for (int j = 0; j < 4; ++j) a[r][j] = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 64) {
        const __m512 x0 = _mm512_loadu_ps(x + i), x1 = _mm512_loadu_ps(x + i + 16), x2 = _mm512_loadu_ps(x + i + 32), x3 = _mm512_loadu_ps(x + i + 48);
        _Pragma("GCC unroll 6")
        for (int r = 0; r < R; ++r) {
            const float * wr = (const float *)(w + r*nb1) + i;
            a[r][0] = _mm512_fmadd_ps(x0, _mm512_loadu_ps(wr), a[r][0]);
            a[r][1] = _mm512_fmadd_ps(x1, _mm512_loadu_ps(wr + 16), a[r][1]);
            a[r][2] = _mm512_fmadd_ps(x2, _mm512_loadu_ps(wr + 32), a[r][2]);
            a[r][3] = _mm512_fmadd_ps(x3, _mm512_loadu_ps(wr + 48), a[r][3]);
        }
    }
    for (int r = 0; r < R; ++r) {
        d[r] = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a[r][0], a[r][2]), _mm512_add_ps(a[r][1], a[r][3])));
    }
}

}

bool iqk_hc_proj_parts_fits(int64_t ne0, int64_t S, int64_t M) {
    return S == 4 && M == k_rows && ne0%16 == 0 && parts_wanted();
}

void iqk_hc_proj_parts(int ne0, int first, int last, int64_t T, const char * fn, size_t fn_nb1, float * x, const char * pre, size_t pre_nb1,
        double * part, float * sum, const struct iqk_hc_streams * make) {
    constexpr int S = 4, M = k_rows;
    const int n = last - first, n64 = n & ~63, n_left = n - n64;
    for (int64_t t = 0; t < T*(M + 2); ++t) part[t] = 0.0;
    if (n <= 0) return;
    // The weights of the thread are 24 short runs per stream, which no hardware prefetcher follows: those of a stream are
    // asked for while the one before it is computed.
    const auto weights = [&] (int s, int m) { return fn + m*fn_nb1 + ((size_t)s*ne0 + first)*sizeof(float); };
    const auto ask = [&] (int s, int m0, int m1) {
        for (int m = m0; s < S && m < m1; ++m) {
            const char * p = weights(s, m);
            for (size_t i = 0; i < n*sizeof(float); i += 64) _mm_prefetch(p + i, _MM_HINT_T0);
        }
    };
    ask(0, 0, M);
    for (int64_t t = 0; t < T; ++t) {
        float       * xt = x + (size_t)t*S*ne0;
        const float * pt = sum ? (const float *)(pre + t*pre_nb1) : nullptr;
        float       * st = sum ? sum + (size_t)t*ne0 : nullptr;
        if (make) {
            make_streams(ne0, first, last, (const float *)(make->in + t*make->in_nb1), (const float *)(make->post + t*make->post_nb1),
                    (const float *)(make->comb + t*make->comb_nb2), make->res + t*make->res_nb2, make->res_nb1, xt, pt, st);
        } else if (sum) {
            collapse(ne0, first, last, S, xt, pt, st);
        }
        if (sum) part[t*(M + 2) + M + 1] = sum_sq_16(n, st + first);
    }
    // The last columns, fewer than 64 for each stream, are added one after the other. By rows that is a chain of up to 48
    // additions for each of them; here one column gives its product to all the rows at once, in the same order.
    __m512 left[48][2];
    for (int s = 0; s < S; ++s) {
        for (int i = 0; i < n_left; i += 16) {
            __m512 c[16];
            transpose_16(weights(s, 0) + (n64 + i)*sizeof(float), fn_nb1, c);
            for (int k = 0; k < 16; ++k) left[i + k][0] = c[k];
            // the rows 8 to 23, of which the first 8 are there already
            transpose_16(weights(s, 8) + (n64 + i)*sizeof(float), fn_nb1, c);
            for (int k = 0; k < 16; ++k) left[i + k][1] = c[k];
        }
        for (int64_t t = 0; t < T; ++t) {
            const float * xs = x + ((size_t)t*S + s)*ne0 + first;
            double      * pt = part + t*(M + 2);
            alignas(64) float d[M];
            for (int m = 0; m < M; m += 6) {
                dots_6(n64, weights(s, m), fn_nb1, xs, d + m);
                if (t == 0) ask(s + 1, m, m + 6);
            }
            __m512 d0 = _mm512_load_ps(d), d1 = _mm512_loadu_ps(d + 8);
            for (int i = 0; i < n_left; ++i) {
                // A product, then a sum, each one rounded: the compiler must not make one operation of the two
                const __m512 v = _mm512_set1_ps(xs[n64 + i]);
                __m512 p0 = _mm512_mul_ps(v, left[i][0]), p1 = _mm512_mul_ps(v, left[i][1]);
                __asm__("" : "+v"(p0), "+v"(p1));
                d0 = _mm512_add_ps(d0, p0);
                d1 = _mm512_add_ps(d1, p1);
            }
            _mm512_store_ps(d, d0);
            _mm256_store_ps(d + 16, _mm512_extractf32x8_ps(d1, 1));
            for (int m = 0; m < M; m += 8) {
                _mm512_storeu_pd(pt + m, _mm512_add_pd(_mm512_loadu_pd(pt + m), _mm512_cvtps_pd(_mm256_load_ps(d + m))));
            }
            pt[M] += sum_sq_16(n, xs);
        }
    }
}

#else

bool iqk_hc_proj_parts_fits(int64_t, int64_t, int64_t) { return false; }
void iqk_hc_proj_parts(int, int, int, int64_t, const char *, size_t, float *, const char *, size_t, double *, float *, const struct iqk_hc_streams *) {
    GGML_ABORT("iqk_hc_proj_parts called without AVX-512");
}
bool iqk_hc_proj_tokens_fits(int64_t, int64_t, int64_t) { return false; }
size_t iqk_hc_proj_tokens_work_size(void) { return 0; }
void iqk_hc_proj_tokens(int, int, int64_t, const char *, size_t, float *, const char *, size_t, float, float *, float *, void *, int, int, const struct iqk_hc_streams *) {
    GGML_ABORT("iqk_hc_proj_tokens called without AVX-512");
}

#endif
