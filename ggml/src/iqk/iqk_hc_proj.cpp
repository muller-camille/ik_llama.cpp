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

#include "iqk_hc_proj.h"
#include "iqk_config.h"

#include "ggml.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {

constexpr int k_rows   = 24;     // rows of the matrix: S*S + 2*S with S = 4 streams, their sums fit in registers
constexpr int k_cols   = 256;    // columns at a time: k_rows runs of them, side by side, take half the L1 cache
constexpr int k_tokens = 16;     // tokens at a time: their streams (80 kB each) stay in the L2 cache

int block_tokens() {
    static const int n = [] {
        const char * env = getenv("GGML_HC_BATCH");
        const int want = env && *env ? atoi(env) : 1;
        return want <= 0 ? 0 : want == 1 ? k_tokens : std::min(want, 256);
    }();
    return n;
}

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
        w += 16*k_rows;
    }
    _Pragma("GCC unroll 24")
    for (int m = 0; m < k_rows; ++m) _mm512_store_ps(acc + 16*m, a[m]);
}

// y = the sum over the streams s of p[s]*x[s], as iqk_mul_multi_add
inline void collapse(int ne0, int S, const float * x, const float * p, float * y) {
    const __m512 p0 = _mm512_set1_ps(p[0]);
    for (int k = 0; k < ne0; k += 16) {
        __m512 v = _mm512_mul_ps(_mm512_loadu_ps(x + k), p0);
        for (int s = 1; s < S; ++s) v = _mm512_fmadd_ps(_mm512_loadu_ps(x + (size_t)s*ne0 + k), _mm512_set1_ps(p[s]), v);
        _mm512_storeu_ps(y + k, v);
    }
}

}

bool iqk_hc_proj_tokens_fits(int64_t ne0, int64_t S, int64_t M) {
    return M == k_rows && ne0%16 == 0 && ne0*S%k_cols == 0 && ne0*S <= INT32_MAX && block_tokens() > 0;
}

size_t iqk_hc_proj_tokens_work_size(void) {
    return ((size_t)k_cols + (size_t)16*block_tokens())*k_rows*sizeof(float);   // a multiple of 64 bytes
}

void iqk_hc_proj_tokens(int ne0, int S, int64_t T, const char * fn, size_t fn_nb1, const float * x, const char * pre, size_t pre_nb1,
        float eps, float * mixes, float * sum, void * work, int ith, int nth) {
    const int n = ne0*S, B = block_tokens();
    float * w   = (float *)work;                       // the columns at hand, [16 columns][row]
    float * acc = w + (size_t)k_cols*k_rows;           // the sums of the tokens at hand, [token][row][16]
    float scale[256];
    const int64_t t0 = T*ith/nth, t1 = T*(ith + 1)/nth;
    for (int64_t b0 = t0; b0 < t1; b0 += B) {
        const int nt = (int)std::min<int64_t>(B, t1 - b0);
        for (int t = 0; t < nt; ++t) {
            const float * xt   = x + (size_t)(b0 + t)*n;
            const float   mean = sum_sq(n, xt)/(int64_t)n;
            scale[t] = 1.0f/sqrtf(mean + eps);
            if (sum) collapse(ne0, S, xt, (const float *)(pre + (size_t)(b0 + t)*pre_nb1), sum + (size_t)(b0 + t)*ne0);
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

#else

bool iqk_hc_proj_tokens_fits(int64_t, int64_t, int64_t) { return false; }
size_t iqk_hc_proj_tokens_work_size(void) { return 0; }
void iqk_hc_proj_tokens(int, int, int64_t, const char *, size_t, const float *, const char *, size_t, float, float *, float *, void *, int, int) {
    GGML_ABORT("iqk_hc_proj_tokens called without AVX-512");
}

#endif
