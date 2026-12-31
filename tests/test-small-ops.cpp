// The small operations that were rewritten for speed give the values of their plain definitions, for one
// thread and for several: rms_norm (sum of squares on several chains), hc_post (vectorized per token), hc_proj
// (norm, projection and collapse in one node), rope (cos/sin tables kept between nodes) and argmax (AVX512).
// For a batch, hc_proj by tokens and the products with a float matrix shared by tokens give, bit for bit, what the
// separate nodes give for each token alone.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../ggml/src/iqk/iqk_hc_proj.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static int n_fail = 0;
static int n_hc_tokens = 0;   // cases of hc_proj by tokens, 0 where there is no AVX-512
static int n_hc_joined = 0;   // ... and of hc_post and hc_proj computed together
static int n_hc_parts  = 0;   // cases of the kernel for a few tokens
static std::mt19937 rng(57);

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "%s:%d: FAILED: %s\n", __FILE__, __LINE__, #cond); \
        n_fail++; \
    } \
} while (0)

static ggml_tensor * rnd(ggml_context * ctx, int n0, int n1 = 1, int n2 = 1, float scale = 1.0f) {
    std::normal_distribution<float> nd(0.0f, scale);
    ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n0, n1, n2);
    for (int64_t i = 0; i < ggml_nelements(t); ++i) {
        ((float *) t->data)[i] = nd(rng);
    }
    return t;
}

static std::vector<float> compute(ggml_context * ctx, ggml_tensor * y, int n_threads) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_graph_compute_with_ctx(ctx, gf, n_threads);
    const float * p = (const float *) y->data;
    return std::vector<float>(p, p + ggml_nelements(y));
}

// largest difference, relative to the largest reference value
static double max_err(const std::vector<float> & y, const std::vector<double> & ref) {
    double err = 0, scale = 1e-30;
    for (size_t i = 0; i < ref.size(); ++i) {
        err   = std::max(err, std::fabs(y[i] - ref[i]));
        scale = std::max(scale, std::fabs(ref[i]));
    }
    return y.size() == ref.size() ? err/scale : 1.0;
}

static const int k_threads[] = { 1, 2, 3, 4, 8 };

static bool same_bits(const float * a, const float * b, size_t n) {
    return memcmp(a, b, n*sizeof(float)) == 0;
}

static void test_rms_norm(int n, int n_rows) {
    ggml_init_params ip = { (size_t) 64 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    const float eps = 1e-6f;
    ggml_tensor * x = rnd(ctx, n, n_rows, 1, 3.0f);
    ggml_tensor * w = rnd(ctx, n);
    std::vector<double> ref((size_t) n*n_rows), ref_w(ref.size());
    for (int r = 0; r < n_rows; ++r) {
        const float * xr = (const float *) x->data + (size_t) r*n;
        double sum = 0;
        for (int i = 0; i < n; ++i) sum += (double) xr[i]*xr[i];
        const double scale = 1.0/std::sqrt(sum/n + eps);
        for (int i = 0; i < n; ++i) {
            ref  [(size_t) r*n + i] = xr[i]*scale;
            ref_w[(size_t) r*n + i] = xr[i]*scale*((const float *) w->data)[i];
        }
    }
    std::vector<float> one[2];
    for (int n_threads : { 1, 2, 3, 4, 8, 12 }) {
        const std::vector<float> y1 = compute(ctx, ggml_rms_norm(ctx, x, eps), n_threads), y2 = compute(ctx, ggml_fused_rms_norm(ctx, x, w, eps), n_threads);
        const double e1 = max_err(y1, ref);
        const double e2 = max_err(y2, ref_w);
        if (n_threads == 1) { one[0] = y1; one[1] = y2; }
        // whoever computes a row, its values are the same
        const bool same = same_bits(y1.data(), one[0].data(), y1.size()) && same_bits(y2.data(), one[1].data(), y2.size());
        if (!(e1 < 1e-5 && e2 < 1e-5) || !same) {
            fprintf(stderr, "FAILED: rms_norm %d x %d, %d threads: %.1e, fused %.1e\n", n, n_rows, n_threads, e1, e2);
            n_fail++;
        }
    }
    ggml_free(ctx);
}

static void test_hc_post(int ne0, int S, int T) {
    ggml_init_params ip = { (size_t) 64 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x    = rnd(ctx, ne0, T);
    ggml_tensor * post = rnd(ctx, S, T);
    ggml_tensor * res  = rnd(ctx, ne0, S, T);
    ggml_tensor * comb = rnd(ctx, S, S, T);
    std::vector<double> ref((size_t) ne0*S*T);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < S; ++i) {
            for (int i0 = 0; i0 < ne0; ++i0) {
                double sum = (double) ((const float *) x->data)[(size_t) t*ne0 + i0] * ((const float *) post->data)[t*S + i];
                for (int j = 0; j < S; ++j) {
                    sum += (double) ((const float *) comb->data)[(size_t) t*S*S + j*S + i] *
                                    ((const float *) res->data)[((size_t) t*S + j)*ne0 + i0];
                }
                ref[((size_t) t*S + i)*ne0 + i0] = sum;
            }
        }
    }
    for (int n_threads : k_threads) {
        const double e = max_err(compute(ctx, ggml_hc_post(ctx, x, post, res, comb), n_threads), ref);
        if (!(e < 1e-5)) {
            fprintf(stderr, "FAILED: hc_post %d x %d streams x %d tokens, %d threads: %.1e\n", ne0, S, T, n_threads, e);
            n_fail++;
        }
    }
    ggml_free(ctx);
}

// hc_proj against rms_norm, then the product with fn, then the weighted sum of the streams
static void test_hc_proj(int ne0, int S, int M, int T, bool with_pre) {
    ggml_init_params ip = { (size_t) 64 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    const float eps = 1e-6f;
    ggml_tensor * x   = rnd(ctx, ne0, S, T, 3.0f);
    ggml_tensor * fn  = rnd(ctx, ne0*S, M);
    ggml_tensor * pre = with_pre ? rnd(ctx, S, T) : nullptr;
    const float * xd = (const float *) x->data;
    std::vector<double> ref_mix((size_t) M*T), ref_sum((size_t) ne0*T);
    for (int t = 0; t < T; ++t) {
        const float * xt = xd + (size_t) t*ne0*S;
        double sq = 0;
        for (int i = 0; i < ne0*S; ++i) sq += (double) xt[i]*xt[i];
        const double scale = 1.0/std::sqrt(sq/(ne0*S) + eps);
        for (int m = 0; m < M; ++m) {
            const float * w = (const float *) fn->data + (size_t) m*ne0*S;
            double sum = 0;
            for (int i = 0; i < ne0*S; ++i) sum += (double) w[i]*xt[i];
            ref_mix[(size_t) t*M + m] = sum*scale;
        }
        for (int i = 0; with_pre && i < ne0; ++i) {
            double sum = 0;
            for (int s = 0; s < S; ++s) sum += (double) ((const float *) pre->data)[t*S + s]*xt[(size_t) s*ne0 + i];
            ref_sum[(size_t) t*ne0 + i] = sum;
        }
    }
    for (int n_threads : k_threads) {
        ggml_tensor * y = ggml_hc_proj(ctx, fn, x, pre, eps);
        const std::vector<float> all = compute(ctx, y, n_threads);
        const double e1 = max_err(std::vector<float>(all.begin(), all.begin() + M*T), ref_mix);
        double e2 = 0;
        if (with_pre) {
            const size_t off = ggml_hc_proj_sum_offset(M, T);
            e2 = all.size() == off + (size_t) ne0*T ? max_err(std::vector<float>(all.begin() + off, all.end()), ref_sum) : 1.0;
        } else if (all.size() != (size_t) M*T) {
            e2 = 1.0;
        }
        if (!(e1 < 1e-5 && e2 < 1e-5)) {
            fprintf(stderr, "FAILED: hc_proj %d x %d streams -> %d, %d tokens%s, %d threads: %.1e, sum %.1e\n",
                    ne0, S, M, T, with_pre ? ", pre" : "", n_threads, e1, e2);
            n_fail++;
        }
    }
    ggml_free(ctx);
}

// The nodes the DeepSeek-V4 graph builds around hc_proj against the ones it built before: rms_norm, mul_mat and
// mul_multi_add. What hc_pre makes of the mixes and the collapsed streams have to agree.
static void test_hc_chain(int ne0, int S, int T) {
    ggml_init_params ip = { (size_t) 256 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    const float eps = 1e-6f;
    const int M = S*S + 2*S;
    ggml_tensor * x     = rnd(ctx, ne0, S, T, 2.0f);
    ggml_tensor * fn    = rnd(ctx, ne0*S, M, 1, 0.02f);
    ggml_tensor * pre   = rnd(ctx, S, T);
    ggml_tensor * scale = rnd(ctx, 3);
    ggml_tensor * bias  = rnd(ctx, M);
    for (int n_threads : k_threads) {
        // before
        ggml_tensor * flat   = ggml_reshape_2d(ctx, x, ne0*S, T);
        ggml_tensor * mixes0 = ggml_mul_mat(ctx, fn, ggml_rms_norm(ctx, flat, eps));
        ggml_tensor * all0   = ggml_hc_pre(ctx, mixes0, scale, bias, S, 20, 1e-6f, 0.0f);
        ggml_tensor * sum0   = ggml_mul_multi_add(ctx, x, ggml_reshape_4d(ctx, pre, 1, S, T, 1));
        // now
        ggml_tensor * proj   = ggml_hc_proj(ctx, fn, x, pre, eps);
        ggml_tensor * mixes1 = ggml_view_2d(ctx, proj, M,   T, M*sizeof(float),   0);
        ggml_tensor * sum1   = ggml_view_2d(ctx, proj, ne0, T, ne0*sizeof(float), ggml_hc_proj_sum_offset(M, T)*sizeof(float));
        ggml_tensor * all1   = ggml_hc_pre(ctx, mixes1, scale, bias, S, 20, 1e-6f, 0.0f);
        ggml_tensor * sum1c  = ggml_cont(ctx, sum1);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        for (ggml_tensor * t : { all0, sum0, all1, sum1c }) {
            ggml_build_forward_expand(gf, t);
        }
        ggml_graph_compute_with_ctx(ctx, gf, n_threads);

        auto values = [] (const ggml_tensor * t) {
            const float * p = (const float *) t->data;
            return std::vector<float>(p, p + ggml_nelements(t));
        };
        auto as_ref = [&values] (const ggml_tensor * t) {
            const std::vector<float> v = values(t);
            return std::vector<double>(v.begin(), v.end());
        };
        const double e1 = max_err(values(all1), as_ref(all0));
        const double e2 = max_err(values(sum1c), as_ref(sum0));
        if (!(e1 < 1e-4 && e2 < 1e-6)) {
            fprintf(stderr, "FAILED: hc chain %d x %d streams, %d tokens, %d threads: hc_pre %.1e, sum %.1e\n",
                    ne0, S, T, n_threads, e1, e2);
            n_fail++;
        }
    }
    ggml_free(ctx);
}

// A sum of two tensors and the weighted sum of the experts, for a token and for the few of a draft: whether the threads
// share the rows or the elements of each row, the results are those of one thread
static void test_long_rows(int n, int T) {
    constexpr int n_used = 6;
    ggml_init_params ip = { (size_t) 4*n*T*(2*n_used + 40) + ((size_t) 16 << 20), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = rnd(ctx, n, T), * b = rnd(ctx, n + 7, T), * x = rnd(ctx, n, n_used, T), * w = rnd(ctx, 1, n_used, T);
    ggml_tensor * bv = ggml_view_2d(ctx, b, n, T, b->nb[1], 3*sizeof(float));   // rows that are not side by side
    ggml_tensor * scales = rnd(ctx, 40), * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, T);
    for (int i = 0; i < n_used*T; ++i) ((int32_t *) ids->data)[i] = rng()%40;
    std::vector<float> ref[4];
    for (int n_threads : k_threads) {
        ggml_tensor * scaled = ggml_mul_multi_add(ctx, x, w);
        scaled->src[2] = scales;
        scaled->src[3] = ids;
        ggml_tensor * nodes[4] = { ggml_add(ctx, a, bv), ggml_add_inplace(ctx, ggml_dup(ctx, a), bv), ggml_mul_multi_add(ctx, x, w), scaled };
        for (int k = 0; k < 4; ++k) {
            const std::vector<float> y = compute(ctx, nodes[k], n_threads);
            if (n_threads == 1) { ref[k] = y; continue; }
            if (!same_bits(y.data(), ref[k].data(), y.size())) {
                fprintf(stderr, "FAILED: %s of %d values, %d tokens, %d threads\n", k < 2 ? "sum" : "weighted sum", n, T, n_threads);
                n_fail++;
            }
        }
    }
    for (int i = 0; i < n*T; ++i) {
        CHECK(ref[0][i] == ((const float *) a->data)[i] + ((const float *) b->data)[(size_t) i/n*(n + 7) + i%n + 3] && ref[1][i] == ref[0][i]);
        if (n_fail > 20) break;
    }
    ggml_free(ctx);
}

// The products of a batch with a float matrix: the results of each token computed alone
static void test_float_batch(ggml_type type, int n, int n_rows, int T) {
    ggml_init_params ip = { (size_t) 16*n*(n_rows + 2*T) + (size_t) 64*n_rows*T + ((size_t) 16 << 20), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * wf = rnd(ctx, n, n_rows), * w = wf;
    if (type == GGML_TYPE_F16) {
        w = ggml_new_tensor_2d(ctx, type, n, n_rows);
        ggml_fp32_to_fp16_row((const float *) wf->data, (ggml_fp16_t *) w->data, ggml_nelements(w));
    }
    ggml_tensor * x = rnd(ctx, n, T, 1, 3.0f);
    std::vector<float> ref;
    for (int t = 0; t < T; ++t) {
        const std::vector<float> r = compute(ctx, ggml_mul_mat(ctx, w, ggml_view_2d(ctx, x, n, 1, x->nb[1], t*x->nb[1])), 1);
        ref.insert(ref.end(), r.begin(), r.end());
    }
    for (int n_threads : k_threads) {
        const std::vector<float> y = compute(ctx, ggml_mul_mat(ctx, w, x), n_threads);
        if (y.size() != ref.size() || !same_bits(y.data(), ref.data(), y.size())) {
            fprintf(stderr, "FAILED: %s matrix of %d x %d by %d tokens, %d threads\n", ggml_type_name(type), n, n_rows, T, n_threads);
            n_fail++;
        }
    }
    ggml_free(ctx);
}

// hc_proj by tokens against rms_norm, mul_mat and mul_multi_add on each token alone
// A BF16 matrix that stands for an F32 one: the products of the F32 one, bit for bit
static void test_f32_values(int n, int n_rows, int T) {
    ggml_init_params ip = { (size_t) 16*n*(n_rows + 2*T) + (size_t) 64*n_rows*T + ((size_t) 16 << 20), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = rnd(ctx, n, n_rows), * x = rnd(ctx, n, T), * w16 = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, n, n_rows);
    for (int64_t i = 0; i < ggml_nelements(w); ++i) {
        uint32_t u;
        memcpy(&u, (float *) w->data + i, 4);
        u &= 0xffff0000u;
        memcpy((float *) w->data + i, &u, 4);
        ((ggml_bf16_t *) w16->data)[i].bits = (uint16_t) (u >> 16);
    }
    w16->flags |= GGML_TENSOR_FLAG_F32_VALUES;
    const std::vector<float> ref = compute(ctx, ggml_mul_mat(ctx, w, x), 1);
    for (int n_threads : k_threads) {
        const std::vector<float> y = compute(ctx, ggml_mul_mat(ctx, w16, x), n_threads);
        CHECK(y.size() == ref.size() && same_bits(y.data(), ref.data(), ref.size()));
    }
    ggml_free(ctx);
}

// Rows written to and read from a tensor by many threads: as by one, also where a row is named twice
static void test_rows(ggml_type type, int n, int n_rows, int n_all) {
    ggml_init_params ip = { (size_t) 64*n*(n_rows + n_all) + ((size_t) 16 << 20), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x = rnd(ctx, n, n_rows), * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_rows), * all = ggml_new_tensor_2d(ctx, type, n, n_all);
    std::uniform_int_distribution<int> row(0, n_all - 1);
    for (int i = 0; i < n_rows; ++i) ((int32_t *) ids->data)[i] = i%3 ? (i + 7)%n_all : row(rng);
    std::vector<char> ref;
    for (int n_threads : k_threads) {
        memset(all->data, 0, ggml_nbytes(all));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, all, x, ids));
        ggml_graph_compute_with_ctx(ctx, gf, n_threads);
        const char * p = (const char *) all->data;
        if (n_threads == 1) ref.assign(p, p + ggml_nbytes(all));
        CHECK(memcmp(p, ref.data(), ref.size()) == 0);
    }
    if (type == GGML_TYPE_F16) {
        // the last row of the list that names a place is the one that is there
        std::vector<int> last(n_all, -1);
        for (int i = 0; i < n_rows; ++i) last[((int32_t *) ids->data)[i]] = i;
        for (int r = 0; r < n_all; ++r) for (int j = 0; j < n; ++j) {
            const ggml_fp16_t want = last[r] < 0 ? 0 : ggml_fp32_to_fp16(((float *) x->data)[(size_t) last[r]*n + j]);
            CHECK(((ggml_fp16_t *) ref.data())[(size_t) r*n + j] == want);
        }
    }
    // one value for each index, as the weights of the experts of a batch are picked
    ggml_tensor * probs = rnd(ctx, 1, 384, n_rows), * picks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 6, n_rows);
    for (int64_t i = 0; i < ggml_nelements(picks); ++i) ((int32_t *) picks->data)[i] = rng()%384;
    for (int n_threads : k_threads) {
        const std::vector<float> y = compute(ctx, ggml_get_rows(ctx, probs, picks), n_threads);
        bool same = true;
        for (int t = 0; t < n_rows; ++t) for (int k = 0; k < 6; ++k) {
            same = same && y[6*t + k] == ((float *) probs->data)[(size_t) 384*t + ((int32_t *) picks->data)[6*t + k]];
        }
        CHECK(same);
    }
    ggml_free(ctx);
}

static void test_hc_tokens(int ne0, int T) {
    constexpr int S = 4, M = 24;
    ggml_init_params ip = { (size_t) 64*ne0*S*(T + 16) + ((size_t) 64 << 20), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    const float eps = 1e-6f;
    ggml_tensor * x   = rnd(ctx, ne0, S, T, 2.0f);
    ggml_tensor * fn  = rnd(ctx, ne0*S, M, 1, 0.02f);
    ggml_tensor * pre = rnd(ctx, S, T);
    if (!ggml_hc_proj_tokens_fits(fn, x)) {
        ggml_free(ctx);
        return;
    }
    for (int t = 0; t < T; ++t) {   // among them a token of zeros, of tiny and of large values
        const float f = t%11 == 3 ? 0.0f : t%11 == 5 ? 1e-22f : t%11 == 7 ? -1e15f : 1.0f;
        for (int i = 0; i < ne0*S; ++i) ((float *) x->data)[(size_t) t*ne0*S + i] *= f;
    }
    std::vector<float> mixes, sum;
    for (int t = 0; t < T; ++t) {
        ggml_tensor * xt = ggml_view_3d(ctx, x, ne0, S, 1, x->nb[1], x->nb[2], t*x->nb[2]);
        ggml_tensor * pt = ggml_view_2d(ctx, pre, S, 1, pre->nb[1], t*pre->nb[1]);
        const std::vector<float> m = compute(ctx, ggml_mul_mat(ctx, fn, ggml_rms_norm(ctx, ggml_reshape_2d(ctx, xt, ne0*S, 1), eps)), 1);
        const std::vector<float> s = compute(ctx, ggml_mul_multi_add(ctx, xt, ggml_reshape_4d(ctx, pt, 1, S, 1, 1)), 1);
        mixes.insert(mixes.end(), m.begin(), m.end());
        sum.insert(sum.end(), s.begin(), s.end());
    }
    for (int n_threads : k_threads) {
        for (bool with_pre : { false, true }) {
            const std::vector<float> y = compute(ctx, ggml_hc_proj_tokens(ctx, fn, x, with_pre ? pre : nullptr, eps), n_threads);
            const size_t off = ggml_hc_proj_sum_offset(M, T);
            const bool size  = y.size() == (with_pre ? off + sum.size() : mixes.size());
            if (!size || !same_bits(y.data(), mixes.data(), mixes.size()) || (with_pre && !same_bits(y.data() + off, sum.data(), sum.size()))) {
                fprintf(stderr, "FAILED: hc_proj by tokens, %d x %d streams, %d tokens%s, %d threads\n", ne0, S, T, with_pre ? ", pre" : "", n_threads);
                n_fail++;
            }
        }
    }
    ++n_hc_tokens;
    ggml_free(ctx);
}

// The streams of a batch written and then read by hc_proj, as DeepSeek-V4.1 does twice in a layer: whether the two nodes are
// computed together or not, in place or not, the streams, the mixes and the sums are those of the separate nodes with one thread
static void test_hc_joined(int ne0, int T) {
    constexpr int S = 4, M = 24, n_steps = 3;
    const char * env = getenv("GGML_HC_JOIN");
    const bool joins = !env || strcmp(env, "0") != 0;   // not joined, the results are the same
    ggml_init_params ip = { (size_t) 32*ne0*S*(T + 16) + ((size_t) 16 << 20), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    const float eps = 1e-6f;
    ggml_tensor * fn = rnd(ctx, ne0*S, M, 1, 0.02f), * res0 = rnd(ctx, ne0, S, T, 2.0f);
    if (!ggml_hc_proj_tokens_fits(fn, res0)) {
        ggml_free(ctx);
        return;
    }
    ggml_tensor * in[n_steps], * post[n_steps], * comb[n_steps], * pre[n_steps];
    for (int k = 0; k < n_steps; ++k) {
        in[k]   = rnd(ctx, ne0 + 16*(k == 1), T);    // rows that are not side by side
        if (k == 1) in[k] = ggml_view_2d(ctx, in[k], ne0, T, in[k]->nb[1], 5*sizeof(float));
        post[k] = rnd(ctx, S, T);
        comb[k] = rnd(ctx, S, S, T, 0.5f);
        pre[k]  = rnd(ctx, S, T);
    }
    const auto values = [] (const ggml_tensor * t) {
        const float * p = (const float *) t->data;
        return std::vector<float>(p, p + ggml_nelements(t));
    };
    // way 0: the streams first, for all the tokens; 1: together; 2: together and in place; 3: in place, with a node in between
    std::vector<std::vector<float>> ref;
    for (int n_threads : k_threads) {
        for (int batch : { 0, 1, 7, 256 }) {
            for (int way = 0; way < 4; ++way) {
                if (way == 0 && (n_threads != 1 || batch != 0)) continue;
                iqk_hc_batch(batch);
                ggml_init_params ip2 = { (size_t) 48*ne0*S*(T + 16) + ((size_t) 16 << 20), nullptr, false };
                ggml_context * ctx2 = ggml_init(ip2);   // for this run
                std::vector<ggml_tensor *> out;
                ggml_tensor * x = ggml_dup(ctx2, res0);
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, x);
                for (int k = 0; k < n_steps; ++k) {
                    x = way >= 2 ? ggml_hc_post_inplace(ctx2, in[k], post[k], x, comb[k]) : ggml_hc_post(ctx2, in[k], post[k], x, comb[k]);
                    ggml_build_forward_expand(gf, x);
                    if (way == 0 || way == 3) {
                        // a node that is computed between the two
                        ggml_build_forward_expand(gf, ggml_scale(ctx2, x, 2.0f));
                    } else {
                        // one that is not
                        ggml_build_forward_expand(gf, ggml_view_1d(ctx2, x, ne0, 0));
                    }
                    // the last one without the sums
                    ggml_tensor * y = ggml_hc_proj_tokens(ctx2, fn, x, k + 1 < n_steps ? pre[k] : nullptr, eps);
                    CHECK(!joins || (y->src[3] == in[k] && y->src[4] == post[k] && y->src[6] == comb[k]));
                    ggml_build_forward_expand(gf, y);
                    out.push_back(y);
                }
                out.push_back(x);
                ggml_graph_compute_with_ctx(ctx2, gf, n_threads);
                for (size_t i = 0; i < out.size(); ++i) {
                    const std::vector<float> y = values(out[i]);
                    if (way == 0) { ref.push_back(y); continue; }
                    // what is between the mixes and the sums is not written
                    const size_t n_mix = i < out.size() - 1 ? (size_t) M*T : y.size(), off = ggml_hc_proj_sum_offset(M, T);
                    const bool   sums  = y.size() > n_mix;
                    if (y.size() != ref[i].size() || !same_bits(y.data(), ref[i].data(), n_mix) ||
                            (sums && !same_bits(y.data() + off, ref[i].data() + off, y.size() - off))) {
                        fprintf(stderr, "FAILED: streams of %d values, %d tokens, %d threads, %d at a time, way %d, result %d\n",
                                ne0, T, n_threads, batch, way, (int) i);
                        n_fail++;
                    }
                }
                ++n_hc_joined;
                ggml_free(ctx2);
            }
        }
    }
    iqk_hc_batch(0);
    // the streams of the reference are those of the plain definition
    std::vector<double> s(ggml_nelements(res0)), next(s.size());
    for (size_t i = 0; i < s.size(); ++i) s[i] = ((const float *) res0->data)[i];
    for (int k = 0; k < n_steps; ++k) {
        for (int t = 0; t < T; ++t) for (int i = 0; i < S; ++i) for (int e = 0; e < ne0; ++e) {
            double sum = (double) ((const float *) ((const char *) in[k]->data + t*in[k]->nb[1]))[e] * ((const float *) post[k]->data)[t*S + i];
            for (int j = 0; j < S; ++j) sum += ((const float *) comb[k]->data)[(size_t) t*S*S + j*S + i]*s[((size_t) t*S + j)*ne0 + e];
            next[((size_t) t*S + i)*ne0 + e] = sum;
        }
        s.swap(next);
    }
    CHECK(max_err(ref.back(), s) < 1e-5);
    ggml_free(ctx);
}

// The few tokens of a draft: the kernel of iqk_hc_proj_parts against the loops it stands for, by itself, together with the hc_post
// before it, and over the streams it starts from. Each number of threads gives them other slices, of any multiple of 16 values.
static void test_hc_parts(int ne0, int T) {
    constexpr int S = 4, M = 24;
    ggml_init_params ip = { (size_t) 32*ne0*S*(T + M) + ((size_t) 16 << 20), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    const float eps = 1e-6f;
    ggml_tensor * fn = rnd(ctx, ne0*S, M, 1, 0.02f), * res = rnd(ctx, ne0, S, T, 2.0f), * in = rnd(ctx, ne0, T);
    ggml_tensor * post = rnd(ctx, S, T), * comb = rnd(ctx, S, S, T, 0.5f), * pre = rnd(ctx, S, T);
    // values of very different sizes: the order of the additions shows in the last bits
    for (int64_t i = 0; i < ggml_nelements(res); ++i) if (rng()%7 == 0) ((float *) res->data)[i] *= std::pow(10.0f, (float) (rng()%9) - 4);
    for (int64_t i = 0; i < ggml_nelements(fn);  ++i) if (rng()%9 == 0) ((float *) fn->data)[i]  *= std::pow(10.0f, (float) (rng()%7) - 3);
    if (!iqk_hc_proj_parts_fits(ne0, S, M)) {
        ggml_free(ctx);
        return;
    }
    for (int n_threads : { 1, 2, 3, 4, 7, 16, 32, 64 }) {
        for (bool with_pre : { false, true }) {
            std::vector<float> ref;
            for (int way = 0; way < 4; ++way) {     // the loops, the kernel, with the hc_post, and in place
                iqk_hc_parts(way > 0);
                ggml_init_params ip2 = { (size_t) 32*ne0*S*(T + 1) + ((size_t) 4 << 20), nullptr, false };
                ggml_context * ctx2 = ggml_init(ip2);
                ggml_cgraph * gf = ggml_new_graph(ctx2);
                ggml_tensor * x0 = ggml_dup(ctx2, res);
                ggml_tensor * x = way == 3 ? ggml_hc_post_inplace(ctx2, in, post, x0, comb) : ggml_hc_post(ctx2, in, post, x0, comb);
                ggml_build_forward_expand(gf, x);
                if (way < 2) ggml_build_forward_expand(gf, ggml_scale(ctx2, x, 2.0f));   // keeps the two apart
                ggml_tensor * y = ggml_hc_proj(ctx2, fn, x, with_pre ? pre : nullptr, eps);
                // what reads the mixes right after, and may be computed by thread 0 alone
                ggml_tensor * z = ggml_scale(ctx2, ggml_view_2d(ctx2, y, M, T, M*sizeof(float), 0), 0.5f);
                ggml_build_forward_expand(gf, z);
                ggml_graph_compute_with_ctx(ctx2, gf, n_threads);
                std::vector<float> all;
                const float * p = (const float *) y->data;
                all.insert(all.end(), p, p + M*T);
                if (with_pre) all.insert(all.end(), p + ggml_hc_proj_sum_offset(M, T), p + ggml_nelements(y));
                for (ggml_tensor * t : { x, z }) all.insert(all.end(), (const float *) t->data, (const float *) t->data + ggml_nelements(t));
                if (way == 0) ref = all;
                if (all.size() != ref.size() || !same_bits(all.data(), ref.data(), all.size())) {
                    fprintf(stderr, "FAILED: streams of %d values, %d tokens%s, %d threads, way %d\n", ne0, T, with_pre ? ", pre" : "", n_threads, way);
                    n_fail++;
                }
                n_hc_parts += way > 0;
                ggml_free(ctx2);
            }
        }
    }
    iqk_hc_parts(-1);
    ggml_free(ctx);
}

// The same in the memory that the allocator of the graphs hands out, where the result of a node takes the place of what no
// later node reads: each sublayer starts from the sums of the one before, and nothing but the results is kept.
// parts: the node for a few tokens, not the one for a batch
static void test_hc_joined_memory(int ne0, int T, int n_threads, bool parts) {
    constexpr int S = 4, M = 24, n_steps = 6;
    ggml_init_params ip = { (size_t) 32*ne0*S*(T + 16) + ((size_t) 16 << 20), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * fn = rnd(ctx, ne0*S, M, 1, 0.02f), * res0 = rnd(ctx, ne0, S, T, 2.0f), * more = rnd(ctx, ne0, T);
    ggml_tensor * post = rnd(ctx, S, T), * comb = rnd(ctx, S, S, T, 0.4f), * pre = rnd(ctx, S, T);
    if (!ggml_hc_proj_tokens_fits(fn, res0)) {
        ggml_free(ctx);
        return;
    }
    std::vector<float> ref;
    for (int way = 0; way < 3; ++way) {     // the streams first, together, together and in place
        ggml_init_params ip2 = { (size_t) 4 << 20, nullptr, true };
        ggml_context * ctx2 = ggml_init(ip2);
        ggml_cgraph * gf = ggml_new_graph(ctx2);
        ggml_tensor * x = ggml_scale(ctx2, res0, 0.5f), * in = more;
        std::vector<ggml_tensor *> out;
        for (int k = 0; k < n_steps; ++k) {
            in = ggml_add(ctx2, in, more);
            ggml_tensor * p = ggml_scale(ctx2, post, 0.3f*k), * c = ggml_scale(ctx2, comb, 1 + 0.1f*k);
            x = way == 2 ? ggml_hc_post_inplace(ctx2, in, p, x, c) : ggml_hc_post(ctx2, in, p, x, c);
            ggml_build_forward_expand(gf, x);
            if (way == 0) ggml_build_forward_expand(gf, ggml_scale(ctx2, post, 2.0f));
            ggml_tensor * y = parts ? ggml_hc_proj(ctx2, fn, x, pre, 1e-6f) : ggml_hc_proj_tokens(ctx2, fn, x, pre, 1e-6f);
            ggml_tensor * mixes = ggml_cont(ctx2, ggml_view_2d(ctx2, y, M, T, M*sizeof(float), 0));
            ggml_set_output(mixes);
            ggml_build_forward_expand(gf, mixes);
            out.push_back(mixes);
            in = ggml_view_2d(ctx2, y, ne0, T, ne0*sizeof(float), ggml_hc_proj_sum_offset(M, T)*sizeof(float));
        }
        for (ggml_tensor * t : { x, in }) {
            t = ggml_cont(ctx2, t);
            ggml_set_output(t);
            ggml_build_forward_expand(gf, t);
            out.push_back(t);
        }
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        CHECK(ggml_gallocr_alloc_graph(galloc, gf));
        ggml_graph_compute_with_ctx(ctx, gf, n_threads);
        std::vector<float> all;
        for (ggml_tensor * t : out) all.insert(all.end(), (const float *) t->data, (const float *) t->data + ggml_nelements(t));
        if (way == 0) ref = all;
        if (all.size() != ref.size() || !same_bits(all.data(), ref.data(), all.size())) {
            fprintf(stderr, "FAILED: streams in shared memory, %d values, %d tokens, %d threads, way %d\n", ne0, T, n_threads, way);
            n_fail++;
        }
        ++n_hc_joined;
        ggml_gallocr_free(galloc);
        ggml_free(ctx2);
    }
    ggml_free(ctx);
}

// plain rope on the last n_dims of each row when flipped, on the first ones otherwise; back = inverse rotation
static void test_rope(int ne0, int n_dims, int n_head, int T, bool back) {
    ggml_init_params ip = { (size_t) 64 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    const float freq_base = 10000.0f;
    ggml_tensor * x   = rnd(ctx, ne0, n_head, T);
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    // the positions of three graphs: the tables of a thread are reused, replaced and come back
    const int first_pos[] = { 5, 1000, 5 };
    for (int round = 0; round < 3; ++round) {
        for (int t = 0; t < T; ++t) {
            ((int32_t *) pos->data)[t] = first_pos[round] + 3*t;
        }
        const int offset = back ? ne0 - n_dims : 0;
        std::vector<double> ref((size_t) ne0*n_head*T);
        const float theta_scale = powf(freq_base, -2.0f/n_dims);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < n_head; ++h) {
                const float * xr = (const float *) x->data + ((size_t) t*n_head + h)*ne0;
                double * yr = ref.data() + ((size_t) t*n_head + h)*ne0;
                for (int i = 0; i < ne0; ++i) yr[i] = xr[i];
                float theta = (float) ((int32_t *) pos->data)[t];
                for (int i = 0; i < n_dims; i += 2) {
                    const float c = cosf(theta), s = (back ? -1.0f : 1.0f)*sinf(theta);
                    yr[offset + i]     = (double) xr[offset + i]*c - (double) xr[offset + i + 1]*s;
                    yr[offset + i + 1] = (double) xr[offset + i]*s + (double) xr[offset + i + 1]*c;
                    theta *= theta_scale;
                }
            }
        }
        for (int n_threads : k_threads) {
            // two rope nodes in one graph, as two layers have
            ggml_tensor * y1 = ggml_rope_ext(ctx, x, pos, nullptr, n_dims, 0, 0, freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            ggml_tensor * y2 = ggml_rope_ext(ctx, x, pos, nullptr, n_dims, 0, 0, freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            if (back) {
                y1->op = y2->op = GGML_OP_ROPE_BACK;
                y1->op_params[15] = y2->op_params[15] = 1;
            }
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y1);
            ggml_build_forward_expand(gf, y2);
            ggml_graph_compute_with_ctx(ctx, gf, n_threads);
            for (ggml_tensor * y : { y1, y2 }) {
                const float * p = (const float *) y->data;
                const double e = max_err(std::vector<float>(p, p + ggml_nelements(y)), ref);
                if (!(e < 1e-5)) {
                    fprintf(stderr, "FAILED: rope%s %d of %d dims x %d heads x %d tokens, round %d, %d threads: %.1e\n",
                            back ? "_back" : "", n_dims, ne0, n_head, T, round, n_threads, e);
                    n_fail++;
                }
            }
        }
    }
    ggml_free(ctx);
}

// what ggml computed before: the last position of the largest value, and its own answer when there is a NaN
static int argmax_ref(const std::vector<float> & x) {
    float max = -INFINITY;
    int idx = 0;
    for (int i = 0; i < (int) x.size(); ++i) {
        max = max > x[i] ? max : x[i];
        if (max == x[i]) idx = i;
    }
    return idx;
}

static void test_argmax() {
    ggml_init_params ip = { (size_t) 64 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    int n_cases = 0;
    for (int n : { 1, 10, 63, 64, 100, 1000, 4097, 129280 }) {
        for (int kind = 0; kind < 8; ++kind) {
            std::vector<float> x(n);
            for (auto & v : x) v = nd(rng);
            std::uniform_int_distribution<int> at(0, n - 1);
            switch (kind) {
                case 0: break;
                case 1: { const float m = 9.0f; x[at(rng)] = m; x[at(rng)] = m; x[at(rng)] = m; } break; // ties
                case 2: x[0] = 9.0f; break;
                case 3: x[n - 1] = 9.0f; break;
                case 4: for (auto & v : x) v = -INFINITY; break;
                case 5: x[at(rng)] = nan; break;
                case 6: x[n - 1] = nan; x[at(rng)] = 9.0f; break;
                case 7: for (auto & v : x) v = 2.5f; break; // all equal
            }
            ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
            memcpy(t->data, x.data(), n*sizeof(float));
            ggml_tensor * y = ggml_argmax(ctx, t);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_graph_compute_with_ctx(ctx, gf, 4);
            const int got = ((const int32_t *) y->data)[0], want = argmax_ref(x);
            ++n_cases;
            if (got != want) {
                fprintf(stderr, "FAILED: argmax of %d values, case %d: %d, expected %d\n", n, kind, got, want);
                n_fail++;
            }
        }
    }
    printf("argmax: %d cases\n", n_cases);
    ggml_free(ctx);
}

int main() {
    for (int n : { 37, 64, 5120, 20480 }) {
        for (int n_rows : { 1, 3, 7 }) {
            test_rms_norm(n, n_rows);
        }
    }
    for (int ne0 : { 64, 100, 5120 }) {
        for (int T : { 1, 2, 3, 7 }) {
            test_hc_post(ne0, 4, T);
        }
    }
    test_hc_post(1000, 8, 2);
    for (bool with_pre : { false, true }) {
        for (int T : { 1, 2, 5, 9 }) {
            test_hc_proj(5120, 4, 24, T, with_pre); // DeepSeek-V4
            test_hc_proj(100,  4, 24, T, with_pre); // elements that do not fill the last cache line
        }
        test_hc_proj(16, 3, 5, 3, with_pre);        // fewer cache lines than threads
        test_hc_proj(7,  8, 64, 1, with_pre);
    }
    for (int T : { 1, 5, 32 }) {
        test_hc_chain(5120, 4, T);
    }
    for (int T : { 1, 3, 15, 16, 17, 40, 131 }) {
        test_hc_tokens(5120, T);
        test_hc_tokens(64,   T);
        test_hc_tokens(320,  T);    // 1280 values: 5 times the columns taken at a time
    }
    for (int T : { 1, 5, 33, 70 }) {
        test_hc_joined(5120, T);
        test_hc_joined(64,   T);
        for (int n_threads : k_threads) {
            for (bool parts : { false, true }) {
                if (parts && T > 8) continue;
                test_hc_joined_memory(5120, T, n_threads, parts);
                test_hc_joined_memory(64,   T, n_threads, parts);
            }
        }
    }
    for (int T : { 1, 2, 3, 4, 5, 8 }) {
        test_hc_parts(5120, T);
        test_hc_parts(1008, T);
        test_hc_parts(64,   T);
    }
    printf("hc_proj by tokens: %d cases, %d with hc_post; for a few tokens: %d\n", n_hc_tokens, n_hc_joined, n_hc_parts);
    for (int T : { 1, 2, 3, 5, 7, 9 }) {
        test_long_rows(5120,   T);   // the experts of DeepSeek-V4.1, and their sum with the shared one
        test_long_rows(4099,   T);
        test_long_rows(100,    T);
        test_long_rows(129280, T);   // the tokens it knows: what the drafter adds to its scores
    }
    for (int T : { 17, 32, 33, 131, 200 }) {
        test_float_batch(GGML_TYPE_F32, 5120, 384, T);   // the gate of the experts of DeepSeek-V4.1
        test_float_batch(GGML_TYPE_F32, 20480, 24, T);   // its hyper-connections
        test_float_batch(GGML_TYPE_F32, 100,   37, T);
        test_float_batch(GGML_TYPE_F16, 384,   50, T);
    }
    for (int T = 1; T <= 17; ++T) {
        test_f32_values(5120, 384, T);
        test_f32_values(320,   37, T);
    }
    for (int n_rows : { 1, 40, 170, 1100, 2048 }) {
        test_rows(GGML_TYPE_F16, 512, n_rows, 4352);
        test_rows(GGML_TYPE_F16, 128, n_rows, 300);
        test_rows(GGML_TYPE_F32, 64,  n_rows, 2100);
    }
    for (bool back : { false, true }) {
        test_rope(512,  64, 64, 1, back); // DeepSeek-V4 query: many rows, one position
        test_rope(512,  64,  1, 1, back); // one row: thread 0 alone
        test_rope(512,  64,  8, 5, back); // more positions than a thread keeps tables for
        test_rope(128, 128,  4, 2, back);
    }
    test_argmax();

    printf(n_fail ? "%d check(s) FAILED\n" : "OK\n", n_fail);
    return n_fail ? 1 : 0;
}
