// The n-gram memory added to the streams of a batch in one operation (ggml_engram_add), against the operations that it stands for, one
// after the other as for a few tokens (ds4_build_engram in src/graphs/build_deepseek4.cpp): the same results bit for bit, whatever the
// number of threads, with or without a scale of the queries and a mask, in other memory or over the streams. Random numbers, no model.

#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::mt19937 rng(77);

static void fill(ggml_tensor * t, float size) {
    std::normal_distribution<float> nd(0.0f, size);
    for (int64_t i = 0; i < ggml_nelements(t); ++i) ((float *) t->data)[i] = nd(rng);
}

static ggml_tensor * one_by_one(ggml_context * c, ggml_tensor * x, ggml_tensor * kv, ggml_tensor * wk, ggml_tensor * wq, ggml_tensor * mask, float eps, float factor) {
    const int64_t n = x->ne[0], S = x->ne[1], T = x->ne[2];
    const auto grouped_norm = [&] (ggml_tensor * t, ggml_tensor * w) {
        t = ggml_rms_norm(c, ggml_reshape_3d(c, t, n, S, T), eps);
        if (!w) return t;
        return ggml_reshape_3d(c, ggml_mul(c, ggml_reshape_2d(c, t, n*S, T), w), n, S, T);
    };
    ggml_tensor * key   = ggml_cont(c, ggml_view_2d(c, kv, n*S, T, kv->nb[1], 0));
    ggml_tensor * value = ggml_cont(c, ggml_view_2d(c, kv, n, T, kv->nb[1], n*S*kv->nb[0]));
    ggml_tensor * s     = ggml_sum_rows(c, ggml_mul(c, grouped_norm(key, wk), grouped_norm(ggml_cont(c, x), wq)));
    s = ggml_scale(c, s, factor);
    ggml_tensor * mag  = ggml_sqrt(c, ggml_clamp(c, ggml_abs(c, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(c, ggml_mul(c, ggml_sgn(c, s), mag));
    if (mask) gate = ggml_mul(c, gate, ggml_reshape_3d(c, mask, 1, 1, T));
    ggml_tensor * v = ggml_repeat_4d(c, ggml_reshape_3d(c, value, n, 1, T), n, S, T, 1);
    return ggml_add(c, x, ggml_mul(c, v, gate));
}

int main() {
    int n_runs = 0, n_fail = 0;
    struct { int n, S, T; } sizes[] = { { 5120, 4, 64 }, { 5120, 4, 131 }, { 64, 4, 401 }, { 16, 4, 97 }, { 272, 3, 130 }, { 96, 2, 77 }, { 4096, 1, 66 } };
    for (const auto & z : sizes) for (int kind = 0; kind < 6; ++kind) {
        const bool with_q = kind%2 == 0, with_mask = kind < 4;
        // values of the usual size; and keys and queries so close that the sigmoid is near 1, or of no size at all
        const float size = kind == 3 ? 1e-20f : kind == 2 ? 30.0f : 1.0f;
        ggml_init_params ip = { (size_t) 80*z.n*(z.S + 1)*z.T + ((size_t) 16 << 20), nullptr, false };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * x  = ggml_new_tensor_3d(c, GGML_TYPE_F32, z.n, z.S, z.T), * kv = ggml_new_tensor_2d(c, GGML_TYPE_F32, z.n*(z.S + 1), z.T);
        ggml_tensor * wk = ggml_new_tensor_2d(c, GGML_TYPE_F32, z.n*z.S, 1), * wq = with_q ? ggml_new_tensor_2d(c, GGML_TYPE_F32, z.n*z.S, 1) : nullptr;
        ggml_tensor * mask = with_mask ? ggml_new_tensor_1d(c, GGML_TYPE_F32, z.T) : nullptr;
        fill(x, size);
        fill(kv, 0.3f*size);
        fill(wk, 1.0f);
        if (wq) fill(wq, 1.0f);
        if (kind == 2) for (int t = 0; t < z.T; t += 2) memcpy((float *) kv->data + (size_t) t*kv->ne[0], (const float *) x->data + (size_t) t*z.n*z.S, (size_t) z.n*z.S*sizeof(float));
        if (mask) for (int t = 0; t < z.T; ++t) ((float *) mask->data)[t] = t%5 == 3 ? 0.0f : 1.0f;
        if (!ggml_engram_add_fits(x, kv)) {
            printf("not in one operation here: nothing to test\n");
            return 0;
        }
        const float eps = 1e-6f, factor = 1.0f/sqrtf((float) z.n);
        ggml_tensor * want = one_by_one(c, x, kv, wk, wq, mask, eps, factor), * got = ggml_engram_add(c, x, kv, wk, wq, mask, eps, factor);
        ggml_cgraph * g1 = ggml_new_graph(c), * g2 = ggml_new_graph(c);
        ggml_build_forward_expand(g1, want);
        ggml_build_forward_expand(g2, got);
        ggml_graph_compute_with_ctx(c, g1, 4);
        const std::vector<uint8_t> streams((const uint8_t *) x->data, (const uint8_t *) x->data + ggml_nbytes(x));
        void * const other = got->data;
        for (int nth : { 1, 2, 3, 5, 8, 32 }) for (bool over : { false, true }) {
            got->data = over ? x->data : other;
            if (!over) memset(other, 0xaa, ggml_nbytes(got));
            ggml_graph_compute_with_ctx(c, g2, nth);
            ++n_runs;
            if (memcmp(got->data, want->data, ggml_nbytes(want)) != 0 && n_fail++ < 10) {
                printf("FAILED: %d values, %d streams, %d tokens, kind %d, %d threads%s: other results\n", z.n, z.S, z.T, kind, nth, over ? ", over the streams" : "");
            }
            memcpy(x->data, streams.data(), streams.size());
        }
        ggml_free(c);
    }
    printf("%d runs, %d failed\n", n_runs, n_fail);
    return n_fail ? 1 : 0;
}
