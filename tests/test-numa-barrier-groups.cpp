// The barrier in two levels (GGML_NUMA_BARRIER): a graph of a few hundred nodes, each reading what the one before
// wrote, computed by several threads in groups, gives what one thread gives. A thread that went on before the
// others were done would read half-written values; a barrier that let one wait forever would not finish (the test
// runs under a timeout). The groups are forced, so the check runs on a machine with one NUMA node too.
//
//   test-numa-barrier-groups [N]   N groups (2 by default)

#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int n_fail = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "%s:%d: FAILED: %s\n", __FILE__, __LINE__, #cond); \
        n_fail++; \
    } \
} while (0)

static std::vector<float> run(int n_tokens, int n_layers, int n_threads, uint32_t seed) {
    const int n_embd = 512, n_expert = 8, n_used = 2;
    ggml_init_params ip = { (size_t) 512 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto fill = [&](ggml_tensor * t, float scale) {
        std::vector<float> f((size_t) ggml_nelements(t));
        for (auto & v : f) v = scale*nd(rng);
        if (t->type == GGML_TYPE_F32) memcpy(t->data, f.data(), f.size()*sizeof(float));
        else ggml_quantize_chunk(t->type, f.data(), t->data, 0, ggml_nrows(t), t->ne[0], nullptr, nullptr);
    };

    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    fill(x, 1.0f);
    ggml_tensor * w  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_embd, n_embd);
    fill(w, 0.05f);
    ggml_tensor * we = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, n_embd, n_embd, n_expert);
    fill(we, 0.05f);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
    for (int t = 0; t < n_tokens; ++t) for (int i = 0; i < n_used; ++i) ((int32_t *) ids->data)[t*n_used + i] = (t + 3*i) % n_expert;

    // each layer: a matrix product, the experts, a norm and a softmax over the result, all reading the layer before
    ggml_tensor * cur = x;
    for (int il = 0; il < n_layers; ++il) {
        ggml_tensor * y = ggml_mul_mat(ctx, w, cur);
        ggml_tensor * e = ggml_mul_mat_id(ctx, we, ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens), ids);
        e = ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, e, 1, 0, 2, 3)));
        e = ggml_reshape_2d(ctx, e, n_embd, n_tokens);
        cur = ggml_add(ctx, cur, ggml_add(ctx, y, e));
        cur = ggml_rms_norm(ctx, cur, 1e-6f);
        cur = ggml_add(ctx, cur, ggml_soft_max(ctx, ggml_scale(ctx, cur, 0.5f)));
    }
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 16384, false);
    ggml_build_forward_expand(gf, cur);
    ggml_graph_compute_with_ctx(ctx, gf, n_threads);
    std::vector<float> out((float *) cur->data, (float *) cur->data + ggml_nelements(cur));
    ggml_free(ctx);
    return out;
}

int main(int argc, char ** argv) {
    const int n_groups = argc > 1 ? atoi(argv[1]) : 2;
    setenv("GGML_NUMA_BARRIER", std::to_string(n_groups).c_str(), 1);

    for (int n_tokens : { 1, 8, 64 }) {
        const int n_layers = 40;
        const std::vector<float> ref = run(n_tokens, n_layers, 1, 7);
        for (int n_threads : { 2*n_groups, 2*n_groups + 1, 3*n_groups, 8 }) {
            for (int rep = 0; rep < 3; ++rep) {
                const std::vector<float> y = run(n_tokens, n_layers, n_threads, 7);
                size_t n_bad = 0;
                double max_err = 0.0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    const double err = std::fabs((double) y[i] - ref[i]);
                    max_err = std::max(max_err, err);
                    n_bad += !(err <= 1e-3*std::fabs(ref[i]) + 1e-4) || std::isnan(y[i]);
                }
                if (rep == 0 || n_bad) {
                    printf("%d groups, %2d token(s), %d threads: %zu of %zu values differ (largest difference %.2e)\n",
                            n_groups, n_tokens, n_threads, n_bad, ref.size(), max_err);
                }
                CHECK(n_bad == 0);
            }
        }
    }
    printf(n_fail ? "%d check(s) FAILED\n" : "OK\n", n_fail);
    return n_fail ? 1 : 0;
}
