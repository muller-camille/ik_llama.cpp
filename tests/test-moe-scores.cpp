// The scores of the experts of a batch with the tiles of AMX first and exactly for those that can be chosen only (GGML_MOE_SCORES,
// ggml_compute_forward_moe_scores in ggml.c), against the product that computes all of them: the same experts in the same order, with
// the same weights bit for bit. Random gates and activations, and some for which the bound has little to go by: experts that are
// nearly or exactly the same, values far apart in size, too large, or not numbers. No model.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

extern "C" int iqk_amx_bf16(void);

enum { RANDOM, LIKE_A_MODEL, NEARLY_THE_SAME, SOME_THE_SAME, SIZES, LARGE, SMALL, NOT_A_NUMBER, NO_BIAS, N_KINDS };
static const char * const k_kinds[N_KINDS] = { "random", "like a model", "nearly the same", "some the same", "sizes far apart", "large", "small", "one not a number", "no bias" };

//   test-moe-scores [k n]     part k of n, 0 <= k < n; without numbers all of them
int main(int argc, char ** argv) {
    const int part = argc > 2 ? atoi(argv[1]) : 0, n_parts = argc > 2 ? std::max(1, atoi(argv[2])) : 1;
    std::mt19937 rng(41 + part);
    std::normal_distribution<float> g;
    int n_graphs = 0, n_fail = 0, n_case = 0;
    std::vector<uint8_t> work;
    for (int kind = 0; kind < N_KINDS; ++kind) for (int n : { 5120, 256 }) for (int n_expert : { 384, 100 }) for (int k : { 6, 16, 1 }) for (int rows : { 64, 333 }) {
        if (n_case++ % n_parts != part) continue;
        ggml_init_params ip = { (size_t) 7*n*n_expert + (size_t) 4*n*rows + ((size_t) 2 << 20), nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n_expert), * w16 = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, n, n_expert);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows), * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_expert);
        w16->flags |= GGML_TENSOR_FLAG_F32_VALUES;
        auto wd = (float *) w->data;
        auto xd = (float *) x->data;
        for (int e = 0; e < n_expert; ++e) for (int i = 0; i < n; ++i) {
            float v = g(rng);
            if (kind == NEARLY_THE_SAME && e > 0) v = wd[i]*(rng() % 50 ? 1.0f : 1.01f);
            if (kind == SOME_THE_SAME && e % 3)   v = wd[(size_t) (e - e % 3)*n + i];
            if (kind == SIZES) v = std::ldexp(v, (int) (rng() % 40) - 20);
            if (kind == LARGE) v *= 1e18f;
            if (kind == SMALL) v *= 1e-25f;
            // as the server makes them: the upper half of the bits, and nothing else in the matrix of floats
            uint32_t u;
            memcpy(&u, &v, 4);
            u &= 0xffff0000u;
            memcpy(wd + (size_t) e*n + i, &u, 4);
            ((uint16_t *) w16->data)[(size_t) e*n + i] = (uint16_t) (u >> 16);
        }
        for (int t = 0; t < rows; ++t) for (int i = 0; i < n; ++i) {
            float v = g(rng);
            // a token that goes with some of the experts
            if (kind == LIKE_A_MODEL || kind == NO_BIAS) for (int j = 0; j < 8; ++j) v += 0.2f*wd[(size_t) ((t*7 + j*j*5) % n_expert)*n + i];
            if (kind == SIZES) v = std::ldexp(v, (int) (rng() % 40) - 20);
            if (kind == LARGE) v *= t % 2 ? 1e19f : 1e3f;
            if (kind == SMALL) v *= t % 2 ? 1e-19f : 1.0f;
            xd[(size_t) t*n + i] = v/std::sqrt((float) n);
        }
        if (kind == NOT_A_NUMBER) {
            xd[(size_t) (rng() % rows)*n + rng() % n] = std::numeric_limits<float>::quiet_NaN();
            xd[(size_t) (rng() % rows)*n + rng() % n] = std::numeric_limits<float>::infinity();
        }
        for (int e = 0; e < n_expert; ++e) ((float *) b->data)[e] = kind == NO_BIAS ? 0.0f : 0.05f*g(rng);
        for (int nth : { 1, 3, 4 }) {
            std::vector<char> ref;
            // the matrix of floats; the one in 16 bits; the same with the tiles
            for (int way = 0; way < 3; ++way) {
                ggml_init_params ip2 = { (size_t) 1 << 20, nullptr, true };
                ggml_context * c = ggml_init(ip2);
                ggml_cgraph * gf = ggml_new_graph(c);
                ggml_tensor * scores = ggml_mul_mat(c, way ? w16 : w, x);
                ggml_tensor * probs  = ggml_sqrt_softplus(c, scores);
                scores->flags |= GGML_TENSOR_FLAG_MOE_SCORES;
                probs->flags  |= GGML_TENSOR_FLAG_MOE_CHOICE;
                ggml_tensor * ids = ggml_top_k(c, ggml_add(c, probs, b), k);
                ggml_tensor * p   = ggml_reshape_2d(c, ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, n_expert, rows), ids), k, rows);
                p = ggml_div(c, p, ggml_sum_rows(c, p));
                ggml_build_forward_expand(gf, p);
                ggml_tensor * out[2] = { ggml_cont(c, ids), ggml_scale(c, p, 2.0f) };
                for (auto * t : out) { ggml_set_output(t); ggml_build_forward_expand(gf, t); }
                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
                if (!ggml_gallocr_alloc_graph(galloc, gf)) { printf("FAILED: no memory\n"); return 1; }
                ggml_moe_scores_enable(way == 2);
                int64_t tokens[2], exact[2];
                ggml_moe_scores_count(&tokens[0], &exact[0]);
                ggml_cplan plan = ggml_graph_plan(gf, nth);
                if (work.size() < plan.work_size + 64) work.resize(plan.work_size + 64);
                plan.work_data = work.data();
                ggml_graph_compute(gf, &plan);
                ggml_moe_scores_count(&tokens[1], &exact[1]);
                std::vector<char> all;
                for (auto * t : out) all.insert(all.end(), (const char *) t->data, (const char *) t->data + ggml_nbytes(t));
                if (way == 0) ref = all;
                // for a token whose scores are not numbers any expert will do, and the weights are not numbers either
                bool same = all.size() == ref.size();
                for (size_t i = 0; same && i < all.size(); i += 4) {
                    float u, v;
                    memcpy(&u, &all[i], 4);
                    memcpy(&v, &ref[i], 4);
                    same = memcmp(&u, &v, 4) == 0 || (i >= ggml_nbytes(out[0]) && u != u && v != v);
                }
                // a thread chooses for 128 tokens at most, else the choice is not made in one node
                const int64_t want = way == 2 && iqk_amx_bf16() && rows <= 128*nth ? rows : 0;
                if ((!same || tokens[1] - tokens[0] != want) && n_fail++ < 20) {
                    printf("FAILED: %s, %d of %d experts, %d values, %d tokens, %d threads, way %d: %s, %d tokens through the tiles instead of %d\n",
                            k_kinds[kind], k, n_expert, n, rows, nth, way, same ? "the same" : "other results", (int) (tokens[1] - tokens[0]), (int) want);
                }
                if (way == 2 && nth == 4 && k == 6 && rows == 333 && n_expert == 384 && n == 5120 && want) {
                    printf("%-16s %6.1f of %d scores computed exactly for a token\n", k_kinds[kind], (double) (exact[1] - exact[0])/rows, n_expert);
                }
                ++n_graphs;
                ggml_gallocr_free(galloc);
                ggml_free(c);
            }
        }
        ggml_free(ctx);
    }
    ggml_moe_scores_enable(-1);
    printf("%d graphs, %d failed\n", n_graphs, n_fail);
    return n_fail ? 1 : 0;
}
