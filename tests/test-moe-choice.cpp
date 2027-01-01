// The choice of the experts of DeepSeek-V4 in one node of the graph (ggml_moe_choice_find in ggml.c) or in the six it is made of: the same
// experts in the same order, with the same weights bit for bit, for any number of threads and wherever the allocator puts the
// tensors. Random scores, some of them equal. No model.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(99);
    int n_cases = 0, n_fail = 0, n_joined = 0;
    std::vector<uint8_t> work;
    for (int n : { 384, 64, 27, 1024 }) for (int k : { 6, 1, 16 }) for (int rows : { 1, 2, 3, 5, 31, 256, 2048 }) {
        const int n_layers = 3;
        ggml_init_params ip = { (size_t) 8*n*rows*n_layers + ((size_t) 2 << 20), nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        std::normal_distribution<float> g(-1, 2), wide(-8, 12);
        std::vector<ggml_tensor *> x(n_layers), b(n_layers);
        for (int il = 0; il < n_layers; ++il) {
            x[il] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows);
            b[il] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
            // in the second layer many scores are the same, and the bias is zero
            for (int64_t i = 0; i < ggml_nelements(x[il]); ++i) ((float *) x[il]->data)[i] = il == 1 ? (float) (rng()%5) : il == 2 ? wide(rng) : g(rng);
            for (int i = 0; i < n; ++i) ((float *) b[il]->data)[i] = il == 1 ? 0.0f : 0.05f*g(rng);
        }
        for (int nth : { 1, 2, 3, 8, 32 }) {
            std::vector<char> ref;
            for (int way = 0; way < 4; ++way) {   // node by node; in one; in one, but the graph does not say that nothing else reads the steps; in one with the scaling after it
                ggml_init_params ip2 = { (size_t) 1 << 20, nullptr, true };
                ggml_context * c = ggml_init(ip2);
                ggml_cgraph * gf = ggml_new_graph(c);
                std::vector<ggml_tensor *> out;
                for (int il = 0; il < n_layers; ++il) {
                    ggml_tensor * logits = ggml_scale(c, x[il], 1.25f);
                    ggml_tensor * probs = ggml_sqrt_softplus(c, logits);
                    if (way != 2) probs->flags |= GGML_TENSOR_FLAG_MOE_CHOICE;
                    ggml_tensor * ids = ggml_top_k(c, ggml_add(c, probs, b[il]), k);
                    ggml_tensor * w = ggml_reshape_2d(c, ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, n, rows), ids), k, rows);
                    w = ggml_div(c, w, ggml_sum_rows(c, w));
                    w = ggml_scale(c, ggml_reshape_3d(c, w, 1, k, rows), 2.3f);
                    ggml_build_forward_expand(gf, w);
                    out.push_back(ggml_cont(c, ids));
                    out.push_back(ggml_scale(c, w, 2.0f));
                    for (int i = 0; i < 2; ++i) { ggml_set_output(out[out.size() - 1 - i]); ggml_build_forward_expand(gf, out[out.size() - 1 - i]); }
                }
                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
                if (!ggml_gallocr_alloc_graph(galloc, gf)) { printf("FAILED: no memory\n"); return 1; }
                ggml_moe_choice_enable(way != 0);
                ggml_draft_join_enable(way == 3 ? 2 : 1);
                const int joined = ggml_graph_n_moe_choices(gf, nth), want = way % 2 == 1 && rows <= 128*nth ? n_layers : 0;
                if (joined != want && n_fail++ < 10) printf("FAILED: %d choices in one node, not %d: %d of %d, %d tokens, %d threads, way %d\n", joined, want, k, n, rows, nth, way);
                const int scaled = ggml_graph_n_moe_scaled(gf, nth);
                if (scaled != (way == 3 ? want : 0) && n_fail++ < 10) printf("FAILED: %d choices scale the weights, %d of %d, %d tokens, %d threads, way %d\n", scaled, k, n, rows, nth, way);
                n_joined += joined;
                ggml_cplan plan = ggml_graph_plan(gf, nth);
                if (work.size() < plan.work_size + 64) work.resize(plan.work_size + 64);
                plan.work_data = work.data();
                ggml_graph_compute(gf, &plan);
                std::vector<char> all;
                for (ggml_tensor * t : out) all.insert(all.end(), (const char *) t->data, (const char *) t->data + ggml_nbytes(t));
                if (way == 0) ref = all;
                if (all != ref && n_fail++ < 10) printf("FAILED: other results: %d of %d, %d tokens, %d threads, way %d\n", k, n, rows, nth, way);
                ++n_cases;
                ggml_gallocr_free(galloc);
                ggml_free(c);
            }
        }
        ggml_free(ctx);
    }
    ggml_moe_choice_enable(-1);
    ggml_draft_join_enable(-1);
    // the estimate of the function, over all that a score can be
    float off = 0;
    std::vector<float> xs(1 << 20);
    for (int part = 0; part < 16; ++part) {
        for (size_t i = 0; i < xs.size(); ++i) xs[i] = -40.0f + 5.0f*(part + (float) i/xs.size());
        off = std::max(off, ggml_moe_estimate_error(xs.data(), (int) xs.size()));
    }
    for (float x : { -1e30f, -1000.0f, -104.0f, -88.0f, 21.0f, 89.0f, 1000.0f, 1e30f }) for (int i = 0; i < 16; ++i) { xs[i] = x; if (i == 15) off = std::max(off, ggml_moe_estimate_error(xs.data(), 16)); }
    printf("the estimate is off by %.1e at most\n", off);
    if (!(off < 0.0005f)) ++n_fail;
    printf("%d graphs, %d choices made in one node, %d failed\n", n_cases, n_joined, n_fail);
    return n_fail || n_joined == 0 ? 1 : 0;
}
