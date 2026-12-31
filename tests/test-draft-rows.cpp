// How sure a drafter is of its tokens, computed by the threads with its graph (src/llama-draft-rows.h), against the function that one
// thread called after it: the same values bit for bit, for any number of threads. Random logits, no model.

#include "../src/llama-draft-rows.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "sampling.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(7);
    int n_cases = 0, n_fail = 0;
    for (int n : { 129280, 32000, 1003, 9 }) for (int n_rows : { 1, 4, 7 }) for (int nth : { 1, 2, 3, 4, 8, 32 }) {
        ggml_init_params ip = { (size_t) 8*n*n_rows + ((size_t) 1 << 20), nullptr, false }, ip2 = { (size_t) 1 << 20, nullptr, true };
        ggml_context * ctx = ggml_init(ip), * c = ggml_init(ip2);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n_rows);
        std::normal_distribution<float> g(0, rng()%2 ? 1.0f : 6.0f);
        for (int64_t i = 0; i < ggml_nelements(x); ++i) ((float *) x->data)[i] = g(rng);
        if (n_rows > 1) for (int i = 0; i < 2; ++i) ((float *) x->data)[n + n/2 + i] = 60.0f;   // two equal largest values, and the rest far away
        static llama_draft_row_fn fn;
        fn = common_top_prob;
        ggml_cgraph * gf = ggml_new_graph(c);
        ggml_tensor * logits = ggml_scale(c, x, 1.5f), * tokens = ggml_argmax(c, logits), * rows = llama_draft_rows(c, tokens, logits, &fn);
        if (!rows) { printf("FAILED: no node\n"); return 1; }
        ggml_build_forward_expand(gf, logits);
        ggml_build_forward_expand(gf, tokens);
        ggml_build_forward_expand(gf, rows);
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        if (!ggml_gallocr_alloc_graph(galloc, gf)) { printf("FAILED: no memory\n"); return 1; }
        ggml_cplan plan = ggml_graph_plan(gf, nth);
        std::vector<uint8_t> work(plan.work_size + 64);
        plan.work_data = work.data();
        ggml_graph_compute(gf, &plan);
        for (int r = 0; r < n_rows; ++r) {
            // the logits and the tokens are read after the graph too: they have to be there still
            const float * row = (const float *) logits->data + (size_t) r*n;
            const float max = *std::max_element(row, row + n), want = common_top_prob(row, n, max);
            const float scaled = ((const float *) x->data)[(size_t) r*n]*1.5f;
            ++n_cases;
            if (memcmp((const char *) rows->data + 4*r, &want, 4) != 0 || row[((const int32_t *) tokens->data)[r]] != max || row[0] != scaled) {
                if (n_fail++ < 10) printf("FAILED: %d logits, row %d of %d, %d threads\n", n, r, n_rows, nth);
            }
        }
        ggml_gallocr_free(galloc);
        ggml_free(c);
        ggml_free(ctx);
    }
    printf("%d rows, %d failed\n", n_cases, n_fail);
    return n_fail ? 1 : 0;
}
