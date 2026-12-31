// The shared expert and the others computed together for a few tokens (GGML_EXPERTS_JOIN, ggml.c), against the same graphs with one after
// the other: every bit has to be the same with as many threads, in graphs whose memory is shared out as for the model, where a
// result lies in the place of what nothing reads any more. Random numbers, no model.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../ggml/src/iqk/iqk_mul_mat.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::mt19937 rng(616);

static ggml_tensor * weights(ggml_context * ctx, ggml_type type, int n0, int n1, int n2 = 1) {
    ggml_tensor * t = ggml_new_tensor_3d(ctx, type, n0, n1, n2);
    std::normal_distribution<float> nd(0.0f, 0.02f);
    std::vector<float> rows((size_t) n0*16);
    for (auto & v : rows) v = nd(rng);
    for (int64_t r = 0; r < ggml_nrows(t); r += 16) {   // rows that differ, without as many random numbers
        std::rotate(rows.begin(), rows.begin() + 1 + r%7, rows.end());
        ggml_quantize_chunk(type, rows.data(), (char *) t->data + r*t->nb[1], 0, 16, n0, nullptr, nullptr);
    }
    return t;
}

struct inputs { ggml_tensor * x, * ids, * scale, * up, * gate, * down, * up_s, * gate_s, * down_s; };

// two layers one after the other; marked: the graph says that the down matrices go together
struct pair { ggml_tensor * up_s, * down; };   // the input of a shared down matrix, and the result of the others

static ggml_cgraph * build(ggml_context * c, const inputs & in, bool marked, std::vector<ggml_tensor *> & out, std::vector<pair> & pairs) {
    ggml_cgraph * gf = ggml_new_graph(c);
    ggml_tensor * x = in.x;
    for (int layer = 0; layer < 2; ++layer) {
        x = ggml_scale(c, x, layer ? 0.5f : 1.5f);
        const int64_t n = x->ne[0], T = x->ne[1];
        ggml_tensor * up_s = ggml_fused_up_gate(c, in.up_s, in.gate_s, x, GGML_UNARY_OP_SILU);
        ggml_tensor * down_s = ggml_mul_mat(c, in.down_s, up_s);
        ggml_tensor * up   = ggml_moe_up_gate(c, in.up, in.gate, ggml_reshape_3d(c, x, n, 1, T), in.ids, GGML_UNARY_OP_SILU);
        ggml_tensor * down = ggml_mul_mat_id(c, in.down, up, in.ids);
        if (marked) down->src[3] = up_s;
        for (ggml_tensor * t : { up_s, up, down_s, down }) ggml_build_forward_expand(gf, t);
        pairs.push_back({ up_s, down });
        x = ggml_add(c, ggml_mul_multi_add(c, down, in.scale), down_s);
        out.push_back(x);
    }
    for (ggml_tensor * t : out) { ggml_set_output(t); ggml_build_forward_expand(gf, t); }
    return gf;
}

int main() {
    int n_graphs = 0, n_fail = 0, n_joined = 0;
    long stolen = iqk_share_stolen();
    struct { int n, n_ff, n_expert, n_used; } sizes[] = { { 1280, 1152, 9, 4 }, { 2560, 640, 5, 3 }, { 320, 96, 7, 2 } };
    for (const auto & z : sizes) for (const int T : { 1, 2, 3, 5, 8, 9 }) {
        ggml_init_params ip = { (size_t) 3*z.n*z.n_ff*(z.n_expert + 4) + ((size_t) 4 << 20), nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        inputs in;
        in.up_s   = weights(ctx, GGML_TYPE_Q8_0_R8, z.n, z.n_ff);
        in.gate_s = weights(ctx, GGML_TYPE_Q8_0_R8, z.n, z.n_ff);
        in.down_s = weights(ctx, GGML_TYPE_Q8_0_R8, z.n_ff, z.n);
        in.up     = weights(ctx, GGML_TYPE_MXFP4_R8, z.n, z.n_ff, z.n_expert);
        in.gate   = weights(ctx, GGML_TYPE_MXFP4_R8, z.n, z.n_ff, z.n_expert);
        in.down   = weights(ctx, GGML_TYPE_MXFP4_R8, z.n_ff, z.n, z.n_expert);
        in.x      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, z.n, T);
        in.ids    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, z.n_used, T);
        in.scale  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, z.n_used, T);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int64_t i = 0; i < ggml_nelements(in.x); ++i) ((float *) in.x->data)[i] = nd(rng);
        for (int64_t i = 0; i < ggml_nelements(in.scale); ++i) ((float *) in.scale->data)[i] = 0.25f + 0.1f*(i%5);
        for (int t = 0; t < T; ++t) {
            std::vector<int32_t> e(z.n_expert);
            for (int i = 0; i < z.n_expert; ++i) e[i] = i;
            std::shuffle(e.begin(), e.end(), rng);
            memcpy((int32_t *) in.ids->data + (size_t) t*z.n_used, e.data(), z.n_used*sizeof(int32_t));
        }
        std::vector<float> ref;
        for (const int nth : { 1, 2, 3, 4, 7, 16 }) for (int way = 0; way < 4; ++way) {
            // with as many threads: a part of a matrix that is not a multiple of 16 rows can go through another kernel
            if (way == 0) ref.clear();
            // one after the other; together; together, but the graph does not say so for the down matrices; or it does, and still the
            // result of the others lies where the input of the shared one is, which only holds one after the other
            ggml_experts_join_enable(way > 0);
            ggml_init_params ip2 = { ggml_tensor_overhead()*128 + ggml_graph_overhead(), nullptr, true };
            ggml_context * c = ggml_init(ip2);
            std::vector<ggml_tensor *> out;
            std::vector<pair> pairs;
            ggml_cgraph * gf = build(c, in, way != 2, out, pairs);
            ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
            if (!ggml_gallocr_alloc_graph(alloc, gf)) { printf("no memory\n"); return 1; }
            std::vector<std::vector<float>> places;
            if (way == 3) for (const pair & p : pairs) {
                places.emplace_back((size_t) ggml_nelements(p.down) + 16);
                p.up_s->data = p.down->data = (void *) (((uintptr_t) places.back().data() + 63) & ~(uintptr_t) 63);
            }
            const int joined = ggml_graph_n_experts_joined(gf, nth);
            if (way == 0 || nth == 1 || T > 8 ? joined != 0 : joined != (way == 1 ? 4 : 2)) {
                if (n_fail++ < 10) printf("FAILED: %d nodes computed with others, %d tokens, %d threads, way %d\n", joined, T, nth, way);
            }
            n_joined += joined;
            ggml_cplan plan = ggml_graph_plan(gf, nth);
            std::vector<uint8_t> work(plan.work_size + 64, 0x55);
            plan.work_data = work.data();
            ggml_graph_compute(gf, &plan);
            std::vector<float> got;
            for (ggml_tensor * t : out) got.insert(got.end(), (const float *) t->data, (const float *) t->data + ggml_nelements(t));
            if (ref.empty()) ref = got;
            ++n_graphs;
            if (memcmp(got.data(), ref.data(), ref.size()*sizeof(float)) != 0 && n_fail++ < 10) {
                printf("FAILED: other results with %d values, %d rows, %d tokens, %d threads, way %d\n", z.n, z.n_ff, T, nth, way);
            }
            ggml_gallocr_free(alloc);
            ggml_free(c);
        }
        ggml_free(ctx);
    }
    ggml_experts_join_enable(-1);
    stolen = iqk_share_stolen() - stolen;
    printf("%d graphs, %d nodes computed with the one before them, %ld units taken from other threads, %d failed\n", n_graphs, n_joined, stolen, n_fail);
    return n_fail || n_joined == 0 ? 1 : 0;
}
