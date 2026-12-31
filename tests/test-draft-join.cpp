// The small steps of a few tokens that the threads do on the way (GGML_DRAFT_JOIN, ggml.c) against the same steps one by one:
// the sum of the experts with the shared one and the hyper-connections after it, the norm of what goes into the next sublayer,
// the rotation of the results of the attention, and the copy that the next product does without. Every bit has to be the same,
// in graphs whose memory is shared out as for the model, where a result lies in the place of what nothing reads any more.
//
//   test-draft-join [k n]      part k of n; without numbers: all of them

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../ggml/src/iqk/iqk_mul_mat.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static std::mt19937 rng(515);

static int n_graphs = 0, n_fail = 0;
static long n_joined = 0;

static ggml_tensor * floats(ggml_context * ctx, int n0, int n1 = 1, int n2 = 1, float scale = 1.0f) {
    std::normal_distribution<float> nd(0.0f, scale);
    ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n0, n1, n2);
    for (int64_t i = 0; i < ggml_nelements(t); ++i) ((float *) t->data)[i] = nd(rng);
    return t;
}

static ggml_tensor * weights(ggml_context * ctx, ggml_type type, int n0, int n1, int n2 = 1) {
    ggml_tensor * t = ggml_new_tensor_3d(ctx, type, n0, n1, n2);
    std::normal_distribution<float> nd(0.0f, 0.02f);
    std::vector<float> rows((size_t) n0*16);
    for (int64_t r = 0; r < ggml_nrows(t); r += 16) {
        for (auto & v : rows) v = nd(rng);
        ggml_quantize_chunk(type, rows.data(), (char *) t->data + r*t->nb[1], 0, 16, n0, nullptr, nullptr);
    }
    return t;
}

// The experts, the shared expert, the hyper-connections, and the norm in front of the next sublayer: two sublayers of a layer
struct layer_inputs { ggml_tensor * experts, * w, * shared, * in2, * pre, * fn, * fn2, * scale, * bias, * norm, * norm2, * x; };

static void test_sums(int ne0, int T, const std::vector<int> & threads) {
    constexpr int S = 4, M = 24, K = 6;
    ggml_init_params ip = { (size_t) 4*ne0*(T*(2*K + 3*S + 8) + 2*S*M + 8) + ((size_t) 4 << 20), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    layer_inputs in;
    in.experts = floats(ctx, ne0, K, T);      in.w     = floats(ctx, 1, K, T, 0.3f);
    in.shared  = floats(ctx, ne0, T);         in.in2   = floats(ctx, ne0, T);
    in.pre     = floats(ctx, S, T);           in.x     = floats(ctx, ne0, S, T, 2.0f);
    in.fn      = floats(ctx, ne0*S, M, 1, 0.02f); in.fn2 = floats(ctx, ne0*S, M, 1, 0.02f);
    in.scale   = floats(ctx, 3);              in.bias  = floats(ctx, M);
    in.norm    = floats(ctx, ne0);            in.norm2 = floats(ctx, ne0);
    std::vector<float> ref;
    for (int nth : threads) for (int way = 0; way < 3; ++way) { // 0: one by one; 1: joined; 2: joined, the experts' sum looked at in between
        ggml_draft_join_enable(way != 0);
        ggml_init_params ip2 = { (size_t) 1 << 20, nullptr, true };
        ggml_context * c = ggml_init(ip2);
        ggml_cgraph * gf = ggml_new_graph(c);
        const auto hc_pre = [&] (ggml_tensor * x, ggml_tensor * fn, ggml_tensor * pre, ggml_tensor ** summed, ggml_tensor ** all) {
            ggml_tensor * proj = ggml_hc_proj(c, fn, x, pre, 1e-6f);
            *summed = ggml_view_2d(c, proj, ne0, T, ne0*sizeof(float), ggml_hc_proj_sum_offset(M, T)*sizeof(float));
            *all    = ggml_hc_pre(c, ggml_view_2d(c, proj, M, T, M*sizeof(float), 0), in.scale, in.bias, S, 5, 1e-6f, 0.0f);
            ggml_build_forward_expand(gf, *all);
        };
        const auto post_of = [&] (ggml_tensor * all) { return ggml_view_2d(c, all, S, T, S*sizeof(float), S*T*sizeof(float)); };
        const auto comb_of = [&] (ggml_tensor * all) { return ggml_view_3d(c, all, S, S, T, S*sizeof(float), S*S*sizeof(float), 2*S*T*sizeof(float)); };
        const auto pre_of  = [&] (ggml_tensor * all) { return ggml_view_2d(c, all, S, T, S*sizeof(float), 0); };
        ggml_tensor * x = ggml_scale(c, in.x, 1.0f), * summed, * all, * out[4];
        // the first sublayer, up to its norm
        hc_pre(x, in.fn, in.pre, &summed, &all);
        ggml_tensor * n1 = ggml_fused_rms_norm(c, summed, in.norm, 1e-6f);
        ggml_build_forward_expand(gf, n1);
        out[0] = ggml_scale(c, n1, 3.0f);
        // the experts, in memory that is given back after their sum
        ggml_tensor * shared  = ggml_add(c, in.shared, ggml_scale(c, n1, 0.5f));
        ggml_build_forward_expand(gf, shared);
        ggml_tensor * experts = ggml_scale(c, in.experts, 2.0f), * w = ggml_scale(c, in.w, 0.7f);
        ggml_tensor * sum     = ggml_mul_multi_add(c, experts, w);
        ggml_build_forward_expand(gf, sum);
        out[1] = way == 2 ? ggml_scale(c, sum, 1.0f) : nullptr;
        if (out[1]) ggml_build_forward_expand(gf, out[1]);
        ggml_tensor * y = ggml_hc_post_inplace(c, ggml_add(c, sum, shared), post_of(all), x, comb_of(all)), * all2;
        // the second one
        hc_pre(y, in.fn2, pre_of(all), &summed, &all2);
        ggml_tensor * n2 = ggml_fused_rms_norm(c, summed, in.norm2, 1e-6f);
        out[2] = ggml_scale(c, n2, 1.0f);
        ggml_build_forward_expand(gf, out[2]);
        out[3] = ggml_scale(c, ggml_hc_post_inplace(c, ggml_add(c, in.in2, n2), post_of(all2), y, comb_of(all2)), 1.0f);
        std::vector<ggml_tensor *> looked_at = { out[0], out[2], out[3] };
        for (ggml_tensor * t : looked_at) { ggml_set_output(t); ggml_build_forward_expand(gf, t); }
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        if (!ggml_gallocr_alloc_graph(galloc, gf)) { printf("no memory\n"); exit(1); }

        const int joined = ggml_graph_n_draft_joined(gf, nth), norms = nth > T && ne0 >= 1024 ? 2 : 0, sums = nth > T && ne0 >= 1024 && ne0*K*T >= 16384 ? 3 : 0;
        const int want = way == 0 ? 0 : way == 1 ? norms + sums : norms;
        if (joined != want && n_fail++ < 20) printf("FAILED: %d nodes joined, not %d: %d values, %d tokens, %d threads, way %d\n", joined, want, ne0, T, nth, way);
        n_joined += joined;
        ggml_graph_compute_with_ctx(ctx, gf, nth);
        std::vector<float> all_values;
        for (ggml_tensor * t : looked_at) all_values.insert(all_values.end(), (const float *) t->data, (const float *) t->data + ggml_nelements(t));
        // what one by one gives does not depend on the threads only where they share the values the same way: the products with fn are
        // added up thread by thread
        if (way == 0) ref = all_values;
        if (memcmp(ref.data(), all_values.data(), ref.size()*sizeof(float)) != 0 && n_fail++ < 20) {
            printf("FAILED: the sums, %d values, %d tokens, %d threads, way %d\n", ne0, T, nth, way);
        }
        ++n_graphs;
        ggml_gallocr_free(galloc);
        ggml_free(c);
    }
    ggml_free(ctx);
}

// The attention, its results rotated back, and the two products after it with the copy between them
static void test_attention(int T, int n_kv, bool lists, const std::vector<int> & threads) {
    constexpr int D = 512, H = 64, G = 8, R = 1024;
    ggml_init_params ip = { (size_t) 512 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q = floats(ctx, D, T, H), * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, n_kv, 1), * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> f((size_t) D*n_kv);
        for (auto & v : f) v = nd(rng);
        ggml_fp32_to_fp16_row(f.data(), (ggml_fp16_t *) k->data, (int64_t) f.size());
    }
    for (int t = 0; t < T; ++t) ((int32_t *) pos->data)[t] = 70000 + t;
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, GGML_PAD(T, GGML_KQ_MASK_PAD)), * list = nullptr;
    std::fill((uint16_t *) mask->data, (uint16_t *) mask->data + ggml_nelements(mask), uint16_t(0xfc00));
    for (int t = 0; t < T; ++t) for (int i = n_kv/8 + t; i < n_kv - T + t; ++i) ((uint16_t *) mask->data)[(size_t) t*n_kv + i] = 0;
    if (lists) {
        const int n_idx = n_kv/2/32*32;
        list = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_idx, T);
        for (int t = 0; t < T; ++t) for (int i = 0; i < n_idx; ++i) ((int32_t *) list->data)[(size_t) t*n_idx + i] = 2*i + t%2;
    }
    ggml_tensor * wa = weights(ctx, GGML_TYPE_Q8_0_R8, D*H/G, R, G), * wb = weights(ctx, GGML_TYPE_Q8_0_R8, R*G, 640);
    std::vector<float> ref;
    for (int nth : threads) for (int way = 0; way < 3; ++way) { // 0: one by one; 1: joined; 2: joined, and something else reads the copy
        ggml_draft_join_enable(way != 0);
        ggml_init_params ip2 = { (size_t) 1 << 20, nullptr, true };
        ggml_context * c = ggml_init(ip2);
        ggml_cgraph * gf = ggml_new_graph(c);
        ggml_tensor * a = ggml_flash_attn_ext(c, ggml_scale(c, q, 0.8f), k, k, mask, 0.05f, 0.0f, 0.0f);
        a->src[5] = list;
        ggml_flash_attn_ext_set_draft(a);   // as the model does: from 8 tokens on it would be a batch
        a = ggml_rope_ext_inplace(c, ggml_reshape_3d(c, a, D, H, T), pos, nullptr, 64, 0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        a->op = GGML_OP_ROPE_BACK;
        a->op_params[15] = 1;
        ggml_tensor * oa = ggml_mul_mat(c, wa, ggml_permute(c, ggml_reshape_3d(c, a, D*H/G, G, T), 0, 2, 1, 3));
        oa = ggml_cont_2d(c, ggml_permute(c, oa, 0, 2, 1, 3), R*G, T);
        if (way != 2) oa->flags |= GGML_TENSOR_FLAG_READ_ONCE;
        std::vector<ggml_tensor *> looked_at = { ggml_scale(c, ggml_mul_mat(c, wb, oa), 1.0f) };
        ggml_build_forward_expand(gf, looked_at[0]);
        if (way == 2) looked_at.push_back(ggml_scale(c, oa, 1.0f));
        for (ggml_tensor * t : looked_at) { ggml_set_output(t); ggml_build_forward_expand(gf, t); }
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        if (!ggml_gallocr_alloc_graph(galloc, gf)) { printf("no memory\n"); exit(1); }
        const int joined = ggml_graph_n_draft_joined(gf, nth), want = way == 0 ? 0 : 1 + (way == 1 && nth > T && T > 1);
        // (with one token the copy is of one piece after the other, and the kernels may take the values of the product otherwise)
        if (T > 1 && joined != want && n_fail++ < 20) printf("FAILED: %d nodes joined, not %d: attention of %d tokens, %d threads, way %d\n", joined, want, T, nth, way);
        n_joined += joined;
        ggml_graph_compute_with_ctx(ctx, gf, nth);
        const float * y = (const float *) looked_at[0]->data;
        const std::vector<float> values(y, y + ggml_nelements(looked_at[0]));
        if (way == 0) ref = values;
        if (memcmp(ref.data(), values.data(), ref.size()*sizeof(float)) != 0 && n_fail++ < 20) {
            printf("FAILED: the attention, %d tokens, %d rows%s, %d threads, way %d\n", T, n_kv, lists ? ", lists" : "", nth, way);
        }
        ++n_graphs;
        ggml_gallocr_free(galloc);
        ggml_free(c);
    }
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    const int part = argc > 2 ? atoi(argv[1]) : 0, parts = argc > 2 ? std::max(1, atoi(argv[2])) : 1;
    int at = 0;
    const auto mine = [&] { return at++ % parts == part; };
    for (int T : { 1, 2, 3, 4, 5, 7, 8, 12, 16 }) {
        for (int ne0 : { 5120, 4096, 1040, 512 }) {
            const bool run = mine();
            if (run) test_sums(ne0, T, { 1, 2, 4, 8, 32 });
        }
        for (int n_kv : { 256, 1024 }) for (bool lists : { false, true }) {
            const bool run = mine();
            if (run) test_attention(T, n_kv, lists, { 1, 3, 8, 32 });
        }
    }
    ggml_draft_join_enable(-1);
    if (iqk_fa_plan_nodes() == 0 && ++n_fail) printf("FAILED: no attention put its results together one by one: the rotation on the way was not tested\n");
    printf("%d graphs, %ld nodes computed on the way, %ld attentions by the plan, %d failed\n", n_graphs, n_joined, iqk_fa_plan_nodes(), n_fail);
    return n_fail ? 1 : 0;
}
