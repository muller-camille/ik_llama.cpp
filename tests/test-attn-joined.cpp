// The attention of a batch of DeepSeek-V4 through the tiles of AMX, with the rotation of its queries before it and the one of its
// results after it: computed together (ggml_attn_joined in ggml.c) or as three nodes, the rotated queries and the results are
// the same bit for bit. Random numbers, no model. Does nothing where there is no AMX.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../ggml/src/iqk/iqk_amx.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::mt19937 rng(2912);
static int rnd(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }

struct shape { int H, T, n_rows, n_list, n_rot, mode; bool two_parts, flipped; };

int main() {
    iqk_amx_attn_enable(1);
    const int D = 512;
    if (!iqk_amx_attn() || !iqk_amx_attn_fits(GGML_TYPE_F16, GGML_TYPE_F16, 1, D, D, 0.0f)) {
        printf("no AMX-BF16 here: nothing to test\n");
        return 0;
    }
    int n_cases = 0, n_fail = 0, n_joined = 0;
    const std::vector<shape> shapes = {
        { 64, 40, 700, 160, 64, 0, true,  true  },   // DeepSeek-V4: the last 64 values, the cache in two parts
        { 64, 40, 700, 160, 64, 0, false, true  },
        { 16, 33, 300,  64, 64, 0, true,  true  },
        { 16, 70, 300,  50, 64, 2, true,  true  },
        {  5, 41, 200,  32, 40, 0, false, false },   // the first values, and some that no register of 16 takes
        {  7, 35, 200,  33, 24, 2, true,  true  },
        { 64,  9, 400,  96, 64, 0, true,  true  },
    };
    for (const auto & s : shapes) for (int round = 0; round < 2; ++round) {
        ggml_init_params ip = { (size_t) 256 << 20, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        std::normal_distribution<float> g(0, 1);
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, s.H, s.T), * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, s.T);
        for (int64_t i = 0; i < ggml_nelements(x); ++i) ((float *) x->data)[i] = g(rng);
        for (int t = 0; t < s.T; ++t) ((int32_t *) pos->data)[t] = 100000*round + 3*t;
        const int n1 = s.n_rows/3;
        ggml_tensor * k1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, 1, n1), * k2 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, 1, s.n_rows - n1);
        for (ggml_tensor * k : { k1, k2 }) for (int64_t i = 0; i < ggml_nelements(k); ++i) ((ggml_fp16_t *) k->data)[i] = ggml_fp32_to_fp16(g(rng));
        ggml_tensor * idx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_list, s.T), * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, s.n_rows, GGML_PAD(s.T, GGML_KQ_MASK_PAD));
        for (int64_t i = 0; i < ggml_nelements(mask); ++i) ((uint16_t *) mask->data)[i] = rnd(0, 9) ? 0 : 0xfc00;
        for (int t = 0; t < s.T; ++t) {
            std::vector<int32_t> all(s.n_rows);
            for (int i = 0; i < s.n_rows; ++i) all[i] = i;
            std::shuffle(all.begin(), all.end(), rng);
            // some lists name no row, those of some tokens only rows that are masked
            const int n = t%13 == 5 ? 0 : t%4 == 1 ? rnd(1, s.n_list) : s.n_list;
            std::sort(all.begin(), all.begin() + n);
            auto l = (int32_t *) idx->data + (size_t) t*s.n_list;
            for (int j = 0; j < s.n_list; ++j) l[j] = j < n ? all[j] : -1;
            if (t%13 == 7) for (int j = 0; j < n; ++j) ((uint16_t *) mask->data)[(size_t) t*s.n_rows + l[j]] = 0xfc00;
        }
        for (int nth : { 1, 2, 3, 8, 32, 48 }) {
            std::vector<float> ref;
            for (int way = 0; way < 5; ++way) {   // three nodes; all together; only the first two; only the last two; three nodes, the usual kernels
                ggml_init_params ip2 = { (size_t) 4 << 20, nullptr, true };
                ggml_context * c = ggml_init(ip2);
                ggml_cgraph * gf = ggml_new_graph(c);
                const auto rope = [&] (ggml_tensor * t, bool back) {
                    t = ggml_rope_ext_inplace(c, t, pos, nullptr, s.n_rot, s.mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
                    t->op_params[15] = s.flipped;
                    if (back) t->op = GGML_OP_ROPE_BACK;
                    return t;
                };
                const auto apart = [&] { ggml_build_forward_expand(gf, ggml_scale(c, pos->type == GGML_TYPE_I32 ? x : nullptr, 1.0f)); };
                ggml_tensor * k = k1, * node;
                if (s.two_parts) {
                    k = ggml_concat(c, k1, k2, 2);
                } else {
                    k = k2;
                }
                const int n_rows = k->ne[2];
                ggml_tensor * m = mask, * l = idx;
                ggml_tensor * q = rope(ggml_scale(c, x, 0.7f), false);
                ggml_tensor * qp = ggml_permute(c, ggml_view_4d(c, q, D, s.H, s.T, 1, q->nb[1], q->nb[2], q->nb[3], 0), 0, 2, 1, 3);
                ggml_tensor * kp = ggml_permute(c, k, 0, 2, 1, 3);
                if (!s.two_parts) {
                    // a list for these rows, those past the end left out
                    l = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_list, s.T);
                    for (int64_t i = 0; i < ggml_nelements(l); ++i) { const int r = ((int32_t *) idx->data)[i]; ((int32_t *) l->data)[i] = r < n_rows ? r : -1; }
                    m = ggml_view_2d(ctx, mask, n_rows, mask->ne[1], mask->nb[1], 0);
                }
                node = ggml_flash_attn_ext(c, qp, kp, kp, m, 0.05f, 0.0f, 0.0f);
                node->src[5] = l;
                for (int i = 1; i < 6; ++i) if (node->src[i]) ggml_build_forward_expand(gf, node->src[i]);
                if (s.two_parts && !ggml_flash_attn_ext_lazy_kv(node)) { ++n_fail; printf("FAILED: the parts of the cache are put together\n"); }
                ggml_build_forward_expand(gf, q);
                if (way == 0 || way == 3) apart();
                ggml_build_forward_expand(gf, node);
                if (way == 0 || way == 2) apart();
                ggml_tensor * y = rope(ggml_reshape_3d(c, node, D, s.H, s.T), true);
                ggml_tensor * out[2] = { ggml_scale(c, y, 2.0f), ggml_scale(c, q, 3.0f) };
                for (ggml_tensor * t : out) { ggml_set_output(t); ggml_build_forward_expand(gf, t); }
                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
                if (!ggml_gallocr_alloc_graph(galloc, gf)) { ++n_fail; printf("FAILED: no memory\n"); }
                iqk_amx_attn_enable(way < 4);
                const int joined = ggml_graph_n_joined(gf), want = way == 1 ? 2 : way == 2 || way == 3 ? 1 : 0;
                if (joined != want) { if (n_fail++ < 10) printf("FAILED: %d nodes joined, not %d, way %d\n", joined, want, way); }
                n_joined += joined;
                // what a list without rows leaves as it was is the same in all the ways
                memset(node->data, 0, ggml_nbytes(node));
                if (way < 4) {
                    ggml_graph_compute_with_ctx(ctx, gf, nth);
                    std::vector<float> all;
                    for (ggml_tensor * t : out) all.insert(all.end(), (const float *) t->data, (const float *) t->data + ggml_nelements(t));
                    // of the tokens without a row, the result is not looked at: its memory held something else
                    for (int t = 0; t < s.T; ++t) {
                        const auto li = (const int32_t *) l->data + (size_t) t*s.n_list;
                        if (std::all_of(li, li + s.n_list, [] (int32_t r) { return r < 0; })) std::fill_n(all.begin() + (size_t) t*D*s.H, D*s.H, 0.0f);
                    }
                    if (way == 0) ref = all;
                    if (all.size() != ref.size() || memcmp(all.data(), ref.data(), all.size()*sizeof(float)) != 0) {
                        if (n_fail++ < 10) printf("FAILED: %d heads, %d tokens, %d rotated, mode %d, %d threads, way %d\n", s.H, s.T, s.n_rot, s.mode, nth, way);
                    }
                    ++n_cases;
                }
                ggml_gallocr_free(galloc);
                ggml_free(c);
            }
        }
        ggml_free(ctx);
    }
    iqk_amx_attn_enable(-1);
    printf("%d graphs, %d nodes computed with the one before them, %d failed\n", n_cases, n_joined, n_fail);
    return n_fail ? 1 : 0;
}
