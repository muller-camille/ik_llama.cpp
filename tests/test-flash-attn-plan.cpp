// The attention of a few tokens by the plan (GGML_FA_PLAN, see "The plan" in iqk_flash_attn.cpp) against the grid of threads
// that it replaces: every bit has to be the same, for every number of threads, with the threads on one node or as if they
// were on two, for rows in view by the mask, with it and a list, or with lists that do not name the same rows.
//
//   test-flash-attn-plan [part of 4]     without a number: all of them; up to 16 tokens, a long draft
//
// GGML_FA_ROW_GROUPS=<n> gives the nodes n ranges of rows: with 2 and more they go by the plan when the threads can be shared out so.

#include "ggml.h"
#include "../ggml/src/iqk/iqk_mul_mat.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

static std::mt19937 rng(77);
static int rnd(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }

struct shape { ggml_type type; int D, H; };
enum { BY_MASK, LISTS, LISTS_AND_MASK, UNEVEN_LISTS, N_KINDS };
static const char * const k_kinds[N_KINDS] = { "by the mask", "lists", "lists and mask", "uneven lists" };

static int  n_graphs = 0, n_fail = 0;
static long n_values = 0, n_other = 0, n_sign = 0, n_long = 0;   // n_long: nodes of long drafts that went by the plan

static void test(const shape & s, int kind, int n_tok, int n_kv, bool sinks, bool two_parts) {
    ggml_init_params ip = { (size_t) 96 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.D, n_tok, s.H);
    for (int64_t i = 0; i < ggml_nelements(q); ++i) ((float *) q->data)[i] = nd(rng);
    std::vector<float> f((size_t) s.D*n_kv);
    for (auto & v : f) v = nd(rng);
    ggml_tensor * k = ggml_new_tensor_3d(ctx, s.type, s.D, n_kv, 1);
    if (s.type == GGML_TYPE_F16) ggml_fp32_to_fp16_row(f.data(), (ggml_fp16_t *) k->data, (int64_t) f.size());
    else ggml_quantize_chunk(s.type, f.data(), k->data, 0, n_kv, s.D, nullptr, nullptr);

    ggml_tensor * mask = nullptr, * list = nullptr, * sink = nullptr;
    if (kind != LISTS && kind != UNEVEN_LISTS) {
        mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, GGML_PAD(n_tok, GGML_KQ_MASK_PAD));
        std::fill((uint16_t *) mask->data, (uint16_t *) mask->data + ggml_nelements(mask), uint16_t(0xfc00));
        // two stretches of rows, further from token to token
        const int a = rnd(0, n_kv/8), b = a + rnd(40, n_kv/4), c = b + rnd(1, n_kv/8), d = std::min(n_kv - n_tok, c + rnd(40, n_kv/3));
        for (int t = 0; t < n_tok; ++t) for (int i = 0; i < n_kv; ++i) {
            if ((i >= a + t && i < b + t) || (i >= c + t && i < d + t)) ((uint16_t *) mask->data)[(size_t) t*n_kv + i] = 0;
        }
    }
    if (kind != BY_MASK) {
        const int n_idx = 32*rnd(3, std::min(20, n_kv/64));
        list = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_idx, n_tok);
        std::set<int> rows;
        for (int t = 0; t < n_tok; ++t) {
            // about half of the rows of the token before; the uneven lists are in other places, and of other lengths
            for (auto it = rows.begin(); it != rows.end(); ) it = rnd(0, 1) ? rows.erase(it) : std::next(it);
            const int want = kind == UNEVEN_LISTS ? rnd(1, n_idx) : n_idx - rnd(0, 20);
            while ((int) rows.size() > want) rows.erase(rows.begin());
            while ((int) rows.size() < want) {
                rows.insert(kind == UNEVEN_LISTS && t % 2 ? std::min(n_kv - 1, n_kv/2 + int(std::fabs(nd(rng))*n_kv/6)) % n_kv : rnd(0, n_kv - 1));
                if (kind == UNEVEN_LISTS && rnd(0, 3) == 0) rows.insert(rnd(0, n_kv - 1));
            }
            while ((int) rows.size() > n_idx) rows.erase(rows.begin());
            auto l = (int32_t *) list->data + (size_t) t*n_idx;
            std::fill(l, l + n_idx, -1);
            std::copy(rows.begin(), rows.end(), l);
        }
    }
    if (sinks) {
        sink = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, s.H);
        for (int h = 0; h < s.H; ++h) ((float *) sink->data)[h] = nd(rng);
    }
    ggml_tensor * kk = k, * vv = k;
    if (two_parts) {
        const int n0 = 32*rnd(1, n_kv/32 - 1);
        ggml_tensor * p0 = ggml_view_3d(ctx, k, s.D, 1, n0, k->nb[1], k->nb[1], 0), * p1 = ggml_view_3d(ctx, k, s.D, 1, n_kv - n0, k->nb[1], k->nb[1], n0*k->nb[1]);
        ggml_tensor * cat = ggml_concat(ctx, p0, p1, 2);
        kk = ggml_permute(ctx, cat, 0, 2, 1, 3);
        vv = ggml_permute(ctx, cat, 0, 2, 1, 3);
    }
    ggml_tensor * y = ggml_flash_attn_ext(ctx, q, kk, vv, mask, 1.0f/std::sqrt((float) s.D), 0.0f, 0.0f);
    if (sink) ggml_flash_attn_ext_add_sinks(y, sink);
    y->src[5] = list;
    if (two_parts) ggml_flash_attn_ext_lazy_kv(y);
    // the same attention twice in a graph, with a node in between: how far the threads were with the first one is not taken for the second
    ggml_tensor * q2 = ggml_scale(ctx, q, 0.75f);
    ggml_tensor * y2 = ggml_flash_attn_ext(ctx, q2, kk, vv, mask, 1.0f/std::sqrt((float) s.D), 0.0f, 0.0f);
    if (sink) ggml_flash_attn_ext_add_sinks(y2, sink);
    y2->src[5] = list;
    if (two_parts) ggml_flash_attn_ext_lazy_kv(y2);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    if (n_tok >= 8) { // a long draft: without this it would go the way of a batch
        ggml_flash_attn_ext_set_draft(y);
        ggml_flash_attn_ext_set_draft(y2);
    }
    ggml_build_forward_expand(gf, y);
    ggml_build_forward_expand(gf, y2);

    for (int nth : { 2, 3, 4, 6, 8, 16, 32 }) {
        ggml_cplan plan = ggml_graph_plan(gf, nth);
        std::vector<char> work(plan.work_size + 64);
        plan.work_data = (uint8_t *) work.data();
        std::vector<float> ref[2];
        for (int mode : { 0, 1, 2 }) {
            iqk_fa_plan_enable(mode);
            const long before = iqk_fa_plan_nodes();
            // nothing may count on what was there before
            memset(work.data(), 0xff, work.size());
            memset(y->data, 0xff, ggml_nbytes(y));
            memset(y2->data, 0xff, ggml_nbytes(y2));
            ggml_graph_compute(gf, &plan);
            if (n_tok >= 8) n_long += iqk_fa_plan_nodes() - before;
            for (int i = 0; i < 2; ++i) {
                const ggml_tensor * r = i ? y2 : y;
                const float * p = (const float *) r->data;
                if (mode == 0) { ref[i].assign(p, p + ggml_nelements(r)); continue; }
                ++n_graphs;
                long other = 0, sign = 0;
                for (int64_t j = 0; j < ggml_nelements(r); ++j) {
                    if (memcmp(p + j, &ref[i][j], 4) == 0) continue;
                    if (p[j] == ref[i][j]) ++sign; else ++other;
                }
                n_values += ggml_nelements(r); n_other += other; n_sign += sign;
                if ((other || sign) && n_fail++ < 20) {
                    printf("FAILED %s head size %d, %d heads, %s, %d tokens, %d rows, sinks %d, two parts %d, %d threads, mode %d: %ld of %ld values differ, %ld by the sign of a zero\n",
                            ggml_type_name(s.type), s.D, s.H, k_kinds[kind], n_tok, n_kv, sinks, two_parts, nth, mode, other, (long) ggml_nelements(r), sign);
                }
            }
        }
        iqk_fa_plan_enable(-1);
    }
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    const int part = argc > 1 ? atoi(argv[1]) : -1;
    const shape shapes[] = { { GGML_TYPE_F16, 512, 64 }, { GGML_TYPE_F16, 128, 16 }, { GGML_TYPE_F16, 64, 12 }, { GGML_TYPE_Q8_0, 64, 8 } };   // the last one: never by the plan
    int n = 0;
    for (const auto & s : shapes) for (int kind = 0; kind < N_KINDS; ++kind) for (int n_tok : { 1, 2, 3, 5, 7, 12, 16 }) for (int n_kv : { 512, 2048 }) {
        const bool mine = part < 0 || n % 4 == part;
        const uint32_t seed = 1000 + n++;
        if (!mine) continue;
        rng.seed(seed);
        test(s, kind, n_tok, n_kv, n % 3 == 0, n % 2 == 0);
    }
    const long planned = iqk_fa_plan_nodes();
    printf("%d of %d attentions differ (%ld of %ld values, and %ld by the sign of a zero); %ld went by the plan, %ld of them long drafts\n",
        n_fail, n_graphs, n_other, n_values, n_sign, planned, n_long);
    return n_fail > 0 || planned < n_graphs/16 || n_long == 0 ? 1 : 0;
}
