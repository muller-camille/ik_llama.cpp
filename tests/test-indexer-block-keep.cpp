// ggml_indexer_topk_set_block_keep: the indexer top-k restricted to the blocks listed for each token selects what it
// selects with the dense mask the graph built before, -inf over the rows of the other blocks added to the visibility
// mask. Keys in f16 go to the AVX-512 kernel (where the CPU has it), keys in f32 to the other one; one token and a
// batch, the visibility as a dense mask or as a count per token.
// Then the rows that each thread gets when there are fewer tokens than threads: all of them, once, in order, and none much
// more to compute than another, with kept blocks that lie side by side.

#include "ggml.h"
#include "../ggml/src/iqk/iqk_amx.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int n_fail = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "%s:%d: FAILED: %s\n", __FILE__, __LINE__, #cond); \
        n_fail++; \
    } \
} while (0)

static std::mt19937 rng(29);

static std::vector<int32_t> run(ggml_context * ctx, ggml_tensor * k, ggml_tensor * q, ggml_tensor * w, ggml_tensor * mask,
        ggml_tensor * blk, int block, int n_top, int n_threads, ggml_tensor ** node = nullptr) {
    ggml_tensor * y = ggml_indexer_topk(ctx, k, q, w, mask, nullptr, GGML_UNARY_OP_RELU, n_top, 0, false, nullptr);
    if (blk) {
        ggml_indexer_topk_set_block_keep(y, blk, block);
    }
    if (node) *node = y;
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_graph_compute_with_ctx(ctx, gf, n_threads);
    const int32_t * p = (const int32_t *) y->data;
    return std::vector<int32_t>(p, p + ggml_nelements(y));
}

static void test(ggml_type k_type, int n_kv, int n_tok, int block, int n_top, int n_threads, bool few_visible, bool side_by_side = false) {
    const int d = 128, n_head = 32;
    const int n_blocks = n_kv / block;
    const int n_keep = std::max(1, n_blocks / 4);

    ggml_init_params ip = { (size_t) 256 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    std::normal_distribution<float> nd(0.0f, 1.0f);
    ggml_tensor * k = ggml_new_tensor_2d(ctx, k_type, d, n_kv);
    for (int64_t i = 0; i < ggml_nelements(k); ++i) {
        const float v = nd(rng);
        if (k_type == GGML_TYPE_F16) ((ggml_fp16_t *) k->data)[i] = ggml_fp32_to_fp16(v);
        else                         ((float *) k->data)[i] = v;
    }
    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, n_head, n_tok);
    for (int64_t i = 0; i < ggml_nelements(q); ++i) ((float *) q->data)[i] = nd(rng);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_head, n_tok);
    for (int64_t i = 0; i < ggml_nelements(w); ++i) ((float *) w->data)[i] = std::fabs(nd(rng));

    // what each token sees (a prefix of the rows), and the blocks it keeps
    std::vector<int> nv(n_tok);
    for (int t = 0; t < n_tok; ++t) {
        nv[t] = few_visible ? 1 + (int) (rng() % (n_top / 2)) : n_kv/2 + (int) (rng() % (n_kv/2 + 1));
    }
    ggml_tensor * blk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_keep, n_tok);
    std::vector<int> all(n_blocks);
    for (int t = 0; t < n_tok; ++t) {
        for (int b = 0; b < n_blocks; ++b) all[b] = b;
        std::shuffle(all.begin(), all.end(), rng);
        if (side_by_side) {
            // three stretches of blocks, in places that the tokens share for the most part
            std::vector<bool> in(n_blocks, false);
            std::vector<int>  first;
            for (int at : { n_blocks/9, n_blocks/2, n_blocks - n_blocks/7 }) {
                for (int j = 0; j < n_keep/3; ++j) {
                    const int b = std::min(n_blocks - 1, at + t + j);
                    if (!in[b]) { in[b] = true; first.push_back(b); }
                }
            }
            for (int b : all) if (!in[b]) first.push_back(b);
            all = first;
        }
        for (int j = 0; j < n_keep; ++j) ((int32_t *) blk->data)[t*n_keep + j] = all[j];
    }

    // the masks: visibility alone, dense or as counts, and visibility plus the blocks (what the graph built before)
    ggml_tensor * m_vis   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_kv, n_tok);
    ggml_tensor * m_count = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n_tok);
    ggml_tensor * m_dense = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_kv, n_tok);
    for (int t = 0; t < n_tok; ++t) {
        std::vector<bool> keep(n_blocks, false);
        for (int j = 0; j < n_keep; ++j) keep[((int32_t *) blk->data)[t*n_keep + j]] = true;
        ((int32_t *) m_count->data)[t] = nv[t];
        for (int j = 0; j < n_kv; ++j) {
            const float vis = j < nv[t] ? 0.0f : -INFINITY;
            ((float *) m_vis->data)[(size_t) t*n_kv + j]   = vis;
            ((float *) m_dense->data)[(size_t) t*n_kv + j] = vis + (keep[j / block] ? 0.0f : -INFINITY);
        }
    }

    const auto ref = run(ctx, k, q, w, m_dense, nullptr, 0, n_top, n_threads);
    ggml_tensor * node = nullptr;
    const auto a   = run(ctx, k, q, w, m_count, blk, block, n_top, n_threads, &node);
    const auto b   = run(ctx, k, q, w, m_vis, blk, block, n_top, n_threads);

    auto same_sets = [&](const std::vector<int32_t> & x) {
        size_t n_bad = 0;
        for (int t = 0; t < n_tok; ++t) {
            std::vector<int32_t> u(ref.begin() + (size_t) t*n_top, ref.begin() + (size_t) (t + 1)*n_top);
            std::vector<int32_t> v(x.begin() + (size_t) t*n_top, x.begin() + (size_t) (t + 1)*n_top);
            std::sort(u.begin(), u.end());
            std::sort(v.begin(), v.end());
            n_bad += u != v;
        }
        return n_bad;
    };
    const size_t bad_a = same_sets(a), bad_b = same_sets(b);
    printf("keys %-4s %5d rows, blocks of %2d (%4d of %4d kept) %2d token(s) %d thread(s)%s: %s%s\n",
            ggml_type_name(k_type), n_kv, block, n_keep, n_blocks, n_tok, n_threads, few_visible ? ", few rows in view" : "",
            bad_a == 0 && bad_b == 0 ? "same rows" : "DIFFERENT rows",
            a == ref && b == ref ? ", same order" : "");
    CHECK(bad_a == 0);
    CHECK(bad_b == 0);
    if (side_by_side) {
        // by all the threads together: also where one thread alone would have written them
        CHECK(a == ref);
        CHECK(b == ref);
        // what a thread has to do: the keys that a token looks at, the products for each token, and a little for every row
        std::vector<int64_t> cost(n_threads), even(n_threads);
        int  at = 0;
        bool ok = true;
        int64_t all_cost = 0, unit_max = 0;
        for (int ith = 0; ith < n_threads; ++ith) {
            int first = -1, end = -1;
            ok = ok && iqk_indexer512_rows_of(node, ith, n_threads, &first, &end) && first == at && end >= first && first % 32 == 0;
            at = end;
            for (int u = 0; u < n_kv/32; ++u) {
                int tokens = 0;
                for (int t = 0; t < n_tok; ++t) {
                    bool look = false;
                    for (int r = 32*u; r < 32*u + 32; ++r) look = look || ((float *) m_dense->data)[(size_t) t*n_kv + r] == 0.0f || (r >= nv[t] && [&] {
                        for (int j = 0; j < n_keep; ++j) if (((int32_t *) blk->data)[t*n_keep + j] == r/block) return true;
                        return false; }());
                    tokens += look;
                }
                const int64_t c = (tokens ? 16 : 0) + 7*tokens + n_tok;
                if (32*u >= first && 32*u < end) cost[ith] += c;
                if (u >= (int64_t) n_kv/32*ith/n_threads && u < (int64_t) n_kv/32*(ith + 1)/n_threads) even[ith] += c;
                if (ith == 0) all_cost += c;
                unit_max = std::max(unit_max, c);
            }
        }
        ok = ok && at == n_kv;
        const int64_t most = *std::max_element(cost.begin(), cost.end()), most_even = *std::max_element(even.begin(), even.end());
        printf("    the most that a thread has to do, over the mean: %.2f (%.2f with as many rows for each)\n",
                (double) most*n_threads/all_cost, (double) most_even*n_threads/all_cost);
        CHECK(ok);
        CHECK(most <= all_cost/n_threads + unit_max + 1);
    }
    ggml_free(ctx);
}

int main() {
    for (ggml_type k_type : { GGML_TYPE_F16, GGML_TYPE_F32 }) {
        for (int block : { 8, 1, 4, 32, 64, 12 }) {
            for (int n_tok : { 1, 3, 40 }) {
                const int n_kv = block == 12 ? 3072 : 4096;
                test(k_type, n_kv, n_tok, block, 256, 4, false);
                test(k_type, n_kv, n_tok, block, 256, 4, true);
            }
        }
    }
    for (int block : { 8, 1, 2, 4, 16, 32, 64, 128 }) {
        for (int n_tok : { 1, 2, 3, 7 }) {
            test(GGML_TYPE_F16, 9216, n_tok, block, 256, 32, false, true);
        }
        test(GGML_TYPE_F16, 9248, 3, block <= 32 ? block : 32, 256, 13, false, true);
    }
    printf(n_fail ? "%d check(s) FAILED\n" : "OK\n", n_fail);
    return n_fail ? 1 : 0;
}
