// The threads that wait ask for what they will read next (GGML_READ_AHEAD). These are hints, so a mistake would not show in the
// results, only in the time: here, for each kind of node, the threads together ask for what the node reads, all of it and
// nothing else, and no two threads for the same rows of a matrix.
// Then the largest logit found by all the threads, against one, and how sure the drafter is, 16 values at a time against 8.

#include "ggml.h"
#include "sampling.h"
#include "../ggml/src/iqk/iqk_mul_mat.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <vector>

static std::mt19937 rng(5);
static int rnd(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }

static int n_cases = 0, n_fail = 0, n_experts_asked = 0;
static void check(bool ok, const char * what, int a, int b, int c) {
    ++n_cases;
    if (!ok && n_fail++ < 20) printf("FAIL %s (%d, %d, %d)\n", what, a, b, c);
}

typedef std::vector<std::pair<const char *, size_t>> runs_t;
static runs_t asked(const ggml_cgraph * gf, const ggml_tensor * t, int ith, int nth) {
    runs_t r;
    for (int i = 0; i < ggml_graph_n_nodes(const_cast<ggml_cgraph *>(gf)); ++i) {
        if (ggml_graph_node(const_cast<ggml_cgraph *>(gf), i) != t) continue;
        ggml_read_ahead_of(gf, i, ith, nth, [] (void * d, const char * p, size_t n) { ((runs_t *) d)->push_back({ p, n }); }, &r);
    }
    return r;
}

// every byte of these matrices once
static void check_matrices(const ggml_cgraph * gf, const ggml_tensor * t, const std::vector<const ggml_tensor *> & w, int nth, const char * what) {
    std::map<const char *, size_t> all;
    size_t n = 0;
    for (int ith = 0; ith < nth; ++ith) for (auto [p, size] : asked(gf, t, ith, nth)) { all[p] = size; n += size; }
    size_t want = 0;
    bool ok = true;
    for (auto * m : w) want += ggml_nbytes(m);
    const char * end = nullptr;
    size_t joined = 0;
    for (auto [p, size] : all) {
        if (end && p < end) ok = false;
        bool inside = false;
        for (auto * m : w) inside |= p >= (const char *) m->data && p + size <= (const char *) m->data + ggml_nbytes(m);
        ok = ok && inside;
        end = p + size;
        joined += size;
    }
    check(ok && n == want && joined == want, what, nth, (int) t->ne[1], (int) (n - want));
}

static void test_matrices() {
    ggml_init_params ip = { (size_t) 512 << 20, nullptr, false };
    for (int n_tok : { 1, 2, 3, 5, 8, 16 }) {
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, n_tok);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        struct mat { ggml_type type; int rows; };
        std::vector<std::pair<ggml_tensor *, std::vector<const ggml_tensor *>>> nodes;
        for (auto m : { mat{ GGML_TYPE_Q8_0_R8, 8192 }, { GGML_TYPE_Q8_0_R8, 1280 }, { GGML_TYPE_Q8_0_R8, 48 }, { GGML_TYPE_BF16, 384 }, { GGML_TYPE_F32, 384 } }) {
            ggml_tensor * w = ggml_new_tensor_2d(ctx, m.type, 1024, m.rows);
            nodes.push_back({ ggml_mul_mat(ctx, w, x), { w } });
        }
        // in groups, as attn_output_a
        ggml_tensor * g = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0_R8, 512, 1024, 8);
        ggml_tensor * y = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 512, n_tok, 8);
        nodes.push_back({ ggml_mul_mat(ctx, g, y), { g } });
        ggml_tensor * up = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0_R8, 1024, 2304), * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0_R8, 1024, 2304);
        nodes.push_back({ ggml_fused_up_gate(ctx, up, gate, x, GGML_UNARY_OP_SILU), { up, gate } });
        ggml_tensor * fn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 5120*4, 24), * streams = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5120, 4, n_tok);
        ggml_tensor * pre = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, n_tok);
        nodes.push_back({ ggml_hc_proj(ctx, fn, streams, pre, 1e-6f), { fn } });
        for (auto & n : nodes) ggml_build_forward_expand(gf, n.first);
        for (int nth : { 2, 3, 8, 32, 64 }) {
            for (auto & n : nodes) check_matrices(gf, n.first, n.second, nth, ggml_op_name(n.first->op));
        }
        ggml_free(ctx);
    }
}

// The experts that the tokens picked: the threads together ask for these, all of each and none of the others
static void test_experts() {
    for (int kind = 0; kind < 3; ++kind) for (int n_tok : { 1, 2, 3, 5, 8, 16, 17 }) for (int round = 0; round < 3; ++round) {
        const int n = 256, n_rows = kind == 1 ? 640 : 288, n_experts = round == 2 ? 7 : 40, n_used = 6;
        ggml_init_params ip = { (size_t) 128 << 20, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4_R8, n, kind == 2 ? 2*n_rows : n_rows, n_experts), * gate = nullptr;
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        std::set<int> picked;
        for (int t = 0; t < n_tok; ++t) {
            std::set<int> s;
            while ((int) s.size() < n_used) s.insert(rnd(0, n_experts - 1));
            int k = 0;
            for (int a : s) ((int32_t *) ids->data)[t*n_used + k++] = a;
            if (round == 1 && t == 0) { s.erase(((int32_t *) ids->data)[2]); ((int32_t *) ids->data)[2] = -1; }   // one that is left out
            picked.insert(s.begin(), s.end());
        }
        ggml_tensor * node;
        if (kind == 1) {
            node = ggml_mul_mat_id(ctx, w, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, n_used, n_tok), ids);
        } else {
            // two matrices, or one with the gate and then the up rows of each expert
            if (kind == 0) gate = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4_R8, n, n_rows, n_experts);
            node = ggml_moe_up_gate(ctx, w, gate, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, 1, n_tok), ids, GGML_UNARY_OP_SILU);
        }
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, node);
        for (int nth : { 2, 3, 8, 32 }) {
            std::map<const char *, size_t> all;
            size_t bytes = 0, least = SIZE_MAX, most = 0;
            for (int ith = 0; ith < nth; ++ith) {
                size_t mine = 0;
                for (auto [p, size] : asked(gf, node, ith, nth)) { all[p] = size; mine += size; }
                bytes += mine;
                least = std::min(least, mine);
                most  = std::max(most, mine);
            }
            const size_t each = w->nb[2], unit = 16*w->nb[1]*(kind == 1 ? 1 : 2);
            const size_t want = picked.size()*each*(gate ? 2 : 1);
            // these are computed in another way, and nothing is asked for: many tokens, little to do for each thread
            if (n_tok > 16 || want < (size_t) nth*64*1024) {
                check(bytes == 0, "experts that are not known in advance", kind, n_tok, nth);
                continue;
            }
            bool ok = bytes == want && most - least <= unit;
            const char * end = nullptr;
            for (auto [p, size] : all) {
                ok = ok && (!end || p >= end);
                end = p + size;
                const ggml_tensor * m = p >= (const char *) w->data && p < (const char *) w->data + ggml_nbytes(w) ? w : gate;
                ok = ok && m && p >= (const char *) m->data && p + size <= (const char *) m->data + ggml_nbytes(m);
                if (!ok) break;
                const size_t off = p - (const char *) m->data;
                ok = picked.count(off/each) && off/each == (off + size - 1)/each;
            }
            check(ok, "experts", kind, n_tok, nth);
            n_experts_asked += ok;
        }
        ggml_free(ctx);
    }
}

// the rows that a query sees, by the mask or by a list
static void test_attention() {
    // by the plan of the threads (iqk_fa_plan_enable), and without it, where the threads of a head group have the rows between them
    for (int plan : { 0, 1, 2 }) for (int kind = 0; kind < 3; ++kind) for (int n_tok : { 1, 2, 3, 5, 7 }) for (int nth : { 2, 8, 32 }) {
        iqk_fa_plan_enable(plan);
        const int D = 512, n_kv = 2048, n_raw = 256, n_idx = 640, H = 64;
        ggml_init_params ip = { (size_t) 64 << 20, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_tok, H);
        memset(q->data, 0, ggml_nbytes(q));
        ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, n_kv, 1);
        ggml_tensor * mask = nullptr, * list = nullptr;
        std::set<int> want;
        if (kind == 0) {
            mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, GGML_PAD(n_tok, GGML_KQ_MASK_PAD));
            auto m = (uint16_t *) mask->data;
            std::fill(m, m + ggml_nelements(mask), uint16_t(0xfc00));
            for (int t = 0; t < n_tok; ++t) for (int i = 0; i < 640; ++i) m[t*n_kv + (i < 128 ? t + i : n_raw + i + t)] = 0;
            for (int t = 0; t < n_tok; ++t) for (int i = 0; i < 640; ++i) want.insert((i < 128 ? t + i : n_raw + i + t)/32*32);
        } else {
            list = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_idx + (kind == 2 ? 128 : 0), n_tok);
            for (int t = 0; t < n_tok; ++t) {
                std::set<int> s;
                while ((int) s.size() < n_idx) s.insert(rnd(0, n_kv - 1));
                auto l = (int32_t *) list->data + t*list->ne[0];
                std::fill(l, l + list->ne[0], -1);
                std::copy(s.begin(), s.end(), l);
                want.insert(s.begin(), s.end());
            }
        }
        ggml_tensor * fa = ggml_flash_attn_ext(ctx, q, k, k, mask, 1.0f, 0.0f, 0.0f);
        fa->src[5] = list;
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, fa);
        // The threads of a head group have the rows between them, every head group the same ones
        std::set<int> got;
        std::map<std::vector<int>, int> groups;
        bool ok = true;
        for (int ith = 0; ith < nth; ++ith) {
            std::vector<int> mine;
            for (auto [p, size] : asked(gf, fa, ith, nth)) {
                const size_t off = p - (const char *) k->data;
                ok = ok && size == D*2 && off % (D*2) == 0 && off < ggml_nbytes(k);
                mine.push_back(off/(D*2));
            }
            groups[mine]++;
            for (int r : mine) got.insert(kind == 0 ? r/32*32 : r);
        }
        size_t rows = 0;
        for (auto & g : groups) {
            ok = ok && (plan || g.second*(int) groups.size() == nth);
            std::set<int> s(g.first.begin(), g.first.end());
            rows += s.size();
        }
        if (kind == 0) for (int r : got) ok = ok && want.count(r);
        ok = ok && got == want && (kind == 0 || plan || rows == want.size());   // no row in two groups
        // by the plan, one more list or range at most for each thread than all the lists and ranges there are, on each node
        size_t asked_for = 0;
        for (auto & g : groups) asked_for += g.first.size()*g.second;
        ok = ok && asked_for <= (size_t) nth*n_tok*640;
        check(ok, kind ? "rows of lists" : "rows by the mask", n_tok, nth, (int) got.size() - (int) want.size());
        iqk_fa_plan_enable(-1);
        ggml_free(ctx);
    }
}

static void test_argmax() {
    std::normal_distribution<float> g(0, 3);
    for (int n : { 16384, 20001, 129280 }) for (int kind = 0; kind < 5; ++kind) for (int rows : { 1, 4 }) {
        ggml_init_params ip = { (size_t) 8 << 20, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows);
        auto f = (float *) x->data;
        for (int i = 0; i < n*rows; ++i) f[i] = kind == 1 ? (float) rnd(0, 3) : kind == 2 ? -INFINITY : kind == 4 ? (rnd(0, 1) ? 0.0f : -0.0f) : g(rng);
        if (kind == 3) f[rnd(0, n*rows - 1)] = std::numeric_limits<float>::quiet_NaN();
        ggml_tensor * y = ggml_argmax(ctx, x);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        std::vector<int32_t> one;
        for (int nth : { 1, 2, 7, 32 }) {
            ggml_cplan plan = ggml_graph_plan(gf, nth);
            std::vector<uint8_t> work(plan.work_size + 64);
            plan.work_data = work.data();
            memset(y->data, 0xff, ggml_nbytes(y));
            ggml_graph_compute(gf, &plan);
            std::vector<int32_t> r((int32_t *) y->data, (int32_t *) y->data + rows);
            if (nth == 1) one = r;
            check(r == one, "argmax", n, kind, nth);
        }
        ggml_free(ctx);
    }
}

static void test_prob() {
    for (int i = 0; i < 600; ++i) {
        const int n = i < 200 ? i + 1 : i < 590 ? rnd(200, 5000) : 129280;
        std::normal_distribution<float> g(0, i % 3 == 0 ? 60.0f : 3.0f);   // now and then values far under the largest one
        std::vector<float> x(n);
        for (auto & v : x) v = g(rng);
        const float max = *std::max_element(x.begin(), x.end());
        const float a = common_prob_of_max(x.data(), n, max, false), b = common_prob_of_max(x.data(), n, max, true);
        check(memcmp(&a, &b, sizeof(a)) == 0, "probability", n, i, 0);
    }
}

int main() {
    ggml_init_params ip = { 1024, nullptr, true };
    ggml_free(ggml_init(ip));   // the tables of ggml
    test_matrices();
    test_experts();
    check(n_experts_asked > 0, "experts asked for", 0, 0, 0);
    test_attention();
    test_argmax();
    test_prob();
    printf("%d cases, %d of them with experts asked for, %d failed\n", n_cases, n_experts_asked, n_fail);
    return n_fail > 0;
}
