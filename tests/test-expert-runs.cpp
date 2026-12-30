// What a generation step does otherwise must not change a bit of it:
//  - the experts of a few tokens in long runs of rows (GGML_EXPERT_RUNS), against one piece of every expert per thread;
//  - the values of a few tokens turned into the input of the matrices by all the threads, against one thread;
//  - the most likely token found in the logits, against std::max_element.

#include "ggml.h"
#include "sampling.h"
#include "../ggml/src/iqk/iqk_mul_mat.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static std::mt19937 rng(77);
static int rnd(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }   // both included

static int n_cases = 0, n_fail = 0;

static void fill(ggml_tensor * t) {
    std::normal_distribution<float> g(0, 1);
    // one group of rows of each kind is enough: the others are copies of them, turned round
    const int64_t rows = ggml_nrows(t), group = 16, kinds = std::min<int64_t>(rows/group, 37);
    std::vector<float> some(group*t->ne[0]);
    const size_t bytes = group*t->nb[1];
    for (int64_t k = 0; k < kinds; ++k) {
        for (auto & v : some) v = 0.05f*g(rng);
        ggml_quantize_chunk(t->type, some.data(), (char *) t->data + k*bytes, 0, group, t->ne[0], nullptr, nullptr);
    }
    for (int64_t k = kinds; k < rows/group; ++k) {
        memcpy((char *) t->data + k*bytes, (char *) t->data + rnd(0, kinds - 1)*bytes, bytes);
    }
}

static void fill_floats(ggml_tensor * t) {
    std::normal_distribution<float> g(0, 1);
    for (int64_t i = 0; i < ggml_nelements(t); ++i) ((float *) t->data)[i] = g(rng)*(i/32%7 == 3 ? 20.0f : 1.0f);
}

static void compute(ggml_cgraph * gf, int n_threads) {
    ggml_cplan plan = ggml_graph_plan(gf, n_threads);
    std::vector<uint8_t> work(plan.work_size + 64, 0x55);
    plan.work_data = (uint8_t *) (((uintptr_t) work.data() + 63) & ~(uintptr_t) 63);
    ggml_graph_compute(gf, &plan);
}

static std::vector<std::vector<float>> run(ggml_cgraph * gf, const std::vector<ggml_tensor *> & out, int n_threads) {
    std::vector<std::vector<float>> r;
    for (auto * t : out) memset(t->data, 0xaa, ggml_nbytes(t));
    compute(gf, n_threads);
    for (auto * t : out) r.emplace_back((const float *) t->data, (const float *) t->data + ggml_nelements(t));
    return r;
}

static bool same(const std::vector<float> & a, const std::vector<float> & b, const char * what) {
    ++n_cases;
    if (a.size() == b.size() && memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0) return true;
    size_t n = 0, first = a.size();
    for (size_t i = 0; i < a.size(); ++i) {
        if (memcmp(&a[i], &b[i], sizeof(float)) != 0) { ++n; first = std::min(first, i); }
    }
    if (n_fail++ < 20) printf("FAIL %s: %zu of %zu values differ, the first at %zu: %.9g instead of %.9g\n", what, n, a.size(), first, b[first], a[first]);
    return false;
}

static void test_experts(ggml_type type, int n, int n_ff, int n_experts, int n_used, const std::vector<int> & threads) {
    const size_t w = ggml_row_size(type, n)*n_ff*n_experts, d = ggml_row_size(type, n_ff)*n*n_experts;
    ggml_init_params ip = { 4*w + d + ((size_t) 128 << 20), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * up     = ggml_new_tensor_3d(ctx, type, n, n_ff, n_experts);
    ggml_tensor * gate   = ggml_new_tensor_3d(ctx, type, n, n_ff, n_experts);
    ggml_tensor * merged = ggml_new_tensor_3d(ctx, type, n, 2*n_ff, n_experts);
    ggml_tensor * down   = ggml_new_tensor_3d(ctx, type, n_ff, n, n_experts);
    ggml_tensor * up_b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_ff, n_experts);
    ggml_tensor * gate_b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_ff, n_experts);
    for (auto * t : { up, gate, merged, down }) fill(t);
    for (auto * t : { up_b, gate_b }) fill_floats(t);
    for (int n_tok : { 1, 2, 3, 5, 8, 16, 17 }) {
        ggml_init_params ip2 = { (size_t) n_tok*(4*n + 4*n_used*(5*n_ff + n))*4 + ((size_t) 16 << 20), nullptr, false };
        ggml_context * c = ggml_init(ip2);
        ggml_tensor * x   = ggml_new_tensor_3d(c, GGML_TYPE_F32, n, 1, n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, n_used, n_tok);
        fill_floats(x);
        for (int t = 0; t < n_tok; ++t) {
            int32_t * p = (int32_t *) ids->data + t*n_used;
            for (int k = 0; k < n_used; ++k) {
                do p[k] = std::min(rnd(0, n_experts - 1), rnd(0, n_experts - 1)); while (std::find(p, p + k, p[k]) != p + k);
            }
        }
        if (n_tok == 3) ((int32_t *) ids->data)[1] = -1;   // an expert that is left out: its values are zeros
        ggml_tensor * mid = ggml_moe_up_gate(c, up, gate, x, ids, GGML_UNARY_OP_SILU);
        std::vector<ggml_tensor *> out = {
            mid,
            ggml_mul_mat_id(c, down, mid, ids),
            ggml_moe_up_gate(c, merged, nullptr, x, ids, GGML_UNARY_OP_SILU),
            ggml_moe_up_gate_ext(c, up, gate, x, ids, up_b, gate_b, GGML_UNARY_OP_GELU),
        };
        ggml_cgraph * gf = ggml_new_graph(c);
        for (auto * t : out) ggml_build_forward_expand(gf, t);
        for (int nth : threads) {
            iqk_expert_runs_enable(0);
            const auto before = run(gf, out, nth);
            for (int again = 0; again < 2; ++again) {   // the threads do not take the same rows every time
                iqk_expert_runs_enable(1);
                const auto now = run(gf, out, nth);
                for (size_t i = 0; i < out.size(); ++i) {
                    char what[160];
                    snprintf(what, sizeof(what), "experts, %s %d x %d, %d tokens, %d threads, node %zu", ggml_type_name(type), n, n_ff, n_tok, nth, i);
                    same(before[i], now[i], what);
                }
            }
        }
        iqk_expert_runs_enable(-1);
        ggml_free(c);
    }
    ggml_free(ctx);
}

// one token through a matrix, and the same token through an expert: the input with any length of row
static void test_inputs(int n) {
    ggml_init_params ip = { (size_t) 64 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    // 512 rows are 32 units of 16. For several tokens the kernel of a row depends on the rows of its call: whole units for every
    // thread, or the values differ from those of one thread whoever prepares the input
    const int n_rows = 512;
    ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0_R8, n, n_rows);
    ggml_tensor * e = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0_R8, n, n_rows, 2);
    fill(m);
    fill(e);
    for (int n_tok : { 1, 3, 7 }) {
        ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n_tok);
        ggml_tensor * x3  = ggml_reshape_3d(ctx, x, n, 1, n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n_tok);
        fill_floats(x);
        for (int t = 0; t < n_tok; ++t) ((int32_t *) ids->data)[t] = t%2;
        std::vector<ggml_tensor *> out = { ggml_mul_mat(ctx, m, x), ggml_mul_mat_id(ctx, e, x3, ids) };
        ggml_cgraph * gf = ggml_new_graph(ctx);
        for (auto * t : out) ggml_build_forward_expand(gf, t);
        const auto one = run(gf, out, 1);
        for (int nth : { 2, 4, 5, 8, 32 }) {
            if (n_tok > 1 && n_rows/16%nth != 0) continue;
            const auto all = run(gf, out, nth);
            for (size_t i = 0; i < out.size(); ++i) {
                char what[160];
                snprintf(what, sizeof(what), "inputs, %d values, %d tokens, %d threads, node %zu", n, n_tok, nth, i);
                same(one[i], all[i], what);
            }
        }
    }
    ggml_free(ctx);
}

// a row in the parts that the threads take, as the whole row gives it
static void test_parts(int n) {
    const auto from_float = ggml_internal_get_type_traits(GGML_TYPE_Q8_2_X4).from_float;
    const size_t bytes = ggml_row_size(GGML_TYPE_Q8_2_X4, n);
    ggml_init_params ip = { (size_t) 1 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    fill_floats(x);
    std::vector<uint8_t> whole(bytes, 0xaa), parts(bytes, 0x55);
    from_float((const float *) x->data, whole.data(), n);
    const int per_row = std::max(1, n/512);
    for (int i = 0; i < per_row; ++i) {
        const int c = 512*i;
        from_float((const float *) x->data + c, parts.data() + (c ? ggml_row_size(GGML_TYPE_Q8_2_X4, c) : 0), i + 1 < per_row ? 512 : n - c);
    }
    ++n_cases;
    if (whole != parts) { ++n_fail; printf("FAIL a row of %d values in parts\n", n); }
    ggml_free(ctx);
}

static void test_argmax() {
    std::normal_distribution<float> g(0, 3);
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    for (int n = 1; n < 400; ++n) {
        for (int kind = 0; kind < 6; ++kind) {
            std::vector<float> x(n);
            for (auto & v : x) {
                v = kind == 1 ? (float) rnd(-2, 2) : kind == 2 ? -inf : kind == 5 ? (rnd(0, 1) ? 0.0f : -0.0f) : g(rng);
                if (kind == 3 && rnd(0, 9) == 0) v = nan;
                if (kind == 4 && rnd(0, 9) == 0) v = rnd(0, 1) ? inf : -inf;
            }
            const int want = (int) (std::max_element(x.begin(), x.end()) - x.begin()), got = common_argmax(x.data(), n);
            ++n_cases;
            if (want != got && n_fail++ < 20) printf("FAIL argmax of %d values, kind %d: %d instead of %d\n", n, kind, got, want);
        }
    }
    std::vector<float> x(129280);
    for (int i = 0; i < 200; ++i) {
        for (auto & v : x) v = g(rng);
        x[rnd(0, 129279)] = 40; x[rnd(0, 129279)] = 40;
        ++n_cases;
        if (common_argmax(x.data(), (int) x.size()) != std::max_element(x.begin(), x.end()) - x.begin()) { ++n_fail; printf("FAIL argmax of the vocabulary\n"); }
    }
}

int main() {
    ggml_init_params ip = { 1024, nullptr, true };
    ggml_free(ggml_init(ip));   // the tables of ggml
    test_argmax();
    for (int n = 32; n <= 8192; n += 32) test_parts(n);
    for (int n : { 32, 1024, 1056, 1504, 2048, 2304, 5120, 8192 }) test_inputs(n);
    const long stolen = iqk_share_stolen();
    test_experts(GGML_TYPE_MXFP4_R8, 5120, 2304, 12, 6, { 32 });     // the sizes of the model
    test_experts(GGML_TYPE_MXFP4_R8, 1056,  672, 24, 4, { 2, 3, 7, 8, 32 });
    test_experts(GGML_TYPE_Q8_0_R8,  1024,  512, 16, 3, { 4, 16 });
    test_experts(GGML_TYPE_Q4_K_R4,  1024,  512, 16, 3, { 4, 16 });
    printf("%d comparisons, %d with a difference, %ld units taken from another thread\n", n_cases, n_fail, iqk_share_stolen() - stolen);
    return n_fail > 0;
}
