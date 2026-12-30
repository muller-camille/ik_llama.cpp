// The experts of a mixture in MXFP4_R8 through the tiles of Intel AMX (ggml/src/iqk/iqk_amx.cpp, iqk_amx_experts_*)
// against the usual kernels: the results have to be the same, bit for bit, for every number of tokens, rows, values
// and threads, for the product alone and for the up and gate products put together.

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" {
int  iqk_amx_experts(void);
void iqk_amx_enable(int on);
const char * iqk_amx_expert_kernel(int k);
void iqk_amx_thread_nodes(int nth, int n_nodes);
bool iqk_mul_mat_moe(long Nx, long Ny, long ne00, int ne11, int typeA, const void * A, long strideA, int typeB, const void * B, long strideB,
        float * C, long nb1, long nb2, const void * vrow_mapping, int ith, int nth);
bool iqk_moe_fused_up_gate(long Nx, long Ny, long ne00, int ne11, int unary_op,
        int typeA, const void * Aup, const void * Agate, long strideA, int typeB, const void * B, long strideB,
        const char * up_b_c, const char * gate_b_c, float * C, long nb1, long nb2, const void * vrow_mapping, float limit,
        float situ_beta, float situ_beta_linear, int ith, int nth);
}

static std::mt19937 rng(1234);

static int rnd(int a, int b) {   // a to b, both included
    return std::uniform_int_distribution<int>(a, b)(rng);
}

// any 4-bit values; the scales of the blocks from the smallest ones to some hundreds
static void fill_weights(ggml_tensor * t) {
    const int64_t n = ggml_nbytes(t);
    uint8_t * p = (uint8_t *) t->data;
    GGML_ASSERT(n%136 == 0);   // 8 exponents, then the 4-bit values of 32 columns of 8 rows
    for (int64_t i = 0; i < n; i += 136) {
        for (int j = 0; j < 8; ++j)   p[i + j] = rnd(0, 30) == 0 ? rnd(0, 3) : rnd(105, 137);
        for (int j = 8; j < 136; ++j) p[i + j] = (uint8_t) rng();
    }
}

static void fill_floats(float * x, int64_t n, int64_t run) {
    std::normal_distribution<float> g(0, 1);
    for (int64_t i = 0; i < n; i += run) {
        const int kind = rnd(0, 20);   // zeros now and then, and blocks of very different sizes
        const float scale = kind == 0 ? 0.0f : std::exp(g(rng)*(kind == 1 ? 6.0f : 1.0f));
        for (int64_t j = i; j < std::min(n, i + run); ++j) x[j] = scale*g(rng);
    }
}

static int n_cases = 0, n_fail = 0;

// Pass 0 is without the tiles, 1 with them, 2 with one of the ways to compute the products, each in turn
static const int k_passes = 3;
static void start_pass(int pass) {
    static int other = 0, n_kernels = 0;
    while (n_kernels == 0 || iqk_amx_expert_kernel(n_kernels)) ++n_kernels;
    iqk_amx_enable(pass > 0);
    iqk_amx_expert_kernel(pass < 2 ? -1 : other++%n_kernels);
}

static void compare(const std::vector<float> & usual, const std::vector<float> & amx, const char * what) {
    ++n_cases;
    if (memcmp(usual.data(), amx.data(), usual.size()*sizeof(float)) == 0) return;
    size_t n = 0, first = usual.size();
    for (size_t i = 0; i < usual.size(); ++i) {
        if (memcmp(&usual[i], &amx[i], sizeof(float)) != 0) { ++n; first = std::min(first, i); }
    }
    if (n_fail++ < 20) {
        printf("FAIL %s: %zu of %zu values differ, the first at %zu: %.9g instead of %.9g\n", what, n, usual.size(), first, amx[first], usual[first]);
    }
}

// ids for n_tok tokens of n_used experts each: the experts of a token are different, some are picked much more often
static void fill_ids(ggml_tensor * ids, int n_experts) {
    std::vector<double> w(n_experts);
    for (auto & x : w) x = std::exp(std::normal_distribution<double>(0, 1.3)(rng));
    std::discrete_distribution<int> pick(w.begin(), w.end());
    int32_t * p = (int32_t *) ids->data;
    for (int t = 0; t < ids->ne[1]; ++t) {
        for (int k = 0; k < ids->ne[0]; ++k) {
            int32_t e;
            do e = pick(rng); while (std::find(p, p + k, e) != p + k);
            p[k] = e;
        }
        p += ids->ne[0];
    }
}

// The nodes of a graph, as the models have them
static void test_graph(int n, int n_rows, int n_experts, int n_used, int n_tok, int n_threads) {
    static const ggml_unary_op ops[] = { GGML_UNARY_OP_SILU, GGML_UNARY_OP_GELU, GGML_UNARY_OP_RELU, GGML_UNARY_OP_SITU_GLU, GGML_UNARY_OP_SWIGLU_OAI };
    const size_t w_bytes = (size_t) n/32*17*n_rows*n_experts;
    ggml_init_params ip = { 6*w_bytes + ((size_t) n + 24*(size_t) n_rows*n_used)*n_tok*4 + (size_t) 16*n_rows*n_experts*4 + ((size_t) 16 << 20), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * up     = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4_R8, n, n_rows, n_experts);
    ggml_tensor * gate   = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4_R8, n, n_rows, n_experts);
    ggml_tensor * merged = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4_R8, n, 2*n_rows, n_experts);
    ggml_tensor * up_b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_rows, n_experts);
    ggml_tensor * gate_b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_rows, n_experts);
    ggml_tensor * x      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, 1, n_tok);
    ggml_tensor * ids    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
    for (auto * t : { up, gate, merged }) fill_weights(t);
    for (auto * t : { up_b, gate_b }) fill_floats((float *) t->data, ggml_nelements(t), n_rows);
    fill_floats((float *) x->data, ggml_nelements(x), 32);
    fill_ids(ids, n_experts);

    const ggml_unary_op op = ops[rnd(0, 4)];
    std::vector<ggml_tensor *> out = {
        ggml_mul_mat_id(ctx, up, x, ids),
        ggml_moe_up_gate(ctx, up, gate, x, ids, op),
        ggml_moe_up_gate(ctx, merged, nullptr, x, ids, GGML_UNARY_OP_SILU),
        ggml_moe_up_gate_ext(ctx, up, gate, x, ids, up_b, gate_b, op),
    };
    for (size_t i = 1; i < out.size(); ++i) {
        const float params[3] = { rnd(0, 1) ? 0.0f : 0.5f, 1.5f, rnd(0, 1) ? 0.0f : 2.0f };   // the limit, and the two of SITU_GLU
        memcpy(out[i]->op_params + 1, params, sizeof(params));
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    for (auto * t : out) ggml_build_forward_expand(gf, t);
    ggml_cplan plan = ggml_graph_plan(gf, n_threads);
    std::vector<uint8_t> work(plan.work_size + 64);
    plan.work_data = (uint8_t *) (((uintptr_t) work.data() + 63) & ~(uintptr_t) 63);

    std::vector<std::vector<float>> usual;
    for (int amx = 0; amx < k_passes; ++amx) {
        for (auto * t : out) memset(t->data, 0xaa, ggml_nbytes(t));
        start_pass(amx);
        ggml_graph_compute(gf, &plan);
        for (size_t i = 0; i < out.size(); ++i) {
            std::vector<float> r((const float *) out[i]->data, (const float *) out[i]->data + ggml_nelements(out[i]));
            if (!amx) { usual.push_back(std::move(r)); continue; }
            char what[200];
            snprintf(what, sizeof(what), "graph, node %zu, %s: %d values, %d rows, %d experts, %d of them for each of %d tokens, %d threads",
                    i, i ? ggml_unary_op_name((ggml_unary_op) out[i]->op_params[0]) : "product", n, n_rows, n_experts, n_used, n_tok, n_threads);
            compare(usual[i], r, what);
        }
    }
    ggml_free(ctx);
}

// One expert, with this number of tokens and the shares of nth threads computed one after the other
static void test_expert(int n, int n_rows, int n_tok, int nth) {
    struct mapping { int32_t i1, i2; };
    constexpr int ne11 = 2;       // activations of a token
    const int n_all = n_tok + 5;  // some tokens do not go to the expert
    const auto type_y = ggml_internal_get_type_traits(GGML_TYPE_MXFP4_R8).vec_dot_type;
    const size_t row_w = ggml_row_size(GGML_TYPE_MXFP4_R8, n), row_y = ggml_row_size(type_y, n);

    ggml_init_params ip = { 2*row_w*n_rows + (1 << 16), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * up   = ggml_new_tensor_2d(ctx, GGML_TYPE_MXFP4_R8, n, n_rows);
    ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_MXFP4_R8, n, n_rows);
    fill_weights(up);
    fill_weights(gate);
    std::vector<float> xf((size_t) n*ne11*n_all);
    fill_floats(xf.data(), xf.size(), 32);
    std::vector<char> y(row_y*ne11*n_all);
    for (int i = 0; i < ne11*n_all; ++i) {
        ggml_internal_get_type_traits(type_y).from_float(xf.data() + (size_t) n*i, y.data() + row_y*i, n);
    }
    std::vector<mapping> rows(n_all);
    for (int i = 0; i < n_all; ++i) rows[i] = { rnd(0, 2*ne11 - 1), i };   // 4 experts for a token, 2 for each activation
    std::shuffle(rows.begin(), rows.end(), rng);

    std::vector<float> usual[2];
    for (int amx = 0; amx < k_passes; ++amx) {
        start_pass(amx);
        for (int kind = 0; kind < 2; ++kind) {
            std::vector<float> out((size_t) n_rows*2*ne11*n_all, -7.0f);
            const long nb1 = n_rows*sizeof(float), nb2 = nb1*2*ne11;
            for (int ith = 0; ith < nth; ++ith) {
                const bool ok = kind == 0
                    ? iqk_mul_mat_moe(n_rows, n_tok, n, ne11, GGML_TYPE_MXFP4_R8, up->data, row_w, type_y, y.data(), row_y,
                            out.data(), nb1, nb2, rows.data(), ith, nth)
                    : iqk_moe_fused_up_gate(n_rows, n_tok, n, ne11, GGML_UNARY_OP_SILU, GGML_TYPE_MXFP4_R8, up->data, gate->data, row_w,
                            type_y, y.data(), row_y, nullptr, nullptr, out.data(), nb1, nb2, rows.data(), 0, 0, 0, ith, nth);
                GGML_ASSERT(ok);
            }
            if (!amx) { usual[kind] = std::move(out); continue; }
            char what[200];
            snprintf(what, sizeof(what), "one expert, %s: %d values, %d rows, %d tokens, %d shares", kind ? "up and gate" : "product", n, n_rows, n_tok, nth);
            compare(usual[kind], out, what);
        }
    }
    ggml_free(ctx);
}

// Q8_0_R8: 8 scales, then the 8-bit values of 32 columns of 8 rows
static void fill_q8(ggml_tensor * t) {
    const int64_t n = ggml_nbytes(t);
    uint8_t * p = (uint8_t *) t->data;
    GGML_ASSERT(n%272 == 0);
    std::uniform_real_distribution<float> scale(-0.004f, 0.004f);
    for (int64_t i = 0; i < n; i += 272) {
        for (int j = 0; j < 8; ++j) ((ggml_fp16_t *) (p + i))[j] = ggml_fp32_to_fp16(rnd(0, 40) == 0 ? 0.0f : scale(rng));
        for (int j = 16; j < 272; ++j) p[i + j] = (uint8_t) (int8_t) rnd(-127, 127);
    }
}

// The shared expert: the shares of nth threads one after the other, and the node of a graph with a few threads
static void test_shared(int n, int n_rows, int n_tok, int nth, int n_threads) {
    static const ggml_unary_op ops[] = { GGML_UNARY_OP_SILU, GGML_UNARY_OP_GELU, GGML_UNARY_OP_RELU, GGML_UNARY_OP_SITU_GLU };
    const auto type_y = ggml_internal_get_type_traits(GGML_TYPE_Q8_0_R8).vec_dot_type;
    const size_t row_w = ggml_row_size(GGML_TYPE_Q8_0_R8, n), row_y = ggml_row_size(type_y, n);
    ggml_init_params ip = { 2*row_w*n_rows + (2*(size_t) n + n_rows)*n_tok*4 + ((size_t) 1 << 20), nullptr, false };   // the work of the graph is in there too
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * up   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0_R8, n, n_rows);
    ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0_R8, n, n_rows);
    ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n_tok);
    fill_q8(up);
    fill_q8(gate);
    fill_floats((float *) x->data, ggml_nelements(x), 32);
    std::vector<char> y(row_y*n_tok);
    for (int i = 0; i < n_tok; ++i) ggml_internal_get_type_traits(type_y).from_float((const float *) x->data + (size_t) n*i, y.data() + row_y*i, n);
    const ggml_unary_op op = ops[rnd(0, 3)];
    const float params[3] = { rnd(0, 1) ? 0.0f : 0.5f, 1.5f, rnd(0, 1) ? 0.0f : 2.0f };
    ggml_tensor * node = ggml_fused_up_gate(ctx, up, gate, x, op);
    memcpy(node->op_params + 1, params, sizeof(params));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, node);

    std::vector<float> usual[2];
    for (int amx = 0; amx < k_passes; ++amx) {
        start_pass(amx);
        iqk_amx_thread_nodes(nth, amx);   // the shares as those of threads on one node, then on two
        const int gap = 5;   // floats after the rows of a token that are not to be written
        std::vector<float> out((size_t) (n_rows + gap)*n_tok, -7.0f);
        for (int ith = 0; ith < nth; ++ith) {
            const bool ok = iqk_moe_fused_up_gate(n_rows, n_tok, n, n_tok, op, GGML_TYPE_Q8_0_R8, up->data, gate->data, row_w, type_y, y.data(), row_y,
                    nullptr, nullptr, out.data(), (n_rows + gap)*sizeof(float), 0, nullptr, params[0], params[1], params[2], ith, nth);
            GGML_ASSERT(ok);
        }
        memset(node->data, 0xaa, ggml_nbytes(node));
        ggml_graph_compute_with_ctx(ctx, gf, n_threads);
        std::vector<float> r((const float *) node->data, (const float *) node->data + ggml_nelements(node));
        if (!amx) { usual[0] = std::move(out); usual[1] = std::move(r); continue; }
        char what[200];
        snprintf(what, sizeof(what), "shared expert, %s: %d values, %d rows, %d tokens, %d shares", ggml_unary_op_name(op), n, n_rows, n_tok, nth);
        compare(usual[0], out, what);
        snprintf(what, sizeof(what), "shared expert in a graph, %s: %d values, %d rows, %d tokens, %d threads", ggml_unary_op_name(op), n, n_rows, n_tok, n_threads);
        compare(usual[1], r, what);
    }
    ggml_free(ctx);
}

// test-amx-experts [part parts]: all the cases, or one part of them
int main(int argc, char ** argv) {
    const int part = argc > 2 ? atoi(argv[1]) : 0, parts = argc > 2 ? atoi(argv[2]) : 1;
    ggml_init_params ip = { 1024, nullptr, true };
    ggml_free(ggml_init(ip));   // the tables of ggml
    if (!iqk_amx_experts()) {
        printf("no AMX-INT8 tiles here, or they are turned off: nothing to compare\n");
        return 0;
    }
    int k = 0;
    const auto mine = [&] { rng.seed(1000 + k); return k++ % parts == part; };

    // every number of tokens on both sides of the changes of kernel, with a whole and a broken number of 4 blocks
    for (int n_tok = 1; n_tok <= 300; ++n_tok) {
        for (int n : { 32, 128, 224 }) {
            const int nth = rnd(1, 9);
            if (mine()) test_expert(n, 16*rnd(1, 12), n_tok, nth);
        }
    }
    // the sizes of a model, cut for the threads of a server
    for (int nth : { 1, 16, 31, 32, 64 }) {
        for (int n_tok : { 15, 16, 47, 82, 127, 128, 200 }) {
            if (mine()) test_expert(2048 + 32*rnd(0, 3), 1024, n_tok, nth);
        }
    }
    for (int i = 0; i < 120; ++i) {
        if (!mine()) continue;
        const int n_experts = rnd(2, 24);
        test_graph(32*rnd(1, 40), 16*rnd(1, 20), n_experts, rnd(1, std::min(n_experts, 4)), rnd(1, 500), 1 + i%4);
    }
    // larger pieces than one per thread: more threads, and experts of very different numbers of tokens
    for (int i = 0; i < 24; ++i) {
        if (!mine()) continue;
        const int n_experts = rnd(4, 40);
        test_graph(32*rnd(8, 72), 16*rnd(16, 60), n_experts, rnd(2, 4), rnd(200, 900), 6 + 2*(i%6));
    }
    // the shared expert: every kind of number of tokens, then the sizes of a model for the threads of a server
    for (int n_tok = 1; n_tok <= 300; n_tok += n_tok < 140 ? 3 : 11) {
        if (mine()) test_shared(32*rnd(1, 24), 16*rnd(1, 20), n_tok, rnd(1, 12), rnd(1, 4));
    }
    for (int nth : { 1, 2, 7, 16, 31, 32, 64 }) {
        for (int n_tok : { 64, 250, 1000 }) {
            if (mine()) test_shared(2048 + 32*rnd(0, 3), 1152, n_tok, nth, 4);
        }
    }
    printf("%d comparisons, %d with a difference\n", n_cases, n_fail);
    return n_fail || n_cases == 0;
}
