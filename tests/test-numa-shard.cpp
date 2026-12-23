// NUMA shard (--numa-shard): the expert operations computed from the rows of each node, each node's rows packed in
// memory of its own, give what they give from the whole weight. The weight's own data is overwritten with NaN once it
// is split, so a read of it would show in the results.

#include "ggml.h"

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

static std::mt19937 rng(17);

static ggml_tensor * new_weight(ggml_context * ctx, ggml_type type, int n_in, int n_out, int n_expert) {
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::vector<float> f((size_t) n_in*n_out*n_expert);
    for (auto & v : f) {
        v = nd(rng);
    }
    ggml_tensor * w = ggml_new_tensor_3d(ctx, type, n_in, n_out, n_expert);
    if (type == GGML_TYPE_F32) {
        memcpy(w->data, f.data(), f.size()*sizeof(float));
    } else {
        ggml_quantize_chunk(type, f.data(), w->data, 0, (int64_t) n_out*n_expert, n_in, nullptr, nullptr);
    }
    return w;
}

static std::vector<float> compute(ggml_context * ctx, ggml_tensor * y, int n_threads) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_graph_compute_with_ctx(ctx, gf, n_threads);
    const float * p = (const float *) y->data;
    return std::vector<float>(p, p + ggml_nelements(y));
}

// node 0 takes rows [0, B) of each matrix, node 1 the rest, B = unit/2 rounded down to 16 (as the loader does)
struct split_weight {
    std::vector<char> part[2];
    ggml_numa_shard_desc desc = {};
};

static void split(ggml_tensor * w, int n_halves, split_weight & s) {
    const int64_t unit = w->ne[1]/n_halves;
    const int64_t b    = (unit/2) & ~(int64_t) 15;
    const size_t  nb01 = w->nb[1];
    s.desc.data     = w->data;
    s.desc.nbytes   = ggml_nbytes(w);
    s.desc.unit     = unit;
    s.desc.n_halves = n_halves;
    s.desc.row0[0]  = 0;  s.desc.nrows[0] = b;
    s.desc.row0[1]  = b;  s.desc.nrows[1] = unit - b;
    for (int k = 0; k < 2; ++k) {
        const size_t rows_bytes = (size_t) s.desc.nrows[k]*nb01;
        s.part[k].resize((size_t) w->ne[2]*n_halves*rows_bytes);
        for (int64_t e = 0; e < w->ne[2]; ++e) {
            for (int h = 0; h < n_halves; ++h) {
                memcpy(s.part[k].data() + (e*n_halves + h)*rows_bytes,
                       (const char *) w->data + e*w->nb[2] + (h*unit + s.desc.row0[k])*nb01, rows_bytes);
            }
        }
        s.desc.base[k] = s.part[k].data();
        s.desc.nb02[k] = n_halves*rows_bytes;
    }
}

static void poison(ggml_tensor * w) {
    // all ones: NaN for the float types, and blocks whose scales are NaN or huge for the quantized ones
    memset(w->data, 0xff, ggml_nbytes(w));
}

enum op_kind { MUL_MAT_ID, MOE_UP_GATE, MOE_UP_GATE_MERGED, MUL_MAT_ID_MERGED };

static const char * op_name(op_kind op) {
    switch (op) {
        case MUL_MAT_ID:         return "mul_mat_id";
        case MOE_UP_GATE:        return "moe_up_gate";
        case MOE_UP_GATE_MERGED: return "moe_up_gate (merged)";
        case MUL_MAT_ID_MERGED:  return "mul_mat_id (merged)";
    }
    return "?";
}

static bool close_enough(const std::vector<float> & a, const std::vector<float> & b, size_t & n_bad) {
    n_bad = 0;
    if (a.size() != b.size()) {
        n_bad = a.size() + b.size();
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        n_bad += !(std::fabs(a[i] - b[i]) <= 1e-5f*std::fabs(b[i]) + 1e-6f);
    }
    return n_bad == 0;
}

static void test_op(op_kind op, ggml_type type, int unit, int n_tokens) {
    const int n_in = 256, n_expert = 8, n_used = 4;

    ggml_init_params ip = { (size_t) 256 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    const bool merged = op == MOE_UP_GATE_MERGED || op == MUL_MAT_ID_MERGED;
    ggml_tensor * w1 = new_weight(ctx, type, n_in, merged ? 2*unit : unit, n_expert);
    ggml_tensor * w2 = op == MOE_UP_GATE ? new_weight(ctx, type, n_in, unit, n_expert) : nullptr;

    std::normal_distribution<float> nd(0.0f, 1.0f);
    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_in, 1, n_tokens);
    for (int64_t i = 0; i < ggml_nelements(x); ++i) {
        ((float *) x->data)[i] = nd(rng);
    }
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
    for (int t = 0; t < n_tokens; ++t) {
        for (int i = 0; i < n_used; ++i) {
            ((int32_t *) ids->data)[t*n_used + i] = (3*t + i) % n_expert; // distinct experts per token
        }
    }

    auto build = [&]() -> ggml_tensor * {
        switch (op) {
            case MUL_MAT_ID:         return ggml_mul_mat_id(ctx, w1, x, ids);
            case MOE_UP_GATE:        return ggml_moe_up_gate(ctx, w1, w2, x, ids, GGML_UNARY_OP_SILU);
            case MOE_UP_GATE_MERGED: return ggml_moe_up_gate_ext(ctx, w1, nullptr, x, ids, nullptr, nullptr, GGML_UNARY_OP_SILU);
            case MUL_MAT_ID_MERGED:  return ggml_mul_mat_id(ctx, w1, x, ids);
        }
        return nullptr;
    };

    const std::vector<float> y_ref = compute(ctx, build(), 4);

    split_weight s1, s2;
    split(w1, merged ? 2 : 1, s1);
    if (w2) {
        split(w2, 1, s2);
    }
    poison(w1);
    if (w2) {
        poison(w2);
    }
    CHECK(ggml_numa_shard_add(&s1.desc));
    CHECK(!ggml_numa_shard_add(&s1.desc)); // once per tensor
    if (w2) {
        CHECK(ggml_numa_shard_add(&s2.desc));
    }

    // even threads compute node 0's rows from part 0, odd threads node 1's from part 1; one thread both
    for (int n_threads : { 4, 3, 2, 1 }) {
        size_t n_bad = 0;
        const std::vector<float> y = compute(ctx, build(), n_threads);
        const bool ok = close_enough(y, y_ref, n_bad);
        printf("%-21s %-10s rows %3d (%3d + %3d) %2d token(s) %d thread(s): %s",
                op_name(op), ggml_type_name(type), unit, (int) s1.desc.nrows[0], (int) s1.desc.nrows[1], n_tokens, n_threads,
                ok ? "same\n" : "");
        if (!ok) {
            printf("%zu of %zu values differ\n", n_bad, y_ref.size());
        }
        CHECK(ok);
    }

    ggml_numa_shard_remove(w1->data);
    if (w2) {
        ggml_numa_shard_remove(w2->data);
    }
    ggml_free(ctx);
}

int main() {
    if (!ggml_numa_shard_supported()) {
        printf("--numa-shard is not supported by this build (IQK kernels and expert chunking): nothing to check\n");
        return 0;
    }
    // the repacked types are those of a model converted with llama-quantize --repack (rows in groups of 4 or 8)
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_MXFP4, GGML_TYPE_Q4_K_R4, GGML_TYPE_Q6_K_R4,
                            GGML_TYPE_IQ4_XS_R8, GGML_TYPE_Q8_0_R8 }) {
        // 512 rows split 256 + 256, 528 rows 256 + 272
        for (int unit : { 512, 528 }) {
            for (int n_tokens : { 1, 5, 40 }) {
                test_op(MUL_MAT_ID, type, unit, n_tokens);
                test_op(MOE_UP_GATE, type, unit, n_tokens);
                test_op(MOE_UP_GATE_MERGED, type, unit, n_tokens);
                test_op(MUL_MAT_ID_MERGED, type, unit, n_tokens);
            }
        }
    }

    // what the registry refuses
    static char data[64], part0[64], part1[64];
    ggml_numa_shard_desc d = {};
    d.data = data; d.nbytes = sizeof(data); d.unit = 64; d.n_halves = 1;
    d.row0[0] = 0;  d.nrows[0] = 32; d.base[0] = part0; d.nb02[0] = 0;
    d.row0[1] = 32; d.nrows[1] = 32; d.base[1] = part1; d.nb02[1] = 0;
    CHECK(ggml_numa_shard_add(&d));
    ggml_numa_shard_remove(data);
    ggml_numa_shard_desc bad = d; bad.nrows[1] = 40;  CHECK(!ggml_numa_shard_add(&bad)); // past the matrix
    bad = d; bad.row0[1] = 24;                        CHECK(!ggml_numa_shard_add(&bad)); // not a multiple of 16
    bad = d; bad.base[1] = nullptr;                   CHECK(!ggml_numa_shard_add(&bad));
    bad = d; bad.n_halves = 3;                        CHECK(!ggml_numa_shard_add(&bad));

    printf(n_fail ? "%d check(s) FAILED\n" : "OK\n", n_fail);
    return n_fail ? 1 : 0;
}
