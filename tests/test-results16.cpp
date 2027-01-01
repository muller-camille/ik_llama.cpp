// The results of the attention of a batch of DeepSeek-V4, and the copy of what the next matrix gives, written as bf16 for the matrix
// products that read them, or as floats that these round: the products are the same bit for bit (ggml_results16_reader in ggml.c).
// And its queries, written as bf16 but for what is to be rotated by the product before it, or as floats (ggml_queries16_of).
// Random numbers, no model. Does nothing where there is no AMX.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../ggml/src/iqk/iqk_amx.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::mt19937 rng(3012);
static int rnd(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }

static void fill_q8(ggml_tensor * t) {   // 8 scales in f16, then the values of 32 columns of 8 rows
    auto p = (uint8_t *) t->data;
    for (size_t i = 0; i < ggml_nbytes(t); i += 272) {
        for (int j = 0; j < 8; ++j) ((ggml_fp16_t *) (p + i))[j] = ggml_fp32_to_fp16(1e-3f*rnd(1, 20));
        for (int j = 16; j < 272; ++j) { p[i + j] = (uint8_t) rng(); if (p[i + j] == 0x80) p[i + j] = 0; }
    }
}

// D: values of a head; G: matrices of the first product, each for H/G heads, of R rows
struct shape { int D, H, G, R, T, n_rows, n_list; };

int main() {
    iqk_amx_attn_enable(1);
    if (!iqk_amx_attn() || !iqk_amx_attn_fits(GGML_TYPE_F16, GGML_TYPE_F16, 1, 512, 512, 0.0f)) {
        printf("no AMX-BF16 here: nothing to test\n");
        return 0;
    }
    int n_cases = 0, n_fail = 0, n_16 = 0, n_queries = 0;
    std::vector<uint8_t> work;
    const auto fail = [&] (const char * what, const shape & s, int nth) {
        if (n_fail++ < 10) printf("FAILED: %s, %d heads of %d, %d tokens, %d threads\n", what, s.H, s.D, s.T, nth);
    };
    for (const shape & s : std::vector<shape> { { 512, 64, 8, 64, 70, 700, 160 }, { 512, 64, 8, 32, 256, 900, 64 }, { 512, 16, 2, 96, 131, 300, 50 }, { 64, 8, 4, 64, 64, 200, 40 },
            { 512, 5, 1, 128, 99, 200, 33 }, { 512, 64, 8, 32, 48, 300, 40 }, { 512, 64, 8, 32, 47, 300, 40 } }) {
        const bool batch = s.T >= 48;   // fewer tokens do not go through the tiles
        ggml_init_params ip = { (size_t) 512 << 20, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        std::normal_distribution<float> g(0, 1);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, s.T), * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, s.T);
        for (int64_t i = 0; i < ggml_nelements(x); ++i) ((float *) x->data)[i] = 0.07f*g(rng);
        ggml_tensor * wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0_R8, 128, (int64_t) s.D*s.H);
        fill_q8(wq);
        for (int t = 0; t < s.T; ++t) ((int32_t *) pos->data)[t] = 1000 + 3*t;
        ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, s.D, 1, s.n_rows);
        for (int64_t i = 0; i < ggml_nelements(k); ++i) ((ggml_fp16_t *) k->data)[i] = ggml_fp32_to_fp16(g(rng));
        ggml_tensor * idx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_list, s.T), * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, s.n_rows, GGML_PAD(s.T, GGML_KQ_MASK_PAD));
        memset(mask->data, 0, ggml_nbytes(mask));
        for (int t = 0; t < s.T; ++t) {
            std::vector<int32_t> all(s.n_rows);
            for (int i = 0; i < s.n_rows; ++i) all[i] = i;
            std::shuffle(all.begin(), all.end(), rng);
            const int n = t%4 == 1 ? rnd(1, s.n_list) : s.n_list;
            std::sort(all.begin(), all.begin() + n);
            auto l = (int32_t *) idx->data + (size_t) t*s.n_list;
            for (int j = 0; j < s.n_list; ++j) l[j] = j < n ? all[j] : -1;
            // all the rows of some tokens are masked
            if (t%13 == 7) for (int j = 0; j < n; ++j) ((uint16_t *) mask->data)[(size_t) t*s.n_rows + l[j]] = 0xfc00;
        }
        const int n_a = s.D*s.H/s.G, n_b = s.R*s.G;
        ggml_tensor * wa = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0_R8, n_a, s.R, s.G), * wb = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0_R8, n_b, 192);
        fill_q8(wa);
        fill_q8(wb);
        // 0: floats; 1: both as bf16; 2: the switch off; 3: a graph that does not say who reads them; 4: only the copy; 5: the first one is
        // read from outside as well; 6: both, and the queries; 7: the queries alone; 8: the queries are read from outside as well;
        // 9: all of it, written past the caches
        for (int nth : { 1, 2, 3, 8, 32 }) {
            std::vector<float> ref;
            for (int way = 0; way < 10; ++way) {
                ggml_init_params ip2 = { (size_t) 4 << 20, nullptr, true };
                ggml_context * c = ggml_init(ip2);
                ggml_cgraph * gf = ggml_new_graph(c);
                const auto rope = [&] (ggml_tensor * t, bool back) {
                    t = ggml_rope_ext_inplace(c, t, pos, nullptr, std::min(64, s.D/2), 0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
                    t->op_params[15] = 1;
                    if (back) t->op = GGML_OP_ROPE_BACK;
                    return t;
                };
                ggml_tensor * qb = ggml_mul_mat(c, wq, x);
                if (way >= 6) qb->flags |= GGML_TENSOR_FLAG_READ_ONCE;
                if (way == 8) ggml_set_output(qb);
                ggml_tensor * q = rope(ggml_reshape_3d(c, qb, s.D, s.H, s.T), false);
                ggml_tensor * y = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), ggml_permute(c, k, 0, 2, 1, 3), ggml_permute(c, k, 0, 2, 1, 3), mask, 0.05f, 0.0f, 0.0f);
                y->src[5] = idx;
                y = rope(ggml_reshape_3d(c, y, s.D, s.H, s.T), true);
                if (way != 3 && way != 4) y->flags |= GGML_TENSOR_FLAG_READ_ONCE;
                if (way == 5) ggml_set_output(y);
                ggml_tensor * a = ggml_mul_mat(c, wa, ggml_permute(c, ggml_reshape_3d(c, y, n_a, s.G, s.T), 0, 2, 1, 3));
                ggml_tensor * oa = ggml_cont_2d(c, ggml_permute(c, a, 0, 2, 1, 3), n_b, s.T);
                if (way != 3) oa->flags |= GGML_TENSOR_FLAG_READ_ONCE;
                ggml_tensor * out = ggml_mul_mat(c, wb, oa);
                ggml_set_output(a);
                ggml_set_output(out);
                ggml_build_forward_expand(gf, out);
                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
                if (!ggml_gallocr_alloc_graph(galloc, gf)) fail("no memory", s, nth);
                iqk_amx_results16_enable(way != 0 && way != 2 && way != 7);
                iqk_amx_queries16_enable(way != 1);
                iqk_amx_stream(way == 9 ? 3 : -1);
                const int got = ggml_graph_n_results16(gf), want = !batch ? 0 : way == 1 || way == 6 || way >= 8 ? 2 : way == 4 || way == 5 ? 1 : 0;
                const int queries = ggml_graph_n_queries16(gf, nth), want_queries = batch && (way == 6 || way == 7 || way == 9);
                if (queries != want_queries && !(s.D < 512 && queries == 0)) fail("the queries are not written as expected", s, nth);
                n_queries += queries;
                // heads of 64 values: the attention itself may go another way
                if (got != want && !(s.D < 512 && got == want - 1)) fail("other nodes than expected write bf16", s, nth);
                n_16 += got;
                ggml_cplan plan = ggml_graph_plan(gf, nth);
                if (work.size() < plan.work_size + 64) work.resize(plan.work_size + 64);
                plan.work_data = work.data();
                // with so many tokens the threads take rows of attn_q_b from each other, each time others: several times
                for (int i = 0; i < (want_queries && s.T == 256 && nth > 1 ? 12 : 1); ++i) {
                    ggml_graph_compute(gf, &plan);
                    std::vector<float> all((const float *) a->data, (const float *) a->data + ggml_nelements(a));
                    all.insert(all.end(), (const float *) out->data, (const float *) out->data + ggml_nelements(out));
                    if (way == 0) ref = all;
                    if (all.size() != ref.size() || memcmp(all.data(), ref.data(), all.size()*sizeof(float)) != 0) {
                        char what[40];
                        snprintf(what, sizeof(what), "other results, way %d", way);
                        fail(what, s, nth);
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
    iqk_amx_results16_enable(-1);
    iqk_amx_queries16_enable(-1);
    iqk_amx_stream(-1);
    printf("%d graphs, %d results and %d times the queries written as bf16, %d failed\n", n_cases, n_16, n_queries, n_fail);
    return n_fail || n_16 == 0 || n_queries == 0 ? 1 : 0;
}
