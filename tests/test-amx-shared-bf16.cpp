// The shared expert of a batch with bf16 values through the tiles of AMX (GGML_AMX_SHARED_BF16, iqk_amx_up_gate16 in ggml/src/iqk/
// iqk_amx.h), against the same sums in double precision with the weights and the activations rounded to bf16 here, and with both
// as they are, where the usual kernel is further off. The results do not depend on the number of threads, on their NUMA nodes nor
// on how rows and columns are taken, bit for bit; fewer than 64 tokens are computed as usual.

#include "ggml.h"
#include "../ggml/src/iqk/iqk_amx.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::mt19937 rng(43);
static int rnd(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }

static float bf16(float x) {   // to the nearest, ties to even
    uint32_t u;
    memcpy(&u, &x, 4);
    u += 0x7fff + ((u >> 16) & 1);
    u &= 0xffff0000u;
    memcpy(&x, &u, 4);
    return x;
}

// blocks of 8 rows by 32 columns: 8 scales in fp16, then 4 columns of each row at a time
static void fill_weights(ggml_tensor * t) {
    const int64_t n = ggml_nbytes(t)/272;
    for (int64_t i = 0; i < n; ++i) {
        uint8_t * p = (uint8_t *) t->data + 272*i;
        for (int j = 0; j < 8; ++j) ((ggml_fp16_t *) p)[j] = ggml_fp32_to_fp16(rnd(0, 50) ? 0.001f*rnd(1, 40) : 0.0f);
        for (int j = 16; j < 272; ++j) ((int8_t *) p)[j] = (int8_t) rnd(-127, 127);
    }
}

static float weight(const ggml_tensor * t, int row, int col) {
    const uint8_t * b = (const uint8_t *) t->data + (size_t) (row/8*8)*t->nb[1] + (size_t) 272*(col/32);
    const int r = row%8, c = col%32;
    return ggml_fp16_to_fp32(((const ggml_fp16_t *) b)[r])*(float) ((const int8_t *) b + 16)[32*(c/4) + 4*r + c%4];
}

int main() {
    iqk_amx_shared16_enable(1);
    if (!iqk_amx_shared16()) {
        printf("no AMX here: nothing to test\n");
        return 0;
    }
    int n_cases = 0, n_fail = 0, n_few = 0;
    double worst = 0, e16 = 0, e8 = 0, all = 0;
    struct { int n, n_rows, n_tok; } sizes[] = { { 320, 96, 120 }, { 1024, 48, 64 }, { 96, 288, 200 }, { 32, 16, 70 }, { 5120, 80, 97 }, { 5120, 1168, 300 }, { 544, 144, 65 }, { 2304, 32, 1000 }, { 320, 96, 63 }, { 320, 96, 8 } };
    for (const auto & z : sizes) {
        const int n = z.n, n_rows = z.n_rows, n_tok = z.n_tok;
        ggml_init_params ip = { (size_t) 8*n*n_tok + (size_t) 4*n*n_rows + (size_t) 8*n_rows*n_tok + ((size_t) 16 << 20), nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * up = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0_R8, n, n_rows), * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0_R8, n, n_rows);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n_tok);
        GGML_ASSERT(up->nb[1] == (size_t) n/32*34);
        fill_weights(up);
        fill_weights(gate);
        std::normal_distribution<float> d(0, 1);
        for (int64_t i = 0; i < ggml_nelements(x); ++i) ((float *) x->data)[i] = d(rng)*(rnd(0, 60) ? 1 : 20)/std::sqrt((float) n);
        ggml_tensor * node = ggml_fused_up_gate(ctx, up, gate, x, GGML_UNARY_OP_SILU);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, node);
        const auto run = [&] (int on, int nth, int stream) {
            iqk_amx_shared16_enable(on);
            iqk_amx_stream(stream);
            memset(node->data, 0xaa, ggml_nbytes(node));
            ggml_cplan plan = ggml_graph_plan(gf, nth);
            std::vector<uint8_t> work(plan.work_size + 64, 0x55);
            plan.work_data = work.data();
            ggml_graph_compute(gf, &plan);
            for (size_t i = plan.work_size; i < work.size(); ++i) if (work[i] != 0x55 && n_fail++ < 10) printf("FAILED: written past the working memory\n");
            const float * p = (const float *) node->data;
            return std::vector<float>(p, p + ggml_nelements(node));
        };
        const auto same = [&] (const std::vector<float> & a, const std::vector<float> & b, const char * what, int nth) {
            ++n_cases;
            if (memcmp(a.data(), b.data(), a.size()*sizeof(float)) != 0 && n_fail++ < 10) {
                printf("FAILED: %d values, %d rows, %d tokens: other results with %d threads, %s\n", n, n_rows, n_tok, nth, what);
            }
        };
        const std::vector<float> usual = run(0, 4, 0), y = run(1, 4, 0);
        if (n_tok < 64) {
            same(usual, y, "few tokens are to be computed as usual", 4);
            ++n_few;
            ggml_free(ctx);
            continue;
        }
        for (int nth : { 1, 2, 3, 8, 32 }) {
            same(run(1, nth, 0), y, "as usual", nth);
            same(run(1, nth, 1), y, "results past the caches", nth);
            for (long w_bytes : { 64L << 10, 256L << 10 }) for (int depth : { 3, 1000 }) {
                iqk_amx_mul_blocks(w_bytes, depth);
                same(run(1, nth, 0), y, "other blocks", nth);
            }
            iqk_amx_mul_blocks(0, 0);
        }
        std::vector<double> xs(n), xr(n);
        for (int t = 0; t < n_tok; t += std::max(1, n_tok/60)) {
            const float * xt = (const float *) x->data + (size_t) t*n;
            for (int i = 0; i < n; ++i) { xs[i] = xt[i]; xr[i] = bf16(xt[i]); }
            for (int r = t%5; r < n_rows; r += std::max(1, n_rows/40)) {
                double s[2] = {}, e[2] = {}, m[2] = {};
                for (int q = 0; q < 2; ++q) for (int i = 0; i < n; ++i) {
                    const float w = weight(q ? gate : up, r, i);
                    s[q] += (double) bf16(w)*xr[i]; e[q] += (double) w*xs[i]; m[q] += std::fabs((double) w*xr[i]);
                }
                const auto silu = [] (double v) { return v/(1 + std::exp(-v)); };
                const double want = s[0]*silu(s[1]), exact = e[0]*silu(e[1]);
                // what the roundings of the sums, and the approximation of the exponential, may do
                const double size = m[0]*std::fabs(silu(s[1])) + (std::fabs(s[0]) + m[0])*m[1];
                const size_t at = (size_t) t*n_rows + r;
                const double off = std::fabs(y[at] - want)/(size + 1e-30);
                worst = std::max(worst, off);
                if (!(off < 2e-6) && n_fail++ < 10) printf("FAILED: %d values, token %d, row %d: %g, not %g\n", n, t, r, y[at], want);
                const double unit = exact*exact + 1e-30;
                if (std::fabs(exact) > 0.01*size/n) { e16 += std::min(1.0, std::pow(y[at] - exact, 2)/unit); e8 += std::min(1.0, std::pow(usual[at] - exact, 2)/unit); all += 1; }
            }
        }
        ggml_free(ctx);
    }
    iqk_amx_shared16_enable(-1);
    iqk_amx_stream(-1);
    printf("%d runs give the same results; at most %.1e of the size of a sum from the exact one with the same inputs\n", n_cases, worst);
    printf("from the exact products with the inputs as they are: %.2f%%, the usual kernel %.2f%%; %d failed\n", 100*std::sqrt(e16/all), 100*std::sqrt(e8/all), n_fail);
    return n_fail || n_few == 0 ? 1 : 0;
}
