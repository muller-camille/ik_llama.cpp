// The experts of a batch with bf16 values through the tiles of AMX (GGML_AMX_EXPERTS_BF16, iqk_amx_experts16 in ggml/src/iqk/
// iqk_amx.h), against the same sums in double precision with the activations rounded to bf16 here, and with the activations as
// they are, where the usual kernels, which give 32 of them one scale, are further off. The results do not depend on the number
// of threads nor on how many columns are taken at a time or in a pass (GGML_AMX_EXPERTS_PASSES), bit for bit, and an expert with
// few tokens is computed as usual.

#include "ggml.h"
#include "../ggml/src/iqk/iqk_amx.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::mt19937 rng(42);
static int rnd(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }

static float bf16(float x) {   // to the nearest, ties to even
    uint32_t u;
    memcpy(&u, &x, 4);
    u += 0x7fff + ((u >> 16) & 1);
    u &= 0xffff0000u;
    memcpy(&x, &u, 4);
    return x;
}

// 8 exponents, then the 4-bit values of 32 columns of 8 rows
static void fill_weights(ggml_tensor * t) {
    uint8_t * p = (uint8_t *) t->data;
    for (size_t i = 0; i < ggml_nbytes(t); i += 136) {
        for (int j = 0; j < 8; ++j)   p[i + j] = rnd(0, 80) == 0 ? rnd(0, 4) : rnd(0, 80) == 0 ? rnd(125, 132) : rnd(116, 124);
        for (int j = 8; j < 136; ++j) p[i + j] = (uint8_t) rng();
    }
}

static double weight(const ggml_tensor * t, int expert, int row, int col) {
    static const double v[16] = { 0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6 };
    const uint8_t * b = (const uint8_t *) t->data + expert*t->nb[2] + (size_t) (row/8*8)*t->nb[1] + (size_t) 136*(col/32);
    const int r = row%8, c = col%32;
    const uint8_t q = b[8 + 32*(c%16/4) + 4*r + c%4];
    return std::ldexp(v[c < 16 ? q & 15 : q >> 4], (int) b[r] - 127);
}

// The weights as the tiles take them, one by one, for every scale that a block can have (255 is no number): v*2^(e - 127), a zero of
// either sign for 0
static int test_weights() {
    const int nb = 40, n = 32*nb, n_rows = 32;
    const size_t row_size = 17*nb;
    int n_wrong = 0;
    static const float v[16] = { 0, .5f, 1, 1.5f, 2, 3, 4, 6, 0, -.5f, -1, -1.5f, -2, -3, -4, -6 };
    for (int round = 0; round < 40; ++round) {
        std::vector<uint8_t> a(row_size*n_rows + 4096), out(iqk_amx_experts16_size(n) + 64);
        for (auto & x : a) x = (uint8_t) rng();
        // all the scales; those of the usual weights; around 1; those of a block alike
        for (int g = 0; g < n_rows/8; ++g) for (int ib = 0; ib < nb; ++ib) {
            const int same = rnd(0, 254);
            for (int r = 0; r < 8; ++r) a[8*g*row_size + 136*ib + r] = round%4 == 0 ? rnd(0, 254) : round%4 == 1 ? rnd(110, 127) : round%4 == 2 ? rnd(125, 130) : same;
        }
        char * o = (char *) (((uintptr_t) out.data() + 63) & ~(uintptr_t) 63);
        iqk_amx_experts16_weights(n, n_rows, a.data(), row_size, 4096, o);
        for (int row = 0; row < n_rows; ++row) for (int c = 0; c < n; ++c) {
            const uint8_t * b = a.data() + row/8*8*row_size + 136*(c/32);
            const int       k = c%32;
            const uint8_t   q = b[8 + 32*(k%16/4) + 4*(row%8) + k%4];
            uint16_t h;
            memcpy(&h, o + (size_t) 1024*nb*(row/16) + 1024*(c/32) + 2*(32*(k/2) + 2*(row%16) + k%2), 2);
            uint32_t u = (uint32_t) h << 16;
            float got, want = std::ldexp(v[k < 16 ? q & 15 : q >> 4], (int) b[row%8] - 127);
            memcpy(&got, &u, 4);
            // below the smallest normal number the tiles take it for 0
            if (std::fabs(want) < 0x1p-126f) want = std::fabs(got) < 0x1p-126f ? got : 0.0f;
            if (got != want && n_wrong++ < 5) printf("FAILED: a weight is %g, not %g, with the scale 2^%d\n", got, want, (int) b[row%8] - 127);
        }
    }
    return n_wrong;
}

int main() {
    iqk_amx_experts16_enable(8);
    if (!iqk_amx_experts16()) {
        printf("no AMX here: nothing to test\n");
        return 0;
    }
    int n_cases = 0, n_fail = test_weights(), n_few = 0;
    double worst = 0, e16 = 0, e8 = 0, all = 0;
    struct { int n, n_rows, n_tok, n_used; } sizes[] = { { 320, 96, 120, 3 }, { 1024, 48, 64, 2 }, { 96, 288, 200, 4 }, { 32, 16, 40, 1 }, { 5120, 16, 90, 2 }, { 544, 80, 33, 3 }, { 2304, 32, 131, 3 },
        // more tokens than stay in the L2 cache: the columns in several passes, and more tokens than can wait for the next one
        { 5120, 112, 330, 2 }, { 3104, 304, 420, 2 }, { 2304, 1152, 2000, 1 } };
    long long in_passes = 0;
    for (const auto & z : sizes) for (int kind = 0; kind < 3; ++kind) {
        const int n = z.n, n_rows = z.n_rows, n_tok = z.n_tok, n_used = z.n_used, n_experts = 7;
        ggml_init_params ip = { (size_t) 32*n*n_tok + (size_t) 8*n*n_rows*n_experts + (size_t) 256*n_rows*n_used*n_tok + ((size_t) 32 << 20), nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        // the product; up and gate; up and gate in one tensor, the gate rows of an expert first
        ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4_R8, n, kind == 2 ? 2*n_rows : n_rows, n_experts), * g = kind == 1 ? ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4_R8, n, n_rows, n_experts) : nullptr;
        fill_weights(w);
        if (g) fill_weights(g);
        const int per_tok = kind == 0 ? n_used : 1;
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, per_tok, n_tok), * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        std::normal_distribution<float> d(0, 1);
        for (int64_t i = 0; i < ggml_nelements(x); ++i) ((float *) x->data)[i] = d(rng)*(rnd(0, 60) ? 1 : 20);
        // the first experts are picked more often: some get many tokens, some a few
        std::vector<int> count(n_experts);
        for (int t = 0; t < n_tok; ++t) for (int k = 0; k < n_used; ++k) {
            auto p = (int32_t *) ids->data + t*n_used;
            do { const float u = std::uniform_real_distribution<float>(0, 1)(rng); p[k] = std::min(n_experts - 1, (int) (n_experts*u*u*u)); } while (std::find(p, p + k, p[k]) != p + k);
            ++count[p[k]];
        }
        ggml_tensor * node = kind == 0 ? ggml_mul_mat_id(ctx, w, x, ids) : ggml_moe_up_gate(ctx, w, g, x, ids, GGML_UNARY_OP_SILU);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, node);
        const auto run = [&] (int depth, int nth, int passes = 0) {
            iqk_amx_experts16_enable(depth);
            iqk_amx_experts16_passes_enable(passes);
            memset(node->data, 0xaa, ggml_nbytes(node));
            ggml_cplan plan = ggml_graph_plan(gf, nth);
            std::vector<uint8_t> work(plan.work_size + 64, 0x55);
            plan.work_data = work.data();
            ggml_graph_compute(gf, &plan);
            const float * p = (const float *) node->data;
            return std::vector<float>(p, p + ggml_nelements(node));
        };
        const std::vector<float> usual = run(0, 4), y = run(8, 4);
        const bool large = (size_t) n*n_rows*n_tok > 100000000;
        const auto compare = [&] (int depth, int nth, int passes) {
            const std::vector<float> a = run(depth, nth, passes);
            ++n_cases;
            if (memcmp(a.data(), y.data(), a.size()*sizeof(float)) != 0) {
                if (n_fail++ < 10) printf("FAILED: %d values, %d rows, %d tokens, kind %d: other results with %d threads, %d blocks at a time, passes %d\n", n, n_rows, n_tok, kind, nth, depth, passes);
            }
        };
        if (!large) for (int nth : { 1, 2, 3, 8, 32 }) for (int depth : { 8, 16, 2, 1000 }) compare(depth, nth, 0);
        const long long before = iqk_amx_experts16_counted(0);
        for (int passes : { 1, 2, 3, 5, 9, 40 }) for (int nth : { 1, 4, 32 }) if (!large || nth == 4 || passes == 1) compare(passes == 3 ? 3 : 8, nth, passes);
        in_passes += iqk_amx_experts16_counted(0) - before;
        if (large && kind > 0 && iqk_amx_experts16_counted(0) == before && n_fail++ < 10) printf("FAILED: %d values, %d rows, %d tokens, kind %d: never in several passes\n", n, n_rows, n_tok, kind);
        std::vector<double> xs(n), xr(n);
        for (int t = 0; t < n_tok; ++t) for (int k = 0; k < n_used; ++k) {
            const int a = ((int32_t *) ids->data)[t*n_used + k];
            const size_t at = ((size_t) t*n_used + k)*n_rows;
            if (count[a] < iqk_amx_experts()) {
                ++n_few;
                if (memcmp(&usual[at], &y[at], n_rows*sizeof(float)) != 0 && n_fail++ < 10) printf("FAILED: an expert of %d tokens is not computed as usual\n", count[a]);
                continue;
            }
            const float * xt = (const float *) x->data + ((size_t) t*per_tok + (kind == 0 ? k : 0))*n;
            for (int i = 0; i < n; ++i) { xs[i] = xt[i]; xr[i] = bf16(xt[i]); }
            for (int r = large ? t%97 : 0; r < n_rows; r += large ? 97 : t%4 == 0 ? 1 : 7) {
                // up, then gate, with the activations as they are and rounded; the sum of the sizes of the products
                double s[2] = {}, e[2] = {}, m[2] = {};
                for (int q = 0; q < (kind == 0 ? 1 : 2); ++q) {
                    const ggml_tensor * mat = q == 1 && kind == 1 ? g : w;
                    const int row = kind == 2 && q == 0 ? n_rows + r : r;
                    for (int i = 0; i < n; ++i) {
                        const double v = weight(mat, a, row, i);
                        s[q] += v*xr[i]; e[q] += v*xs[i]; m[q] += std::fabs(v*xr[i]);
                    }
                }
                const auto silu = [] (double v) { return v/(1 + std::exp(-v)); };
                const double want = kind == 0 ? s[0] : s[0]*silu(s[1]), exact = kind == 0 ? e[0] : e[0]*silu(e[1]);
                // what the roundings of the sums, and the approximation of the exponential, may do
                const double size = kind == 0 ? m[0] : m[0]*std::fabs(silu(s[1])) + (std::fabs(s[0]) + m[0])*m[1];
                const double off  = std::fabs(y[at + r] - want)/(size + 1e-30);
                worst = std::max(worst, off);
                if (!(off < 2e-6) && n_fail++ < 10) printf("FAILED: %d values, kind %d, token %d, row %d: %g, not %g\n", n, kind, t, r, y[at + r], want);
                if (kind == 0) { e16 += std::pow(y[at + r] - exact, 2)/(m[0]*m[0]/n + 1e-300); e8 += std::pow(usual[at + r] - exact, 2)/(m[0]*m[0]/n + 1e-300); all += exact*exact/(m[0]*m[0]/n + 1e-300); }
            }
        }
        ggml_free(ctx);
    }
    iqk_amx_experts16_enable(-1);
    printf("%d runs give the same results; at most %.1e of the size of a sum from the exact one with the same inputs; %d results of experts with few tokens as usual\n", n_cases, worst, n_few);
    iqk_amx_experts16_passes_enable(-1);
    printf("%lld tokens of an expert, by some of its rows, with the columns in several passes\n", in_passes);
    printf("from the exact products with the inputs as they are: %.2f%%, the usual kernels %.2f%%; %d failed\n", 100*std::sqrt(e16/all), 100*std::sqrt(e8/all), n_fail);
    return n_fail || n_few == 0 ? 1 : 0;
}
