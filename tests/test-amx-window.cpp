// The attention of a batch on a sliding window, layers 0 and 1 of DeepSeek-V4.1, through the tiles of AMX with a list of rows made from
// the mask (GGML_AMX_WINDOW=1, src/llama-amx-window.h), against sums written out here in double
// precision: as near as the rounding of the scores and the weights to bf16 allows, and the same for any number of threads.
// Random numbers, no model. Does nothing where there is no AMX.

#include "ggml.h"
#include "../src/llama-amx-window.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    iqk_amx_attn_enable(1);
    const int D = 512, n_win = 128;
    if (!iqk_amx_attn() || !iqk_amx_attn_fits(GGML_TYPE_F16, GGML_TYPE_F16, 1, D, D, 0.0f)) {
        printf("no AMX-BF16 here: nothing to test\n");
        return 0;
    }
    // the switch, as the graph of the model asks for it: only for a batch, and only with the attention through AMX
    setenv("GGML_AMX_WINDOW", "1", 1);
    const bool batch = llama_amx_window_rows(n_win, 2048) == n_win, few = llama_amx_window_rows(n_win, 4) == -1, none = llama_amx_window_rows(0, 2048) == -1;
    iqk_amx_attn_enable(0);
    const bool off = llama_amx_window_rows(n_win, 2048) == -1;
    iqk_amx_attn_enable(1);
    if (!batch || !few || !none || !off) {
        printf("FAILED: GGML_AMX_WINDOW=1 is not followed (%d %d %d %d)\n", batch, few, none, off);
        return 1;
    }
    std::mt19937 rng(5);
    std::normal_distribution<float> g(0, 1);
    int n_fail = 0, n_cases = 0;
    double worst[2] = {};
    std::vector<uint8_t> work;
    struct { int H, T, n_rows, end; } shapes[] = { { 8, 300, 768, 40 }, { 64, 70, 512, 0 }, { 5, 200, 512, 300 } };   // end: rows after the last one that is seen
    for (const auto & s : shapes) {
        ggml_init_params ip = { (size_t) 64 << 20, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, s.H, s.T), * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, 1, s.n_rows), * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, s.H);
        for (int64_t i = 0; i < ggml_nelements(q); ++i) ((float *) q->data)[i] = g(rng);
        for (int64_t i = 0; i < ggml_nelements(k); ++i) ((ggml_fp16_t *) k->data)[i] = ggml_fp32_to_fp16(g(rng));
        for (int h = 0; h < s.H; ++h) ((float *) sinks->data)[h] = g(rng);
        ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, s.n_rows, GGML_PAD(s.T, GGML_KQ_MASK_PAD));
        for (int64_t t = 0; t < mask->ne[1]; ++t) for (int i = 0; i < s.n_rows; ++i) {
            const int64_t last = s.n_rows - 1 - s.end - s.T + 1 + t;     // the first tokens of a text see fewer rows, or none at all where last < 0
            ((uint16_t *) mask->data)[t*s.n_rows + i] = t < s.T && i <= last && i > last - n_win ? 0 : 0xfc00;
        }
        const float scale = 1/std::sqrt((float) D);
        std::vector<float> first[2];
        for (int nth : { 1, 3, 8, 32 }) for (int listed = 0; listed < 2; ++listed) {
            ggml_init_params ip2 = { ((size_t) 8 << 20) + (size_t) 4*D*s.H*s.T, nullptr, false };
            ggml_context * c = ggml_init(ip2);
            ggml_tensor * kp = ggml_permute(c, k, 0, 2, 1, 3);
            ggml_tensor * y = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), kp, kp, mask, scale, 0.0f, 0.0f);
            if (listed) y->src[5] = ggml_mask_to_index(c, mask, 256);
            ggml_flash_attn_ext_add_sinks(y, sinks);
            ggml_cgraph * gf = ggml_new_graph(c);
            ggml_build_forward_expand(gf, y);
            ggml_cplan plan = ggml_graph_plan(gf, nth);
            if (work.size() < plan.work_size + 64) work.resize(plan.work_size + 64);
            plan.work_data = work.data();
            memset(y->data, 0, ggml_nbytes(y));
            const long rows = iqk_amx_attn_rows(0);
            ggml_graph_compute(gf, &plan);
            if ((iqk_amx_attn_rows(0) > rows) != (listed == 1)) { ++n_fail; printf("FAILED: %s through AMX\n", listed ? "not" : "it went"); }
            std::vector<float> r((const float *) y->data, (const float *) y->data + ggml_nelements(y));
            ++n_cases;
            if (first[listed].empty()) first[listed] = r;
            else if (memcmp(r.data(), first[listed].data(), r.size()*sizeof(float)) != 0) { ++n_fail; printf("FAILED: other results with %d threads\n", nth); }
            ggml_free(c);
        }
        for (int t = 0; t < s.T; t += 7) for (int h = 0; h < s.H; h += 3) {
            const float * x = (const float *) q->data + ((size_t) t*s.H + h)*D;
            std::vector<double> sum(D);
            double max = ((float *) sinks->data)[h], all = 0;
            std::vector<double> score(s.n_rows, -INFINITY);
            const auto row = [&] (int i) { return (const ggml_fp16_t *) k->data + (size_t) i*D; };
            for (int i = 0; i < s.n_rows; ++i) if (((uint16_t *) mask->data)[(size_t) t*s.n_rows + i] == 0) {
                double v = 0;
                for (int d = 0; d < D; ++d) v += (double) x[d]*ggml_fp16_to_fp32(row(i)[d]);
                score[i] = v*scale;
                max = std::max(max, score[i]);
            }
            all = std::exp(((float *) sinks->data)[h] - max);
            for (int i = 0; i < s.n_rows; ++i) if (score[i] > -INFINITY) {
                const double w = std::exp(score[i] - max);
                all += w;
                for (int d = 0; d < D; ++d) sum[d] += w*ggml_fp16_to_fp32(row(i)[d]);
            }
            for (int listed = 0; listed < 2; ++listed) {
                double off = 0, size = 0;
                for (int d = 0; d < D; ++d) {
                    const double want = sum[d]/all;
                    off  += std::pow(first[listed][((size_t) t*s.H + h)*D + d] - want, 2);
                    size += want*want;
                }
                const double e = size > 0 ? std::sqrt(off/size) : std::sqrt(off);
                worst[listed] = std::max(worst[listed], e);
            }
        }
        ggml_free(ctx);
    }
    iqk_amx_attn_enable(-1);
    if (!(worst[0] < 1e-5) || !(worst[1] < 0.01)) ++n_fail;
    printf("%d runs, %.1e from the exact results at most through AMX, %.1e without it, %d failed\n", n_cases, worst[1], worst[0], n_fail);
    return n_fail ? 1 : 0;
}
