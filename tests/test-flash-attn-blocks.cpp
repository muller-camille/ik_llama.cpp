// The attention kernels leave out the blocks of cache rows that no query row of the group at hand sees. This checks
// that the result stays the same bit for bit, in batches of tokens on a sliding window and on other masks.
//
// The kernels take a cache row as seen where the mask is 0. A block is only left out where the mask is -inf for the
// whole group, so another value than these two, one per block of 32 rows, has them go through all the blocks and
// mask the same rows: that is the result to compare with.
//
// Then rows that no query sees at all are filled with NaN: blocks made of such rows alone must not be read.

#include "ggml.h"
#include "../ggml/src/iqk/iqk_mul_mat.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::mt19937 rng(7);

enum { WINDOW, CAUSAL, TWO_PLACES, HOLES, SOME_SEE_NOTHING, NOTHING, ALL, N_LAYOUTS };
static const char * k_names[N_LAYOUTS] = { "sliding window", "causal", "two places", "holes", "some see nothing", "nothing seen", "all seen" };

static bool sees(int layout, int iq, int n_q, int ik, int n_kv) {
    // the last query row is at the end of the cache, less some rows of padding
    const int at = n_kv - 40 - n_q + iq;
    switch (layout) {
        case WINDOW:           return ik <= at && ik > at - 128;
        case CAUSAL:           return ik <= std::max(at, 0);
        case TWO_PLACES:       return (ik <= at && ik > at - 60) || (ik < 50 && iq % 3 != 0);
        case HOLES:            return (ik/160) % 3 == (iq/70) % 3 && ik % 7 != iq % 7;
        case SOME_SEE_NOTHING: return (iq/64) % 2 == 0 && iq % 5 != 0 && ik <= at && ik > at - 128;
        case NOTHING:          return false;
        default:               return true;
    }
}

int main() {
    struct shape { ggml_type type; int D, n_head, n_head_kv; };
    const shape shapes[] = {
        { GGML_TYPE_F16,  512, 8, 1 },  // DeepSeek-V4, with fewer heads
        { GGML_TYPE_F16,  128, 4, 4 },
        { GGML_TYPE_F16,   64, 6, 2 },
        { GGML_TYPE_Q8_0, 512, 4, 1 },
        { GGML_TYPE_Q8_0,  64, 4, 4 },
    };
    const float inf = INFINITY;
    const ggml_fp16_t h_zero = ggml_fp32_to_fp16(0.0f), h_inf = ggml_fp32_to_fp16(-inf), h_other = ggml_fp32_to_fp16(-1000.0f);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int n_cases = 0, n_bad = 0;
    uint64_t hash = 0xcbf29ce484222325ull;    // of all the results, to compare builds
    for (const auto & s : shapes) for (int n_kv : { 256, 544, 1024, 2560 }) for (int n_q : { 8, 13, 64, 100, 203, 1100 }) {
        if (n_q > n_kv || (n_q > 300 && s.D != 512)) continue;
        ggml_init_params ip = { (size_t) 1 << 28, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.D, n_q, s.n_head);
        for (int64_t i = 0; i < ggml_nelements(q); ++i) ((float *) q->data)[i] = nd(rng);
        const size_t n_rows = (size_t) n_kv*s.n_head_kv;
        std::vector<float> f(n_rows*s.D);
        ggml_tensor * kv[2];
        for (auto & t : kv) {
            t = ggml_new_tensor_3d(ctx, s.type, s.D, n_kv, s.n_head_kv);
            for (auto & x : f) x = nd(rng);
            if (s.type == GGML_TYPE_F16) ggml_fp32_to_fp16_row(f.data(), (ggml_fp16_t *) t->data, f.size());
            else ggml_quantize_chunk(s.type, f.data(), t->data, 0, n_rows, s.D, nullptr, nullptr);
        }
        ggml_tensor * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, s.n_head);
        for (int h = 0; h < s.n_head; ++h) ((float *) sinks->data)[h] = nd(rng);
        ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, GGML_PAD(n_q, GGML_KQ_MASK_PAD));
        auto m = (ggml_fp16_t *) mask->data;

        for (int layout = 0; layout < N_LAYOUTS; ++layout) {
            const bool with_sinks = (layout + n_q) % 2 == 0;
            std::vector<char> seen(n_kv, 0);
            for (int64_t i = 0; i < ggml_nelements(mask); ++i) m[i] = h_inf;
            for (int iq = 0; iq < n_q; ++iq) for (int ik = 0; ik < n_kv; ++ik) {
                if (sees(layout, iq, n_q, ik, n_kv)) { m[(size_t) iq*n_kv + ik] = h_zero; seen[ik] = 1; }
            }
            auto run = [&] (int n_threads) {
                ggml_init_params ip = { (size_t) 1 << 26, nullptr, false };
                ggml_context * c = ggml_init(ip);
                ggml_tensor * y = ggml_flash_attn_ext(c, q, kv[0], kv[1], mask, 1.0f/std::sqrt((float) s.D), 0.0f, 0.0f);
                if (with_sinks) ggml_flash_attn_ext_add_sinks(y, sinks);
                ggml_cgraph * gf = ggml_new_graph(c);
                ggml_build_forward_expand(gf, y);
                ggml_graph_compute_with_ctx(c, gf, n_threads);
                const float * p = (const float *) y->data;
                std::vector<float> r(p, p + ggml_nelements(y));
                ggml_free(c);
                return r;
            };
            const long long all0 = iqk_fa_batch_rows(0), done0 = iqk_fa_batch_rows(1);
            const auto y1 = run(1), y3 = run(3);
            const long long all1 = iqk_fa_batch_rows(0), done1 = iqk_fa_batch_rows(1);

            // all the blocks: the last masked row of every 32 gets the other value, in every query row
            const std::vector<ggml_fp16_t> kept(m, m + ggml_nelements(mask));
            for (int iq = 0; iq < n_q; ++iq) for (int b = 0; b < n_kv; b += 32) {
                for (int l = 31; l >= 0; --l) if (m[(size_t) iq*n_kv + b + l] == h_inf) { m[(size_t) iq*n_kv + b + l] = h_other; break; }
            }
            const auto ref = run(1);
            const long long all2 = iqk_fa_batch_rows(0), done2 = iqk_fa_batch_rows(1);
            // whole blocks of 128 rows for 64 query rows, and nothing left out at all
            std::copy(kept.begin(), kept.end(), m);
            iqk_fa_skip_enable(128);
            const auto y128 = run(1);
            iqk_fa_skip_enable(0);
            const auto y0 = run(1);
            iqk_fa_skip_enable(-1);

            // Parts of 32 rows that nobody sees, in f16: NaN in the place of their rows, where the kernels take parts (AVX-512), else
            // blocks of 128. A group that sees nothing at all may go through the first block, for its results to be set to zero:
            // that one is left as it is then.
            bool nan_ok = true;
            if (s.type == GGML_TYPE_F16 && layout != NOTHING) {
                std::vector<char> copy[2];
                for (int i = 0; i < 2; ++i) copy[i].assign((char *) kv[i]->data, (char *) kv[i]->data + ggml_nbytes(kv[i]));
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
                const int n_part = 32;
#else
                const int n_part = 128;
#endif
                for (int b = layout == SOME_SEE_NOTHING ? 128 : 0; b + n_part <= n_kv; b += n_part) {
                    if (std::count(seen.begin() + b, seen.begin() + b + n_part, 1) > 0) continue;
                    for (auto * t : kv) for (int h = 0; h < s.n_head_kv; ++h) {
                        memset((char *) t->data + h*t->nb[2] + b*t->nb[1], 0x7f, n_part*t->nb[1]);
                    }
                }
                const auto y = run(1);
                nan_ok = memcmp(y.data(), y1.data(), y.size()*sizeof(float)) == 0;
                for (int i = 0; i < 2; ++i) memcpy(kv[i]->data, copy[i].data(), copy[i].size());
            }

            bool finite = true;
            for (float x : y1) {
                finite = finite && std::isfinite(x);
                uint32_t u;
                memcpy(&u, &x, 4);
                hash = (hash ^ u)*0x100000001b3ull;
            }
            const bool same  = memcmp(y1.data(), ref.data(), ref.size()*sizeof(float)) == 0 && memcmp(y1.data(), y128.data(), y1.size()*sizeof(float)) == 0 &&
                memcmp(y1.data(), y0.data(), y1.size()*sizeof(float)) == 0;
            const bool same3 = memcmp(y3.data(), ref.data(), ref.size()*sizeof(float)) == 0;
            const double part = all1 > all0 ? double(done1 - done0)/(all1 - all0) : 1, part_ref = all2 > all1 ? double(done2 - done1)/(all2 - all1) : 1;
            // 1100 tokens on a window of 128 rows: 8 of them see 135 rows, in 5 or 6 parts of 32
            const bool part_ok = part_ref == 1 && (layout != ALL || part == 1) && !(layout == WINDOW && n_kv == 2560 && n_q == 1100 && part > 0.07);
            ++n_cases;
            if (!same || !same3 || !finite || !nan_ok || !part_ok) {
                ++n_bad;
                fprintf(stderr, "FAILED: %s, head size %d, %d heads, %d K/V heads, %d query rows, %d cache rows, %s%s:%s%s%s%s%s (%.0f%% of the rows, %.0f%% with all)\n",
                        ggml_type_name(s.type), s.D, s.n_head, s.n_head_kv, n_q, n_kv, k_names[layout], with_sinks ? ", sinks" : "",
                        same ? "" : " other bits", same3 ? "" : " other bits with 3 threads", finite ? "" : " not finite",
                        nan_ok ? "" : " rows read that nobody sees", part_ok ? "" : " another part of the rows", 100*part, 100*part_ref);
            }
            if (s.type == GGML_TYPE_F16 && s.D == 512 && n_kv == 2560 && n_q == 1100) {
                printf("%-16s: %5.1f%% of the rows gone through\n", k_names[layout], 100*part);
            }
        }
        ggml_free(ctx);
    }
    printf("%d of %d cases failed, results %016llx\n", n_bad, n_cases, (unsigned long long) hash);
    return n_bad ? 1 : 0;
}
