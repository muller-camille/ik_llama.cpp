// The products of a batch of tokens through the tiles of AMX, with threads that take tokens from each other when they are done
// with their own (iqk_amx_mul_share_run): whoever computes a part, every bit is the one that a single thread gives.
//  - by itself, with threads that begin late, or do not compute their own part at all: the others do all that can be taken;
//  - in graphs, for matrices that share one input, and with the threads on one node or as if they were on two.
// Random numbers, no model. Does nothing where there is no AMX.

#include "ggml.h"
#include "../ggml/src/iqk/iqk_amx.h"
#include "../ggml/src/iqk/iqk_mul_mat.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

static std::mt19937 rng(616);
static int rnd(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }   // both included

static int n_runs = 0, n_fail = 0;

static bool check(bool ok, const char * what, long nx, long ny, long ne00, int nth, int way) {
    if (!ok && n_fail++ < 20) printf("FAILED: %s: %ld rows of %ld, %ld tokens, %d threads, way %d\n", what, nx, ne00, ny, nth, way);
    return ok;
}

static ggml_tensor * weights(ggml_context * ctx, int n_in, int n_out) {
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0_R8, n_in, n_out);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::vector<float> f((size_t) n_in*64);
    for (auto & v : f) v = nd(rng);
    for (int r = 0; r < n_out; r += 8) {   // rows that differ, without as many random numbers
        std::rotate(f.begin(), f.begin() + 1 + r%5, f.begin() + n_in*8);
        ggml_quantize_chunk(GGML_TYPE_Q8_0_R8, f.data(), (char *) w->data + r*w->nb[1], 0, 8, n_in, nullptr, nullptr);
    }
    return w;
}

struct shape { int nx, ne00, ny; std::vector<int> threads; };

static void test_product(const shape & s) {
    ggml_init_params ip = { (size_t) 2*s.nx*s.ne00 + ((size_t) 16 << 20), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = weights(ctx, s.ne00, s.nx);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const long row = 2L*s.ne00, gap = 16*rnd(0, 2), stride = s.nx + gap;
    std::vector<char> mem((size_t) row*s.ny + 64);
    char * b = (char *) (((uintptr_t) mem.data() + 63) & ~(uintptr_t) 63);
    std::vector<float> x(s.ne00);
    for (int t = 0; t < s.ny; ++t) {
        if (t < 40 || t%7 == 0) for (auto & v : x) v = nd(rng);
        iqk_amx_from_float(x.data(), b + (size_t) t*row, s.ne00);
    }
    std::vector<float> ref((size_t) stride*s.ny, -7.0f);
    iqk_amx_thread_nodes(1, 1);
    if (!iqk_amx_mul_mat(s.nx, s.ny, s.ne00, w->type, w->data, w->nb[1], b, row, ref.data(), stride, 0, 1)) {
        check(false, "no product", s.nx, s.ny, s.ne00, 1, 0);
        ggml_free(ctx);
        return;
    }
    int n_shared = 0;
    for (int nth : s.threads) for (int n_nodes : { 1, 2 }) for (int way = 0; way < 4; ++way) {
        if (nth%n_nodes != 0) continue;
        std::vector<char> slot_mem((size_t) (nth + 1)*IQK_SHARE_SLOT_SIZE);
        void * slots = (void *) (((uintptr_t) slot_mem.data() + IQK_SHARE_SLOT_SIZE - 1) & ~(uintptr_t) (IQK_SHARE_SLOT_SIZE - 1));
        std::vector<float> y((size_t) stride*s.ny, -7.0f);
        std::atomic<int> opened{0}, shared{0};
        const long stolen = iqk_share_stolen();
        // way 1: a thread is late; 2: a thread computes nothing of its own before the others are done; 3: only one thread computes its own
        const int late = rnd(0, nth - 1);
        std::vector<std::thread> threads;
        std::atomic<int> finished{0};
        for (int ith = 0; ith < nth; ++ith) threads.emplace_back([&, ith] {
            iqk_amx_thread_nodes(nth, n_nodes);
            shared += iqk_amx_mul_share_init(slots, s.nx, s.ny, s.ne00, w->type, ith, nth);
            ++opened;
            while (opened < nth) std::this_thread::yield();
            if (shared == 0) return;
            const auto run = [&] (int steal) {
                iqk_amx_mul_share_run(slots, steal, s.nx, s.ny, s.ne00, w->data, w->nb[1], b, row, y.data(), stride, ith, nth);
            };
            if (way == 1 && ith == late) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            const bool waits = way == 2 ? ith == late : way == 3 && ith != late;
            if (!waits) {
                run(0);
                run(1);
                ++finished;
                return;
            }
            while (finished < (way == 2 ? nth - 1 : 1)) std::this_thread::yield();
            run(0);   // what is too little to be worth taking
            run(1);
        });
        for (auto & t : threads) t.join();
        if (shared == 0) continue;
        ++n_shared;
        ++n_runs;
        check(shared == nth, "not the same answer for all the threads", s.nx, s.ny, s.ne00, nth, way);
        check(memcmp(y.data(), ref.data(), y.size()*sizeof(float)) == 0, "other values", s.nx, s.ny, s.ne00, nth, way);
        if (way >= 2) check(iqk_share_stolen() > stolen, "nothing was taken", s.nx, s.ny, s.ne00, nth, way);
    }
    check(n_shared > 0, "never shared", s.nx, s.ny, s.ne00, 0, 0);
    ggml_free(ctx);
}

static void test_graph(int n_in, int n_tok) {
    ggml_init_params ip = { (size_t) 1 << 30, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    // matrices with the same input are computed in one go; the third is too small to be shared
    std::vector<ggml_tensor *> w = { weights(ctx, n_in, 4096), weights(ctx, n_in, 2048), weights(ctx, n_in, 64), weights(ctx, n_in, 3072) };
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_in, n_tok);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int64_t i = 0; i < ggml_nelements(x); ++i) ((float *) x->data)[i] = nd(rng);
    std::vector<float> ref;
    for (int nth : { 1, 2, 4, 8, 16 }) for (int on : { 0, 1 }) {
        iqk_amx_mul_share_enable(on);
        ggml_init_params ip2 = { (size_t) 512 << 20, nullptr, false };
        ggml_context * c = ggml_init(ip2);
        ggml_cgraph * gf = ggml_new_graph(c);
        std::vector<ggml_tensor *> y;
        for (auto * wi : w) { y.push_back(ggml_mul_mat(c, wi, x)); ggml_build_forward_expand(gf, y.back()); }
        ggml_graph_compute_with_ctx(c, gf, nth);
        std::vector<float> out;
        for (auto * yi : y) out.insert(out.end(), (const float *) yi->data, (const float *) yi->data + ggml_nelements(yi));
        if (ref.empty()) ref = out;
        ++n_runs;
        check(memcmp(out.data(), ref.data(), ref.size()*sizeof(float)) == 0, "other values in a graph", 0, n_tok, n_in, nth, on);
        ggml_free(c);
    }
    iqk_amx_mul_share_enable(-1);
    ggml_free(ctx);
}

int main() {
    if (!iqk_amx_wanted(GGML_TYPE_Q8_0_R8, 4096, 256, 1280)) {
        printf("no AMX-BF16 here: nothing to test\n");
        return 0;
    }
    // the last two are attn_q_b, with a quarter of its rows, and ffn_down_shexp for a batch of 2048 tokens and the threads of the server
    for (const auto & s : std::vector<shape>{ { 8192, 1280, 256, { 2, 3, 4, 6, 8 } }, { 8192, 1280, 333, { 2, 4, 8 } }, { 4104, 1280, 512, { 2, 3, 4, 6 } },
            { 5120, 1024, 700, { 2, 3, 4, 6, 8 } }, { 3000, 640, 1000, { 2, 4, 5 } }, { 8192, 1280, 2048, { 32 } }, { 5120, 2304, 2048, { 32 } } }) {
        test_product(s);
    }
    for (const int n_tok : { 256, 401 }) for (const int n_in : { 1280, 2304 }) test_graph(n_in, n_tok);
    printf("%d runs, %ld units taken from other threads, %d failed\n", n_runs, iqk_share_stolen(), n_fail);
    return n_fail ? 1 : 0;
}
