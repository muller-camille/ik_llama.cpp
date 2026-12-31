// The products of a batch of tokens through the tiles of AMX, with threads that take tokens from each other when they are done
// with their own (iqk_amx_mul_share_run): whoever computes a part, every bit is the one that a single thread gives.
//  - by itself, with threads that begin late, or do not compute their own part at all: the others do all that can be taken;
//  - with columns that take several passes, where the last pass can be taken once a thread has got there, and in groups;
//  - the up and gate matrices of the shared expert (iqk_amx_up_gate16) in the same way;
//  - in graphs, for matrices that share one input, and with the threads on one node or as if they were on two;
//  - the attention of a batch in a graph, with tokens that have much less to read than others.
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

struct shape { int nx, ne00, ny; std::vector<int> threads; int n_groups = 1; };

static int n_ways[2] = {};   // products whose last pass alone was shared, and whole ones
static int n_late[2] = {};   // of the former, those with a thread that begins last, and how many of them the others waited in

static void test_product(const shape & s) {
    ggml_init_params ip = { (size_t) 2*s.nx*s.ne00*s.n_groups + ((size_t) 16 << 20), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = weights(ctx, s.ne00, s.nx*s.n_groups);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const long row = 2L*s.ne00, gap = 16*rnd(0, 2), stride = s.nx + gap;
    const long step_w = s.nx*w->nb[1], step_b = row*s.ny, step_y = stride*s.ny;
    std::vector<char> mem((size_t) step_b*s.n_groups + 64);
    char * b = (char *) (((uintptr_t) mem.data() + 63) & ~(uintptr_t) 63);
    std::vector<float> x(s.ne00);
    for (int t = 0; t < s.ny*s.n_groups; ++t) {
        if (t < 40 || t%7 == 0) for (auto & v : x) v = nd(rng);
        iqk_amx_from_float(x.data(), b + (size_t) t*row, s.ne00);
    }
    std::vector<float> ref((size_t) step_y*s.n_groups, -7.0f);
    iqk_amx_thread_nodes(1, 1);
    for (int g = 0; g < s.n_groups; ++g) {
        if (!iqk_amx_mul_mat(s.nx, s.ny, s.ne00, w->type, (char *) w->data + g*step_w, w->nb[1], b + g*step_b, row, ref.data() + g*step_y, stride, 0, 1)) {
            check(false, "no product", s.nx, s.ny, s.ne00, 1, 0);
            ggml_free(ctx);
            return;
        }
    }
    int n_shared = 0;
    const long stolen_before = iqk_share_stolen();
    for (int nth : s.threads) for (int n_nodes : { 1, 2 }) for (int way = 0; way < 4; ++way) {
        if (nth%n_nodes != 0) continue;
        std::vector<char> slot_mem((size_t) (nth + 1)*IQK_SHARE_SLOT_SIZE);
        void * slots = (void *) (((uintptr_t) slot_mem.data() + IQK_SHARE_SLOT_SIZE - 1) & ~(uintptr_t) (IQK_SHARE_SLOT_SIZE - 1));
        std::vector<float> y(ref.size(), -7.0f);
        // whole: the columns go in one pass, and all of a thread's part can be taken from the start
        std::atomic<int> opened{0}, shared{0}, n_whole{0};
        std::atomic<int64_t> waited{0};
        const long stolen = iqk_share_stolen();
        // way 1: a thread is late; 2: a thread computes nothing of its own before the others are done; 3: only one thread computes its own
        const int late = rnd(0, nth - 1);
        std::vector<std::thread> threads;
        std::atomic<int> finished{0}, own_done{0};
        for (int ith = 0; ith < nth; ++ith) threads.emplace_back([&, ith] {
            iqk_amx_thread_nodes(nth, n_nodes);
            shared += iqk_amx_mul_share_init(slots, s.n_groups, s.nx, s.ny, s.ne00, w->type, ith, nth);
            n_whole += iqk_share_left(slots, ith) > 0;
            ++opened;
            while (opened < nth) std::this_thread::yield();
            if (shared == 0) return;
            const bool whole = n_whole == nth;
            const auto run = [&] (int steal) {
                iqk_amx_mul_share_run(slots, steal, s.n_groups, s.nx, s.ny, s.ne00, w->data, w->nb[1], step_w, b, row, step_b, y.data(), stride, step_y, ith, nth);
            };
            if (way == 1 && ith == late) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            // with several passes the others wait for the late thread to get to its last one: it waits for their own parts only
            if (way == 2 && !whole && ith == late) while (own_done < nth - 1) std::this_thread::yield();
            const bool waits = whole && (way == 2 ? ith == late : way == 3 && ith != late);
            if (!waits) {
                iqk_amx_share_waited();
                run(0);
                ++own_done;
                run(1);
                waited += iqk_amx_share_waited();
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
        const bool whole = n_whole == nth;
        ++n_ways[whole];
        check(whole || n_whole == 0, "a part of the threads has nothing", s.nx, s.ny, s.ne00, nth, way);
        // the others have nothing to do until the late thread gets to its last pass, and the profile is told, unless the machine gives them
        // no time meanwhile; as a whole nobody waits
        if (whole) check(waited == 0, "waited for nothing", s.nx, s.ny, s.ne00, nth, way);
        else if (way == 2) { ++n_late[0]; n_late[1] += waited > 0; }
        if (way >= 2 && whole) check(iqk_share_stolen() > stolen, "nothing was taken", s.nx, s.ny, s.ne00, nth, way);
    }
    check(n_shared > 0, "never shared", s.nx, s.ny, s.ne00, 0, 0);
    check(iqk_share_stolen() > stolen_before, "nothing was ever taken", s.nx, s.ny, s.ne00, 0, 0);
    ggml_free(ctx);
}

// Which thread of the test this is, and what it has to do slowly (test_up_gate, way 4)
static thread_local int  t_ith = 0;
static thread_local bool t_held = false;

// the up and gate matrices: the result is gate times up plus the number of the token and of the row
static void test_up_gate(int nx, int ne00, int ny, const std::vector<int> & all_threads) {
    ggml_init_params ip = { (size_t) 4*nx*ne00 + ((size_t) 16 << 20), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * up = weights(ctx, ne00, nx), * gate = weights(ctx, ne00, nx);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const long row = 2L*ne00;
    std::vector<char> mem((size_t) row*ny + 64);
    char * b = (char *) (((uintptr_t) mem.data() + 63) & ~(uintptr_t) 63);
    std::vector<float> x(ne00);
    for (int t = 0; t < ny; ++t) {
        if (t < 40 || t%7 == 0) for (auto & v : x) v = nd(rng);
        iqk_amx_from_float(x.data(), b + (size_t) t*row, ne00);
    }
    struct result { std::vector<float> y; std::vector<std::atomic<int>> times; int nx;
        std::vector<int> * owner = nullptr;   // [lot][32 rows]: whose part it is
        std::atomic<int> n_slow{0};
        int slow = -1;                        // the thread that is slow in its first rows; -1: write down whose part is whose, if there is a place
        result(int nx, int ny) : y((size_t) nx*ny, -7.0f), times((size_t) nx*ny), nx(nx) {} };
    const auto finish = [] (void * p, long t, int nt, long r, int nr, float * g, float * u) {
        auto & to = *(result *) p;
        if (to.owner) {
            int & owner = (*to.owner)[(size_t) t/32*((to.nx + 31)/32) + r/32];
            if (to.slow < 0) {
                owner = t_ith;
            } else if (owner != t_ith) {
                // Taken from another thread: this one takes long over the sums that it was given. Whoever made them is at its next rows
                // meanwhile and must not write over them.
                if (!t_held) std::this_thread::sleep_for(std::chrono::milliseconds(400));
                t_held = true;
            } else if (owner == to.slow && !t_held) {
                // the slow one, until something was taken from it
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
                if (++to.n_slow == 24) t_held = true;
            }
        }
        for (int j = 0; j < nt; ++j) for (int i = 0; i < nr; ++i) {
            const size_t at = (size_t) (t + j)*to.nx + r + i;
            to.y[at] = g[32*j + i]*u[32*j + i] + (float) (t + j) + 0.001f*(r + i);
            ++to.times[at];
        }
    };
    iqk_amx_thread_nodes(1, 1);
    result ref(nx, ny);
    iqk_amx_up_gate16(nullptr, nx, ny, ne00, up->data, gate->data, up->nb[1], b, row, 0, 1, finish, &ref);
    const long stolen = iqk_share_stolen();
    std::vector<int> owner;
    for (int nth : all_threads) for (int n_nodes : { 1, 2 }) for (int way = 0; way < 5; ++way) {
        if (nth%n_nodes != 0) continue;
        std::vector<char> slot_mem((size_t) (nth + 1)*IQK_SHARE_SLOT_SIZE);
        void * slots = (void *) (((uintptr_t) slot_mem.data() + IQK_SHARE_SLOT_SIZE - 1) & ~(uintptr_t) (IQK_SHARE_SLOT_SIZE - 1));
        result y(nx, ny);
        if (way == 3) owner.assign((size_t) (ny + 31)/32*((nx + 31)/32), -1);
        if (way >= 3) y.owner = &owner;
        if (way == 4) y.slow = nth - 1;
        const int late = rnd(0, nth - 1);
        std::atomic<int> opened{0}, done{0};
        std::vector<std::thread> threads;
        for (int ith = 0; ith < nth; ++ith) threads.emplace_back([&, ith] {
            iqk_amx_thread_nodes(nth, n_nodes);
            iqk_share_open(slots, ith, 0, 0, 0);
            ++opened;
            while (opened < nth) std::this_thread::yield();
            t_ith  = ith;
            t_held = false;
            // way 1 and 2: a thread is late, 3: nothing is taken, 4: a thread is slow, and what is taken from it takes long
            if ((way == 1 || way == 2) && ith == late) std::this_thread::sleep_for(std::chrono::milliseconds(way == 1 ? 3 : 20));
            iqk_amx_up_gate16(way == 3 ? nullptr : slots, nx, ny, ne00, up->data, gate->data, up->nb[1], b, row, ith, nth, finish, &y);
            // as at the end of a node: what the others go on with stays until all of them are done
            ++done;
            while (done < nth) std::this_thread::yield();
        });
        for (auto & t : threads) t.join();
        ++n_runs;
        check(memcmp(y.y.data(), ref.y.data(), ref.y.size()*sizeof(float)) == 0, "other values, up and gate", nx, ny, ne00, nth, way);
        check(std::all_of(y.times.begin(), y.times.end(), [] (const std::atomic<int> & n) { return n == 1; }), "not every value once, up and gate", nx, ny, ne00, nth, way);
    }
    check(iqk_share_stolen() > stolen, "nothing was ever taken, up and gate", nx, ny, ne00, 0, 0);
    ggml_free(ctx);
}

// n_tok tokens of H heads on n_rows rows, a list for each: those of the first part of the tokens name a few rows only
static void test_attention(int D, int H, int n_tok, int n_rows, int n_list) {
    iqk_amx_attn_enable(1);
    ggml_init_params ip = { (size_t) 8*D*H*n_tok + (size_t) 4*D*n_rows + (size_t) 4*n_list*n_tok + ((size_t) 64 << 20), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_tok, H), * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, n_rows, 1);
    ggml_tensor * idx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_list, n_tok);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int64_t i = 0; i < ggml_nelements(q); ++i) ((float *) q->data)[i] = nd(rng);
    for (int64_t i = 0; i < ggml_nelements(k); ++i) ((ggml_fp16_t *) k->data)[i] = ggml_fp32_to_fp16(nd(rng));
    std::vector<int> rows(n_rows);
    for (int i = 0; i < n_rows; ++i) rows[i] = i;
    for (int t = 0; t < n_tok; ++t) {
        auto * l = (int32_t *) idx->data + (size_t) t*n_list;
        const int n = t < n_tok/3 ? 1 + t%3 : t%50 == 0 ? 0 : n_list - t%5;
        if (t%8 == 0) std::shuffle(rows.begin(), rows.end(), rng);
        std::copy(rows.begin(), rows.begin() + n, l);
        std::sort(l, l + n);
        std::fill(l + n, l + n_list, -1);
    }
    ggml_tensor * y = ggml_flash_attn_ext(ctx, q, k, k, nullptr, 0.1f, 0.0f, 0.0f);
    y->src[5] = idx;
    check(iqk_fa_through_tiles(y), "the attention does not go through the tiles", H, n_tok, D, 0, 0);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    std::vector<float> ref;
    const long stolen = iqk_share_stolen();
    for (int nth : { 1, 2, 3, 4, 7, 8, 16 }) for (int on : { 0, 1 }) {
        iqk_amx_mul_share_enable(on);
        memset(y->data, 0, ggml_nbytes(y));   // a token whose list names no row leaves it as it is
        ggml_graph_compute_with_ctx(ctx, gf, nth);
        const float * p = (const float *) y->data;
        if (ref.empty()) ref.assign(p, p + ggml_nelements(y));
        ++n_runs;
        check(memcmp(p, ref.data(), ggml_nbytes(y)) == 0, "other values, attention", H, n_tok, D, nth, on);
    }
    check(iqk_share_stolen() > stolen, "nothing was ever taken, attention", H, n_tok, D, 0, 0);
    iqk_amx_mul_share_enable(-1);
    iqk_amx_attn_enable(-1);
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

// a matrix in groups, each with its own part of the input, as attn_output_a
static void test_groups_graph(int n_in, int n_out, int n_groups, int n_tok) {
    ggml_init_params ip = { (size_t) 2*n_in*n_out*n_groups + (size_t) 4*n_in*n_tok*n_groups + ((size_t) 16 << 20), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = ggml_reshape_3d(ctx, weights(ctx, n_in, n_out*n_groups), n_in, n_out, n_groups);
    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_in, n_tok, n_groups);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int64_t i = 0; i < ggml_nelements(x); ++i) ((float *) x->data)[i] = nd(rng);
    std::vector<float> ref;
    const long stolen = iqk_share_stolen();
    for (int nth : { 1, 4, 6, 8, 16 }) for (int on : { 0, 1 }) {
        iqk_amx_mul_share_enable(on);
        ggml_init_params ip2 = { (size_t) 5*n_out*n_tok*n_groups + ((size_t) 64 << 20), nullptr, false };
        ggml_context * c = ggml_init(ip2);
        ggml_cgraph * gf = ggml_new_graph(c);
        ggml_tensor * y = ggml_mul_mat(c, w, x);
        ggml_build_forward_expand(gf, y);
        ggml_graph_compute_with_ctx(c, gf, nth);
        const float * p = (const float *) y->data;
        if (ref.empty()) ref.assign(p, p + ggml_nelements(y));
        ++n_runs;
        check(memcmp(p, ref.data(), ggml_nbytes(y)) == 0, "other values in a graph, in groups", n_out, n_tok, n_in, nth, on);
        ggml_free(c);
    }
    check(iqk_share_stolen() > stolen, "nothing was ever taken in a graph, in groups", n_out, n_tok, n_in, 0, 0);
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
    // several passes: half of attn_output_b, then in groups: attn_output_a with 2 of its 8 groups, and 4 groups for as many threads or more
    for (const auto & s : std::vector<shape>{ { 2560, 8192, 1024, { 4, 8, 16 } }, { 2568, 8192, 777, { 4, 6, 8 } },
            { 1024, 4096, 1500, { 4, 8 }, 2 }, { 1024, 4096, 1024, { 4, 8, 16 }, 4 } }) {
        test_product(s);
    }
    test_up_gate(1152, 5120, 1024, { 4, 8, 16 });
    test_up_gate(1168, 5120,  700, { 2, 3, 6 });
    test_up_gate( 640,  640, 1500, { 2, 4 });      // one pass
    test_attention(512, 16, 300, 900, 288);
    test_attention(128,  5, 257, 400, 96);
    for (const int n_tok : { 256, 401 }) for (const int n_in : { 1280, 2304 }) test_graph(n_in, n_tok);
    test_groups_graph(4096, 1024, 4, 1030);
    check(2*n_late[1] > n_late[0], "the threads did not wait for the late one", n_late[0], n_late[1], 0, 0, 2);
    check(n_ways[0] > 0 && n_ways[1] > 0, "not both ways", n_ways[0], n_ways[1], 0, 0, 0);
    printf("%d runs, %d products shared as a whole and %d in their last pass, %ld units taken from other threads, %d failed\n",
        n_runs, n_ways[1], n_ways[0], iqk_share_stolen(), n_fail);
    return n_fail ? 1 : 0;
}
