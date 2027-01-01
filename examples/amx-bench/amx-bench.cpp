// llama-amx-bench: the ways the products of a prompt batch can be computed with the tiles of Intel AMX, side by side on
// this machine. They all give the same results; which one is the fastest depends on the processor and its memory. No model
// is needed: the weights are random numbers, in the sizes of DeepSeek-V4.1 Flash, with 2048 tokens for all the threads.
// First, how fast the threads read the memory, which sets the speed while tokens are written.
//
//   numactl --interleave=all ./llama-amx-bench [-t threads] [-r rounds]
//       takes less than a minute and 2.5 GB. Stop the server first: it would take part of the processor and of the memory
//   ./llama-amx-bench --check
//       times nothing: small sizes, and whether all the ways give the same results

#include "ggml.h"
#include "../../ggml/src/iqk/iqk_amx.h"
#include "../../ggml/src/iqk/iqk_hc_proj.h"
#include "../../ggml/src/iqk/iqk_mul_mat.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

static int  n_threads = 0;
static int  n_rounds  = 9;
static bool check     = false;
static int  n_other_results = 0;

struct random_bits {
    uint64_t s;
    explicit random_bits(uint64_t seed) : s(seed*0x9e3779b97f4a7c15ull + 1) {}
    uint64_t operator()() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
};

// Memory in large pages where the system has them, given back at the end of a comparison
struct arena {
    std::vector<std::pair<void *, size_t>> pieces;
    void * take(size_t size) {
        size = (size + (2u << 20)) & ~(size_t) ((2u << 20) - 1);
#ifdef __linux__
        void * p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) p = nullptr; else madvise(p, size, MADV_HUGEPAGE);
#else
        void * p = malloc(size);
#endif
        if (!p) { fprintf(stderr, "no memory for %zu MB\n", size >> 20); exit(1); }
        pieces.emplace_back(p, size);
        return p;
    }
    ~arena() {
#ifdef __linux__
        for (auto & p : pieces) munmap(p.first, p.second);
#else
        for (auto & p : pieces) free(p.first);
#endif
    }
};

static void in_parallel(size_t n, const std::function<void(size_t, size_t, int)> & work) {
    const int nt = std::max(1, std::min<int>(n_threads, 64));
    std::vector<std::thread> threads;
    for (int i = 0; i < nt; ++i) threads.emplace_back([&, i] { work(n*i/nt, n*(i + 1)/nt, i); });
    for (auto & t : threads) t.join();
}

static void fill(ggml_tensor * t, uint64_t seed) {
    char * data = (char *) t->data;
    const size_t bytes = ggml_nbytes(t);
    if (t->type == GGML_TYPE_MXFP4_R8 || t->type == GGML_TYPE_Q8_0_R8) {
        // 8 exponents, or 8 scales in f16, then the values of 32 columns of 8 rows
        const bool mx = t->type == GGML_TYPE_MXFP4_R8;
        const size_t block = mx ? 136 : 272;
        in_parallel(bytes/block, [&](size_t first, size_t last, int) {
            random_bits rnd(seed + 1000*first);
            for (size_t b = first; b < last; ++b) {
                uint8_t * p = (uint8_t *) data + b*block;
                for (size_t i = mx ? 8 : 16; i < block; i += 8) { const uint64_t v = rnd(); memcpy(p + i, &v, 8); }
                if (mx) {
                    for (int i = 0; i < 8; ++i) p[i] = 118 + rnd()%6;
                } else {
                    for (int i = 0; i < 8; ++i) ((ggml_fp16_t *) p)[i] = ggml_fp32_to_fp16(1e-4f*(1 + rnd()%20));
                    for (size_t i = 16; i < block; ++i) if (p[i] == 0x80) p[i] = 0x81;
                }
            }
        });
        return;
    }
    static const std::vector<float> values = [] {
        std::vector<float> v(65536);
        random_bits rnd(5);
        for (auto & x : v) {
            const double u1 = ((rnd() >> 12) + 1)/4503599627370497.0, u2 = (rnd() >> 12)/4503599627370496.0;
            x = (float) (std::sqrt(-2*std::log(u1))*std::cos(6.283185307179586*u2));
        }
        return v;
    }();
    in_parallel(ggml_nelements(t), [&](size_t first, size_t last, int) {
        random_bits rnd(seed + 77*first);
        for (size_t i = first; i < last; ++i) {
            const float x = values[rnd()%65536];
            if (t->type == GGML_TYPE_F16) ((ggml_fp16_t *) data)[i] = ggml_fp32_to_fp16(x); else ((float *) data)[i] = x;
        }
    });
}

static const std::string without_amx = "without AMX";

struct way {
    std::string name;
    std::function<void()> choose;
    bool same = true;    // the results are those of the first way, bit for bit
    std::vector<ggml_cgraph *> graphs = {};   // its own graphs, where it computes other nodes than the first way
};

// The graphs differ in their weights only, taken in turn so that these come from the memory and not from the caches. result:
// where they all write.
static void compare(const std::string & what, const std::vector<ggml_cgraph *> & graphs, const std::vector<way> & ways, const ggml_tensor * result) {
    // the work space, in large pages where there are any, as the server has it
    struct {
        std::unique_ptr<arena> mem;
        uint8_t * p = nullptr;
        size_t size = 0;
        void need(size_t n) {
            if (n <= size) return;
            mem.reset(new arena);
            p = (uint8_t *) mem->take(n);
            size = n;
        }
    } work;
    const auto run = [&] (const way & w, size_t g) {
        ggml_cgraph * graph = (w.graphs.empty() ? graphs : w.graphs)[g];
        ggml_cplan plan = ggml_graph_plan(graph, n_threads);
        work.need(plan.work_size + 64);
        plan.work_data = (uint8_t *) (((uintptr_t) work.p + 63) & ~(uintptr_t) 63);
        const auto t0 = std::chrono::steady_clock::now();
        ggml_graph_compute(graph, &plan);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    printf("%s\n", what.c_str());
    if (check) {
        std::vector<char> ref;
        for (const auto & w : ways) {
            if (!w.same) continue;
            w.choose();
            memset(result->data, 0x55, ggml_nbytes(result));
            run(w, 0);
            const char * p = (const char *) result->data;
            if (ref.empty()) { ref.assign(p, p + ggml_nbytes(result)); continue; }
            const bool ok = memcmp(ref.data(), p, ref.size()) == 0;
            printf("    %-72s %s\n", w.name.c_str(), ok ? "the same results" : "OTHER RESULTS");
            n_other_results += !ok;
        }
        return;
    }
    // The ways one after the other, round after round: what changes on the machine meanwhile changes for all of them. Each round starts
    // with another one, and each way runs before it is timed: the first of the list came right after the way without AMX, and two
    // ways with the same settings were 20% apart (rhel8-b5497). Once is not enough after that one (rhel8-b5504): for 30 ms at least.
    std::vector<std::vector<double>> ms(ways.size());
    size_t g = 0;
    bool after_no_amx = false;
    for (int r = -1; r < n_rounds; ++r) {
        for (size_t k = 0; k < ways.size(); ++k) {
            const size_t i = (k + (r + 1)) % ways.size();
            ways[i].choose();
            for (double t = 0; t == 0 || (after_no_amx && t < 30); ) t += run(ways[i], g++%graphs.size());
            ways[i].choose();
            const double t = run(ways[i], g++%graphs.size());
            if (r >= 0) ms[i].push_back(t);
            after_no_amx = ways[i].name == without_amx;
        }
    }
    double first = 0;
    for (size_t i = 0; i < ways.size(); ++i) {
        std::sort(ms[i].begin(), ms[i].end());
        const double median = ms[i][ms[i].size()/2];
        if (i == 0) first = median;
        printf("    %8.2f ms  (%.2f to %.2f)  %+6.1f%%  %s\n", median, ms[i].front(), ms[i].back(), 100*(median/first - 1), ways[i].name.c_str());
    }
    fflush(stdout);
}

// Where the threads keep their data, and how far ahead the tiles ask for it: the ways that every comparison has
static int stream_usual = 1;   // 4 where the results are smaller here than in a batch of the model: see iqk_amx_stream
static void at_hand(bool large_pages, int ahead) {
    iqk_amx_enable(1);
    iqk_amx_large_pages(large_pages);
    iqk_amx_tiles_ahead(ahead);
    iqk_amx_tokens_ahead(-1);
    iqk_amx_stream(stream_usual);
    iqk_amx_mul_share_enable(1);
    iqk_amx_experts16_passes_enable(1);
    iqk_amx_lots_ahead(1);
    iqk_amx_queries_ahead(1);
}

static void add_at_hand(std::vector<way> & ways, const std::function<void()> & usual, bool same = true, const std::string & what = "") {
    ways.push_back({ what + "as in use", [=] { at_hand(true, 0); usual(); }, same });
    ways.push_back({ what + "pages of 4 kB, as up to rhel8-b5495 (GGML_AMX_LARGE_PAGES=0)", [=] { at_hand(false, 0); usual(); }, same });
    for (int ahead : { 1, 2, 4 }) {
        ways.push_back({ what + "tiles asked for " + std::to_string(ahead) + " ahead (GGML_AMX_TILES_AHEAD=" + std::to_string(ahead) + ")",
            [=] { at_hand(true, ahead); usual(); }, same });
    }
    ways.push_back({ what + "tokens not asked for ahead as they are read, as up to rhel8-b5500 (GGML_AMX_TOKENS_AHEAD=0)",
        [=] { at_hand(true, 0); iqk_amx_tokens_ahead(0); usual(); }, same });
    ways.push_back({ what + "the next 32 tokens not asked for meanwhile, as up to rhel8-b5510 (GGML_AMX_LOTS_AHEAD=0)",
        [=] { at_hand(true, 0); iqk_amx_lots_ahead(0); usual(); }, same });
    ways.push_back({ what + "results written by way of the caches (GGML_AMX_STREAM=0)", [=] { at_hand(true, 0); iqk_amx_stream(0); usual(); }, same });
    ways.push_back({ what + "results written past the caches, whatever they are", [=] { at_hand(true, 0); iqk_amx_stream(3); usual(); }, same });
}

// the columns of an expert in several passes, where its tokens do not all stay in the L2 cache
static void add_passes(std::vector<way> & ways) {
    for (int passes : { 0, 2, 4, 8 }) {
        ways.push_back({ "bf16 values: " + (passes ? "the columns in " + std::to_string(passes) + " passes" : std::string("all the columns at once, as up to rhel8-b5508")) +
            " (GGML_AMX_EXPERTS_PASSES=" + std::to_string(passes) + ")",
            [passes] { at_hand(true, 0); iqk_amx_experts16_enable(8); iqk_amx_experts16_passes_enable(passes); }, false });
    }
}

// routed: the experts that the tokens pick, which can also take bf16 values; not the shared expert
static std::vector<way> expert_ways(bool routed) {
    std::vector<way> ways;
    add_at_hand(ways, [] { iqk_amx_experts16_enable(0); iqk_amx_shared16_enable(0); iqk_amx_mul_blocks(0, 0); iqk_amx_expert_kernel(-1); });
    // the others were no faster (rhel8-b5489): only their results are looked at
    for (int k = 0; check && iqk_amx_expert_kernel(k); ++k) {
        ways.push_back({ iqk_amx_expert_kernel(k), [k] { at_hand(true, 3); iqk_amx_experts16_enable(0); iqk_amx_shared16_enable(0); iqk_amx_expert_kernel(k); } });
    }
    ways.push_back({ without_amx, [] { iqk_amx_enable(0); } });
    if (!routed) {
        // other results, nearer to the exact ones
        add_at_hand(ways, [] { iqk_amx_shared16_enable(1); iqk_amx_mul_blocks(0, 0); }, false, "bf16 values (GGML_AMX_SHARED_BF16=1): ");
        ways.push_back({ "bf16 values: every thread its part and no more, as up to rhel8-b5504 (GGML_AMX_MUL_SHARE=0)",
            [] { at_hand(true, 0); iqk_amx_shared16_enable(1); iqk_amx_mul_blocks(0, 0); iqk_amx_mul_share_enable(0); }, false });
        for (long kb : { 1024, 1792 }) {
            ways.push_back({ "bf16 values: " + std::to_string(kb) + " kB of weights in the L2 cache instead of 1536",
                [kb] { at_hand(true, 0); iqk_amx_shared16_enable(1); iqk_amx_mul_blocks(kb << 10, 0); }, false });
        }
    }
    if (routed) {
        // other results, nearer to the exact ones
        add_at_hand(ways, [] { iqk_amx_experts16_enable(8); }, false, "bf16 values: ");
        for (int depth : { 16, 32 }) {
            ways.push_back({ "bf16 values: " + std::to_string(32*depth) + " columns at a time instead of 256", [depth] { at_hand(true, 0); iqk_amx_experts16_enable(depth); }, false });
        }
        add_passes(ways);
    }
    return ways;
}

// as the environment says again
static void usual_ways() {
    iqk_amx_enable(-1);
    iqk_amx_large_pages(-1);
    iqk_amx_tiles_ahead(-1);
    iqk_amx_tokens_ahead(-1);
    iqk_amx_stream(-1);
    iqk_amx_experts16_enable(-1);
    iqk_amx_experts16_passes_enable(-1);
    iqk_amx_shared16_enable(-1);
    iqk_amx_expert_kernel(-1);
    iqk_amx_mul_mode(-1);
    iqk_amx_mul_blocks(0, 0);
    iqk_amx_mul_share_enable(-1);
    iqk_amx_lots_ahead(-1);
    iqk_amx_queries_ahead(-1);
}

static ggml_tensor * tensor(ggml_context * ctx, arena & mem, ggml_type type, int64_t n0, int64_t n1, int64_t n2 = 1) {
    ggml_tensor * t = ggml_new_tensor_3d(ctx, type, n0, n1, n2);
    t->data = mem.take(ggml_nbytes(t));
    return t;
}

static ggml_cgraph * graph_of(ggml_context * ctx, ggml_tensor * node, void * result) {
    node->data = result;
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, node);
    return gf;
}

static ggml_context * new_context() {
    ggml_init_params ip = { (size_t) 32 << 20, nullptr, true };
    return ggml_init(ip);
}

// Some experts are picked much more often than others, about 82 tokens each as in a batch of a text; large: twice as many, as in a
// batch of 4096 tokens
static void experts(bool up_gate, bool large) {
    const int n_experts = check ? 5 : 40, n_tok = check ? 60 : large ? 1094 : 547, n_used = check ? 3 : 6;
    const int n = check ? 160 : up_gate ? 5120 : 2304, n_rows = check ? 96 : up_gate ? 2304 : 5120;
    arena mem;
    ggml_context * ctx = new_context();
    ggml_tensor * w1 = tensor(ctx, mem, GGML_TYPE_MXFP4_R8, n, n_rows, n_experts), * w2 = up_gate ? tensor(ctx, mem, GGML_TYPE_MXFP4_R8, n, n_rows, n_experts) : nullptr;
    ggml_tensor * x = up_gate ? tensor(ctx, mem, GGML_TYPE_F32, n, 1, n_tok) : tensor(ctx, mem, GGML_TYPE_F32, n, n_used, n_tok);
    ggml_tensor * ids = tensor(ctx, mem, GGML_TYPE_I32, n_used, n_tok);
    fill(w1, 1);
    if (w2) fill(w2, 2);
    fill(x, 3);
    random_bits rnd(4);
    for (int t = 0; t < n_tok; ++t) {
        int32_t * p = (int32_t *) ids->data + (size_t) t*n_used;
        for (int k = 0; k < n_used; ++k) {
            do {
                const double u = (rnd() >> 12)/4503599627370496.0;
                p[k] = std::min(n_experts - 1, (int) (n_experts*u*u));
            } while (std::find(p, p + k, p[k]) != p + k);
        }
    }
    ggml_tensor * node = up_gate ? ggml_moe_up_gate(ctx, w1, w2, x, ids, GGML_UNARY_OP_SILU) : ggml_mul_mat_id(ctx, w1, x, ids);
    ggml_cgraph * gf = graph_of(ctx, node, mem.take(ggml_nbytes(node)));
    stream_usual = 4;
    std::vector<way> ways;
    if (large) {
        ways.push_back({ "bf16 values: as in use", [] { at_hand(true, 0); iqk_amx_experts16_enable(8); } });
        ways.push_back({ "bf16 values: the next 32 tokens not asked for meanwhile, as up to rhel8-b5510 (GGML_AMX_LOTS_AHEAD=0)",
            [] { at_hand(true, 0); iqk_amx_experts16_enable(8); iqk_amx_lots_ahead(0); } });
        add_passes(ways);
    } else {
        ways = expert_ways(true);
    }
    compare(std::string(up_gate ? "experts, up and gate" : "experts, down") + (large ? ", a batch of 4096 tokens" : ""), { gf }, ways, node);
    stream_usual = 1;
    usual_ways();
    ggml_free(ctx);
}

static void shared_expert() {
    const int n = check ? 256 : 5120, n_rows = check ? 160 : 2304, n_tok = check ? 100 : 2048, n_copies = check ? 1 : 8;
    arena mem;
    ggml_context * ctx = new_context();
    ggml_tensor * x = tensor(ctx, mem, GGML_TYPE_F32, n, n_tok), * node = nullptr;
    fill(x, 1);
    void * result = mem.take((size_t) n_rows*n_tok*sizeof(float));
    std::vector<ggml_cgraph *> graphs;
    for (int c = 0; c < n_copies; ++c) {
        ggml_tensor * up = tensor(ctx, mem, GGML_TYPE_Q8_0_R8, n, n_rows), * gate = tensor(ctx, mem, GGML_TYPE_Q8_0_R8, n, n_rows);
        fill(up, 2 + c);
        fill(gate, 50 + c);
        node = ggml_fused_up_gate(ctx, up, gate, x, GGML_UNARY_OP_SILU);
        graphs.push_back(graph_of(ctx, node, result));
    }
    compare("shared expert, up and gate", graphs, expert_ways(false), node);
    usual_ways();
    ggml_free(ctx);
}

static void matrix(const char * name, int n, int n_rows, int n_groups) {
    const int n_tok = check ? 160 : 2048;
    if (check) { n = std::max(64, n/16/32*32); n_rows = std::max(64, n_rows/16/8*8); }
    const size_t w_bytes = ggml_row_size(GGML_TYPE_Q8_0_R8, n)*n_rows*n_groups;
    const int n_copies = check ? 1 : (int) std::max<size_t>(2, std::min<size_t>(16, ((size_t) 200 << 20)/w_bytes));
    arena mem;
    ggml_context * ctx = new_context();
    ggml_tensor * x = tensor(ctx, mem, GGML_TYPE_F32, n, n_tok, n_groups), * node = nullptr;
    fill(x, 1);
    void * result = mem.take((size_t) n_rows*n_tok*n_groups*sizeof(float));
    std::vector<ggml_cgraph *> graphs;
    for (int c = 0; c < n_copies; ++c) {
        ggml_tensor * w = tensor(ctx, mem, GGML_TYPE_Q8_0_R8, n, n_rows, n_groups);
        fill(w, 2 + c);
        node = ggml_mul_mat(ctx, w, x);
        graphs.push_back(graph_of(ctx, node, result));
    }
    const auto with = [] (int mode, long w_bytes, int depth) {
        return [=] { at_hand(true, 0); iqk_amx_mul_mode(mode); iqk_amx_mul_blocks(w_bytes, depth); iqk_amx_mul_share_enable(1); };
    };
    std::vector<way> ways;
    add_at_hand(ways, [] { iqk_amx_mul_mode(2); iqk_amx_mul_blocks(0, 0); iqk_amx_mul_share_enable(1); });
    ways.push_back({ "256 columns at a time, 1.5 MB of weights in the L2 cache", with(2, 3L << 19, 8) });
    ways.push_back({ "512 columns, 1.5 MB",                                      with(2, 3L << 19, 16) });
    ways.push_back({ "256 columns, 1.75 MB",                                     with(2, 7L << 18, 8) });
    ways.push_back({ "every thread its part and no more, as up to rhel8-b5501 (GGML_AMX_MUL_SHARE=0)",
        [] { at_hand(true, 0); iqk_amx_mul_mode(2); iqk_amx_mul_blocks(0, 0); iqk_amx_mul_share_enable(0); } });
    if (check) ways.push_back({ "by rows, as up to rhel8-b5485",                 with(0, 0, 0) });
    ways.push_back({ without_amx, [] { iqk_amx_enable(0); }, false });
    compare(name, graphs, ways, node);
    usual_ways();
    ggml_free(ctx);
}

// The attention of a batch of DeepSeek-V4.1 on the rows of its lists, with the rotations around it, and the two matrices that take what
// it gives: 640 rows for each token, the 128 before it and 512 that are chosen, half of them those of the token before
static void attention() {
    const int D = 512, H = 64, G = 8, n_tok = check ? 70 : 2048, n_rows = check ? 900 : 40000, n_win = check ? 16 : 128, n_list = check ? 80 : 640, n_copies = check ? 1 : 3;
    const int R = check ? 64 : 1024, n_out = check ? 320 : 5120;
    iqk_amx_enable(1);
    iqk_amx_attn_enable(1);
    if (!iqk_amx_attn() || !iqk_amx_attn_fits(GGML_TYPE_F16, GGML_TYPE_F16, 1, D, D, 0.0f)) return;
    arena mem;
    ggml_context * ctx = new_context();
    ggml_tensor * x = tensor(ctx, mem, GGML_TYPE_F32, D, H, n_tok), * k = tensor(ctx, mem, GGML_TYPE_F16, D, 1, n_rows);
    ggml_tensor * pos = tensor(ctx, mem, GGML_TYPE_I32, n_tok, 1), * idx = tensor(ctx, mem, GGML_TYPE_I32, n_list, n_tok);
    fill(x, 1);
    fill(k, 2);
    random_bits rnd(3);
    std::vector<int32_t> chosen(n_list - n_win);
    for (int t = 0; t < n_tok; ++t) {
        ((int32_t *) pos->data)[t] = 1000 + t;
        const int n_far = n_rows - n_tok - n_win;   // the rows further back than any window
        for (auto & r : chosen) if (t == 0 || rnd()%2) r = rnd()%n_far;
        std::vector<int32_t> l(chosen);
        std::sort(l.begin(), l.end());
        l.erase(std::unique(l.begin(), l.end()), l.end());
        for (int i = 0; i < n_win; ++i) l.push_back(n_far + t + i);
        l.resize(n_list, -1);
        memcpy((int32_t *) idx->data + (size_t) t*n_list, l.data(), n_list*sizeof(int32_t));
    }
    const size_t att_bytes = (size_t) D*H*n_tok*sizeof(float), small = (size_t) R*G*n_tok*sizeof(float);
    void * att = mem.take(att_bytes), * a_out = mem.take(small), * a_cont = mem.take(small), * result = mem.take((size_t) n_out*n_tok*sizeof(float));
    ggml_tensor * node = nullptr;
    std::vector<ggml_cgraph *> graphs;
    for (int c = 0; c < n_copies; ++c) {
        ggml_tensor * wa = tensor(ctx, mem, GGML_TYPE_Q8_0_R8, D*H/G, R, G), * wb = tensor(ctx, mem, GGML_TYPE_Q8_0_R8, R*G, n_out);
        fill(wa, 5 + c);
        fill(wb, 50 + c);
        const auto view = [] (ggml_tensor * t) { t->data = (char *) t->view_src->data + t->view_offs; return t; };
        const ggml_tensor * k0 = k;
        ggml_tensor * kp = view(ggml_permute(ctx, const_cast<ggml_tensor *>(k0), 0, 2, 1, 3));
        ggml_tensor * y = ggml_flash_attn_ext(ctx, view(ggml_permute(ctx, x, 0, 2, 1, 3)), kp, kp, nullptr, 0.05f, 0.0f, 0.0f);
        y->data = att;
        y->src[5] = idx;
        y = view(ggml_reshape_3d(ctx, y, D, H, n_tok));
        y = view(ggml_rope_ext_inplace(ctx, y, pos, nullptr, 64, 0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f));
        y->op = GGML_OP_ROPE_BACK;
        y->op_params[15] = 1;
        y->flags |= GGML_TENSOR_FLAG_READ_ONCE;
        ggml_tensor * a = ggml_mul_mat(ctx, wa, view(ggml_permute(ctx, view(ggml_reshape_3d(ctx, y, D*H/G, G, n_tok)), 0, 2, 1, 3)));
        a->data = a_out;
        ggml_tensor * oa = ggml_cont_2d(ctx, view(ggml_permute(ctx, a, 0, 2, 1, 3)), R*G, n_tok);
        oa->data = a_cont;
        oa->flags |= GGML_TENSOR_FLAG_READ_ONCE;
        node = ggml_mul_mat(ctx, wb, oa);
        graphs.push_back(graph_of(ctx, node, result));
    }
    std::vector<way> ways;
    add_at_hand(ways, [] { iqk_amx_results16_enable(1); });
    ways.push_back({ "results as floats, as up to rhel8-b5495 (GGML_RESULTS_BF16=0)", [] { at_hand(true, 0); iqk_amx_results16_enable(0); } });
    ways.push_back({ "every thread its part and no more, as up to rhel8-b5504 (GGML_AMX_MUL_SHARE=0)", [] { at_hand(true, 0); iqk_amx_results16_enable(1); iqk_amx_mul_share_enable(0); } });
    ways.push_back({ "the queries of the next token not asked for meanwhile (GGML_AMX_QUERIES_AHEAD=0)",
        [] { at_hand(true, 0); iqk_amx_results16_enable(1); iqk_amx_queries_ahead(0); } });
    if (check && ggml_graph_n_results16(graphs[0]) != 2) {
        printf("    the results are not written as bf16\n");
        ++n_other_results;
    }
    compare("attention of 2048 tokens (GGML_AMX_ATTN=1), attn_output_a and attn_output_b", graphs, ways, node);
    usual_ways();
    iqk_amx_attn_enable(-1);
    iqk_amx_results16_enable(-1);
    ggml_free(ctx);
}

// The attention of layers 0 and 1 of DeepSeek-V4.1, on the 128 rows of the sliding window alone
static void window() {
    const int D = 512, H = check ? 8 : 64, n_tok = check ? 200 : 2048, n_win = 128, n_rows = check ? 512 : 2560;
    arena mem;
    ggml_context * ctx = new_context();
    ggml_tensor * x = tensor(ctx, mem, GGML_TYPE_F32, D, H, n_tok), * k = tensor(ctx, mem, GGML_TYPE_F16, D, 1, n_rows);
    ggml_tensor * mask = tensor(ctx, mem, GGML_TYPE_F16, n_rows, GGML_PAD(n_tok, GGML_KQ_MASK_PAD)), * idx = tensor(ctx, mem, GGML_TYPE_I32, 256, mask->ne[1]);
    fill(x, 1);
    fill(k, 2);
    for (int64_t t = 0; t < mask->ne[1]; ++t) {
        auto m = (uint16_t *) mask->data + t*n_rows;
        auto l = (int32_t *) idx->data + t*256;
        const int last = n_rows - 100 - n_tok + (int) t;
        for (int i = 0; i < n_rows; ++i) m[i] = t < n_tok && i <= last && i > last - n_win ? 0 : 0xfc00;
        for (int i = 0; i < 256; ++i) l[i] = t < n_tok && i < n_win && last - n_win + 1 + i >= 0 ? last - n_win + 1 + i : -1;
    }
    const auto view = [] (ggml_tensor * t) { t->data = (char *) t->view_src->data + t->view_offs; return t; };
    void * result = mem.take((size_t) D*H*n_tok*sizeof(float));
    ggml_tensor * node = nullptr;
    std::vector<ggml_cgraph *> graphs[2];
    for (int listed = 0; listed < 2; ++listed) {
        ggml_tensor * kp = view(ggml_permute(ctx, k, 0, 2, 1, 3));
        node = ggml_flash_attn_ext(ctx, view(ggml_permute(ctx, x, 0, 2, 1, 3)), kp, kp, mask, 0.05f, 0.0f, 0.0f);
        if (listed) node->src[5] = idx;
        graphs[listed].push_back(graph_of(ctx, node, result));
    }
    iqk_amx_attn_enable(1);
    compare("attention of layers 0 and 1, 128 rows a token", graphs[0], {
        { "as in use, the masked rows left out 32 at a time",                [] { at_hand(true, 0); iqk_fa_skip_enable(1); } },
        { "in blocks of 128, as up to rhel8-b5496 (GGML_FA_SKIP_MASKED=128)", [] { at_hand(true, 0); iqk_fa_skip_enable(128); } },
        { "through AMX, other results (GGML_AMX_WINDOW=1)",                  [] { at_hand(true, 0); iqk_fa_skip_enable(1); }, false, graphs[1] },
    }, node);
    usual_ways();
    iqk_fa_skip_enable(-1);
    iqk_amx_attn_enable(-1);
    ggml_free(ctx);
}

// The streams of the hyper-connections written after a sublayer and read for the next one, as DeepSeek-V4.1 does twice in a layer
static void streams() {
    const int n = check ? 320 : 5120, S = 4, M = 24, n_tok = check ? 70 : 2048, n_copies = check ? 1 : 8;
    arena mem;
    ggml_context * ctx = new_context();
    ggml_tensor * in = tensor(ctx, mem, GGML_TYPE_F32, n, n_tok), * res = tensor(ctx, mem, GGML_TYPE_F32, n, S, n_tok);
    ggml_tensor * post = tensor(ctx, mem, GGML_TYPE_F32, S, n_tok), * pre = tensor(ctx, mem, GGML_TYPE_F32, S, n_tok);
    ggml_tensor * comb = tensor(ctx, mem, GGML_TYPE_F32, S, S, n_tok), * node = nullptr;
    fill(in, 1);
    fill(res, 2);
    fill(post, 3);
    fill(pre, 4);
    // streams that are written over themselves again and again have to stay as large as they are
    for (int64_t i = 0; i < ggml_nelements(comb); ++i) ((float *) comb->data)[i] = i%16%5 == 0 ? 0.5f : 0.05f;
    void * other = mem.take(ggml_nbytes(res)), * result = mem.take((size_t) (n + M + 16)*n_tok*sizeof(float));
    std::vector<ggml_cgraph *> together, apart;
    for (int c = 0; c < n_copies; ++c) {
        ggml_tensor * fn = tensor(ctx, mem, GGML_TYPE_F32, n*S, M);
        fill(fn, 5 + c);
        if (!ggml_hc_proj_tokens_fits(fn, res)) {
            ggml_free(ctx);
            return;
        }
        node = ggml_hc_proj_tokens(ctx, fn, ggml_hc_post_inplace(ctx, in, post, res, comb), pre, 1e-6f);
        together.push_back(graph_of(ctx, node, result));
        ggml_tensor * x = ggml_hc_post(ctx, in, post, res, comb);
        x->data = other;
        ggml_tensor * y = ggml_hc_proj_tokens(ctx, fn, x, pre, 1e-6f);
        for (int i = 3; i < GGML_MAX_SRC; ++i) y->src[i] = nullptr;   // not known to follow the other node
        apart.push_back(graph_of(ctx, y, result));
    }
    // each way starts from the same streams, where the results are compared
    std::vector<char> start(check ? ggml_nbytes(res) : 0);
    if (check) memcpy(start.data(), res->data, start.size());
    const auto with = [&] (int tokens) {
        return [&start, res, tokens] {
            iqk_hc_batch(tokens);
            if (!start.empty()) memcpy(res->data, start.data(), start.size());
        };
    };
    compare("hyper-connections, the streams written and read", together, {
        { "together, 32 tokens at a time (in use)",           with(0) },
        { "together, 8 tokens",                               with(8) },
        { "together, 16 tokens",                              with(16) },
        { "together, 22 tokens",                              with(22) },
        { "together, 64 tokens",                              with(64) },
        { "one after the other, 16 tokens (b5491)",           with(0), true, apart },
        { "one after the other, 64 tokens",                   with(64), true, apart },
    }, node);
    iqk_hc_batch(0);
    ggml_free(ctx);
}

// The n-gram memory added to the streams, in 2 layers of DeepSeek-V4.1: in one operation, or in those that it stands for
static void engram() {
    const int64_t n = check ? 320 : 5120, S = 4, T = check ? 70 : 2048;
    arena mem;
    ggml_context * ctx = new_context();
    ggml_tensor * x = tensor(ctx, mem, GGML_TYPE_F32, n, S, T), * kv = tensor(ctx, mem, GGML_TYPE_F32, n*(S + 1), T);
    ggml_tensor * w = tensor(ctx, mem, GGML_TYPE_F32, n*S, 1);
    fill(x, 1);
    fill(kv, 2);
    fill(w, 3);
    if (!ggml_engram_add_fits(x, kv)) {
        ggml_free(ctx);
        return;
    }
    const float eps = 1e-6f, factor = 1.0f/sqrtf((float) n);
    void * const result = mem.take(ggml_nbytes(x));
    ggml_tensor * node = ggml_engram_add(ctx, x, kv, w, w, nullptr, eps, factor);
    ggml_cgraph * together = graph_of(ctx, node, result);

    const auto grouped_norm = [&] (ggml_tensor * t) {
        t = ggml_mul(ctx, ggml_reshape_2d(ctx, ggml_rms_norm(ctx, ggml_reshape_3d(ctx, t, n, S, T), eps), n*S, T), w);
        return ggml_reshape_3d(ctx, t, n, S, T);
    };
    ggml_tensor * key   = ggml_cont(ctx, ggml_view_2d(ctx, kv, n*S, T, kv->nb[1], 0));
    ggml_tensor * value = ggml_cont(ctx, ggml_view_2d(ctx, kv, n, T, kv->nb[1], n*S*kv->nb[0]));
    ggml_tensor * s     = ggml_scale(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, grouped_norm(key), grouped_norm(ggml_cont(ctx, x)))), factor);
    ggml_tensor * gate  = ggml_sigmoid(ctx, ggml_mul(ctx, ggml_sgn(ctx, s), ggml_sqrt(ctx, ggml_clamp(ctx, ggml_abs(ctx, s), 1e-6f, INFINITY))));
    ggml_tensor * out   = ggml_add(ctx, x, ggml_mul(ctx, ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, value, n, 1, T), n, S, T, 1), gate));
    ggml_cgraph * apart = ggml_new_graph(ctx);
    ggml_build_forward_expand(apart, out);
    out->data = result;
    // the large ones over what they read where nothing else does, as the allocator of the graphs has it
    for (int i = 0; i < ggml_graph_n_nodes(apart); ++i) {
        ggml_tensor * t = ggml_graph_node(apart, i);
        if (t->view_src || t == out) continue;
        const ggml_tensor * from = t->src[0]->view_src ? t->src[0]->view_src : t->src[0];
        const bool over = ggml_nbytes(t) == ggml_nbytes(x) && from != x && from != kv && (t->op == GGML_OP_RMS_NORM || t->op == GGML_OP_MUL) && ggml_nbytes(from) == ggml_nbytes(t);
        t->data = over ? from->data : mem.take(ggml_nbytes(t));
    }
    for (int i = 0; i < ggml_graph_n_nodes(apart); ++i) {
        ggml_tensor * t = ggml_graph_node(apart, i);
        if (t->view_src) t->data = (char *) t->view_src->data + t->view_offs;
    }
    compare("n-gram memory added to the streams", { together }, {
        { "in one operation (in use)", [] { at_hand(true, 0); } },
        { "one operation after the other, as up to rhel8-b5510 (GGML_ENGRAM_JOIN=0)", [] { at_hand(true, 0); }, true, { apart } },
    }, node);
    ggml_free(ctx);
}

#if defined(__AVX512F__)
// How fast the threads read the memory of their own processor, nothing else: each one its own bytes, once, in one piece or in
// several places at a time, with or without asking for what comes next. While tokens are written the weights come from the
// memory, which then sets the speed; this says how far the kernels are from what the machine can give.
struct reading {
    int    places;            // read side by side, 256 bytes of each in turn
    int    ahead;             // bytes, 0: left to the processor
    bool   into_l2;           // where to: the L2 cache, else the L1 cache
    size_t bytes;             // of each thread
    std::vector<const char *> * regions;
    std::vector<uint64_t>     * sums;     // [thread*8], for the test
};

template <int hint>
static __m512i read_places(const char * p, size_t bytes, int places, int ahead) {
    __m512i a = _mm512_setzero_si512();
    const size_t each = bytes/places;
    for (size_t at = 0; at < each; at += 256) {
        for (int k = 0; k < places; ++k) {
            const char * q = p + k*each + at;
            if (ahead) for (int i = 0; i < 256; i += 64) _mm_prefetch(q + ahead + i, (_mm_hint) hint);
            const __m512i b = _mm512_xor_si512(_mm512_load_si512(q), _mm512_load_si512(q + 64)), c = _mm512_xor_si512(_mm512_load_si512(q + 128), _mm512_load_si512(q + 192));
            a = _mm512_xor_si512(a, _mm512_xor_si512(b, c));
        }
    }
    return a;
}

static void read_memory(ggml_tensor *, const ggml_tensor *, int ith, int, void * data) {
    const auto & r = *(const reading *) data;
    const char * p = (*r.regions)[ith];
    const __m512i a = r.into_l2 ? read_places<_MM_HINT_T1>(p, r.bytes, r.places, r.ahead) : read_places<_MM_HINT_T0>(p, r.bytes, r.places, r.ahead);
    _mm512_storeu_si512(r.sums->data() + 8*(size_t) ith, a);
}

static void memory() {
    arena mem;
    const size_t bytes = check ? (size_t) 1 << 20 : (size_t) 64 << 20;
    int n_nodes = 1;
#ifdef __linux__
    while (!check && ggml_is_numa() && access(("/sys/devices/system/node/node" + std::to_string(n_nodes)).c_str(), F_OK) == 0) ++n_nodes;
#endif
    std::vector<const char *> regions(n_threads);
    std::vector<uint64_t> sums(8*(size_t) n_threads), first;
    bool placed = n_nodes > 1;
    for (int i = 0; i < n_threads; ++i) {
        char * p = (char *) mem.take(bytes + 65536);
#ifdef __linux__
        if (n_nodes > 1) {
            // thread i runs on node i % n_nodes, and numactl spreads the memory over all of them
            const unsigned long mask = 1ul << (i % n_nodes);
            constexpr int k_mpol_bind = 2;
            placed = syscall(SYS_mbind, p, bytes + 65536, k_mpol_bind, &mask, 8*sizeof(mask), 0) == 0 && placed;
        }
#endif
        regions[i] = p;
    }
    in_parallel(n_threads, [&](size_t a, size_t b, int) {
        for (size_t i = a; i < b; ++i) {
            random_bits rnd(i + 1);
            auto p = (uint64_t *) regions[i];
            for (size_t k = 0; k < (bytes + 65536)/8; ++k) p[k] = k*0x9e3779b97f4a7c15ull ^ i;
            p[rnd()%(bytes/8)] ^= rnd();
        }
    });
    struct { const char * name; int places, ahead; bool into_l2; } ways[] = {
        { "one place",                                    1, 0,     false },
        { "one place, 1 kB ahead into L1",                1, 1024,  false },
        { "one place, 2 kB ahead into L1",                1, 2048,  false },
        { "one place, 2 kB ahead into L2",                1, 2048,  true  },
        { "one place, 4 kB ahead into L2",                1, 4096,  true  },
        { "one place, 8 kB ahead into L2",                1, 8192,  true  },
        { "one place, 16 kB ahead into L2",               1, 16384, true  },
        { "2 places at a time",                           2, 0,     false },
        { "2 places, 2 kB ahead into L2",                 2, 2048,  true  },
        { "2 places, 4 kB ahead into L2",                 2, 4096,  true  },
        { "4 places at a time",                           4, 0,     false },
        { "4 places, 2 kB ahead into L2",                 4, 2048,  true  },
        { "8 places at a time",                           8, 0,     false },
        { "8 places, 1 kB ahead into L2",                 8, 1024,  true  },
    };
    printf("reading the memory, %zu MB for each thread%s\n", bytes >> 20, placed ? ", on its own NUMA node" : n_nodes > 1 ? ", NOT on its own NUMA node" : "");
    constexpr int n_ways = sizeof(ways)/sizeof(ways[0]);
    std::vector<std::vector<double>> ms(n_ways);
    ggml_context * ctx = new_context();
    std::vector<reading> what(n_ways);
    std::vector<ggml_cgraph *> graphs;
    ggml_tensor * one = tensor(ctx, mem, GGML_TYPE_F32, 1, 1);
    for (int w = 0; w < n_ways; ++w) {
        what[w] = { ways[w].places, ways[w].ahead, ways[w].into_l2, bytes, &regions, &sums };
        graphs.push_back(graph_of(ctx, ggml_map_custom1(ctx, one, read_memory, n_threads, &what[w]), mem.take(64)));
    }
    std::vector<uint8_t> work(4096);
    for (int r = check ? 0 : -1; r < (check ? 1 : n_rounds); ++r) for (int w = 0; w < n_ways; ++w) {
        ggml_cplan plan = ggml_graph_plan(graphs[w], n_threads);
        if (work.size() < plan.work_size) work.resize(plan.work_size);
        plan.work_data = work.data();
        const auto t0 = std::chrono::steady_clock::now();
        ggml_graph_compute(graphs[w], &plan);
        const double t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (r >= 0) ms[w].push_back(t);
        if (first.empty()) first = sums;
        if (sums != first) {   // not every byte once
            ++n_other_results;
            printf("    %-52s OTHER BYTES\n", ways[w].name);
        } else if (check && w > 0) {
            printf("    %-52s the same bytes\n", ways[w].name);
        }
    }
    double base = 0;
    for (int w = 0; w < n_ways && !check; ++w) {
        std::sort(ms[w].begin(), ms[w].end());
        const double gb = 1e-6*bytes*n_threads, median = gb/ms[w][ms[w].size()/2];
        if (w == 0) base = median;
        printf("    %8.1f GB/s (%.1f to %.1f)  %+6.1f%%  %s\n", median, gb/ms[w].back(), gb/ms[w].front(), 100*(median/base - 1), ways[w].name);
    }
    fflush(stdout);
    ggml_free(ctx);
}
#else
static void memory() {}
#endif

static void indexer() {
    const int d = 128, n_head = 32, n_kv = check ? 4096 : 79744, n_tok = check ? 70 : 2048, n_top = check ? 100 : 512;
    arena mem;
    ggml_context * ctx = new_context();
    ggml_tensor * k = tensor(ctx, mem, GGML_TYPE_F16, d, n_kv), * q = tensor(ctx, mem, GGML_TYPE_F32, d, n_head, n_tok);
    ggml_tensor * w = tensor(ctx, mem, GGML_TYPE_F32, n_head, n_tok), * m = tensor(ctx, mem, GGML_TYPE_I32, 1, n_tok);
    fill(k, 1);
    fill(q, 2);
    fill(w, 3);
    for (int64_t i = 0; i < ggml_nelements(w); ++i) ((float *) w->data)[i] /= 64;
    for (int t = 0; t < n_tok; ++t) ((int32_t *) m->data)[t] = n_kv - (n_tok - t)/2;
    ggml_tensor * node = ggml_indexer_topk(ctx, k, q, w, m, nullptr, GGML_UNARY_OP_RELU, n_top, 0, false, nullptr);
    ggml_cgraph * gf = graph_of(ctx, node, mem.take(ggml_nbytes(node)));
    const int rounds = n_rounds;
    n_rounds = std::min(n_rounds, 5);   // a tenth of a second each
    std::vector<way> ways;
    add_at_hand(ways, [] { iqk_indexer512_rough(1); iqk_indexer512_one_pass(1); iqk_indexer512_together(2); });
    for (int units : { 1, 3, 4 }) {
        ways.push_back({ std::to_string(32*units) + " rows at a time instead of 64 (GGML_INDEXER_TOGETHER=" + std::to_string(units) + ")",
            [units] { at_hand(true, 0); iqk_indexer512_rough(1); iqk_indexer512_one_pass(1); iqk_indexer512_together(units); } });
    }
    ways.push_back({ "the keys as the rows of the tiles, as up to rhel8-b5503 (GGML_INDEXER_TOGETHER=0)",
        [] { at_hand(true, 0); iqk_indexer512_rough(1); iqk_indexer512_one_pass(1); iqk_indexer512_together(0); } });
    ways.push_back({ "a pass over the keys for every 13 tokens, as up to rhel8-b5500 (GGML_INDEXER_ONE_PASS=0)",
        [] { at_hand(true, 0); iqk_indexer512_rough(1); iqk_indexer512_one_pass(0); } });
    ways.push_back({ "three products for every row (b5489)", [] { at_hand(true, 0); iqk_indexer512_rough(0); } });
    if (check) ways.push_back({ "the same, asked for 2 ahead", [] { at_hand(true, 2); iqk_indexer512_rough(0); } });
    compare("indexer, 79744 rows", { gf }, ways, node);
    usual_ways();
    n_rounds = rounds;
    iqk_indexer512_rough(-1);
    iqk_indexer512_one_pass(-1);
    iqk_indexer512_together(-1);
    ggml_free(ctx);
}

// The same for the 3 tokens of a draft: all the threads go over the rows, and choose among them together
static void indexer_draft() {
    const int d = 128, n_head = 32, n_kv = check ? 8192 : 79744, n_tok = 3, n_top = check ? 100 : 512, n_copies = check ? 2 : 8;
    arena mem;
    ggml_context * ctx = new_context();
    ggml_tensor * w = tensor(ctx, mem, GGML_TYPE_F32, n_head, n_tok), * m = tensor(ctx, mem, GGML_TYPE_I32, 1, n_tok), * node = nullptr;
    fill(w, 3);
    for (int64_t i = 0; i < ggml_nelements(w); ++i) ((float *) w->data)[i] /= 64;
    for (int t = 0; t < n_tok; ++t) ((int32_t *) m->data)[t] = n_kv - 40;
    std::vector<ggml_cgraph *> graphs;
    void * result = nullptr;
    // as many layers, for the keys to come from the memory
    for (int c = 0; c < n_copies; ++c) {
        ggml_tensor * k = tensor(ctx, mem, GGML_TYPE_F16, d, n_kv), * q = tensor(ctx, mem, GGML_TYPE_F32, d, n_head, n_tok);
        fill(k, 11 + c);
        fill(q, 31 + c);
        node = ggml_indexer_topk(ctx, k, q, w, m, nullptr, GGML_UNARY_OP_RELU, n_top, 0, false, nullptr);
        ggml_format_name(node, "indexer-%d", c);
        if (!result) result = mem.take(ggml_nbytes(node));
        graphs.push_back(graph_of(ctx, node, result));
    }
    const auto with = [] (int guess, int ahead) {
        return [=] { at_hand(true, 0); iqk_indexer512_guess(guess); iqk_indexer512_keys_ahead(ahead); };
    };
    compare("indexer of a draft of 3 tokens, 79744 rows", graphs, {
        { "as in use", with(1, 1) },
        { "the keys not asked for ahead (GGML_INDEXER_KEYS_AHEAD=0)", with(1, 0) },
        { "every choice from the start (GGML_INDEXER_GUESS=0)", with(0, 1) },
        { "neither", with(0, 0) },
    }, node);
    usual_ways();
    iqk_indexer512_guess(-1);
    iqk_indexer512_keys_ahead(-1);
    ggml_free(ctx);
}

// The 384 scores of the experts for each token, and the choice of 6 of them: all the scores in floats, as up to rhel8-b5500, then with the
// tiles first and exactly for those that can be chosen
static void scores() {
    const int n = 5120, n_expert = 384, n_tok = check ? 130 : 2048, k = 6;
    arena mem;
    ggml_context * ctx = new_context();
    ggml_tensor * w[2] = { tensor(ctx, mem, GGML_TYPE_F32, n, n_expert), tensor(ctx, mem, GGML_TYPE_BF16, n, n_expert) };
    ggml_tensor * x = tensor(ctx, mem, GGML_TYPE_F32, n, n_tok), * b = tensor(ctx, mem, GGML_TYPE_F32, n_expert, 1);
    fill(w[0], 1);
    fill(x, 2);
    memset(b->data, 0, ggml_nbytes(b));
    w[1]->flags |= GGML_TENSOR_FLAG_F32_VALUES;
    for (int64_t i = 0; i < ggml_nelements(w[0]); ++i) {
        uint32_t & u = ((uint32_t *) w[0]->data)[i];
        u &= 0xffff0000u;
        ((uint16_t *) w[1]->data)[i] = (uint16_t) (u >> 16);
    }
    void * place[8] = {};     // both graphs write to the same places
    std::vector<struct way> ways;
    ggml_tensor * node = nullptr;
    for (int way = 0; way < 2; ++way) {
        ggml_tensor * s = ggml_mul_mat(ctx, w[way], x), * p = ggml_sqrt_softplus(ctx, s);
        s->flags |= GGML_TENSOR_FLAG_MOE_SCORES;
        p->flags |= GGML_TENSOR_FLAG_MOE_CHOICE;
        ggml_tensor * ids = ggml_top_k(ctx, ggml_add(ctx, p, ggml_reshape_1d(ctx, b, n_expert)), k);
        node = ggml_reshape_2d(ctx, ggml_get_rows(ctx, ggml_reshape_3d(ctx, p, 1, n_expert, n_tok), ids), k, n_tok);
        node = ggml_div(ctx, node, ggml_sum_rows(ctx, node));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, node);
        int n_place = 0;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor * t = ggml_graph_node(gf, i);
            if (t->view_src) continue;
            void *& at = place[n_place++];
            if (!at) at = mem.take(ggml_nbytes(t));
            t->data = at;
        }
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor * t = ggml_graph_node(gf, i);
            if (t->view_src) t->data = (char *) t->view_src->data + t->view_offs;
        }
        ways.push_back({ way ? "with the tiles first, exactly for those that can be chosen (in use)" : "all of them in floats, as up to rhel8-b5500 (GGML_MOE_SCORES=0)",
            [=] { at_hand(true, 0); ggml_moe_scores_enable(way); }, true, { gf } });
    }
    compare("scores of the 384 experts for each token, and the choice", ways[0].graphs, ways, node);
    ggml_moe_scores_enable(-1);
    usual_ways();
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if      (arg == "--check")               check     = true;
        else if (arg == "-t" && i + 1 < argc)    n_threads = atoi(argv[++i]);
        else if (arg == "-r" && i + 1 < argc)    n_rounds  = std::max(1, atoi(argv[++i]));
        else {
            printf("usage: numactl --interleave=all %s [-t threads] [-r rounds]   compares, in less than a minute\n"
                   "       %s --check                                          checks the results, times nothing\n", argv[0], argv[0]);
            return arg == "-h" || arg == "--help" ? 0 : 1;
        }
    }
    if (n_threads <= 0) {
        // one per physical core, as deepseek.sh
        n_threads = std::max(1u, std::thread::hardware_concurrency());
#ifdef __linux__
        if (FILE * f = fopen("/sys/devices/system/cpu/smt/active", "r")) {
            if (fgetc(f) == '1') n_threads = std::max(1, n_threads/2);
            fclose(f);
        }
#endif
        if (check) n_threads = std::min(n_threads, 4);
    }
    ggml_context * ctx = new_context();   // the tables of ggml: the first context also forgets what is known of the NUMA nodes
    ggml_free(ctx);
    if (!check) {
        ggml_numa_init(GGML_NUMA_STRATEGY_DISTRIBUTE);   // as the server with --numa-mirror
#ifdef __linux__
        if (!ggml_is_numa() && access("/sys/devices/system/node/node1", F_OK) == 0) {
            printf("this machine has several NUMA nodes, but the threads are not placed on them: nothing here can be relied on\n");
        }
#endif
    }
    if (!iqk_amx_experts()) {
        printf("no AMX-INT8 on this machine, or not for this process: nothing to compare\n");
        return check ? 0 : 1;
    }
    if (!check) {
        printf("%d threads%s, %d rounds: median (lowest to highest), and the difference to the first line\n", n_threads,
                ggml_is_numa() ? " on the NUMA nodes in turn" : "", n_rounds);
    }
    memory();
    experts(true, false);
    experts(false, false);
    experts(true, true);
    experts(false, true);
    shared_expert();
    matrix("attn_q_a, 1280 rows of 5120",          5120,  1280, 1);
    matrix("attn_kv, 512 rows of 5120",            5120,   512, 1);
    matrix("attn_q_b, 32768 rows of 1280",         1280, 32768, 1);
    matrix("attn_output_a, 8 times 1024 of 4096",  4096,  1024, 8);
    matrix("attn_output_b, 5120 rows of 8192",     8192,  5120, 1);
    matrix("ffn_down_shexp, 5120 rows of 2304",    2304,  5120, 1);
    attention();
    window();
    streams();
    engram();
    indexer();
    indexer_draft();
    scores();
    long bytes = 0, large = 0;
    iqk_amx_buffers_pages(&bytes, &large);
    printf("working memory of the threads asked for in pages of 2 MB: %ld MB, given so: %ld MB\n", bytes >> 20, large >> 20);
    if (check) printf(n_other_results ? "%d way(s) give other results\n" : "all the ways give the same results\n", n_other_results);
    return n_other_results ? 1 : 0;
}
