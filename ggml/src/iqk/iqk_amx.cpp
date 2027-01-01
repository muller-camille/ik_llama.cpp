//
// Matrix products of a batch of tokens with the tiles of Intel AMX, see iqk_amx.h, and the attention of a batch
// of tokens on the rows of their lists (iqk_amx_flash_attn, at the end)
//

#include "iqk_amx.h"
#include "iqk_mul_mat.h"     // the ranges that threads take work from

#include "ggml.h"
#include "ggml-quants.h"   // the layouts of the quantized blocks

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) && defined(__linux__) && defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11
#define IQK_AMX_BUILD 1
#else
#define IQK_AMX_BUILD 0
#endif

#if IQK_AMX_BUILD

#include <cpuid.h>
#include <ctime>
#include <immintrin.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {

// ----------------------------------------------------------------------------------------------------------
// What follows up to the "target" pragma is compiled for the processor of the build, like the rest of the
// library: it also runs where there is no AVX-512. Nothing of the standard library is used past that pragma, so
// that no inline function compiled there can take the place of its plain copy at link time.
// ----------------------------------------------------------------------------------------------------------

constexpr int  k_min_tokens = 48;        // fewer tokens than this: the kernels of the type itself
constexpr long k_kc_max     = 2048;      // columns of one pass: an A panel of 32 tokens is 128 kB at most
constexpr long k_w_bytes    = 1 << 20;   // converted weights kept at hand between two passes (L2 is 2 MB)

// Why the tiles cannot be used, or nullptr if they can. The second value tells whether the processor has them.
const char * detect(bool & cpu) {
    cpu = false;
    unsigned a, b, c, d;
    if (__get_cpuid_max(0, nullptr) < 7) return "no AMX";
    __cpuid_count(7, 0, a, b, c, d);
    const bool avx512 = (b >> 16 & 1) && (b >> 17 & 1) && (b >> 30 & 1) && (b >> 31 & 1);   // F, DQ, BW, VL
    const bool amx    = (d >> 22 & 1) && (d >> 24 & 1);                                     // AMX-BF16, AMX-TILE
    if (!avx512 || !amx) return "no AMX";
    __cpuid_count(7, 1, a, b, c, d);
    if (!(a >> 5 & 1)) return "no AVX512-BF16";
    cpu = true;
    __cpuid(1, a, b, c, d);
    if (!(c >> 27 & 1)) return "the system does not save the extended registers";
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    // the system saves the SSE, AVX and AVX-512 registers and the two parts of the tile state
    constexpr unsigned k_need = 1u << 1 | 1u << 2 | 1u << 5 | 1u << 6 | 1u << 7 | 1u << 17 | 1u << 18;
    if ((lo & k_need) != k_need) return "the system does not save the AMX tiles (a kernel without AMX support)";
    // Linux gives the tile data to the processes that ask for it: ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA
    if (syscall(SYS_arch_prctl, 0x1023, 18) != 0) return "the system refused the permission to use the AMX tiles";
    return nullptr;
}

// Once, and only on a processor that has the tiles: one line that says whether they are used
bool detect_and_tell() {
    bool cpu;
    const char * why = detect(cpu);
    const char * env = getenv("GGML_AMX");
    const bool off = env && env[0] == '0' && atoi(env) == 0;
    if (cpu) {
        if (why)      fprintf(stderr, "ggml: this processor has AMX-BF16, but %s: the usual kernels are used\n", why);
        else if (off) fprintf(stderr, "ggml: AMX-BF16 is not used for the batches of tokens (GGML_AMX=0)\n");
        else          fprintf(stderr, "ggml: AMX-BF16 tiles for the matrix products of a batch of tokens (GGML_AMX=0 turns them off)\n");
    }
    return !why && !off;
}

std::atomic<int> g_forced{-1};

bool enabled() {
    static const bool on = detect_and_tell();
    const int forced = g_forced.load(std::memory_order_relaxed);
    return on && forced != 0;
}

// The working memory of the threads in pages of 2 MB. What a thread keeps at hand for the tiles is meant to stay in its L2 cache,
// 1.5 MB of the 2. In pages of 4 kB, which lie anywhere in the memory, it need not fit: where a part of the cache gets more of
// these pages than it has room for, they take each other's place each time they are gone through. A single large page fills
// the cache evenly, and is found at once. The results are the same.
// GGML_AMX_LARGE_PAGES=0 in the environment: pages of 4 kB, as before.
constexpr size_t k_large_page = (size_t)2 << 20;
constexpr size_t k_large_from = (size_t)64 << 10;    // smaller buffers stay as they are

std::atomic<int> g_large_pages{-1};

bool large_pages() {
    static const bool on = [] { const char * env = getenv("GGML_AMX_LARGE_PAGES"); return !(env && env[0] == '0'); }();
    const int set = g_large_pages.load(std::memory_order_relaxed);
    return set >= 0 ? set != 0 : on;
}

// those that were asked for in large pages, for iqk_amx_buffers_pages()
struct LargeBuffer { char * p; size_t size; };
// never destroyed: a thread may end after everything else
std::mutex & large_mutex() { static auto * m = new std::mutex; return *m; }
std::vector<LargeBuffer> & large_buffers() { static auto * v = new std::vector<LargeBuffer>; return *v; }

struct Buffer {
    char * p = nullptr;
    size_t size = 0;
    void * mapped = nullptr;     // where p is a part of a mapping: all of it
    size_t mapped_size = 0;
    const bool large;            // to be asked for in large pages, whether they are given or not

    explicit Buffer(bool large) : large(large) {}
    Buffer(const Buffer &) = delete;

    void release() {
        if (mapped) {
            {
                std::lock_guard<std::mutex> lock(large_mutex());
                auto & all = large_buffers();
                for (size_t i = 0; i < all.size(); ++i) if (all[i].p == p) { all[i] = all.back(); all.pop_back(); break; }
            }
            munmap(mapped, mapped_size);
        } else {
            free(p);
        }
        p = nullptr; size = 0; mapped = nullptr; mapped_size = 0;
    }

    bool map(size_t want) {
        // what surrounds the pages cannot be used, so that they are a mapping of their own in /proc/self/smaps
        want = (want + k_large_page - 1) & ~(k_large_page - 1);
        const size_t all = want + 2*k_large_page;
        void * m = mmap(nullptr, all, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (m == MAP_FAILED) return false;
        char * from = (char *)(((uintptr_t)m + k_large_page) & ~(uintptr_t)(k_large_page - 1));
        if (mprotect(from, want, PROT_READ | PROT_WRITE) != 0) {
            munmap(m, all);
            return false;
        }
        madvise(from, want, MADV_HUGEPAGE);
        // on the memory of the processor that this thread runs on, also under numactl --interleave: MPOL_PREFERRED without a node
        (void)!syscall(SYS_mbind, from, want, 1, nullptr, 0, 0);
        p = from; size = want; mapped = m; mapped_size = all;
        std::lock_guard<std::mutex> lock(large_mutex());
        large_buffers().push_back({ p, size });
        return true;
    }
    ~Buffer() { release(); }
};

// The buffers of a thread: the converted weights, a zero-padded copy of the last tokens when they are not 32,
// and the results of a tile product that does not go straight to its place.
struct Buffers {
    Buffer w;
    Buffer a;
    Buffer f;   // all that the attention of a token needs
    Buffer o;   // the order of the tokens of a product
    explicit Buffers(bool large) : w(large), a(large), f(large), o(large) {}
};

// Both kinds are kept, for llama-amx-bench, which goes from one to the other: what is not used takes no memory.
Buffers & buffers() {
    thread_local Buffers small(false), large(true);
    return large_pages() ? large : small;
}

char * grow(Buffer & b, size_t want) {
    if (b.size < want) {
        b.release();
        if (!b.large || want < k_large_from || !b.map(want)) {
            want = (want + 4095) & ~(size_t)4095;
            b.p = (char *)aligned_alloc(4096, want);
            GGML_ASSERT(b.p);
            b.size = want;
        }
    }
    return b.p;
}

// How many blocks of 32 columns ahead the tile kernels ask for the weights and the tokens to come into the L1 cache, and for
// the place of the results: GGML_AMX_TILES_AHEAD, 0 = not at all. The results are the same.
constexpr int k_tiles_ahead = 0;
std::atomic<int> g_tiles_ahead{-1};

int tiles_ahead() {
    static const int env_ahead = [] {
        const char * env = getenv("GGML_AMX_TILES_AHEAD");
        const int want = env && *env ? atoi(env) : k_tiles_ahead;
        return want < 0 ? 0 : want > 16 ? 16 : want;
    }();
    const int set = g_tiles_ahead.load(std::memory_order_relaxed);
    return set >= 0 ? set : env_ahead;
}

// See iqk_amx_tokens_ahead() in iqk_amx.h
constexpr int k_tokens_ahead = 6;
std::atomic<int> g_tokens_ahead{-1};

int tokens_ahead() {
    static const int env_ahead = [] {
        const char * env = getenv("GGML_AMX_TOKENS_AHEAD");
        const int want = env && *env ? atoi(env) : k_tokens_ahead;
        return want < 0 ? 0 : want > 32 ? 32 : want;
    }();
    const int set = g_tokens_ahead.load(std::memory_order_relaxed);
    return set >= 0 ? set : env_ahead;
}

// See iqk_amx_lots_ahead() in iqk_amx.h
std::atomic<int> g_lots_ahead{-1};

bool lots_ahead() {
    static const bool env_on = [] { const char * env = getenv("GGML_AMX_LOTS_AHEAD"); return !(env && env[0] == '0'); }();
    const int set = g_lots_ahead.load(std::memory_order_relaxed);
    return set >= 0 ? set != 0 : env_on;
}

// See iqk_amx_queries_ahead() in iqk_amx.h
std::atomic<int> g_queries_ahead{-1};

bool queries_ahead() {
    static const bool env_on = [] { const char * env = getenv("GGML_AMX_QUERIES_AHEAD"); return !(env && env[0] == '0'); }();
    const int set = g_queries_ahead.load(std::memory_order_relaxed);
    return set >= 0 ? set != 0 : env_on;
}

// See iqk_amx_queries16() and iqk_amx_result_pieces() in iqk_amx.h
std::atomic<int> g_queries16{-1};
thread_local int t_piece = 0, t_plain = 0;

// The first lines of up to 8 rows, before they are read side by side
inline void ask_for_rows(const char * const * rows, int n, int lines) {
    for (int l = 0; l < lines; ++l) for (int t = 0; t < n; ++t) _mm_prefetch(rows[t] + 64*(size_t)l, _MM_HINT_T0);
}

// See iqk_amx_stream() in iqk_amx.h
constexpr size_t k_stream_from = (size_t)64 << 20;
std::atomic<int> g_stream{-1};
thread_local size_t t_result_bytes = 0;
std::atomic<long long> g_streamed{0};
thread_local long long t_streamed = 0;   // of this thread, until it is done with its part

int stream_mode() {
    static const int env_mode = [] { const char * env = getenv("GGML_AMX_STREAM"); return env && *env ? atoi(env) : 1; }();
    const int set = g_stream.load(std::memory_order_relaxed);
    return set >= 0 ? set : env_mode;
}
// helps: whether the result is one of those that are made faster so
bool streams(bool helps) {
    const int mode = stream_mode();
    return mode > 0 && (helps || mode == 2 || mode == 3) && (mode > 2 || t_result_bytes >= k_stream_from);
}
void count_streamed() {
    g_streamed.fetch_add(t_streamed, std::memory_order_relaxed);
    t_streamed = 0;
}

constexpr int k_expert_tokens = 16;   // tokens of an expert from which on it goes through the tiles

// The least number of tokens of an expert for the tiles, 0 = never. GGML_AMX_EXPERTS=0 turns them off, a number above 1
// takes the place of the one above.
int experts_tokens() {
    static const int least = [] {
        const char * env = getenv("GGML_AMX_EXPERTS");
        const int want = env && *env ? atoi(env) : 1;
        unsigned a, b, c, d;
        if (want <= 0 || !enabled()) return 0;
        __cpuid_count(7, 0, a, b, c, d);
        if (!(d >> 25 & 1)) return 0;   // AMX-INT8
        const int n = want > 1 ? want : k_expert_tokens;
        fprintf(stderr, "ggml: AMX-INT8 tiles for the MXFP4 experts of %d tokens or more (GGML_AMX_EXPERTS=0 turns them off)\n", n);
        return n;
    }();
    return enabled() ? least : 0;
}

// The ways to compute the products of the experts: the same operations in the same order, so the same results, but the sums
// of the tiles are taken up sooner or later. GGML_AMX_EXPERT_KERNEL=<n> chooses one; llama-amx-bench compares them. On the
// server (2 x 16 Sapphire Rapids cores) the last one takes as long as the first for the up and gate matrices of the experts, 2%
// less for the down ones and 14% less for the shared expert (rhel8-b5489): it is the one in use.
struct ExpertKernel { int ahead, depth; const char * name; };   // ahead 0: 32 rows at a time
const ExpertKernel k_expert_kernels[] = {
    { 2, 32, "sums taken up 2 blocks later" },
    { 4, 32, "sums taken up 4 blocks later" },
    { 8, 32, "sums taken up 8 blocks later" },
    { 0, 32, "32 rows at a time" },
    { 0, 16, "32 rows at a time, 16 blocks deep" },
    { 4, 16, "sums taken up 4 blocks later, 16 blocks deep" },
};
constexpr int k_n_expert_kernels = sizeof(k_expert_kernels)/sizeof(k_expert_kernels[0]);
constexpr int k_expert_kernel    = 5;
std::atomic<int> g_expert_kernel{-1};
int env_kernel(const char * name, int n, int usual) {
    const char * env = getenv(name);
    const int k = env && *env ? atoi(env) : usual;
    return k < 0 || k >= n ? usual : k;
}
const ExpertKernel & expert_kernel() {
    static const int chosen = env_kernel("GGML_AMX_EXPERT_KERNEL", k_n_expert_kernels, k_expert_kernel);
    const int forced = g_expert_kernel.load(std::memory_order_relaxed);
    return k_expert_kernels[forced < 0 || forced >= k_n_expert_kernels ? chosen : forced];
}

// The same for the scores of the indexer: how many tokens later the products of a token are taken up (GGML_AMX_INDEXER_AHEAD)
constexpr int k_indexer_ahead_max = 2;
std::atomic<int> g_indexer_ahead{-1};
int indexer_ahead() {
    static const int chosen = env_kernel("GGML_AMX_INDEXER_AHEAD", k_indexer_ahead_max + 1, 0);
    const int forced = g_indexer_ahead.load(std::memory_order_relaxed);
    return forced < 0 || forced > k_indexer_ahead_max ? chosen : forced;
}

std::atomic<int> g_attn_forced{-1};

// The attention of a batch through the tiles: only when asked for
bool attn_enabled() {
    static const bool on = [] {
        const char * env = getenv("GGML_AMX_ATTN");
        const bool want = env && atoi(env) != 0;
        if (want && enabled()) fprintf(stderr, "ggml: AMX-BF16 tiles for the attention of a batch of tokens (GGML_AMX_ATTN=1)\n");
        return want;
    }();
    const int forced = g_attn_forced.load(std::memory_order_relaxed);
    return enabled() && (forced < 0 ? on : forced != 0);
}

// GGML_AMX_ATTN_REUSE=0: every token converts all its rows, also those of the token before it. For the tests: as
// iqk_amx_attn_enable()
std::atomic<int> g_attn_reuse{-1};
bool attn_reuse() {
    static const bool on = [] { const char * env = getenv("GGML_AMX_ATTN_REUSE"); return !(env && *env && atoi(env) == 0); }();
    const int forced = g_attn_reuse.load(std::memory_order_relaxed);
    return forced < 0 ? on : forced != 0;
}

// the rows that the tokens read since the start, and those among them that were converted
std::atomic<long> g_attn_listed{0}, g_attn_converted{0};
void count_rows(long listed, long converted) {
    g_attn_listed.fetch_add(listed, std::memory_order_relaxed);
    g_attn_converted.fetch_add(converted, std::memory_order_relaxed);
}

// Where the time of the threads goes in the attention and in the experts, for GGML_PROFILE=1: ticks of the clock of the
// processor, by phase, and how many tokens they are for
const char * const k_phase_names[IQK_AMX_N_PHASES] = {
    "lists of rows compared", "queries as tiles", "rows read and converted", "rows as tiles", "scores", "softmax", "sums and result",
    "weights as tiles", "tokens as tiles", "products", "activation and result",
    "weights as tiles", "tokens as tiles", "products", "activation and result",
    "weights as tiles", "tokens packed", "products",
    "keys as tiles", "products and sums", "rows chosen",
    "keys as tiles", "products and sums", "wait for the scores of the other threads", "scores counted, rows written",
    "undecided rows computed again", "wait for the counts of the other threads",
    "rows of the lists gathered", "scores and softmax", "sums", "wait for the parts of the others", "parts put together",
    "rows in view found", "scores and softmax", "sums", "wait for the parts of the others", "parts put together" };
struct PhaseKind { int first, end; const char * what, * unit; bool tiles = true; const char * more = ""; };
const PhaseKind k_phase_kinds[] = {
    { IQK_AMX_ATTN_PHASES,   IQK_AMX_EXPERT_PHASES, "attention of a batch",              "us, a token in a layer" },
    { IQK_AMX_EXPERT_PHASES, IQK_AMX_SHARED_PHASES, "experts of a batch",                "us, a token of an expert, rows of one thread" },
    { IQK_AMX_SHARED_PHASES, IQK_AMX_MUL_PHASES,    "shared expert of a batch",          "us, a token, rows of one thread" },
    { IQK_AMX_MUL_PHASES,    IQK_AMX_INDEXER_PHASES, "matrix products of a batch (bf16)", "us, a token in a matrix, rows of one thread" },
    { IQK_AMX_INDEXER_PHASES, IQK_AMX_INDEXER_FEW_PHASES, "indexer of a batch",          "us, a token in a layer" },
    { IQK_AMX_INDEXER_FEW_PHASES, IQK_FA_LISTED_PHASES, "indexer of a few tokens",       "us, a token in a layer, rows of one thread" },
    { IQK_FA_LISTED_PHASES,  IQK_FA_SEEN_PHASES,    "attention of a few tokens",         "us, a layer, a thread", false, ", the rows of index lists" },
    { IQK_FA_SEEN_PHASES,    IQK_AMX_N_PHASES,      "attention of a few tokens",         "us, a layer, a thread", false, ", rows in view read in place" },
};
constexpr int k_n_phase_kinds = sizeof(k_phase_kinds)/sizeof(k_phase_kinds[0]);
std::atomic<uint64_t> g_phase[IQK_AMX_N_PHASES], g_phase_tokens[k_n_phase_kinds];
std::atomic<uint64_t> g_clock_ticks{0}, g_clock_ns{0};   // both clocks, at the first call

uint64_t clock_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec*1000000000 + t.tv_nsec;
}

bool phases_on() {
    static const bool on = [] {
        const char * env = getenv("GGML_PROFILE");
        if (!env || atoi(env) == 0) return false;
        g_clock_ticks = __builtin_ia32_rdtsc();
        g_clock_ns    = clock_ns();
        return true;
    }();
    return on;
}

// What the weighted sum of a query row is multiplied by: 1 over the sum of its weights, the sink of the row
// counted as the usual kernels count it. M: the largest score of the row, S: the sum of exp(score - M).
__attribute__((noinline))
void attn_factors(int nq, const float * M, const float * S, const float * sinks, float * f) {
    for (int j = 0; j < nq; ++j) {
        float sum = S[j], m = 1;
        if (sinks) {
            if (sinks[j] > M[j]) {
                m   = expf(M[j] - sinks[j]);
                sum = sum*m + 1;
            } else {
                sum += expf(sinks[j] - M[j]);
            }
        }
        f[j] = sum > 0 ? m/sum : 0;
    }
}

// Units [first, first + n) for thread ith of nth: every unit once, and no thread more than one above another
inline void split(long nunit, int ith, int nth, long & first, long & n) {
    first = nunit*ith/nth;
    n     = nunit*(ith + 1)/nth - first;
}

// How the products of a batch are shared out. GGML_AMX_MUL=0: by rows, as up to rhel8-b5485; 1: by rows and tokens; 2,
// unless told otherwise: the same, and the columns are taken in blocks for which the tokens stay in the L1 cache
constexpr int k_mul_mode = 2;
std::atomic<int> g_mul_forced{-1};
int mul_mode() {
    static const int mode = [] {
        const char * env = getenv("GGML_AMX_MUL");
        const int want = env && *env ? atoi(env) : k_mul_mode;
        return want < 0 || want > 2 ? k_mul_mode : want;
    }();
    const int forced = g_mul_forced.load(std::memory_order_relaxed);
    return forced < 0 ? mode : forced;
}

// Where this thread computes, see iqk_amx_thread_nodes(). For each thread its own copy: two graphs at once do not mix.
struct ThreadNodes { int nth = 1, n_nodes = 1; };
thread_local ThreadNodes t_nodes;

inline int nodes_of(int nth) {
    return t_nodes.nth == nth && t_nodes.n_nodes > 1 && nth%t_nodes.n_nodes == 0 ? t_nodes.n_nodes : 1;
}

// The threads as a grid: parts_t groups of tokens by nth/parts_t groups of rows, and for a thread the columns of a pass
// and the blocks of its rows. A thread reads its tokens once per block of rows, and its rows once: with every thread on
// all the tokens, the smaller matrices of a layer spent most of their time reading tokens (rhel8-b5482: 32 threads on a
// matrix of 1280 rows by 5120 columns did 150 G products a second each, those on 32768 rows by 1280 columns 320).
struct MulPlan {
    int  parts_t;
    long kc;      // columns of a pass, a multiple of 32
    long n_blk;   // blocks of rows whose converted weights fit in the L2 cache, for a pass
};

// By llama-amx-bench on the server (rhel8-b5489), for the six matrices of a layer:
//  - 1.5 MB of weights at hand instead of 1.25: 8, 16 and 18% less time for attn_output_a, ffn_down_shexp and attn_output_b, the
//    same for the three others; with 0.75 MB up to 68% more;
//  - blocks of 256 columns: 22% less for attn_q_a and attn_kv, 5120 columns, but 10% more for attn_q_b, which has 1280.
constexpr long k_mul_w_bytes   = 3L << 19;   // converted weights kept at hand: 1.5 MB of the 2 MB of the L2 cache
constexpr int  k_mul_depth     = 8;          // blocks of 32 columns taken for all the rows at hand, with mode 2
constexpr long k_mul_undivided = 1280;       // columns up to which they are taken all at once
std::atomic<long> g_mul_w_bytes{k_mul_w_bytes};   // both for llama-amx-bench, before the threads start
std::atomic<int>  g_mul_depth{0};                 // 0: by the two lines above
int mul_depth(long ne00) {
    const int depth = g_mul_depth.load(std::memory_order_relaxed);
    return depth > 0 ? depth : ne00 <= k_mul_undivided ? 0 : k_mul_depth;
}

// n_mat: matrices of nx rows each whose rows go together (the up and gate matrices of the shared expert)
MulPlan mul_plan(long nx, long ny, long ne00, int nth, int n_nodes, int n_mat = 1) {
    // Nanoseconds, for a thread. Only the order of the plans depends on them, not the results.
    constexpr double t_product = 1e-3;   // a weight by a token
    constexpr double t_weight  = 0.17;   // a weight read and converted
    constexpr double t_here    = 0.13;   // a value of a token from the L3 cache of this node, and of another one
    constexpr double t_there   = 0.26;
    constexpr double t_sum     = 0.3;    // a sum put aside after a pass and taken back
    const long nux = (nx + 31)/32, nchunk = (ny + 31)/32;
    const long w_bytes = g_mul_w_bytes.load(std::memory_order_relaxed);
    MulPlan best = { 1, 0, 0 };
    double t_best = 0;
    for (int parts_t = 1; parts_t <= nth && parts_t <= nchunk; ++parts_t) {
        if (nth%parts_t != 0) continue;
        const long parts_x = nth/parts_t;
        const double t_value = parts_t%n_nodes == 0 ? t_here : (t_here + (n_nodes - 1)*t_there)/n_nodes;
        const long rows   = 32*((nux + parts_x - 1)/parts_x);
        const long tokens = 32*((nchunk + parts_t - 1)/parts_t);
        for (long n_pass = 1; n_pass == 1 || ne00/n_pass >= 256; ++n_pass) {
            const long kc = ((ne00 + n_pass - 1)/n_pass + 31) & ~31L;
            const long rb = (w_bytes/(2*kc*n_mat)) & ~31L;
            if (rb < 32) continue;
            const long n_blk = (rows + rb - 1)/rb;
            const double t = (double)n_mat*rows*tokens*ne00*t_product + (double)n_blk*tokens*ne00*t_value + (double)n_mat*rows*ne00*t_weight
                + (double)(n_pass - 1)*n_mat*rows*tokens*t_sum;
            if (best.kc == 0 || t < 0.999*t_best) { best = { parts_t, kc, n_blk }; t_best = t; }
            if (n_blk == 1) break;   // more passes only add to it
        }
    }
    if (best.kc == 0) best = { 1, 32, (nx + 31)/32 };   // cannot be: 32 rows of 256 columns fit
    return best;
}

}

#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512dq,avx512vl,avx512bf16,amx-tile,amx-bf16,amx-int8,prfchw")

#define IQK_AMX_INLINE inline __attribute__((always_inline))

namespace {

struct alignas(64) TileConfig {
    uint8_t  palette;
    uint8_t  start_row;
    uint8_t  reserved[14];
    uint16_t colsb[16];
    uint8_t  rows[16];
};

// n cache lines into the L1 cache
IQK_AMX_INLINE void ask_for(const char * p, int n) {
    for (int i = 0; i < n; ++i) _mm_prefetch(p + 64*i, _MM_HINT_T0);
}

// What the next products will read, asked for little by little while the tiles compute: rows of cache lines, into the L2 cache. A value
// of a token takes 0.13 ns to come from the L3 cache and 0.04 from this one (mul_plan, expert16_order), and the sums that wait there
// for the next columns 0.3 ns each; the tiles leave the cores nothing to do meanwhile.
struct AskAhead {
    const char * row[64];
    int  lines[64];
    int  n = 0, at_row = 0, at_line = 0, per_step = 0;
    long total = 0;
    void add(const char * p, int n_lines) {
        if (n == 64 || n_lines <= 0) return;
        row[n]     = p;
        lines[n++] = n_lines;
        total     += n_lines;
    }
    // some() is called so many times
    void spread(long steps) { per_step = steps > 0 ? (int)((total + steps - 1)/steps) : 0; }
    IQK_AMX_INLINE void some() {
        for (int k = 0; k < per_step && at_row < n; ++k) {
            _mm_prefetch(row[at_row] + 64*(size_t)at_line, _MM_HINT_T1);
            if (++at_line == lines[at_row]) { at_line = 0; ++at_row; }
        }
    }
};

// 8 tiles of 16 rows of 64 bytes
__attribute__((noinline))
void configure_tiles() {
    TileConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.palette = 1;
    for (int i = 0; i < 8; ++i) { cfg.rows[i] = 16; cfg.colsb[i] = 64; }
    _tile_loadconfig(&cfg);
}

// The weights as the tiles take them. A panel is 16 rows of the matrix; for each block of 32 columns it holds
// 16 tile rows of 64 bytes, tile row p being the columns 2p and 2p + 1 of the 16 matrix rows.
// Q8_0_R8: rows [0, nr) of the matrix at A (nr a multiple of 8), blocks [ib0, ib0 + nb), to np panels
// (the panels past the rows there are, are zero).
__attribute__((noinline))
void convert_q8_0_r8(const char * A, long strideA, int nr, int np, int ib0, int nb, char * w) {
    const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i odd  = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    const __m512i rep[4] = {
        _mm512_setr_epi32( 0,  0,  0,  0,  1,  1,  1,  1,  2,  2,  2,  2,  3,  3,  3,  3),
        _mm512_setr_epi32( 4,  4,  4,  4,  5,  5,  5,  5,  6,  6,  6,  6,  7,  7,  7,  7),
        _mm512_setr_epi32( 8,  8,  8,  8,  9,  9,  9,  9, 10, 10, 10, 10, 11, 11, 11, 11),
        _mm512_setr_epi32(12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15),
    };
    for (int p = 0; p < np; ++p) {
        char * out = w + (size_t)p*nb*1024;
        if (16*p >= nr) {
            memset(out, 0, (size_t)nb*1024);
            continue;
        }
        const block_q8_0_r8 * g0 = (const block_q8_0_r8 *)(A + (size_t)(16*p)*strideA) + ib0;
        const block_q8_0_r8 * g1 = 16*p + 8 < nr ? (const block_q8_0_r8 *)(A + (size_t)(16*p + 8)*strideA) + ib0 : nullptr;
        for (int ib = 0; ib < nb; ++ib) {
            const __m256 d0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)g0[ib].d));
            const __m256 d1 = g1 ? _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)g1[ib].d)) : _mm256_setzero_ps();
            const __m512 d  = _mm512_insertf32x8(_mm512_castps256_ps512(d0), d1, 1);
            const __m512 ds[4] = { _mm512_permutexvar_ps(rep[0], d), _mm512_permutexvar_ps(rep[1], d),
                                   _mm512_permutexvar_ps(rep[2], d), _mm512_permutexvar_ps(rep[3], d) };
            const int8_t * q0 = g0[ib].qs;
            const int8_t * q1 = g1 ? g1[ib].qs : nullptr;
            // 4 columns of the 8 rows of a group are 32 bytes in a row: [row][column]
            for (int q = 0; q < 8; ++q) {
                __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(q0 + 32*q))));
                __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(q0 + 32*q + 16))));
                __m512 f2 = _mm512_setzero_ps(), f3 = _mm512_setzero_ps();
                if (q1) {
                    f2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(q1 + 32*q))));
                    f3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(q1 + 32*q + 16))));
                }
                const __m256i h0 = (__m256i)_mm512_cvtneps_pbh(_mm512_mul_ps(f0, ds[0]));
                const __m256i h1 = (__m256i)_mm512_cvtneps_pbh(_mm512_mul_ps(f1, ds[1]));
                const __m256i h2 = (__m256i)_mm512_cvtneps_pbh(_mm512_mul_ps(f2, ds[2]));
                const __m256i h3 = (__m256i)_mm512_cvtneps_pbh(_mm512_mul_ps(f3, ds[3]));
                // 32 bits = 2 columns of a row: the even ones of the 16 rows are one tile row, the odd ones the next
                const __m512i x0 = _mm512_inserti64x4(_mm512_castsi256_si512(h0), h1, 1);
                const __m512i x1 = _mm512_inserti64x4(_mm512_castsi256_si512(h2), h3, 1);
                _mm512_storeu_si512((__m512i *)(out + 128*q),      _mm512_permutex2var_epi32(x0, even, x1));
                _mm512_storeu_si512((__m512i *)(out + 128*q + 64), _mm512_permutex2var_epi32(x0, odd,  x1));
            }
            out += 1024;
        }
    }
}

// 32 tokens by 32 rows over nb blocks of 32 columns. a: the tokens, as rows of bf16 a_stride bytes apart, from
// the first column of the pass. w0, w1: the two panels of the rows. c: where the 32 x 32 results are,
// c[token*c_stride + row]; they are added to what is there if add is set.
__attribute__((noinline))
void product_32x32(const char * a, long a_stride, const char * w0, const char * w1, int nb,
                   float * c, long c_stride, bool add) {
    const long cs = c_stride*(long)sizeof(float);
    if (add) {
        _tile_loadd(4, c, cs);
        _tile_loadd(5, c + 16, cs);
        _tile_loadd(6, c + 16*c_stride, cs);
        _tile_loadd(7, c + 16*c_stride + 16, cs);
    } else {
        _tile_zero(4);
        _tile_zero(5);
        _tile_zero(6);
        _tile_zero(7);
    }
    const char * a1 = a + 16*a_stride;
    for (int ib = 0; ib < nb; ++ib) {
        _tile_loadd(0, a  + 64*ib, a_stride);
        _tile_loadd(1, a1 + 64*ib, a_stride);
        _tile_loadd(2, w0 + 1024*(size_t)ib, 64);
        _tile_loadd(3, w1 + 1024*(size_t)ib, 64);
        _tile_dpbf16ps(4, 0, 2);
        _tile_dpbf16ps(5, 0, 3);
        _tile_dpbf16ps(6, 1, 2);
        _tile_dpbf16ps(7, 1, 3);
    }
    _tile_stored(4, c, cs);
    _tile_stored(5, c + 16, cs);
    _tile_stored(6, c + 16*c_stride, cs);
    _tile_stored(7, c + 16*c_stride + 16, cs);
}

// The same with tokens that were packed, and sums that come from one place and go to another. a: for each block of 32
// columns the 32 tokens one after the other, 64 bytes each. from: the sums so far, or nullptr for zeros.
// ahead: see tiles_ahead(). next: the first of the two panels of the product after this one, as far from the second as here.
__attribute__((noinline))
void product_packed(const char * a, const char * w0, const char * w1, int nb, const float * from, long from_stride, float * to, long to_stride,
                    int ahead, const char * next) {
    if (from) {
        const long fs = from_stride*(long)sizeof(float);
        _tile_loadd(4, from, fs);
        _tile_loadd(5, from + 16, fs);
        _tile_loadd(6, from + 16*from_stride, fs);
        _tile_loadd(7, from + 16*from_stride + 16, fs);
    } else {
        _tile_zero(4);
        _tile_zero(5);
        _tile_zero(6);
        _tile_zero(7);
    }
    // the rows of the result, which come from the memory where they are not in the buffer of the sums: some of them per block
    const int  rows_step = ahead > 0 && to_stride != 32 ? (32 + nb - 1)/nb : 0;
    const long panel     = w1 - w0;
    int row = 0;
    for (int ib = 0; ib < nb; ++ib) {
        if (ahead > 0) {
            const int    at = ib + ahead;
            const char * w  = at < nb ? w0 + 1024*(size_t)at : next + 1024*(size_t)(at - nb);
            ask_for(w, 16);
            ask_for(w + panel, 16);
            if (at < nb) ask_for(a + 2048*(size_t)at, 32);
            for (const int last = row + rows_step < 32 ? row + rows_step : 32; row < last; ++row) {
                __builtin_prefetch(to + (size_t)row*to_stride, 1, 3);
                __builtin_prefetch(to + (size_t)row*to_stride + 16, 1, 3);
            }
        }
        _tile_loadd(0, a + 2048*(size_t)ib, 64);
        _tile_loadd(1, a + 2048*(size_t)ib + 1024, 64);
        _tile_loadd(2, w0 + 1024*(size_t)ib, 64);
        _tile_loadd(3, w1 + 1024*(size_t)ib, 64);
        _tile_dpbf16ps(4, 0, 2);
        _tile_dpbf16ps(5, 0, 3);
        _tile_dpbf16ps(6, 1, 2);
        _tile_dpbf16ps(7, 1, 3);
    }
    const long ts = to_stride*(long)sizeof(float);
    _tile_stored(4, to, ts);
    _tile_stored(5, to + 16, ts);
    _tile_stored(6, to + 16*to_stride, ts);
    _tile_stored(7, to + 16*to_stride + 16, ts);
}

// nt tokens (32 at most, the others are zeros), nb blocks of 32 columns each, as product_packed takes them. 8 tokens are
// read side by side.
__attribute__((noinline))
void pack_tokens(const char * a, long a_stride, int nt, int nb, char * out) {
    const int ahead = tokens_ahead();
    for (int t0 = 0; t0 < 32; t0 += 8) {
        const int n = nt - t0 < 8 ? nt - t0 : 8;
        if (ahead > 0 && n > 0) {
            const char * rows[8];
            for (int t = 0; t < n; ++t) rows[t] = a + (size_t)(t0 + t)*a_stride;
            ask_for_rows(rows, n, ahead < nb ? ahead : nb);
        }
        for (int ib = 0; ib < nb; ++ib) {
            if (ahead > 0 && ib + ahead < nb) {
                for (int t = 0; t < n; ++t) _mm_prefetch(a + (size_t)(t0 + t)*a_stride + 64*(size_t)(ib + ahead), _MM_HINT_T0);
            }
            char * o = out + 2048*(size_t)ib + 64*t0;
            for (int t = t0; t < t0 + 8; ++t, o += 64) {
                _mm512_store_si512((__m512i *)o, t < nt ? _mm512_loadu_si512((const __m512i *)(a + (size_t)t*a_stride + 64*(size_t)ib)) : _mm512_setzero_si512());
            }
        }
    }
}

// n activations to bf16, rounded to the nearest
__attribute__((noinline))
void to_bf16(const float * x, uint16_t * y, int64_t n) {
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        _mm512_storeu_si512((__m512i *)(y + i), (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(x + i + 16), _mm512_loadu_ps(x + i)));
    }
    if (i < n) {
        const __mmask16 m0 = (__mmask16)((1u << (n - i < 16 ? n - i : 16)) - 1);
        const __mmask16 m1 = n - i > 16 ? (__mmask16)((1u << (n - i - 16)) - 1) : 0;
        const __m512i h = (__m512i)_mm512_cvtne2ps_pbh(_mm512_maskz_loadu_ps(m1, x + i + 16), _mm512_maskz_loadu_ps(m0, x + i));
        _mm512_mask_storeu_epi16(y + i, (__mmask32)m1 << 16 | m0, h);
    }
}

// The same past the caches: n a multiple of 32, y on a cache line
__attribute__((noinline))
void to_bf16_streamed(const float * x, uint16_t * y, int64_t n) {
    for (int64_t i = 0; i < n; i += 32) {
        _mm512_stream_si512((__m512i *)(y + i), (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(x + i + 16), _mm512_loadu_ps(x + i)));
    }
}

// Rows [x0, x1) of the matrix by tokens [t0, t1). x0 is a multiple of 32, and so is t0.
void product(long x0, long x1, long t0, long t1, long ne00, const char * A, long strideA,
             const char * B, long strideB, float * C, long stride_C) {
    if (x0 >= x1 || t0 >= t1) return;
    // the columns in passes of kc, the rows in blocks whose converted weights stay in the L2 cache
    const long npass = (ne00 + k_kc_max - 1)/k_kc_max;
    const long kc    = ((ne00 + npass - 1)/npass + 31) & ~31L;
    const long rb    = (k_w_bytes/(2*kc)) & ~31L;
    // blocks of the same size: the activations go by once per block, whatever its number of rows
    const long nblk  = (x1 - x0 + (rb < 32 ? 32 : rb) - 1)/(rb < 32 ? 32 : rb);
    const long rows  = ((x1 - x0 + nblk - 1)/nblk + 31) & ~31L;

    auto & buf = buffers();
    char * w   = grow(buf.w, (size_t)rows*kc*2);
    char * pad = (t1 - t0)%32 ? grow(buf.a, (size_t)32*kc*2) : nullptr;
    alignas(64) float tmp[32*32];

    for (long xb = x0; xb < x1; xb += rows) {
        const int nr = (int)(x1 - xb < rows ? x1 - xb : rows);
        const int nu = (nr + 31)/32;
        for (long k0 = 0; k0 < ne00; k0 += kc) {
            const long kn  = ne00 - k0 < kc ? ne00 - k0 : kc;
            const int  nb  = (int)(kn/32);
            const bool add = k0 > 0;
            convert_q8_0_r8(A + (size_t)xb*strideA, strideA, nr, 2*nu, (int)(k0/32), nb, w);
            for (long t = t0; t < t1; t += 32) {
                const int    nt = (int)(t1 - t < 32 ? t1 - t : 32);
                const char * a  = B + (size_t)t*strideB + 2*k0;
                long a_stride   = strideB;
                if (nt < 32) {
                    for (int i = 0; i < nt; ++i) memcpy(pad + (size_t)i*2*kn, a + (size_t)i*strideB, 2*kn);
                    memset(pad + (size_t)nt*2*kn, 0, (size_t)(32 - nt)*2*kn);
                    a = pad; a_stride = 2*kn;
                }
                for (int u = 0; u < nu; ++u) {
                    const int    nx = nr - 32*u < 32 ? nr - 32*u : 32;
                    const char * w0 = w + (size_t)(2*u)*nb*1024;
                    const char * w1 = w0 + (size_t)nb*1024;
                    float * c = C + (size_t)t*stride_C + xb + 32*u;
                    if (nt == 32 && nx == 32) {
                        product_32x32(a, a_stride, w0, w1, nb, c, stride_C, add);
                    } else {
                        // the results a thread may write are fewer than 32 x 32: through a copy
                        if (add) {
                            memset(tmp, 0, sizeof(tmp));
                            for (int i = 0; i < nt; ++i) memcpy(tmp + 32*i, c + (size_t)i*stride_C, nx*sizeof(float));
                        }
                        product_32x32(a, a_stride, w0, w1, nb, tmp, 32, add);
                        for (int i = 0; i < nt; ++i) memcpy(c + (size_t)i*stride_C, tmp + 32*i, nx*sizeof(float));
                    }
                }
            }
        }
    }
}


// A product as a plan says, block of rows by block of rows. Every sum is made of the same instructions in the same order whatever
// the plan is, one for each block of 32 columns: the results do not depend on it, bit for bit, nor on the thread.
struct PlannedProduct {
    long ne00, ny;
    const char * A; long strideA;
    const char * B; long strideB;
    float * C; long stride_C;
    MulPlan plan;
    int  depth;          // the blocks of 32 columns taken for all the rows before the next ones, so that the tokens stay in the L1 cache
    bool past_caches;    // the results written past the caches (GGML_AMX_STREAM)

    const int piece = t_piece, plain = t_plain;   // the first `plain` values of each `piece` as bf16 (iqk_amx_result_pieces)
    int      ahead    = tiles_ahead();
    bool     prof     = iqk_amx_phases_on();
    uint64_t ticks[3] = {}, last = prof ? __rdtsc() : 0;
    // the weights at hand: rows [xb, xb + nr), columns from k0 on, 32*nb of them
    char  * w = nullptr, * packed = nullptr;
    float * acc = nullptr;   // the sums of the tokens at hand between two blocks of columns: 32 x 32 for each unit of 32 rows
    long xb = -1, k0 = 0;
    int  nr = 0, nu = 0, nb = 0;

    void lap(int phase) {
        if (!prof) return;
        const uint64_t t = __rdtsc();
        ticks[phase] += t - last;
        last = t;
    }
    void room(long rows) {
        GGML_ASSERT(piece == 0 || (plan.kc >= ne00 && piece%32 == 0 && plain%32 == 0));
        const int nb_max = (int)(plan.kc/32);
        auto & buf = buffers();
        w      = grow(buf.w, (size_t)rows*plan.kc*2);
        packed = grow(buf.a, (size_t)2048*nb_max + (size_t)4096*(rows/32));
        acc    = (float *)(packed + (size_t)2048*nb_max);
    }
    void weights(long xb_, int nr_, long k0_) {
        xb = xb_; nr = nr_; k0 = k0_;
        nu = (nr + 31)/32;
        nb = (int)((ne00 - k0 < plan.kc ? ne00 - k0 : plan.kc)/32);
        convert_q8_0_r8(A + (size_t)xb*strideA, strideA, nr, 2*nu, (int)(k0/32), nb, w);
        lap(0);
    }
    // the weights at hand by 32 tokens from t on; next: the first of those that come after them, -1 if that is not known
    void tokens(long t, long next_t = -1) {
        const int nt = (int)(ny - t < 32 ? ny - t : 32);
        pack_tokens(B + (size_t)t*strideB + 2*k0, strideB, nt, nb, packed);
        lap(1);
        float * ct = C + (size_t)t*stride_C + xb;
        const int step = depth > 0 && nb > depth + depth/2 ? depth : nb;
        AskAhead ask;
        if (next_t >= 0 && lots_ahead()) {
            const int n = (int)(ny - next_t < 32 ? ny - next_t : 32);
            for (int i = 0; i < n; ++i) ask.add(B + (size_t)(next_t + i)*strideB + 2*k0, nb);
            if (k0 > 0) for (int i = 0; i < n; ++i) ask.add((const char *)(C + (size_t)(next_t + i)*stride_C + xb), (nr + 15)/16);
            ask.spread((long)((nb + step - 1)/step)*nu);
        }
        for (int b0 = 0; b0 < nb; b0 += step) {
            const int  n1    = nb - b0 < step ? nb - b0 : step;
            const bool first = b0 == 0, final = b0 + n1 == nb;
            for (int u = 0; u < nu; ++u) {
                const int nx = nr - 32*u < 32 ? nr - 32*u : 32;
                const char * w0 = w + (size_t)(2*u)*nb*1024 + (size_t)1024*b0;
                const char * w1 = w0 + (size_t)nb*1024;
                float * c = ct + 32*u, * ac = acc + (size_t)1024*u;
                const bool whole = nt == 32 && nx == 32;
                const float * from = first ? (k0 > 0 ? (whole ? c : ac) : nullptr) : ac;
                if (first && k0 > 0 && !whole) {
                    // the results a thread may write are fewer than 32 x 32: through a copy
                    memset(ac, 0, 4096);
                    for (int i = 0; i < nt; ++i) memcpy(ac + 32*i, c + (size_t)i*stride_C, nx*sizeof(float));
                }
                const bool streamed = past_caches && final && whole && k0 + plan.kc >= ne00;
                const int  at     = piece > 0 ? (int)((xb + 32*u)%piece) : 0;
                const bool halved = final && piece > 0 && at < plain;
                float * to = final && whole && !streamed && !halved ? c : ac;
                // after the last rows come the next blocks of columns of the first ones, or these again for the next tokens
                const char * next = u + 1 < nu ? w1 + (size_t)nb*1024 : final ? w : w + (size_t)1024*(b0 + n1);
                product_packed(packed + (size_t)2048*b0, w0, w1, n1, from, from == c ? stride_C : 32, to, to == c ? stride_C : 32, ahead, next);
                ask.some();
                if (halved) {
                    if (streamed) t_streamed += 2048;
                    for (int i = 0; i < nt; ++i) {
                        const __m512i h = (__m512i)_mm512_cvtne2ps_pbh(_mm512_load_ps(ac + 32*i + 16), _mm512_load_ps(ac + 32*i));
                        __m512i * half = (__m512i *)((uint16_t *)(c + (size_t)i*stride_C - at) + at);
                        if (streamed) _mm512_stream_si512(half, h); else _mm512_storeu_si512(half, h);
                    }
                } else if (streamed) {
                    t_streamed += 4096;
                    for (int i = 0; i < 32; ++i) {
                        _mm512_stream_ps(c + (size_t)i*stride_C, _mm512_load_ps(ac + 32*i));
                        _mm512_stream_ps(c + (size_t)i*stride_C + 16, _mm512_load_ps(ac + 32*i + 16));
                    }
                } else if (final && !whole) {
                    for (int i = 0; i < nt; ++i) memcpy(c + (size_t)i*stride_C, ac + 32*i, nx*sizeof(float));
                }
            }
        }
        lap(2);
    }
    // n_tokens: as if each had been by all the rows of a thread
    void done(long n_tokens) {
        if (past_caches) _mm_sfence();
        if (past_caches) count_streamed();
        if (prof) iqk_amx_phases_add(IQK_AMX_MUL_PHASES, ticks, 3, n_tokens);
    }
};

inline long plan_rows(long n_rows, const MulPlan & plan) {
    const long n_blk = plan.n_blk < 1 ? 1 : plan.n_blk;
    return ((n_rows + n_blk - 1)/n_blk + 31) & ~31L;
}

// A matrix with more rows than columns gives more values than it takes: for the others, writing is the smaller part, and what comes
// next finds a part of the results in the caches (rhel8-b5504: attn_q_b 71 ms of a batch instead of 114, attn_output_a 110 instead of 103)
inline bool past_the_caches(const float * c, long stride_C, long n_rows, long n_columns) {
    return streams(n_rows >= n_columns) && ((uintptr_t)c | (uintptr_t)stride_C*sizeof(float)) % 64 == 0;
}

// Rows [x0, x1) of nx by the tokens of the lots of 32 named by lots[0 .. n_lots), of ny in all.
void product_by_plan(long x0, long x1, const int * lots, long n_lots, long nx, long ny, long ne00, const char * A, long strideA,
                     const char * B, long strideB, float * C, long stride_C, const MulPlan & plan, int depth) {
    if (x0 >= x1 || n_lots <= 0) return;
    const long rows = plan_rows(x1 - x0, plan);
    PlannedProduct p = { ne00, ny, A, strideA, B, strideB, C, stride_C, plan, depth, past_the_caches(C + x0, stride_C, nx, ne00) };
    p.room(rows);
    for (long xb = x0; xb < x1; xb += rows) {
        for (long k0 = 0; k0 < ne00; k0 += plan.kc) {
            p.weights(xb, (int)(x1 - xb < rows ? x1 - xb : rows), k0);
            for (long l = 0; l < n_lots; ++l) p.tokens(32L*lots[l], l + 1 < n_lots ? 32L*lots[l + 1] : -1);
        }
    }
    p.done(32*n_lots);
}

// The part of a thread, by its rank: rows [x0, x1), and lots [l0, l0 + n_lots) of the order in which the threads take the tokens
struct MulPart {
    long x0, x1, l0, n_lots;
};

MulPart mul_part(long Nx, long Ny, const MulPlan & plan, int rank, int nth) {
    const int parts_x = nth/plan.parts_t;
    long x, nx, t, nt;
    split((Nx + 31)/32, rank%parts_x, parts_x, x, nx);
    split((Ny + 31)/32, rank/parts_x, plan.parts_t, t, nt);
    return { 32*x, 32*(x + nx) < Nx ? 32*(x + nx) : Nx, t, nt };
}

// Threads that take tokens from each other. The parts of a plan are equal, and still the threads of a batch waited 22% of
// attn_q_b for the last one, 36 ms of 2.1 s for 2048 tokens (rhel8-b5497): each result is written to memory, which does not take
// it from all of them at the same speed. So a part is cut into units: a block of rows by k_unit_lots lots of 32 tokens, block after
// block. A thread takes its own from the front, with the weights of the block at hand; one that is done takes some from the
// end of the thread that has most left, and converts the weights for them. So where a pass takes all the columns; for several, see
// below. GGML_AMX_MUL_SHARE=0 in the environment: every thread its part and no more.
constexpr long k_unit_lots  = 2;
constexpr int  k_least_left = 4;   // units: with fewer, their thread is done before another one has converted the weights
std::atomic<int> g_mul_share_forced{-1};

bool mul_share_on() {
    static const bool on = [] { const char * env = getenv("GGML_AMX_MUL_SHARE"); return !(env && env[0] == '0'); }();
    const int forced = g_mul_share_forced.load(std::memory_order_relaxed);
    return forced < 0 ? on : forced != 0;
}

// Where the columns take several passes, the sums of a pass wait in the results, or with the thread, for the next one. What the others
// can take is then the last pass of a block of rows, lot by lot, once the thread has done the passes before it (attn_output_a,
// attn_output_b and the shared expert in bf16: threads busy 80 to 87% of them, 93% of attn_q_b, rhel8-b5504 with every setting on).
// A thread that is done waits for the others to get there: it would only wait for them after the product.
// In a matrix in groups (attn_output_a: 8 times 1024 rows, each group with its own part of the input) the threads of every group
// form a plan of their own; those that are done take from any group.
constexpr int k_last_pass_lots = 12;   // lots of a thread from which on the last pass is shared: some of them have to be left
constexpr int k_weights_lots   = 5;    // converting the weights again takes as long as the products of so many lots

inline long units_of_block(const MulPart & part) { return (part.n_lots + k_unit_lots - 1)/k_unit_lots; }

inline long units_of(const MulPart & part, const MulPlan & plan) {
    if (part.x0 >= part.x1 || part.n_lots <= 0) return 0;
    const long rows = plan_rows(part.x1 - part.x0, plan);
    return (part.x1 - part.x0 + rows - 1)/rows*units_of_block(part);
}

}

namespace {

// How a product is shared out: for each of n_groups groups of rows with their own input a plan of nth/n_groups threads. Thread t is
// in group t%n_groups, as iqk_mul_mat_4d() has it.
struct ShareOut {
    enum { no, units, last_pass } kind = no;
    MulPlan plan;
    int  n_groups = 1, nth_group = 1, n_mat = 1;
    long Nx = 0, Ny = 0, ne00 = 0;

    ShareOut(long Nx, long Ny, long ne00, int nth, int n_groups, int n_mat) : n_groups(n_groups), nth_group(nth/n_groups), n_mat(n_mat), Nx(Nx), Ny(Ny), ne00(ne00) {
        plan = mul_plan(Nx, Ny, ne00, nth_group, nodes_of(nth_group), n_mat);
        // the same answer for all the threads: from the smallest part there is
        const MulPart least = mul_part(Nx, Ny, plan, 0, nth_group);
        if (nth < 2 || !mul_share_on() || mul_mode() < 1 || (double)n_mat*Nx*Ny*ne00/nth_group < 1e8) return;
        if (plan.kc >= ne00 && n_mat == 1 && n_groups == 1) kind = units_of(least, plan) < 2*k_least_left ? no : units;
        else                                                kind = least.x0 >= least.x1 || least.n_lots < k_last_pass_lots ? no : last_pass;
    }
    MulPart part(int thread) const { return mul_part(Nx, Ny, plan, iqk_amx_thread_rank(thread/n_groups, nth_group), nth_group); }
    int  group(int thread) const { return thread%n_groups; }
    int  n_pass() const { return (int)((ne00 + plan.kc - 1)/plan.kc); }
    long rows_of_block(const MulPart & p) const { return plan_rows(p.x1 - p.x0, plan); }
    int  n_blocks(const MulPart & p) const { return p.x0 >= p.x1 || p.n_lots <= 0 ? 0 : (int)((p.x1 - p.x0 + rows_of_block(p) - 1)/rows_of_block(p)); }

    void open(void * slots, int ith) const {
        if (kind == units) iqk_share_open(slots, ith, 0, 0, (uint32_t)units_of(part(ith), plan));
        else               iqk_share_open(slots, ith, 0, 0, 0);   // run b + 1: the last pass of block b
    }
};

thread_local int64_t t_waited = 0;   // iqk_amx_share_waited()

inline void relax(int & turns) {
    for (int i = 0; i < 32; ++i) _mm_pause();
    if (++turns > 100) std::this_thread::yield();   // more threads than cores
}

// The lots of the last passes that others have left, for a thread that is done with its own: take(from, block, first, n) is told
// which. at_hand(from, block): whether the weights it needs are those it had last.
template <typename Take, typename AtHand>
void steal_last_passes(void * slots, const ShareOut & s, int ith, int nth, const AtHand & at_hand, const Take & take) {
    const int n_nodes = nodes_of(nth);
    uint64_t since = 0;
    const auto waited = [&since] { if (since) t_waited += (int64_t)(clock_ns() - since); since = 0; };
    for (int turns = 0;;) {
        // whoever has most left once the weights are paid for; of those with as much, the first one after this thread on the same node
        int  from = -1, most = 1;
        bool to_come = false;
        for (int far = 0; far < n_nodes; ++far) for (int k = far; k < nth; k += n_nodes) {
            const int other = (ith + k)%nth;
            if (other == ith) continue;
            uint32_t run;
            const int left = iqk_share_run_of(slots, other, &run), blocks = s.n_blocks(s.part(other));
            to_come = to_come || (int)run < blocks;
            const int n = left > 0 ? (left - (at_hand(other, (int)run - 1) ? 0 : k_weights_lots))/2 : 0;
            if (n > most) { most = n; from = other; }
        }
        if (from < 0) {
            if (!to_come) {
                waited();
                return;
            }
            if (!since) since = clock_ns();
            relax(turns);
            continue;
        }
        waited();
        turns = 0;
        uint32_t run, first;
        const int n = iqk_share_steal(slots, from, most, &run, &first);
        if (n > 0) take(from, (int)run - 1, (int)first, n);
    }
}

}

void iqk_amx_mul_share_enable(int on) {
    g_mul_share_forced.store(on, std::memory_order_relaxed);
}

int iqk_amx_mul_share_on(void) {
    return mul_share_on();
}

int64_t iqk_amx_share_waited(void) {
    const int64_t ns = t_waited;
    t_waited = 0;
    return ns;
}

bool iqk_amx_mul_share_init(void * slots, int n_groups, long Nx, long Ny, long ne00, int typeA, int ith, int nth) {
    if (nth%n_groups != 0 || !iqk_amx_wanted(typeA, Nx, Ny, ne00)) return false;
    const ShareOut s(Nx, Ny, ne00, nth, n_groups, 1);
    if (s.kind == ShareOut::no) return false;
    s.open(slots, ith);
    return true;
}

void iqk_amx_mul_share_run(void * slots, int steal, int n_groups, long Nx, long Ny, long ne00, const void * A, long strideA, long step_A,
                           const void * B, long strideB, long step_B, float * C, long stride_C, long step_C, int ith, int nth) {
    const ShareOut s(Nx, Ny, ne00, nth, n_groups, 1);
    const MulPlan & plan = s.plan;
    auto & buf = buffers();
    int * lots = (int *)grow(buf.o, (size_t)((Ny + 31)/32)*sizeof(int));
    iqk_amx_token_order(Ny, 32, s.nth_group, lots);
    PlannedProduct p = { ne00, Ny, (const char *)A, strideA, (const char *)B, strideB, C, stride_C, plan,
                         mul_mode() > 1 ? mul_depth(ne00) : 0, (n_groups == 1 || step_C%16 == 0) && past_the_caches(C, stride_C, Nx, ne00) };
    const int  n_pass  = s.n_pass();
    const long k0_last = (n_pass - 1)*plan.kc;
    bool ready = false;
    int  group = 0;
    long n_done = 0;   // lots by a pass and a block
    const auto weights = [&] (int of_group, const MulPart & part, long xb, long k0) {
        if (!ready) {
            const long parts_x = s.nth_group/plan.parts_t;
            p.room(plan_rows(32*(((Nx + 31)/32 + parts_x - 1)/parts_x), plan));   // those of the largest part
            configure_tiles();
            ready = true;
        }
        if (p.xb == xb && p.k0 == k0 && group == of_group) return;
        group = of_group;
        p.A = (const char *)A + group*step_A;
        p.B = (const char *)B + group*step_B;
        p.C = C + group*step_C;
        const long rows = s.rows_of_block(part);
        p.weights(xb, (int)(part.x1 - xb < rows ? part.x1 - xb : rows), k0);
    };
    // end: of the lots that go by the weights at hand; the one after this is most likely the next one here
    const auto tokens = [&] (long lot, long end) {
        p.tokens(32L*lots[lot], lot + 1 < end ? 32L*lots[lot + 1] : -1);
        ++n_done;
    };
    if (s.kind == ShareOut::units) {
        const auto compute = [&] (const MulPart & part, long first, long n) {
            const long rows = s.rows_of_block(part), per_block = units_of_block(part);
            for (long u = first; u < first + n; ++u) {
                weights(0, part, part.x0 + u/per_block*rows, 0);
                for (long l = u%per_block*k_unit_lots, l1 = l + k_unit_lots; l < l1 && l < part.n_lots; ++l) tokens(part.l0 + l, part.l0 + part.n_lots);
            }
        };
        if (!steal) {
            const MulPart mine = s.part(ith);
            uint32_t first;
            for (int n; (n = iqk_share_take(slots, ith, 1, &first)) > 0; ) compute(mine, first, n);
        } else {
            for (;;) {
                // whoever has most left; of those with as much, the first one after this thread on the same node
                int from = -1, most = 0;
                const int n_nodes = nodes_of(nth);
                for (int far = 0; far < n_nodes; ++far) for (int k = far; k < nth; k += n_nodes) {
                    const int other = (ith + k)%nth, left = other == ith ? 0 : iqk_share_left(slots, other);
                    if (left > most) { most = left; from = other; }
                }
                if (most < k_least_left) break;
                const MulPart theirs = s.part(from);
                // half of it at most, all of one block of rows
                uint32_t id, first;
                const int n = iqk_share_steal_within(slots, from, most/2, (int)units_of_block(theirs), &id, &first);
                if (n > 0) compute(theirs, first, n);
            }
        }
    } else if (!steal) {
        const MulPart mine = s.part(ith);
        const long rows = s.rows_of_block(mine);
        for (int b = 0; b < s.n_blocks(mine); ++b) {
            for (long k0 = 0; k0 < k0_last; k0 += plan.kc) {
                weights(s.group(ith), mine, mine.x0 + b*rows, k0);
                for (long l = 0; l < mine.n_lots; ++l) tokens(mine.l0 + l, mine.l0 + mine.n_lots);
            }
            // the sums of all the lots are in the results: whoever comes can go on with them
            iqk_share_open(slots, ith, (uint32_t)b + 1, 0, (uint32_t)mine.n_lots);
            weights(s.group(ith), mine, mine.x0 + b*rows, k0_last);
            uint32_t first;
            while (iqk_share_take(slots, ith, 1, &first) > 0) tokens(mine.l0 + first, mine.l0 + mine.n_lots);
        }
    } else {
        // a thread with the same rows and other tokens needs the weights that this one has at hand
        steal_last_passes(slots, s, ith, nth, [&] (int from, int block) {
                const MulPart theirs = s.part(from);
                return p.k0 == k0_last && p.xb == theirs.x0 + block*s.rows_of_block(theirs) && group == s.group(from);
            }, [&] (int from, int block, int first, int n) {
                const MulPart theirs = s.part(from);
                if (p.prof) p.last = __rdtsc();   // what it waited is no part of the phases
                weights(s.group(from), theirs, theirs.x0 + block*s.rows_of_block(theirs), k0_last);
                for (int l = first; l < first + n; ++l) tokens(theirs.l0 + l, theirs.l0 + first + n);
            });
    }
    if (ready) {
        _tile_release();
        const long n_blk = (plan.n_blk < 1 ? 1 : plan.n_blk)*n_pass;
        p.done((32*n_done + n_blk - 1)/n_blk);
    }
}

static std::atomic<int> g_shared16{-1};

void iqk_amx_shared16_enable(int on) {
    g_shared16.store(on, std::memory_order_relaxed);
}

int iqk_amx_shared16(void) {
    static const bool on = [] { const char * env = getenv("GGML_AMX_SHARED_BF16"); return env && atoi(env) > 0; }();
    const int set = g_shared16.load(std::memory_order_relaxed);
    return (set >= 0 ? set != 0 : on) && iqk_amx_bf16() && iqk_amx_experts() > 0;
}

namespace {

// Two matrices of as many rows, up and gate, by the same tokens. The sums of a block of rows by a lot of 32 tokens stay with a thread
// until all the columns are done; then finish makes the result of both. As in PlannedProduct every sum is made of the same instructions
// in the same order whatever the plan is, and whoever computes it.
struct UpGateProduct {
    long ne00, ny;
    const char * up, * gate; long strideA;
    const char * B; long strideB;
    const ShareOut & s;
    int  depth;
    iqk_amx_up_gate_finish finish;
    void * ctx;

    const int ahead = tiles_ahead();
    int     nu_max = 0;
    char  * w = nullptr, * packed = nullptr;
    float * sums = nullptr;          // of this thread's own lots, 2*nu_max times 32 x 32 for each; of the lot at hand with one pass
    long xb = -1, k0 = -1;           // the weights at hand
    int  nr = 0, nu = 0, nb = 0;
    bool     prof     = iqk_amx_phases_on();
    uint64_t ticks[4] = {}, last = prof ? __rdtsc() : 0;

    void lap(int phase) {
        if (!prof) return;
        const uint64_t t = __rdtsc();
        ticks[phase] += t - last;
        last = t;
    }
    // n_lots: of the thread
    void room(long n_lots) {
        const long parts_x = s.nth_group/s.plan.parts_t, rows = plan_rows(32*(((s.Nx + 31)/32 + parts_x - 1)/parts_x), s.plan);
        const int  nb_max  = (int)(s.plan.kc/32);
        nu_max = (int)(rows/32);
        auto & buf = buffers();
        w      = grow(buf.w, (size_t)2*rows*s.plan.kc*2);
        packed = grow(buf.a, (size_t)2048*nb_max + (size_t)4096*2*nu_max*(s.n_pass() > 1 ? n_lots : 1));
        sums   = (float *)(packed + (size_t)2048*nb_max);
    }
    size_t size_of_lot() const { return s.n_pass() > 1 ? (size_t)2*nu_max*1024 : 0; }
    void weights(const MulPart & part, long xb_, long k0_) {
        if (xb == xb_ && k0 == k0_) return;
        xb = xb_; k0 = k0_;
        const long rows = s.rows_of_block(part);
        nr = (int)(part.x1 - xb < rows ? part.x1 - xb : rows);
        nu = (nr + 31)/32;
        nb = (int)((ne00 - k0 < s.plan.kc ? ne00 - k0 : s.plan.kc)/32);
        // the units of the gate, then those of the up matrix
        const char * const from[2] = { gate, up };
        for (int m = 0; m < 2; ++m) {
            convert_q8_0_r8(from[m] + (size_t)xb*strideA, strideA, nr, 2*nu, (int)(k0/32), nb, w + (size_t)m*2*nu*nb*1024);
        }
        lap(0);
    }
    // the 32 tokens from t on by the weights at hand, on top of the sums at acc if these are not the first columns; next_t, next_acc: the
    // same of those that come after them, or -1
    void tokens(long t, float * acc, long next_t = -1, const float * next_acc = nullptr) {
        const int nt = (int)(ny - t < 32 ? ny - t : 32);
        pack_tokens(B + (size_t)t*strideB + 2*k0, strideB, nt, nb, packed);
        lap(1);
        const int step = depth > 0 && nb > depth + depth/2 ? depth : nb;
        AskAhead ask;
        if (next_t >= 0 && lots_ahead()) {
            const int n = (int)(ny - next_t < 32 ? ny - next_t : 32);
            for (int i = 0; i < n; ++i) ask.add(B + (size_t)(next_t + i)*strideB + 2*k0, nb);
            if (k0 > 0) ask.add((const char *)next_acc, 2*nu*64);
            ask.spread((long)((nb + step - 1)/step)*2*nu);
        }
        for (int b0 = 0; b0 < nb; b0 += step) {
            const int  n1    = nb - b0 < step ? nb - b0 : step;
            const bool final = b0 + n1 == nb;
            for (int u = 0; u < 2*nu; ++u) {
                const char * w0 = w + (size_t)(2*u)*nb*1024 + (size_t)1024*b0;
                const char * w1 = w0 + (size_t)nb*1024;
                float * ac = acc + (size_t)1024*u;
                const char * next = u + 1 < 2*nu ? w1 + (size_t)nb*1024 : final ? w : w + (size_t)1024*(b0 + n1);
                product_packed(packed + (size_t)2048*b0, w0, w1, n1, k0 > 0 || b0 > 0 ? ac : nullptr, 32, ac, 32, ahead, next);
                ask.some();
            }
        }
        lap(2);
        if (k0 + s.plan.kc >= ne00) {
            for (int u = 0; u < nu; ++u) {
                finish(ctx, t, nt, xb + 32*u, nr - 32*u < 32 ? nr - 32*u : 32, acc + (size_t)1024*u, acc + (size_t)1024*(nu + u));
            }
            lap(3);
        }
    }
};

}

void iqk_amx_up_gate16(void * slots, long Nx, long Ny, long ne00, const void * up, const void * gate, long strideA, const void * B, long strideB,
                       int ith, int nth, iqk_amx_up_gate_finish finish, void * ctx) {
    // a group of threads on the same tokens is on one node, and has those that the threads of this node prepared
    const ShareOut s(Nx, Ny, ne00, nth, 1, 2);
    const MulPart mine = s.part(ith);
    const bool shared = slots && s.kind == ShareOut::last_pass;
    const int  n_blocks = s.n_blocks(mine);
    if (!shared && n_blocks == 0) return;
    auto & buf = buffers();
    int * lots = (int *)grow(buf.o, (size_t)((Ny + 31)/32)*sizeof(int));
    iqk_amx_token_order(Ny, 32, nth, lots);
    UpGateProduct p = { ne00, Ny, (const char *)up, (const char *)gate, strideA, (const char *)B, strideB, s, mul_depth(ne00), finish, ctx };
    // A thread that took tokens of a block goes on with their sums while this one is at its next block: every block has a place of its own
    const long blocks_of_sums = shared && n_blocks > 1 ? n_blocks : 1;
    p.room((mine.n_lots > 0 ? mine.n_lots : 1)*blocks_of_sums);
    configure_tiles();
    const long rows = s.rows_of_block(mine), k0_last = (s.n_pass() - 1)*s.plan.kc;
    if (shared) iqk_share_note(slots, ith, p.sums);
    long n_done = 0;
    for (int b = 0; b < n_blocks; ++b) {
        float * const sums = p.sums + (shared ? b*mine.n_lots*p.size_of_lot() : 0);
        for (long k0 = 0; k0 < ne00; k0 += s.plan.kc) {
            if (shared && k0 == k0_last) iqk_share_open(slots, ith, (uint32_t)b + 1, 0, (uint32_t)mine.n_lots);
            p.weights(mine, mine.x0 + b*rows, k0);
            uint32_t l = 0;
            for (long i = 0; shared && k0 == k0_last ? iqk_share_take(slots, ith, 1, &l) > 0 : i < mine.n_lots; ++i) {
                if (!(shared && k0 == k0_last)) l = (uint32_t)i;
                p.tokens(32L*lots[mine.l0 + l], sums + l*p.size_of_lot(), l + 1 < mine.n_lots ? 32L*lots[mine.l0 + l + 1] : -1, sums + (l + 1)*p.size_of_lot());
                ++n_done;
            }
        }
    }
    if (shared) {
        // the sums of the others are where they made them, which they leave alone until all the threads are done
        steal_last_passes(slots, s, ith, nth, [&] (int from, int block) {
                const MulPart theirs = s.part(from);
                return p.k0 == k0_last && p.xb == theirs.x0 + block*s.rows_of_block(theirs);
            }, [&] (int from, int block, int first, int n) {
                const MulPart theirs = s.part(from);
                if (p.prof) p.last = __rdtsc();
                float * sums = s.n_pass() > 1 ? (float *)iqk_share_noted(slots, from) + block*theirs.n_lots*p.size_of_lot() : p.sums;
                p.weights(theirs, theirs.x0 + block*s.rows_of_block(theirs), k0_last);
                for (int l = first; l < first + n; ++l, ++n_done) {
                    p.tokens(32L*lots[theirs.l0 + l], sums + l*p.size_of_lot(), l + 1 < first + n ? 32L*lots[theirs.l0 + l + 1] : -1, sums + (l + 1)*p.size_of_lot());
                }
            });
    }
    _tile_release();
    const long n_blk = (s.plan.n_blk < 1 ? 1 : s.plan.n_blk)*s.n_pass();
    if (p.prof) iqk_amx_phases_add(IQK_AMX_SHARED_PHASES, p.ticks, 4, (32*n_done + n_blk - 1)/n_blk);
}

bool iqk_amx_mul_mat(long Nx, long Ny, long ne00, int typeA, const void * A, long strideA,
                     const void * B, long strideB, float * C, long stride_C, int ith, int nth) {
    if (!iqk_amx_wanted(typeA, Nx, Ny, ne00)) return false;

    if (const int mode = mul_mode(); mode > 0) {
        // a group of threads on the same tokens is on one node, and has those that the threads of this node prepared
        const MulPlan plan = mul_plan(Nx, Ny, ne00, nth, nodes_of(nth));
        const MulPart part = mul_part(Nx, Ny, plan, iqk_amx_thread_rank(ith, nth), nth);
        if (part.x0 >= part.x1 || part.n_lots <= 0) return true;
        auto & buf = buffers();
        int * lots = (int *)grow(buf.o, (size_t)((Ny + 31)/32)*sizeof(int));
        iqk_amx_token_order(Ny, 32, nth, lots);
        configure_tiles();
        product_by_plan(part.x0, part.x1, lots + part.l0, part.n_lots, Nx, Ny, ne00, (const char *)A, strideA, (const char *)B, strideB, C, stride_C, plan,
                        mode > 1 ? mul_depth(ne00) : 0);
        _tile_release();
        return true;
    }

    // The work is cut in units of 32 rows, and when there are few of them for the threads, the tokens are cut
    // too: a thread then has whole units, and at each end of its range a unit for some of the token slices only.
    const long nux    = (Nx + 31)/32;
    const long nchunk = (Ny + 31)/32;
    long nty = nux >= 4L*nth ? 1 : (4L*nth + nux - 1)/nux;
    if (nty > nchunk) nty = nchunk;
    long first, n;
    split(nux*nty, ith, nth, first, n);
    if (n <= 0) return true;
    const long last = first + n;

    configure_tiles();

    auto rows_of   = [Nx] (long u) { return u*32 < Nx ? u*32 : Nx; };
    auto tokens_of = [Ny, nchunk, nty] (long s) { const long t = 32*(nchunk*s/nty); return t < Ny ? t : Ny; };
    auto run = [&] (long u0, long u1, long s0, long s1) {
        product(rows_of(u0), rows_of(u1), tokens_of(s0), tokens_of(s1), ne00,
                (const char *)A, strideA, (const char *)B, strideB, C, stride_C);
    };
    const long u_first = first/nty, s_first = first%nty;
    const long u_last  = last/nty,  s_last  = last%nty;
    if (u_first == u_last) {
        run(u_first, u_first + 1, s_first, s_last);
    } else {
        long u = u_first;
        if (s_first > 0) { run(u, u + 1, s_first, nty); ++u; }
        run(u, u_last, 0, nty);
        if (s_last > 0) run(u_last, u_last + 1, 0, s_last);
    }

    _tile_release();
    return true;
}

void iqk_amx_from_float(const float * x, void * y, int64_t n) {
    to_bf16(x, (uint16_t *)y, n);
}

// ----------------------------------------------------------------------------------------------------------
// The attention of a token of a batch on the rows of its list
//
// A tile product is C[m][n] += sum over k of A[m][2k]*B[k][2n] + A[m][2k+1]*B[k][2n+1], 16 x 32 bf16 values by
// 32 x 16 into 16 x 16 floats. Two of them make the attention:
//   scores[row][query]  = K[row] . Q[query]         A: 16 rows of K, 32 values each
//                                                   B: the same 32 values of 16 query rows, two values per query
//   sum[query][value]   = weight[query][row] * V    A: the weights of 16 query rows for 32 rows of V
//                                                   B: 16 values of these 32 rows, two rows per value
// K and V are the same rows, so one pass over the rows of the list writes both forms; the softmax in between runs
// on 16 query rows at a time.
// ----------------------------------------------------------------------------------------------------------

namespace {

alignas(64) const uint16_t k_pair_lo[32] = {  0, 32,  1, 33,  2, 34,  3, 35,  4, 36,  5, 37,  6, 38,  7, 39,
                                              8, 40,  9, 41, 10, 42, 11, 43, 12, 44, 13, 45, 14, 46, 15, 47 };
alignas(64) const uint16_t k_pair_hi[32] = { 16, 48, 17, 49, 18, 50, 19, 51, 20, 52, 21, 53, 22, 54, 23, 55,
                                             24, 56, 25, 57, 26, 58, 27, 59, 28, 60, 29, 61, 30, 62, 31, 63 };

// exp(x) for x <= 0, the polynomial of v_expf in iqk_utils.h. Below -87 the result would be a denormal: -87 is
// taken, a weight of 1.6e-38 next to the 1 of the row with the largest score.
inline __m512 attn_exp(__m512 x) {
    x = _mm512_max_ps(_mm512_set1_ps(-87.f), x);
    const __m512 r = _mm512_set1_ps(0x1.8p23f);
    const __m512 z = _mm512_fmadd_ps(x, _mm512_set1_ps(0x1.715476p+0f), r);
    const __m512 n = _mm512_sub_ps(z, r);
    const __m512 b = _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.7f7d1cp-20f),
                                      _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.62e4p-1f), x));
    const __m512 u = _mm512_mul_ps(b, b);
    const __m512 j = _mm512_fmadd_ps(
        _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_set1_ps(0x1.0e4020p-7f), b, _mm512_set1_ps(0x1.573e2ep-5f)), u,
                        _mm512_fmadd_ps(_mm512_set1_ps(0x1.555e66p-3f), b, _mm512_set1_ps(0x1.fffdb6p-2f))), u,
        _mm512_fmadd_ps(_mm512_set1_ps(0x1.ffffecp-1f), b, _mm512_set1_ps(1.0f)));
    return _mm512_scalef_ps(j, n);
}

// A row of the cache, nb blocks of 32 f16 values, as bf16
inline void attn_convert(const uint16_t * r, int nb, char * out) {
    for (int c = 0; c < nb; ++c) {
        _mm512_storeu_si512((__m512i *)(out + (size_t)64*c), (__m512i)_mm512_cvtne2ps_pbh(
                _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(r + 32*c + 16))),
                _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(r + 32*c)))));
    }
}

inline void attn_ask_for(const void * row, int nb, bool l1) {
    const char * r = (const char *)row;
    if (l1) for (int o = 0; o < 64*nb; o += 64) _mm_prefetch(r + o, _MM_HINT_T0);
    else    for (int o = 0; o < 64*nb; o += 64) _mm_prefetch(r + o, _MM_HINT_T1);
}

// 32 converted rows as the two products take them:
//   kt: 2*nb tiles, the tile of rows 0-15 for each block, then that of rows 16-31; a tile row is 32 values of a row
//   vt: 2*nb tiles, one per 16 values; tile row p is these 16 values of rows 2p and 2p + 1, two rows per value
__attribute__((noinline))
void attn_row_tiles(const char * const * rows, int nb, char * kt, char * vt) {
    const __m512i lo = _mm512_load_si512((const __m512i *)k_pair_lo);
    const __m512i hi = _mm512_load_si512((const __m512i *)k_pair_hi);
    for (int p = 0; p < 16; ++p) {
        const char * r0 = rows[2*p], * r1 = rows[2*p + 1];
        char * k = kt + (size_t)(p/8)*nb*1024 + (2*p%16)*64;
        char * v = vt + p*64;
        for (int c = 0; c < nb; ++c) {
            const __m512i x0 = _mm512_loadu_si512((const __m512i *)(r0 + (size_t)64*c));
            const __m512i x1 = _mm512_loadu_si512((const __m512i *)(r1 + (size_t)64*c));
            _mm512_storeu_si512((__m512i *)(k + (size_t)c*1024),      x0);
            _mm512_storeu_si512((__m512i *)(k + (size_t)c*1024 + 64), x1);
            _mm512_storeu_si512((__m512i *)(v + (size_t)(2*c)*1024),     _mm512_permutex2var_epi16(x0, lo, x1));
            _mm512_storeu_si512((__m512i *)(v + (size_t)(2*c + 1)*1024), _mm512_permutex2var_epi16(x0, hi, x1));
        }
    }
}

// 16 rows of 16 values of 32 bits, the other way round: out row k is value k of each row
inline void attn_turn16(const char * in, size_t stride, char * out) {
    __m512i r[16], a[16];
    for (int i = 0; i < 16; ++i) r[i] = _mm512_loadu_si512((const __m512i *)(in + i*stride));
    for (int i = 0; i < 8; ++i) {
        a[2*i]     = _mm512_unpacklo_epi32(r[2*i], r[2*i + 1]);
        a[2*i + 1] = _mm512_unpackhi_epi32(r[2*i], r[2*i + 1]);
    }
    for (int i = 0; i < 4; ++i) {
        r[4*i]     = _mm512_unpacklo_epi64(a[4*i],     a[4*i + 2]);
        r[4*i + 1] = _mm512_unpackhi_epi64(a[4*i],     a[4*i + 2]);
        r[4*i + 2] = _mm512_unpacklo_epi64(a[4*i + 1], a[4*i + 3]);
        r[4*i + 3] = _mm512_unpackhi_epi64(a[4*i + 1], a[4*i + 3]);
    }
    // r[4*i + k]: values k, 4 + k, 8 + k and 12 + k of rows 4*i to 4*i + 3, one 128-bit lane each
    for (int k = 0; k < 4; ++k) {
        const __m512i x = _mm512_shuffle_i32x4(r[k],     r[4 + k],  0x88), y = _mm512_shuffle_i32x4(r[k],     r[4 + k],  0xdd);
        const __m512i z = _mm512_shuffle_i32x4(r[8 + k], r[12 + k], 0x88), w = _mm512_shuffle_i32x4(r[8 + k], r[12 + k], 0xdd);
        _mm512_storeu_si512((__m512i *)(out + 64*k),        _mm512_shuffle_i32x4(x, z, 0x88));
        _mm512_storeu_si512((__m512i *)(out + 64*(4 + k)),  _mm512_shuffle_i32x4(y, w, 0x88));
        _mm512_storeu_si512((__m512i *)(out + 64*(8 + k)),  _mm512_shuffle_i32x4(x, z, 0xdd));
        _mm512_storeu_si512((__m512i *)(out + 64*(12 + k)), _mm512_shuffle_i32x4(y, w, 0xdd));
    }
}

// The query rows as tiles: for 16 query rows and each block of 32 values, tile row k is the values 2k and 2k + 1
// of the 16 rows. qb: the rows as bf16, stride bytes apart, their number a multiple of 16; blocks [c0, c1) of them. By shuffles: with one gather per tile row
// the queries were 11% of the attention of a batch (rhel8-b5504).
__attribute__((noinline))
void attn_query_tiles(const char * qb, size_t stride, int D, int nqb, int c0, int c1, char * qt) {
    const int nb = D/32;
    for (int b = 0; b < nqb; ++b) for (int c = c0; c < c1; ++c) {
        attn_turn16(qb + (size_t)16*b*stride + 64*c, stride, qt + ((size_t)b*nb + c)*1024);
    }
}

// The queries of the next token: what the product before the attention wrote, 128 kB a token, lies in memory. All the threads together
// read and write some 120 GB/s in this node, of the 450 that there are, so they are asked for while the thread computes.
struct AttnNextQueries {
    const char * row = nullptr;
    long stride = 0;
    int  left = 0;              // query rows
    int  line = 0, lines = 0;   // the next line of the row at hand, of so many
    int  gap = 0, after = 0;    // where a part of the row is bf16 (iqk_amx_result_pieces): after line `gap` - 1 comes line `after`
    static constexpr int per_step = 4;
    inline void some() {
        for (int i = 0; i < per_step && left > 0; ++i) {
            _mm_prefetch(row + 64*(size_t)line, _MM_HINT_T1);
            if (++line == gap) line = after;
            if (line >= lines) { line = 0; row += stride; --left; }
        }
    }
};

// The products of 32 rows with all the query rows: st[row*stride + query], stride in floats. Meanwhile the n_ahead rows
// of the cache at ahead[] are asked for, one per step, and after them some of the queries of the next token.
__attribute__((noinline))
void attn_scores(const char * kt, const char * qt, int nb, int nqb, float * st, long stride, const uint16_t * const * ahead, int n_ahead, int tiles,
                 AttnNextQueries & queries) {
    const long sb = stride*(long)sizeof(float);
    for (int b = 0; b < nqb; b += 2) {
        const bool   two = b + 1 < nqb;
        const char * q0  = qt + (size_t)b*nb*1024;
        const char * q1  = q0 + (size_t)nb*1024;
        _tile_zero(4);
        _tile_zero(5);
        _tile_zero(6);
        _tile_zero(7);
        for (int c = 0; c < nb; ++c) {
            if (n_ahead > 0) {
                attn_ask_for(*ahead++, nb, false);
                --n_ahead;
            } else if (queries.left > 0) {
                queries.some();
            }
            if (tiles > 0) {   // past the last blocks of these queries come those of the next ones
                ask_for(q0 + (size_t)(c + tiles)*1024, 16);
                if (two) ask_for(q1 + (size_t)(c + tiles)*1024, 16);
                if (c + tiles < nb) {
                    ask_for(kt + (size_t)(c + tiles)*1024, 16);
                    ask_for(kt + (size_t)(nb + c + tiles)*1024, 16);
                }
            }
            _tile_loadd(0, kt + (size_t)c*1024, 64);
            _tile_loadd(1, kt + (size_t)(nb + c)*1024, 64);
            _tile_loadd(2, q0 + (size_t)c*1024, 64);
            _tile_dpbf16ps(4, 0, 2);
            _tile_dpbf16ps(6, 1, 2);
            if (two) {
                _tile_loadd(3, q1 + (size_t)c*1024, 64);
                _tile_dpbf16ps(5, 0, 3);
                _tile_dpbf16ps(7, 1, 3);
            }
        }
        float * s = st + 16*b;
        _tile_stored(4, s, sb);
        _tile_stored(6, s + 16*stride, sb);
        if (two) {
            _tile_stored(5, s + 16, sb);
            _tile_stored(7, s + 16*stride + 16, sb);
        }
    }
}

// The weights exp(score - largest score of the query row) of the first nk rows, rounded to bf16, the other way
// round: pb[query*stride + 2*row], stride in bytes, zero for the rows from nk to 16*ng. S gets their sums.
__attribute__((noinline))
void attn_weights(const float * st, long stride, int nk, int ng, int nqb, const float * M, float * S, char * pb, long pb_stride) {
    for (int g = 0; g < ng; ++g) for (int b = 0; b < nqb; ++b) {
        const __m512 vm  = _mm512_loadu_ps(M + 16*b);
        __m512       sum = _mm512_loadu_ps(S + 16*b);
        __m256i r[16], a[16];
        for (int i = 0; i < 16; ++i) {
            const int row = 16*g + i;
            if (row < nk) {
                const __m512  e = attn_exp(_mm512_sub_ps(_mm512_loadu_ps(st + (size_t)row*stride + 16*b), vm));
                const __m256i h = (__m256i)_mm512_cvtneps_pbh(e);
                // the sum is that of the weights the tiles see
                sum  = _mm512_add_ps(sum, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16)));
                r[i] = h;
            } else {
                r[i] = _mm256_setzero_si256();
            }
        }
        _mm512_storeu_ps(S + 16*b, sum);
        // r[row] holds 16 query rows: turned into 16 query rows of 16 rows each
        for (int i = 0; i < 8; ++i) {
            a[2*i]     = _mm256_unpacklo_epi16(r[2*i], r[2*i + 1]);
            a[2*i + 1] = _mm256_unpackhi_epi16(r[2*i], r[2*i + 1]);
        }
        for (int i = 0; i < 4; ++i) {
            r[4*i]     = _mm256_unpacklo_epi32(a[4*i],     a[4*i + 2]);
            r[4*i + 1] = _mm256_unpackhi_epi32(a[4*i],     a[4*i + 2]);
            r[4*i + 2] = _mm256_unpacklo_epi32(a[4*i + 1], a[4*i + 3]);
            r[4*i + 3] = _mm256_unpackhi_epi32(a[4*i + 1], a[4*i + 3]);
        }
        for (int i = 0; i < 2; ++i) for (int k = 0; k < 4; ++k) {
            a[8*i + 2*k]     = _mm256_unpacklo_epi64(r[8*i + k], r[8*i + 4 + k]);
            a[8*i + 2*k + 1] = _mm256_unpackhi_epi64(r[8*i + k], r[8*i + 4 + k]);
        }
        char * p = pb + (size_t)16*b*pb_stride + 32*g;
        for (int j = 0; j < 8; ++j) {
            _mm256_storeu_si256((__m256i *)(p + (size_t)j*pb_stride),       _mm256_permute2x128_si256(a[j], a[8 + j], 0x20));
            _mm256_storeu_si256((__m256i *)(p + (size_t)(j + 8)*pb_stride), _mm256_permute2x128_si256(a[j], a[8 + j], 0x31));
        }
    }
}

// The sums weight * V over the nkb blocks of 32 rows, each query row multiplied by its factor on the way out. The rows
// at ahead[] are asked for meanwhile, two per step.
__attribute__((noinline))
void attn_values(const char * pb, long pb_stride, const char * vt, int nkb, int nb16, int nq, const float * f,
                 float * out, long stride_out, const uint16_t * const * ahead, int n_ahead, int tiles) {
    alignas(64) float tmp[16*16];
    const int nqb = (nq + 15)/16;
    auto put = [&] (int q0, int d) {
        const int nr = nq - q0 < 16 ? nq - q0 : 16;
        for (int i = 0; i < nr; ++i) {
            float * o = (float *)((char *)out + (size_t)(q0 + i)*stride_out) + 16*d;
            _mm512_storeu_ps(o, _mm512_mul_ps(_mm512_set1_ps(f[q0 + i]), _mm512_load_ps(tmp + 16*i)));
        }
    };
    for (int b = 0; b < nqb; b += 2) {
        const bool   two = b + 1 < nqb;
        const char * p0  = pb + (size_t)16*b*pb_stride;
        const char * p1  = p0 + (size_t)16*pb_stride;
        for (int d = 0; d < nb16; d += 2) {
            for (int i = 0; i < 2 && n_ahead > 0; ++i, --n_ahead) attn_ask_for(*ahead++, nb16/2, false);
            _tile_zero(4);
            _tile_zero(5);
            _tile_zero(6);
            _tile_zero(7);
            for (int kb = 0; kb < nkb; ++kb) {
                const char * v = vt + ((size_t)kb*nb16 + d)*1024;
                if (tiles > 0) {   // after the last rows come the first ones, for the next 32 values
                    const int at = kb + tiles;
                    ask_for(at < nkb ? vt + ((size_t)at*nb16 + d)*1024 : vt + ((size_t)(at - nkb)*nb16 + d + 2)*1024, 32);
                }
                _tile_loadd(0, p0 + 64*kb, pb_stride);
                _tile_loadd(2, v, 64);
                _tile_loadd(3, v + 1024, 64);
                _tile_dpbf16ps(4, 0, 2);
                _tile_dpbf16ps(5, 0, 3);
                if (two) {
                    _tile_loadd(1, p1 + 64*kb, pb_stride);
                    _tile_dpbf16ps(6, 1, 2);
                    _tile_dpbf16ps(7, 1, 3);
                }
            }
            _tile_stored(4, tmp, 64); put(16*b, d);
            _tile_stored(5, tmp, 64); put(16*b, d + 1);
            if (two) {
                _tile_stored(6, tmp, 64); put(16*b + 16, d);
                _tile_stored(7, tmp, 64); put(16*b + 16, d + 1);
            }
        }
    }
}

}

namespace {

// The rows of the cache that one token reads, and where their converted copies are. The tokens of a thread follow each
// other in the text: a token reads most of the window of the one before it, and the indexer picks many of the same
// rows for both. The copies of these rows stay where they are, the others make room for the new rows.
struct AttnRows {
    int               n   = 0;         // rows
    int             * key = nullptr;   // row of the cache, one after the other as the list of the token has them
    int             * at  = nullptr;   // number of its copy
    const uint16_t ** missing = nullptr;   // the rows that are to be converted, in order
    int             * first   = nullptr;   // block of 32 rows -> the first of them
};

}

long iqk_amx_attn_rows(int converted) {
    return (converted ? g_attn_converted : g_attn_listed).load(std::memory_order_relaxed);
}

void iqk_amx_flash_attn_tokens(int D, int nq, int n, int n_tok, const float * q, long stride_q, long token_q,
                               const void * kv, long stride_kv, int n_first, const void * kv_rest, long stride_rest,
                               const int * idx, long token_idx, const uint16_t * mask, long token_mask,
                               const float * sinks, float scale, float * out, long stride_out, long token_out,
                               const struct iqk_fa_rows * rows_fn, int first_token, const struct iqk_fa_more * more) {
    const int nb   = D/32;
    const int nqb  = (nq + 15)/16, nq16 = 16*nqb;
    const int n32  = (n + 31) & ~31;
    const bool keep = attn_reuse();
    const int  tiles = tiles_ahead();
    const bool ask_queries = queries_ahead();
    const int  plain = rows_fn ? rows_fn->plain : 0;   // the values of a query row that are bf16 already

    // the buffers of this thread, all in one piece
    const auto   whole     = [] (size_t bytes) { return (bytes + 63) & ~(size_t)63; };
    const size_t size_ints = whole((size_t)n32*sizeof(int)), size_ptrs = whole((size_t)n32*sizeof(void *));
    const size_t size_plan = 2*size_ints + size_ptrs + whole((size_t)(n32/32 + 1)*sizeof(int));
    const size_t size_row  = (size_t)64*nb;
    const size_t size_q    = (size_t)nq16*D*2;          // the query rows as bf16, then as tiles
    const size_t size_kt   = (size_t)2*nb*1024;         // K of the 32 rows at hand
    const size_t size_vt   = (size_t)(n32/32)*2*nb*1024;
    const size_t size_st   = (size_t)n32*nq16*sizeof(float);
    const size_t size_pb   = (size_t)nq16*n32*2;
    const size_t size_msf  = (size_t)3*nq16*sizeof(float);
    const bool   bf16      = rows_fn && rows_fn->bf16;
    const size_t size_res  = bf16 ? (size_t)nq*D*sizeof(float) : 0;   // the result of a token before it is rounded
    auto & buf = buffers();
    char * mem = grow(buf.f, 2*size_plan + size_ints + (n32 + 1)*size_row + 2*size_q + size_kt + size_vt + size_st + size_pb + size_msf + size_res);
    const auto take = [&mem] (size_t bytes) { char * p = mem; mem += bytes; return p; };
    AttnRows plans[2];
    for (auto & p : plans) {
        p.key     = (int *)take(size_ints);
        p.at      = (int *)take(size_ints);
        p.missing = (const uint16_t **)take(size_ptrs);
        p.first   = (int *)take(size_plan - 2*size_ints - size_ptrs);
    }
    auto unused = (int *)take(size_ints);     // the numbers of the copies that no row of the token has
    int n_unused = n32;
    for (int i = 0; i < n32; ++i) unused[i] = n32 - 1 - i;
    char * copies = take((n32 + 1)*size_row);
    char * zeros  = copies + n32*size_row;    // in the place of a row past the last one
    memset(zeros, 0, size_row);
    auto qb   = (uint16_t *)take(size_q);
    char * qt = take(size_q);
    char * kt = take(size_kt);
    char * vt = take(size_vt);
    auto st   = (float *)take(size_st);
    char * pb = take(size_pb);
    auto M    = (float *)take(size_msf);
    float * S = M + nq16, * f = S + nq16;
    float * res = (float *)take(size_res);

    // What token t reads, given what the token before it did: false if its list names no row
    const auto plan = [&] (int t, const AttnRows & before, AttnRows & now) {
        const int      * it = (const int *)((const char *)idx + (size_t)t*token_idx);
        const uint16_t * mt = mask ? (const uint16_t *)((const char *)mask + (size_t)t*token_mask) : nullptr;
        now.n = 0;
        bool listed = false;
        for (int j = 0; j < n; ++j) {
            if (it[j] < 0) continue;
            listed = true;
            if (mt && mt[it[j]] != 0) continue;
            now.key[now.n++] = it[j];
        }
        // both lists have their rows in rising order; where they do not, a row is only converted again
        int b = 0;
        for (int j = 0; j < now.n; ++j) {
            while (b < before.n && before.key[b] < now.key[j]) unused[n_unused++] = before.at[b++];
            now.at[j] = keep && b < before.n && before.key[b] == now.key[j] ? before.at[b++] : -1;
        }
        while (b < before.n) unused[n_unused++] = before.at[b++];
        int n_missing = 0;
        for (int j = 0; j < now.n; ++j) {
            if (j%32 == 0) now.first[j/32] = n_missing;
            const int r = now.key[j];
            if (now.at[j] < 0) now.missing[n_missing++] = (const uint16_t *)(r < n_first ? (const char *)kv + (size_t)r*stride_kv
                                                                                         : (const char *)kv_rest + (size_t)(r - n_first)*stride_rest);
        }
        now.first[(now.n + 31)/32] = n_missing;
        return listed;
    };

    // what the profile says about the phases: the ticks since the last call go to one of them
    const bool prof = iqk_amx_phases_on();
    uint64_t ticks[7] = {}, last = prof ? __rdtsc() : 0;
    const auto lap = [&] (int phase) {
        if (!prof) return;
        const uint64_t t = __rdtsc();
        ticks[phase] += t - last;
        last = t;
    };

    long n_listed = 0, n_converted = 0;
    const __m512 vscale = _mm512_set1_ps(scale);
    configure_tiles();
    int  cur    = 0;
    bool listed = n_tok > 0 && plan(0, plans[1], plans[0]);
    // whether token t + 1 is this thread's as well
    const auto goes_on = [&] (int t) {
        if (t + 1 >= n_tok && more) n_tok += more->tokens(more->ctx);
        return t + 1 < n_tok;
    };
    lap(0);
    const bool past_caches = bf16 && streams(false) && D%32 == 0 && ((uintptr_t)out | (uintptr_t)token_out | (uintptr_t)(stride_out/2)) % 64 == 0;
    // what is left to do with the result of token t
    const auto finish = [&] (int t, float * r, long stride) {
        if (rows_fn && rows_fn->after) rows_fn->after(rows_fn->ctx_after, first_token + t, r, stride, nq);
        if (!bf16) return;
        char * to = (char *)out + (size_t)t*token_out;
        for (int j = 0; j < nq; ++j) {
            const float * from = (const float *)((const char *)r + (size_t)j*stride);
            uint16_t * row = (uint16_t *)(to + (size_t)j*(stride_out/2));
            if (past_caches) to_bf16_streamed(from, row, D); else to_bf16(from, row, D);
        }
    };
    for (int t = 0; t < n_tok; ++t) {
        AttnRows & now = plans[cur], & next = plans[1 - cur];
        float * out_t = bf16 ? res : (float *)((char *)out + (size_t)t*token_out);
        const long stride_t = bf16 ? (long)D*(long)sizeof(float) : stride_out;
        const int nk = now.n, nkb = (nk + 31)/32;
        n_listed    += nk;
        n_converted += now.first[nkb];
        const char * qh = (const char *)q + (size_t)t*token_q;
        if (rows_fn && rows_fn->before) rows_fn->before(rows_fn->ctx_before, first_token + t, (float *)const_cast<char *>(qh), stride_q, nq);
        if (nk == 0) {
            // a list without rows leaves the result as it is, one whose rows are all masked gives zeros
            if (listed || bf16) for (int j = 0; j < nq; ++j) memset((char *)out_t + (size_t)j*stride_t, 0, D*sizeof(float));
            finish(t, out_t, stride_t);
            listed = goes_on(t) && plan(t + 1, now, next);
            cur = 1 - cur;
            continue;
        }

        // what is bf16 already goes into the tiles from where it is, unless the last tile lacks rows
        const bool from_there = nq16 == nq;
        for (int j = 0; j < nq; ++j) {
            const char * row = qh + (size_t)j*stride_q;
            if (plain > 0 && !from_there) memcpy(qb + (size_t)j*D, row, 2*(size_t)plain);
            to_bf16((const float *)row + plain, qb + (size_t)j*D + plain, D - plain);
        }
        if (nq16 > nq) memset(qb + (size_t)nq*D, 0, (size_t)(nq16 - nq)*D*2);
        if (plain > 0 && from_there) attn_query_tiles(qh, (size_t)stride_q, D, nqb, 0, plain/32, qt);
        attn_query_tiles((const char *)qb, (size_t)2*D, D, nqb, from_there ? plain/32 : 0, nb, qt);
        lap(1);

        for (int b = 0; b < nqb; ++b) {
            _mm512_storeu_ps(M + 16*b, _mm512_set1_ps(-INFINITY));
            _mm512_storeu_ps(S + 16*b, _mm512_setzero_ps());
        }
        AttnNextQueries queries;
        if (ask_queries && t + 1 < n_tok) {
            queries.row    = (const char *)q + (size_t)(t + 1)*token_q;
            queries.stride = stride_q;
            queries.left   = nq;
            queries.lines  = D/16;
            queries.gap    = plain/32;   // of none: a line that is never reached
            queries.after  = plain/16;
        }
        for (int kb = 0; kb < nkb; ++kb) {
            float * s = st + (size_t)32*kb*nq16;
            const int nr = nk - 32*kb < 32 ? nk - 32*kb : 32;
            const char * rows[32];
            int im = now.first[kb];
            const int n_missing = now.first[nkb];
            for (int i = 0; i < 32; ++i) {
                if (i >= nr) { rows[i] = zeros; continue; }
                int & at = now.at[32*kb + i];
                if (at < 0) {
                    at = unused[--n_unused];
                    if (im + 3 < n_missing) attn_ask_for(now.missing[im + 3], nb, true);
                    attn_convert(now.missing[im++], nb, copies + at*size_row);
                }
                rows[i] = copies + at*size_row;
            }
            lap(2);
            attn_row_tiles(rows, nb, kt, vt + (size_t)kb*2*nb*1024);
            lap(3);
            attn_scores(kt, qt, nb, nqb, s, nq16, now.missing + im, kb + 1 < nkb ? now.first[kb + 2] - im : 0, tiles, queries);
            // the scores of the rows that are there, and the largest one of each query row
            for (int b = 0; b < nqb; ++b) {
                __m512 vm = _mm512_loadu_ps(M + 16*b);
                for (int i = 0; i < nr; ++i) {
                    float * si = s + (size_t)i*nq16 + 16*b;
                    const __m512 v = _mm512_mul_ps(vscale, _mm512_loadu_ps(si));
                    _mm512_storeu_ps(si, v);
                    vm = _mm512_max_ps(vm, v);
                }
                _mm512_storeu_ps(M + 16*b, vm);
            }
            lap(4);
        }
        // the copies have done their work for this token: what the next one reads, whose rows come in meanwhile
        listed = goes_on(t) && plan(t + 1, now, next);
        const int n_ahead = t + 1 < n_tok ? next.first[(next.n + 31)/32] : 0;
        lap(0);
        attn_weights(st, nq16, nk, 2*nkb, nqb, M, S, pb, 64L*nkb);
        attn_factors(nq, M, S, sinks, f);
        lap(5);
        attn_values(pb, 64L*nkb, vt, nkb, 2*nb, nq, f, out_t, stride_t, next.missing, n_ahead, tiles);
        finish(t, out_t, stride_t);
        lap(6);
        cur = 1 - cur;
    }
    _tile_release();
    if (past_caches) {
        _mm_sfence();
        t_streamed += (long long)n_tok*nq*D*2;
        count_streamed();
    }
    count_rows(n_listed, n_converted);
    if (prof) iqk_amx_phases_add(IQK_AMX_ATTN_PHASES, ticks, 7, n_tok);
}

void iqk_amx_flash_attn(int D, int nq, int n, const float * q, long stride_q, const void * kv, long stride_kv,
                        const int * idx, const uint16_t * mask, const float * sinks, float scale,
                        float * out, long stride_out) {
    iqk_amx_flash_attn_tokens(D, nq, n, 1, q, stride_q, 0, kv, stride_kv, INT32_MAX, nullptr, 0, idx, 0, mask, 0, sinks, scale, out, stride_out, 0, nullptr, 0, nullptr);
}

// ----------------------------------------------------------------------------------------------------------
// The scores of the indexer, see iqk_amx.h
//
//   dots[row][head] = K[row] . Q[head]         A: 16 rows of keys, 32 values each
//                                              B: the same 32 values of 16 heads, two values per head
// with K = K1 + K2 and Q = Q1 + Q2 + the rest: K2.Q1 + K1.Q1 + K1.Q2, added up in the same tiles, or K1.Q1 alone.
// ----------------------------------------------------------------------------------------------------------

namespace {

// 32 values of 16 heads, one head after the other, as a tile with two values of a head side by side
inline void indexer_query_tile(const uint16_t * b, char * out) {
    for (int i = 0; i < 16; ++i) {
        for (int h = 0; h < 16; ++h) memcpy(out + 64*i + 4*h, b + 32*h + 2*i, 4);
    }
}

// the sums of the values of 16 registers, in one
inline __m512 indexer_hsum16(const __m512 * v) {
    __m512 t[8], u[4];
    for (int i = 0; i < 8; ++i) {
        t[i] = _mm512_add_ps(_mm512_unpacklo_ps(v[2*i], v[2*i + 1]), _mm512_unpackhi_ps(v[2*i], v[2*i + 1]));
    }
    for (int i = 0; i < 4; ++i) {
        const __m512d a = _mm512_castps_pd(t[2*i]), b = _mm512_castps_pd(t[2*i + 1]);
        u[i] = _mm512_add_ps(_mm512_castpd_ps(_mm512_unpacklo_pd(a, b)), _mm512_castpd_ps(_mm512_unpackhi_pd(a, b)));
    }
    // the 128-bit lanes of u[i] are to be added up, those of the 4 registers side by side
    const __m512 x = _mm512_add_ps(_mm512_shuffle_f32x4(u[0], u[1], 0x88), _mm512_shuffle_f32x4(u[0], u[1], 0xdd));
    const __m512 y = _mm512_add_ps(_mm512_shuffle_f32x4(u[2], u[3], 0x88), _mm512_shuffle_f32x4(u[2], u[3], 0xdd));
    return _mm512_add_ps(_mm512_shuffle_f32x4(x, y, 0x88), _mm512_shuffle_f32x4(x, y, 0xdd));
}

// 32 rows by 32 heads. k1, k2: the two parts of the keys, rows of d bf16. q1, q2: the two parts of the query, each
// two panels of 16 heads. c: 32 x 32 results
__attribute__((noinline))
void indexer_dots(int d, const char * k1, const char * k2, const char * q1, const char * q2, float * c, int tiles) {
    const long   ks = 2L*d;                  // bytes of a row of keys
    const size_t qp = (size_t)32*d;          // bytes of a panel of 16 heads
    _tile_zero(4);
    _tile_zero(5);
    _tile_zero(6);
    _tile_zero(7);
    for (int ib = 0; ib < d/32; ++ib) {
        const size_t kb = (size_t)64*ib, qb = (size_t)1024*ib;
        if (tiles > 0) {
            const size_t at = qb + (size_t)1024*tiles;
            ask_for(q1 + at, 16);
            ask_for(q1 + qp + at, 16);
            ask_for(q2 + at, 16);
            ask_for(q2 + qp + at, 16);
        }
        _tile_loadd(0, k2 + kb, ks);
        _tile_loadd(1, k2 + 16*ks + kb, ks);
        _tile_loadd(2, q1 + qb, 64);
        _tile_loadd(3, q1 + qp + qb, 64);
        _tile_dpbf16ps(4, 0, 2);
        _tile_dpbf16ps(5, 0, 3);
        _tile_dpbf16ps(6, 1, 2);
        _tile_dpbf16ps(7, 1, 3);
        _tile_loadd(0, k1 + kb, ks);
        _tile_loadd(1, k1 + 16*ks + kb, ks);
        _tile_dpbf16ps(4, 0, 2);
        _tile_dpbf16ps(5, 0, 3);
        _tile_dpbf16ps(6, 1, 2);
        _tile_dpbf16ps(7, 1, 3);
        _tile_loadd(2, q2 + qb, 64);
        _tile_loadd(3, q2 + qp + qb, 64);
        _tile_dpbf16ps(4, 0, 2);
        _tile_dpbf16ps(5, 0, 3);
        _tile_dpbf16ps(6, 1, 2);
        _tile_dpbf16ps(7, 1, 3);
    }
    _tile_stored(4, c, 128);
    _tile_stored(5, c + 16, 128);
    _tile_stored(6, c + 16*32, 128);
    _tile_stored(7, c + 16*32 + 16, 128);
}

// the same with the first product alone
__attribute__((noinline))
void indexer_dots_rough(int d, const char * k1, const char * q1, float * c, int tiles) {
    const long   ks = 2L*d;
    const size_t qp = (size_t)32*d;
    _tile_zero(4);
    _tile_zero(5);
    _tile_zero(6);
    _tile_zero(7);
    for (int ib = 0; ib < d/32; ++ib) {
        const size_t kb = (size_t)64*ib, qb = (size_t)1024*ib;
        if (tiles > 0) {
            ask_for(q1 + qb + (size_t)1024*tiles, 16);
            ask_for(q1 + qp + qb + (size_t)1024*tiles, 16);
        }
        _tile_loadd(0, k1 + kb, ks);
        _tile_loadd(1, k1 + 16*ks + kb, ks);
        _tile_loadd(2, q1 + qb, 64);
        _tile_loadd(3, q1 + qp + qb, 64);
        _tile_dpbf16ps(4, 0, 2);
        _tile_dpbf16ps(5, 0, 3);
        _tile_dpbf16ps(6, 1, 2);
        _tile_dpbf16ps(7, 1, 3);
    }
    _tile_stored(4, c, 128);
    _tile_stored(5, c + 16, 128);
    _tile_stored(6, c + 16*32, 128);
    _tile_stored(7, c + 16*32 + 16, 128);
}

}

void iqk_amx_indexer_query_norms(int d, int n_head, const float * q, long stride, double * q1, double * rest) {
    for (int h = 0; h < n_head; ++h) {
        const float * x = (const float *)((const char *)q + (size_t)h*stride);
        __m512d s1 = _mm512_setzero_pd(), s2 = s1;
        for (int i = 0; i < d; i += 16) {
            // the first part as iqk_amx_indexer_query makes it. What is left is exact in fp32, and its square in fp64.
            const __m512 v  = _mm512_loadu_ps(x + i);
            const __m512 v1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32((__m256i)_mm512_cvtneps_pbh(v)), 16));
            const __m512 v2 = _mm512_sub_ps(v, v1);
            const __m512d a = _mm512_cvtps_pd(_mm512_castps512_ps256(v1)), b = _mm512_cvtps_pd(_mm512_extractf32x8_ps(v1, 1));
            const __m512d e = _mm512_cvtps_pd(_mm512_castps512_ps256(v2)), f = _mm512_cvtps_pd(_mm512_extractf32x8_ps(v2, 1));
            s1 = _mm512_fmadd_pd(b, b, _mm512_fmadd_pd(a, a, s1));
            s2 = _mm512_fmadd_pd(f, f, _mm512_fmadd_pd(e, e, s2));
        }
        q1[h]   = _mm_cvtsd_f64(_mm_sqrt_pd(_mm_set1_pd(_mm512_reduce_add_pd(s1))));
        rest[h] = _mm_cvtsd_f64(_mm_sqrt_pd(_mm_set1_pd(_mm512_reduce_add_pd(s2))));
    }
}

void iqk_amx_tiles_begin(void) {
    configure_tiles();
}

void iqk_amx_tiles_end(void) {
    _tile_release();
}

void iqk_amx_indexer_query(int d, int n_head, const float * q, long stride, void * out) {
    const int    np = 2*((n_head + 31)/32);       // panels of 16 heads
    const size_t qp = (size_t)32*d;
    char * o1 = (char *)out;                      // the first part, then the second
    char * o2 = o1 + np*qp;
    uint16_t b1[16*32], b2[16*32];
    for (int p = 0; p < np; ++p) {
        for (int i = 0; i < d; i += 32) {
            for (int h = 0; h < 16; ++h) {
                if (16*p + h >= n_head) {
                    memset(b1 + 32*h, 0, 64);
                    memset(b2 + 32*h, 0, 64);
                    continue;
                }
                const float * x = (const float *)((const char *)q + (size_t)(16*p + h)*stride) + i;
                for (int j = 0; j < 32; j += 16) {
                    const __m512  v  = _mm512_loadu_ps(x + j);
                    const __m256i h1 = (__m256i)_mm512_cvtneps_pbh(v);
                    const __m512  r  = _mm512_sub_ps(v, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h1), 16)));
                    _mm256_storeu_si256((__m256i *)(b1 + 32*h + j), h1);
                    _mm256_storeu_si256((__m256i *)(b2 + 32*h + j), (__m256i)_mm512_cvtneps_pbh(r));
                }
            }
            indexer_query_tile(b1, o1 + p*qp + (size_t)32*i);
            indexer_query_tile(b2, o2 + p*qp + (size_t)32*i);
        }
    }
}

void iqk_amx_indexer_keys(int d, const uint16_t * const * rows, void * out, float * norm, float * norm2, int parts, const uint16_t * const * next) {
    // The upper 16 bits of a float are a bf16 value, its first 7 bits after the point. An f16 value has 10 of them,
    // so what is left over has 3 bits at most and is a bf16 value too: the split loses nothing. The first part is the nearest
    // bf16 value, for the second one to be small: half a unit of its last place is added before the lower bits are cut off.
    alignas(64) uint16_t upper[32];
    for (int i = 0; i < 32; ++i) upper[i] = (uint16_t)(2*i + 1);
    const __m512i up   = _mm512_load_si512((const __m512i *)upper);
    const __m512i mask = _mm512_set1_epi32((int)0xffff0000u), half = _mm512_set1_epi32(0x8000);
    char * o1 = (char *)out, * o2 = o1 + (size_t)64*d;
    const auto root = [] (__m512 a, __m512 b) {
        return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(_mm512_reduce_add_ps(_mm512_add_ps(a, b)))));
    };
    for (int r = 0; r < 32; ++r) {
        const uint16_t * x = rows[r];
        if (next) for (int i = 0; i < d; i += 32) _mm_prefetch((const char *)(next[r] + i), _MM_HINT_T1);
        __m512 n0 = _mm512_setzero_ps(), n1 = _mm512_setzero_ps(), m0 = n0, m1 = n0;
        for (int i = 0; i < d; i += 32) {
            const __m512 a  = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(x + i)));
            const __m512 b  = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(x + i + 16)));
            const __m512 a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_add_epi32(_mm512_castps_si512(a), half), mask));
            const __m512 b1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_add_epi32(_mm512_castps_si512(b), half), mask));
            const __m512 a2 = _mm512_sub_ps(a, a1);
            const __m512 b2 = _mm512_sub_ps(b, b1);
            _mm512_storeu_si512((__m512i *)(o1 + 2*i), _mm512_permutex2var_epi16(_mm512_castps_si512(a1), up, _mm512_castps_si512(b1)));
            if (parts > 1) _mm512_storeu_si512((__m512i *)(o2 + 2*i), _mm512_permutex2var_epi16(_mm512_castps_si512(a2), up, _mm512_castps_si512(b2)));
            n0 = _mm512_fmadd_ps(a, a, n0);
            n1 = _mm512_fmadd_ps(b, b, n1);
            m0 = _mm512_fmadd_ps(a2, a2, m0);
            m1 = _mm512_fmadd_ps(b2, b2, m1);
        }
        norm[r] = root(n0, n1);
        if (norm2) norm2[r] = root(m0, m1);
        o1 += (size_t)2*d;
        o2 += (size_t)2*d;
    }
}

// The dots of 32 rows with 32 heads turned into a part of the scores
static inline void indexer_take_up(const float * c, const float * w, float * score) {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 w0 = _mm512_loadu_ps(w);
    const __m512 w1 = _mm512_loadu_ps(w + 16);
    for (int g = 0; g < 2; ++g) {
        __m512 v[16];
        for (int r = 0; r < 16; ++r) {
            const float * cr = c + (size_t)32*(16*g + r);
            v[r] = _mm512_fmadd_ps(_mm512_max_ps(_mm512_load_ps(cr + 16), zero), w1,
                                   _mm512_mul_ps(_mm512_max_ps(_mm512_load_ps(cr), zero), w0));
        }
        _mm512_storeu_ps(score + 16*g, _mm512_add_ps(_mm512_loadu_ps(score + 16*g), indexer_hsum16(v)));
    }
}

// The first product alone, the other way round: the heads are the rows of the tiles, and the results of a head for 16 rows of keys lie
// side by side. The query is taken as it is, and the scores add up head after head without a shuffle.
//
//   dots[head][row] = Q1[head] . K1[row]       A: 16 heads, 32 values each
//                                              B: the same 32 values of 16 rows of keys, two values per row
namespace {

// 16 rows of 16 pairs of values each: out gets the first pair of every row, then the second one of every row, ...
inline void indexer_pairs(const __m512i * r, char * out) {
    __m512i t[16], u[16];
    for (int i = 0; i < 16; i += 2) {
        t[i]     = _mm512_unpacklo_epi32(r[i], r[i + 1]);
        t[i + 1] = _mm512_unpackhi_epi32(r[i], r[i + 1]);
    }
    for (int i = 0; i < 16; i += 4) {
        u[i]     = _mm512_unpacklo_epi64(t[i],     t[i + 2]);
        u[i + 1] = _mm512_unpackhi_epi64(t[i],     t[i + 2]);
        u[i + 2] = _mm512_unpacklo_epi64(t[i + 1], t[i + 3]);
        u[i + 3] = _mm512_unpackhi_epi64(t[i + 1], t[i + 3]);
    }
    // u[4g + e] holds, in its 128-bit lane L, the pairs 4L + e of the rows 4g .. 4g + 3
    for (int e = 0; e < 4; ++e) {
        const __m512i lo_a = _mm512_shuffle_i32x4(u[e],     u[4 + e],  0x88);
        const __m512i hi_a = _mm512_shuffle_i32x4(u[e],     u[4 + e],  0xdd);
        const __m512i lo_b = _mm512_shuffle_i32x4(u[8 + e], u[12 + e], 0x88);
        const __m512i hi_b = _mm512_shuffle_i32x4(u[8 + e], u[12 + e], 0xdd);
        _mm512_storeu_si512((__m512i *)(out + 64*(e +  0)), _mm512_shuffle_i32x4(lo_a, lo_b, 0x88));
        _mm512_storeu_si512((__m512i *)(out + 64*(e +  8)), _mm512_shuffle_i32x4(lo_a, lo_b, 0xdd));
        _mm512_storeu_si512((__m512i *)(out + 64*(e +  4)), _mm512_shuffle_i32x4(hi_a, hi_b, 0x88));
        _mm512_storeu_si512((__m512i *)(out + 64*(e + 12)), _mm512_shuffle_i32x4(hi_a, hi_b, 0xdd));
    }
}

// 32 heads by 32 rows of keys. q1: the heads, rows of d bf16 values. k1: two panels of 16 rows of keys. c: 32 x 32 results
__attribute__((noinline))
void indexer_dots_heads(int d, const char * q1, const char * k1, float * c) {
    const long   qs = 2L*d;                  // bytes of a head
    const size_t kp = (size_t)32*d;          // bytes of a panel of 16 rows of keys
    _tile_zero(4);
    _tile_zero(5);
    _tile_zero(6);
    _tile_zero(7);
    for (int ib = 0; ib < d/32; ++ib) {
        _tile_loadd(0, q1 + (size_t)64*ib, qs);
        _tile_loadd(1, q1 + 16*qs + (size_t)64*ib, qs);
        _tile_loadd(2, k1 + (size_t)1024*ib, 64);
        _tile_loadd(3, k1 + kp + (size_t)1024*ib, 64);
        _tile_dpbf16ps(4, 0, 2);
        _tile_dpbf16ps(5, 0, 3);
        _tile_dpbf16ps(6, 1, 2);
        _tile_dpbf16ps(7, 1, 3);
    }
    _tile_stored(4, c, 128);
    _tile_stored(5, c + 16, 128);
    _tile_stored(6, c + 16*32, 128);
    _tile_stored(7, c + 16*32 + 16, 128);
}

// The dots of 32 heads with 32 rows turned into a part of the scores
IQK_AMX_INLINE void indexer_take_up_heads(const float * c, const float * w, float * score) {
    const __m512 zero = _mm512_setzero_ps();
    __m512 s[4], t[4];
    for (int i = 0; i < 4; ++i) s[i] = t[i] = zero;
    for (int h = 0; h < 32; h += 4) {
        for (int i = 0; i < 4; ++i) {
            const __m512 wh = _mm512_set1_ps(w[h + i]);
            s[i] = _mm512_fmadd_ps(_mm512_max_ps(_mm512_load_ps(c + (size_t)32*(h + i)),      zero), wh, s[i]);
            t[i] = _mm512_fmadd_ps(_mm512_max_ps(_mm512_load_ps(c + (size_t)32*(h + i) + 16), zero), wh, t[i]);
        }
    }
    _mm512_storeu_ps(score,      _mm512_add_ps(_mm512_loadu_ps(score),      _mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3]))));
    _mm512_storeu_ps(score + 16, _mm512_add_ps(_mm512_loadu_ps(score + 16), _mm512_add_ps(_mm512_add_ps(t[0], t[1]), _mm512_add_ps(t[2], t[3]))));
}

}

void iqk_amx_indexer_query_heads(int d, int n_head, const float * q, long stride, void * out) {
    const int nh = (n_head + 31) & ~31;
    for (int h = 0; h < nh; ++h) {
        char * o = (char *)out + (size_t)2*d*h;
        if (h < n_head) to_bf16((const float *)((const char *)q + (size_t)h*stride), (uint16_t *)o, d);
        else            memset(o, 0, (size_t)2*d);
    }
}

void iqk_amx_indexer_keys_pairs(int d, const uint16_t * const * rows, void * out, float * norm, float * norm2) {
    // the first parts and the norms, as iqk_amx_indexer_keys makes them
    alignas(64) uint16_t upper[32];
    for (int i = 0; i < 32; ++i) upper[i] = (uint16_t)(2*i + 1);
    const __m512i up   = _mm512_load_si512((const __m512i *)upper);
    const __m512i mask = _mm512_set1_epi32((int)0xffff0000u), half = _mm512_set1_epi32(0x8000);
    for (int r0 = 0; r0 < 32; r0 += 16) {
        __m512 n0[16], n1[16], m0[16], m1[16];
        for (int r = 0; r < 16; ++r) n0[r] = n1[r] = m0[r] = m1[r] = _mm512_setzero_ps();
        char * o = (char *)out + (size_t)32*d*(r0/16);
        for (int i = 0; i < d; i += 32) {
            __m512i first[16];
            for (int r = 0; r < 16; ++r) {
                const uint16_t * x = rows[r0 + r];
                const __m512 a  = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(x + i)));
                const __m512 b  = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(x + i + 16)));
                const __m512 a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_add_epi32(_mm512_castps_si512(a), half), mask));
                const __m512 b1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_add_epi32(_mm512_castps_si512(b), half), mask));
                const __m512 a2 = _mm512_sub_ps(a, a1);
                const __m512 b2 = _mm512_sub_ps(b, b1);
                first[r] = _mm512_permutex2var_epi16(_mm512_castps_si512(a1), up, _mm512_castps_si512(b1));
                n0[r] = _mm512_fmadd_ps(a, a, n0[r]);
                n1[r] = _mm512_fmadd_ps(b, b, n1[r]);
                m0[r] = _mm512_fmadd_ps(a2, a2, m0[r]);
                m1[r] = _mm512_fmadd_ps(b2, b2, m1[r]);
            }
            indexer_pairs(first, o + (size_t)32*i);
        }
        for (int r = 0; r < 16; ++r) {
            norm [r0 + r] = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(_mm512_reduce_add_ps(_mm512_add_ps(n0[r], n1[r])))));
            norm2[r0 + r] = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(_mm512_reduce_add_ps(_mm512_add_ps(m0[r], m1[r])))));
        }
    }
}

void iqk_amx_indexer_scores_heads(int d, int n_head, int n_unit, const void * keys, int n_tok, const void * const * query, const float * const * w,
        const uint8_t * wanted, float * const * score) {
    const int nc = (n_head + 31)/32;
    alignas(64) float c[32*32];
    for (int t = 0; t < n_tok; ++t) for (int ic = 0; ic < nc; ++ic) {
        for (int u = 0; u < n_unit; ++u) {
            if (!(wanted[t] >> u & 1)) continue;
            indexer_dots_heads(d, (const char *)query[t] + (size_t)64*d*ic, (const char *)keys + (size_t)64*d*u, c);
            indexer_take_up_heads(c, w[t] + 32*ic, score[t] + 32*u);
        }
    }
}

void iqk_amx_indexer_scores(int d, int n_head, const void * keys, int n_tok, const void * const * query, const float * const * w, float * const * score,
        int rough) {
    const int    nc = (n_head + 31)/32, n = n_tok*nc, ahead = indexer_ahead(), tiles = tiles_ahead();
    const size_t qp = (size_t)32*d;
    const char * k1 = (const char *)keys, * k2 = k1 + (size_t)64*d;
    alignas(64) float c[k_indexer_ahead_max + 1][32*32];
    for (int i = 0; i < n + ahead; ++i) {
        if (i < n) {
            const int t = i/nc, ic = i%nc;
            const char * q1 = (const char *)query[t], * q2 = q1 + 2*nc*qp;
            if (rough) indexer_dots_rough(d, k1, q1 + 2*ic*qp, c[i%(ahead + 1)], tiles);
            else       indexer_dots(d, k1, k2, q1 + 2*ic*qp, q2 + 2*ic*qp, c[i%(ahead + 1)], tiles);
        }
        const int j = i - ahead;
        if (j >= 0) indexer_take_up(c[j%(ahead + 1)], w[j/nc] + 32*(j%nc), score[j/nc]);
    }
}

// ----------------------------------------------------------------------------------------------------------
// The experts, see iqk_amx.h
//
//   sums[token][row] = sum over 32 values of y[token] * w[row]     A: 16 tokens, 32 bytes each
//                                                                  B: the 32 values of 16 rows, 4 values per row
// The weights of 16 rows, block after block: 16 scales, then the 8 rows of 64 bytes of B (as a block_q8_0_r16, which
// the usual kernels convert the weights to, but with signed values or with 12 added).
// The tokens: the A of every block (512 bytes), then the 16 scales of every block, then its 16 d_y*sum(y).
// ----------------------------------------------------------------------------------------------------------

namespace {

constexpr int k_x_block  = 576;   // bytes of a block of 16 rows of weights: 16 floats and 512 bytes

inline void experts_tiles(int n_tok) {
    TileConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.palette = 1;
    for (int i = 0; i < 2; ++i) {
        cfg.rows[i]     = n_tok; cfg.colsb[i]     = 64;   // sums
        cfg.rows[6 + i] = n_tok; cfg.colsb[6 + i] = 64;
        cfg.rows[2 + i] = n_tok; cfg.colsb[2 + i] = 32;   // tokens
        cfg.rows[4 + i] = 8;     cfg.colsb[4 + i] = 64;   // weights
    }
    _tile_loadconfig(&cfg);
}

// 16 rows by NT tokens over the blocks [b0, b1). acc: [NT][16], added to. offset: acc_y too, in accy.
// AHEAD: the blocks between a tile product and the use of its sums, a power of two. A result takes some 100 cycles to come
// out of the tiles and through the memory, and what waits for it fills the queues of the core meanwhile.
#define IQK_AMX_UNROLL _Pragma("GCC unroll 16")   // the loops over the tokens whole: their sums stay in registers

template <int NT>
inline void experts_offset_sums(int b0, int b1, const char * w, const float * my, float * accy) {
    __m512 a[NT];
    IQK_AMX_UNROLL
    for (int t = 0; t < NT; ++t) a[t] = _mm512_loadu_ps(accy + 16*t);
    for (int j = b0; j < b1; ++j) {
        const __m512 dw = _mm512_loadu_ps((const float *)(w + (size_t)k_x_block*j));
        IQK_AMX_UNROLL
        for (int t = 0; t < NT; ++t) a[t] = _mm512_fmadd_ps(dw, _mm512_set1_ps(my[16*j + t]), a[t]);
    }
    IQK_AMX_UNROLL
    for (int t = 0; t < NT; ++t) _mm512_storeu_ps(accy + 16*t, a[t]);
}

template <int NT>
IQK_AMX_INLINE void experts_add_block(const int32_t * sums, const char * w, const float * dy, __m512 * a) {
    const __m512 dw = _mm512_loadu_ps((const float *)w);
    IQK_AMX_UNROLL
    for (int t = 0; t < NT; ++t) {
        a[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512((const __m512i *)(sums + 16*t))), _mm512_mul_ps(dw, _mm512_set1_ps(dy[t])), a[t]);
    }
}

template <int NT, bool offset, int AHEAD>
__attribute__((noinline))
void experts_16rows(int b0, int b1, const char * w, const char * y, const float * dy, const float * my, float * acc, float * accy, int tiles) {
    alignas(64) int32_t sums[2*AHEAD][256];
    __m512 a[NT];
    IQK_AMX_UNROLL
    for (int t = 0; t < NT; ++t) a[t] = _mm512_loadu_ps(acc + 16*t);
    for (int i = b0; i < b1 + AHEAD; ++i) {
        if (i < b1) {
            const char * wi = w + (size_t)k_x_block*i + 64;
            const char * yi = y + (size_t)512*i;
            if (tiles > 0) {
                ask_for(wi - 64 + (size_t)k_x_block*tiles, k_x_block/64);
                ask_for(yi + (size_t)512*tiles, 8);
            }
            // two sets of tiles in turn, so that a block does not wait for the one before it
            if (i & 1) {
                _tile_zero(1);
                _tile_loadd(3, yi, 32);
                _tile_loadd(5, wi, 64);
                if (offset) _tile_dpbsud(1, 3, 5); else _tile_dpbssd(1, 3, 5);
                _tile_stored(1, sums[i%(2*AHEAD)], 64);
            } else {
                _tile_zero(0);
                _tile_loadd(2, yi, 32);
                _tile_loadd(4, wi, 64);
                if (offset) _tile_dpbsud(0, 2, 4); else _tile_dpbssd(0, 2, 4);
                _tile_stored(0, sums[i%(2*AHEAD)], 64);
            }
        }
        const int j = i - AHEAD;
        if (j >= b0) experts_add_block<NT>(sums[j%(2*AHEAD)], w + (size_t)k_x_block*j, dy + 16*j, a);
    }
    IQK_AMX_UNROLL
    for (int t = 0; t < NT; ++t) _mm512_storeu_ps(acc + 16*t, a[t]);
    if (offset) experts_offset_sums<NT>(b0, b1, w, my, accy);
}

// The same for 32 rows: the tokens of a block are loaded once for both groups of 16, and the sums of 4 blocks are added up
// while the tiles are at the next 4. w1, acc1, accy1: those of the second group.
template <int NT, bool offset>
__attribute__((noinline))
void experts_32rows(int b0, int b1, const char * w, const char * w1, const char * y, const float * dy, const float * my,
                    float * acc, float * acc1, float * accy, float * accy1, int tiles) {
    constexpr int RUN = 4;
    alignas(64) int32_t sums[2][2][RUN][256];
    const auto add = [&] (int r0, int r1, const int32_t (*from)[256], const char * wg, float * to) {
        __m512 a[NT];
        IQK_AMX_UNROLL
        for (int t = 0; t < NT; ++t) a[t] = _mm512_loadu_ps(to + 16*t);
        for (int j = r0; j < r1; ++j) experts_add_block<NT>(from[j - r0], wg + (size_t)k_x_block*j, dy + 16*j, a);
        IQK_AMX_UNROLL
        for (int t = 0; t < NT; ++t) _mm512_storeu_ps(to + 16*t, a[t]);
    };
    int turn = 0, r0 = b0;
    for (; r0 < b1; r0 += RUN, turn ^= 1) {
        const int r1 = b1 - r0 < RUN ? b1 : r0 + RUN;
        for (int i = r0; i < r1; ++i) {
            const size_t at = (size_t)k_x_block*i + 64;
            int32_t * s0 = sums[turn][0][i - r0], * s1 = sums[turn][1][i - r0];
            if (tiles > 0) {
                const size_t later = at - 64 + (size_t)k_x_block*tiles;
                ask_for(w  + later, k_x_block/64);
                ask_for(w1 + later, k_x_block/64);
                ask_for(y + (size_t)512*(i + tiles), 8);
            }
            if (i & 1) {
                _tile_loadd(3, y + (size_t)512*i, 32);
                _tile_zero(6);
                _tile_zero(7);
                _tile_loadd(4, w  + at, 64);
                if (offset) _tile_dpbsud(6, 3, 4); else _tile_dpbssd(6, 3, 4);
                _tile_loadd(5, w1 + at, 64);
                if (offset) _tile_dpbsud(7, 3, 5); else _tile_dpbssd(7, 3, 5);
                _tile_stored(6, s0, 64);
                _tile_stored(7, s1, 64);
            } else {
                _tile_loadd(2, y + (size_t)512*i, 32);
                _tile_zero(0);
                _tile_zero(1);
                _tile_loadd(4, w  + at, 64);
                if (offset) _tile_dpbsud(0, 2, 4); else _tile_dpbssd(0, 2, 4);
                _tile_loadd(5, w1 + at, 64);
                if (offset) _tile_dpbsud(1, 2, 5); else _tile_dpbssd(1, 2, 5);
                _tile_stored(0, s0, 64);
                _tile_stored(1, s1, 64);
            }
        }
        if (r0 > b0) {
            add(r0 - RUN, r0, sums[turn ^ 1][0], w,  acc);
            add(r0 - RUN, r0, sums[turn ^ 1][1], w1, acc1);
        }
    }
    r0 -= RUN;
    add(r0, b1, sums[turn ^ 1][0], w,  acc);
    add(r0, b1, sums[turn ^ 1][1], w1, acc1);
    if (offset) {
        experts_offset_sums<NT>(b0, b1, w,  my, accy);
        experts_offset_sums<NT>(b0, b1, w1, my, accy1);
    }
}

#undef IQK_AMX_UNROLL

constexpr int k_x_groups = 4;     // groups of 16 rows in a product, at most

// depth: blocks taken for all the rows before the next ones. With 32 of them 16 kB of tokens stay in the L1 cache.
template <int NT, bool offset>
void experts_product(int nb, int n_groups, const char * weights, const char * tokens, float * out) {
    const float * dy = (const float *)(tokens + (size_t)512*nb), * my = dy + (size_t)16*nb;
    alignas(64) float accy[k_x_groups*256];
    const ExpertKernel & kernel = expert_kernel();
    const int depth = kernel.depth, tiles = tiles_ahead();
    memset(out, 0, (size_t)256*n_groups*sizeof(float));
    if (offset) memset(accy, 0, (size_t)256*n_groups*sizeof(float));
    experts_tiles(NT);
    for (int b0 = 0; b0 < nb; b0 += depth) {
        const int b1 = nb - b0 < depth ? nb : b0 + depth;
        for (int g = 0; g < n_groups; ++g) {
            const char * w = weights + (size_t)k_x_block*nb*g;
            float * o = out + 256*g, * oy = accy + 256*g;
            if (kernel.ahead == 0 && g + 1 < n_groups) {
                experts_32rows<NT, offset>(b0, b1, w, w + (size_t)k_x_block*nb, tokens, dy, my, o, o + 256, oy, oy + 256, tiles);
                ++g;
                continue;
            }
            switch (kernel.ahead) {
                case 2:  experts_16rows<NT, offset, 2>(b0, b1, w, tokens, dy, my, o, oy, tiles); break;
                case 8:  experts_16rows<NT, offset, 8>(b0, b1, w, tokens, dy, my, o, oy, tiles); break;
                default: experts_16rows<NT, offset, 4>(b0, b1, w, tokens, dy, my, o, oy, tiles); break;
            }
        }
    }
    _tile_release();
    if (offset) {
        for (int g = 0; g < n_groups; ++g) {
            for (int t = 0; t < NT; ++t) {
                float * o = out + 256*g + 16*t;
                _mm512_storeu_ps(o, _mm512_fmadd_ps(_mm512_set1_ps(-12.f), _mm512_loadu_ps(accy + 256*g + 16*t), _mm512_loadu_ps(o)));
            }
        }
    }
}

}

void iqk_amx_experts_weights(int n, int n_rows, const void * A, long strideA, int offset, int prefetch, void * out) {
    // the values of an MXFP4 quant, times 2
    alignas(16) static const int8_t values[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
    const __m512i table = _mm512_add_epi8(_mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)values)), _mm512_set1_epi8(offset ? 12 : 0));
    const __m512i m4  = _mm512_set1_epi8(0xf);
    const __m512i one = _mm512_set1_epi32(1);
    const int nb = n/32;
    char * o = (char *)out;
    for (int r = 0; r < n_rows; r += 16) {
        const block_mxfp4_r8 * x0 = (const block_mxfp4_r8 *)((const char *)A + (size_t)(r + 0)*strideA);
        const block_mxfp4_r8 * x1 = (const block_mxfp4_r8 *)((const char *)A + (size_t)(r + 8)*strideA);
        for (int ib = 0; ib < nb; ++ib) {
            if (prefetch > 0) {
                for (int l = 0; l < 192; l += 64) {   // a block is 136 bytes
                    _mm_prefetch((const char *)(x0 + ib) + prefetch + l, _MM_HINT_T0);
                    _mm_prefetch((const char *)(x1 + ib) + prefetch + l, _MM_HINT_T0);
                }
            }
            // half of 2^(e - 127), as convert_mxfp4_scales: the two smallest exponents give denormals
            const __m512i e  = _mm512_cvtepu8_epi32(_mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)x0[ib].e), _mm_loadl_epi64((const __m128i *)x1[ib].e)));
            const __m512i d1 = _mm512_slli_epi32(_mm512_sub_epi32(e, one), 23);
            const __m512i d2 = _mm512_slli_epi32(_mm512_add_epi32(e, one), 21);
            _mm512_storeu_si512((__m512i *)o, _mm512_mask_blend_epi32(_mm512_cmpgt_epi32_mask(e, one), d2, d1));
            for (int j = 0; j < 4; ++j) {
                const __m512i bits = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)x0[ib].qs + j)),
                                                        _mm256_loadu_si256((const __m256i *)x1[ib].qs + j), 1);
                _mm512_storeu_si512((__m512i *)(o + 64 + 64*j),  _mm512_shuffle_epi8(table, _mm512_and_si512(bits, m4)));
                _mm512_storeu_si512((__m512i *)(o + 320 + 64*j), _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_srli_epi16(bits, 4), m4)));
            }
            o += k_x_block;
        }
    }
}

void iqk_amx_experts_weights_q8(int n, int n_rows, const void * A, long strideA, int prefetch, void * out) {
    const int nb = n/32;
    char * o = (char *)out;
    for (int r = 0; r < n_rows; r += 16) {
        const block_q8_0_r8 * x0 = (const block_q8_0_r8 *)((const char *)A + (size_t)(r + 0)*strideA);
        const block_q8_0_r8 * x1 = (const block_q8_0_r8 *)((const char *)A + (size_t)(r + 8)*strideA);
        for (int ib = 0; ib < nb; ++ib) {
            if (prefetch > 0) {
                for (int l = 0; l < 320; l += 64) {   // a block is 272 bytes
                    _mm_prefetch((const char *)(x0 + ib) + prefetch + l, _MM_HINT_T0);
                    _mm_prefetch((const char *)(x1 + ib) + prefetch + l, _MM_HINT_T0);
                }
            }
            const __m256i d = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)x0[ib].d)),
                                                      _mm_loadu_si128((const __m128i *)x1[ib].d), 1);
            _mm512_storeu_ps((float *)o, _mm512_cvtph_ps(d));
            // 4 columns of the 8 rows of a group are 32 bytes in a row, as the tiles take them for 16 rows
            for (int j = 0; j < 8; ++j) {
                _mm512_storeu_si512((__m512i *)(o + 64 + 64*j), _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)x0[ib].qs + j)),
                                                                                   _mm256_loadu_si256((const __m256i *)x1[ib].qs + j), 1));
            }
            o += k_x_block;
        }
    }
}

void iqk_amx_experts_tokens(int n, int n_tok, const char * const * rows, void * out) {
    const int nb = n/32, nb4 = nb/4;
    char  * y  = (char *)out;
    float * dy = (float *)(y + (size_t)512*nb), * my = dy + (size_t)16*nb;
    for (int t = 0; t < 16; t += 4) {
        // 4 tokens at a time: their 4 scales and 4 sums of a block_q8_2_x4 are transposed together
        const char * r[4];
        for (int k = 0; k < 4; ++k) r[k] = t + k < n_tok ? rows[t + k] : nullptr;
        if (!r[0]) break;   // the tokens up to the next multiple of 4 are there, as zeros
        const int ahead4 = (tokens_ahead() + 1)/2;   // blocks of 4 x 32 values, two lines and a little
        for (int ib4 = 0; ib4 < nb4; ++ib4) {
            if (ahead4 > 0 && ib4 + ahead4 < nb4) {
                for (int k = 0; k < 4; ++k) if (r[k]) {
                    const char * p = (const char *)((const block_q8_2_x4 *)r[k] + ib4 + ahead4);
                    for (size_t o = 0; o < sizeof(block_q8_2_x4); o += 64) _mm_prefetch(p + o, _MM_HINT_T0);
                }
            }
            __m128 d[4], m[4];
            for (int k = 0; k < 4; ++k) {
                const block_q8_2_x4 * b = r[k] ? (const block_q8_2_x4 *)r[k] + ib4 : nullptr;
                const __m128i v = b ? _mm_loadu_si128((const __m128i *)b->d) : _mm_setzero_si128();
                d[k] = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(v), 16));
                m[k] = _mm_mul_ps(d[k], _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128(v, 8))));
                for (int l = 0; l < 4; ++l) {
                    const __m256i q = b ? _mm256_loadu_si256((const __m256i *)b->qs + l) : _mm256_setzero_si256();
                    _mm256_storeu_si256((__m256i *)(y + (size_t)512*(4*ib4 + l) + 32*(t + k)), q);
                }
            }
            _MM_TRANSPOSE4_PS(d[0], d[1], d[2], d[3]);
            _MM_TRANSPOSE4_PS(m[0], m[1], m[2], m[3]);
            for (int l = 0; l < 4; ++l) {
                _mm_storeu_ps(dy + (size_t)16*(4*ib4 + l) + t, d[l]);
                _mm_storeu_ps(my + (size_t)16*(4*ib4 + l) + t, m[l]);
            }
        }
        // what is over a multiple of 4 blocks has them one by one
        for (int ib = 4*nb4; ib < nb; ++ib) {
            for (int k = 0; k < 4; ++k) {
                const block_q8_2 * b = r[k] ? (const block_q8_2 *)r[k] + ib : nullptr;
                float d = 0, m = 0;
                if (b) {
                    const uint32_t u = (uint32_t)b->d << 16;
                    int16_t s;
                    memcpy(&d, &u, sizeof(d));
                    memcpy(&s, &b->s, sizeof(s));
                    m = d*s;
                }
                dy[(size_t)16*ib + t + k] = d;
                my[(size_t)16*ib + t + k] = m;
                _mm256_storeu_si256((__m256i *)(y + (size_t)512*ib + 32*(t + k)), b ? _mm256_loadu_si256((const __m256i *)b->qs) : _mm256_setzero_si256());
            }
        }
    }
}

void iqk_amx_experts_product(int n, int n_rows, int n_tok, const void * weights, const void * tokens, int offset, float * out) {
    const int nb = n/32, ng = n_rows/16;
    GGML_ASSERT(ng <= k_x_groups);
    const char * w = (const char *)weights, * y = (const char *)tokens;
    switch ((n_tok + 3)/4) {
        case 1:  offset ? experts_product< 4, true>(nb, ng, w, y, out) : experts_product< 4, false>(nb, ng, w, y, out); break;
        case 2:  offset ? experts_product< 8, true>(nb, ng, w, y, out) : experts_product< 8, false>(nb, ng, w, y, out); break;
        case 3:  offset ? experts_product<12, true>(nb, ng, w, y, out) : experts_product<12, false>(nb, ng, w, y, out); break;
        default: offset ? experts_product<16, true>(nb, ng, w, y, out) : experts_product<16, false>(nb, ng, w, y, out); break;
    }
}

// ----------------------------------------------------------------------------------------------------------
// The experts in bf16, see iqk_amx.h
//
//   sums[token][row] += y[token] . w[row]     A: 16 tokens, 32 values each
//                                             B: the same 32 values of 16 rows, two values per row
// ----------------------------------------------------------------------------------------------------------

namespace {

// tiles 0 and 1: 16 tokens and n1 more, 2 and 3: weights, 4 to 7: the sums of 2 panels by the first tokens, then by the others.
// With 16 tokens at most: tile 0 the tokens, 1 to 3 the weights, 4 to 7 the sums of 4 panels.
void experts16_tiles(int n0, int n1) {
    TileConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.palette = 1;
    const int rows[8] = { n0, n1 ? n1 : 16, 16, 16, n0, n0, n1 ? n1 : n0, n1 ? n1 : n0 };
    for (int i = 0; i < 8; ++i) { cfg.rows[i] = (uint8_t)rows[i]; cfg.colsb[i] = 64; }
    _tile_loadconfig(&cfg);
}

constexpr long k_x16_sums = 32*sizeof(float);     // from a token to the next one

// more than 16 tokens by 32 rows, over nb blocks
__attribute__((noinline))
void experts16_two_lots(const char * a, const char * w0, const char * w1, int nb, float * c, bool add, int tiles, const char * next) {
    float * c1 = c + 16*32;
    if (add) {
        _tile_loadd(4, c,       k_x16_sums);
        _tile_loadd(5, c + 16,  k_x16_sums);
        _tile_loadd(6, c1,      k_x16_sums);
        _tile_loadd(7, c1 + 16, k_x16_sums);
    } else {
        _tile_zero(4);
        _tile_zero(5);
        _tile_zero(6);
        _tile_zero(7);
    }
    for (int ib = 0; ib < nb; ++ib) {
        if (tiles > 0) {
            const int    at = ib + tiles;
            const char * w  = at < nb ? w0 + 1024*(size_t)at : next + 1024*(size_t)(at - nb);
            ask_for(w, 16);
            ask_for(w + (w1 - w0), 16);
            if (at < nb) ask_for(a + 2048*(size_t)at, 32);
        }
        _tile_loadd(0, a + 2048*(size_t)ib, 64);
        _tile_loadd(1, a + 2048*(size_t)ib + 1024, 64);
        _tile_loadd(2, w0 + 1024*(size_t)ib, 64);
        _tile_loadd(3, w1 + 1024*(size_t)ib, 64);
        _tile_dpbf16ps(4, 0, 2);
        _tile_dpbf16ps(5, 0, 3);
        _tile_dpbf16ps(6, 1, 2);
        _tile_dpbf16ps(7, 1, 3);
    }
    _tile_stored(4, c,       k_x16_sums);
    _tile_stored(5, c + 16,  k_x16_sums);
    _tile_stored(6, c1,      k_x16_sums);
    _tile_stored(7, c1 + 16, k_x16_sums);
}

// up to 16 tokens by 32 rows at c and, if there is a d, by 32 others: a sum takes longer to come out of the tiles than two products
__attribute__((noinline))
void experts16_one_lot(const char * a, const char * w, const char * v, size_t panel, int nb, float * c, float * d, bool add, int tiles) {
    if (add) {
        _tile_loadd(4, c,      k_x16_sums);
        _tile_loadd(5, c + 16, k_x16_sums);
        if (d) {
            _tile_loadd(6, d,      k_x16_sums);
            _tile_loadd(7, d + 16, k_x16_sums);
        }
    } else {
        _tile_zero(4);
        _tile_zero(5);
        _tile_zero(6);
        _tile_zero(7);
    }
    for (int ib = 0; ib < nb; ++ib) {
        const size_t at = 1024*(size_t)ib;
        if (tiles > 0 && ib + tiles < nb) {
            const size_t later = at + 1024*(size_t)tiles;
            ask_for(a + 2*later, 16);
            ask_for(w + later, 16);
            ask_for(w + panel + later, 16);
            if (d) {
                ask_for(v + later, 16);
                ask_for(v + panel + later, 16);
            }
        }
        _tile_loadd(0, a + 2*at, 64);
        _tile_loadd(1, w + at, 64);
        _tile_dpbf16ps(4, 0, 1);
        _tile_loadd(2, w + panel + at, 64);
        _tile_dpbf16ps(5, 0, 2);
        if (d) {
            _tile_loadd(3, v + at, 64);
            _tile_dpbf16ps(6, 0, 3);
            _tile_loadd(1, v + panel + at, 64);
            _tile_dpbf16ps(7, 0, 1);
        }
    }
    _tile_stored(4, c,      k_x16_sums);
    _tile_stored(5, c + 16, k_x16_sums);
    if (d) {
        _tile_stored(6, d,      k_x16_sums);
        _tile_stored(7, d + 16, k_x16_sums);
    }
}

}

void iqk_amx_to_bf16(const float * x, void * y, long n) {
    to_bf16(x, (uint16_t *)y, n);
}

void iqk_amx_experts16_weights(int n, int n_rows, const void * A, long strideA, int prefetch, void * out) {
    // The values of an MXFP4 quant as bf16, for a scale of 1. The scale of a block of 32 columns of a row is 2^(e - 127), which is
    // added to the exponent. A zero has none.
    alignas(64) static const uint16_t values[32] = {
        0, 0x3f00, 0x3f80, 0x3fc0, 0x4000, 0x4040, 0x4080, 0x40c0, 0, 0xbf00, 0xbf80, 0xbfc0, 0xc000, 0xc040, 0xc080, 0xc0c0,
        0, 0x3f00, 0x3f80, 0x3fc0, 0x4000, 0x4040, 0x4080, 0x40c0, 0, 0xbf00, 0xbf80, 0xbfc0, 0xc000, 0xc040, 0xc080, 0xc0c0 };
    const __m512i table = _mm512_load_si512((const __m512i *)values);
    // For scales up to 1, those of nearly all the blocks: a zero as -0, from which a saturated sum with a scale that is not positive
    // leaves -0. A product with it adds nothing to a sum, whatever its sign. This spares the comparison of every value with zero.
    const __m512i table_down = _mm512_mask_mov_epi16(table, _mm512_testn_epi16_mask(table, table), _mm512_set1_epi16((short)0x8000));
    const __m512i m4    = _mm512_set1_epi8(0xf);
    // of 16 rows of 4 columns, a byte each, the first two columns and the last two, as 16-bit numbers
    const __m512i first = _mm512_broadcast_i32x4(_mm_setr_epi8(0, -1, 1, -1, 4, -1, 5, -1, 8, -1,  9, -1, 12, -1, 13, -1));
    const __m512i last  = _mm512_broadcast_i32x4(_mm_setr_epi8(2, -1, 3, -1, 6, -1, 7, -1, 10, -1, 11, -1, 14, -1, 15, -1));
    const int nb = n/32;
    char * o = (char *)out;
    for (int r = 0; r < 32; r += 16) {
        if (r >= n_rows) {
            memset(o, 0, (size_t)1024*nb);
            break;
        }
        const block_mxfp4_r8 * x0 = (const block_mxfp4_r8 *)((const char *)A + (size_t)(r + 0)*strideA);
        const block_mxfp4_r8 * x1 = (const block_mxfp4_r8 *)((const char *)A + (size_t)(r + 8)*strideA);
        for (int ib = 0; ib < nb; ++ib) {
            if (prefetch > 0) {
                // past the last of these columns come the first ones of the next 16 rows
                const int    far  = ib + prefetch/(int)sizeof(block_mxfp4_r8);
                const size_t next = far < nb ? 0 : (size_t)16*strideA - (size_t)nb*sizeof(block_mxfp4_r8);
                for (int l = 0; l < 192; l += 64) {   // a block is 136 bytes
                    _mm_prefetch((const char *)(x0 + far) + next + l, _MM_HINT_T0);
                    _mm_prefetch((const char *)(x1 + far) + next + l, _MM_HINT_T0);
                }
            }
            const __m128i e8 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)x0[ib].e), _mm_loadl_epi64((const __m128i *)x1[ib].e));
            const __m512i e  = _mm512_cvtepu8_epi32(e8);
            // the exponents of the values go from e - 1 to e + 2: outside of 1 to 254 they are not those of bf16 numbers
            const bool usual = _mm512_cmpge_epu32_mask(e, _mm512_set1_epi32(2)) == 0xffff && _mm512_cmple_epu32_mask(e, _mm512_set1_epi32(252)) == 0xffff;
            const __m512i shift = _mm512_slli_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(127)), 7);
            const __m512i scale = _mm512_or_si512(_mm512_slli_epi32(shift, 16), _mm512_and_si512(shift, _mm512_set1_epi32(0xffff)));   // for both columns
            const bool down = usual && _mm512_cmple_epu32_mask(e, _mm512_set1_epi32(127)) == 0xffff;
            for (int j = 0; j < 4; ++j) {
                const __m512i bits = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)x0[ib].qs + j)),
                                                        _mm256_loadu_si256((const __m256i *)x1[ib].qs + j), 1);
                const __m512i half[2] = { _mm512_and_si512(bits, m4), _mm512_and_si512(_mm512_srli_epi16(bits, 4), m4) };
                for (int h = 0; h < 2; ++h) {
                    const __m512i pair[2] = { _mm512_shuffle_epi8(half[h], first), _mm512_shuffle_epi8(half[h], last) };
                    if (down) {
                        _mm512_storeu_si512((__m512i *)(o + 512*h + 128*j),      _mm512_adds_epi16(_mm512_permutexvar_epi16(pair[0], table_down), scale));
                        _mm512_storeu_si512((__m512i *)(o + 512*h + 128*j + 64), _mm512_adds_epi16(_mm512_permutexvar_epi16(pair[1], table_down), scale));
                        continue;
                    }
                    for (int k = 0; k < 2; ++k) {
                        const __m512i v = _mm512_permutexvar_epi16(pair[k], table);
                        const __m512i y = _mm512_mask_add_epi16(v, _mm512_test_epi16_mask(v, v), v, scale);
                        _mm512_storeu_si512((__m512i *)(o + 512*h + 128*j + 64*k), y);
                    }
                }
            }
            if (!usual) {
                // a scale at one end of its range, by way of a float: what is too small for a bf16 number is 0 for the tiles
                uint16_t * y = (uint16_t *)o;
                for (int row = 0; row < 16; ++row) {
                    const block_mxfp4_r8 & b = row < 8 ? x0[ib] : x1[ib];
                    const float s = ldexpf(1.0f, (int)b.e[row%8] - 127);
                    for (int c = 0; c < 32; ++c) {
                        const uint8_t q = b.qs[32*(c%16/4) + 4*(row%8) + c%4];
                        const uint32_t vu = (uint32_t)values[c < 16 ? q & 15 : q >> 4] << 16;
                        float f;
                        memcpy(&f, &vu, sizeof(f));
                        f *= s;
                        uint32_t u;
                        memcpy(&u, &f, sizeof(u));
                        y[32*(c/2) + 2*row + c%2] = (uint16_t)(u >> 16);
                    }
                }
            }
            o += 1024;
        }
    }
}

void iqk_amx_experts16_tokens(int n, int n_tok, const char * const * rows, void * out) {
    const int nb = n/32, ahead = tokens_ahead() < nb ? tokens_ahead() : nb;
    for (int t0 = 0; t0 < n_tok; t0 += 8) {
        const int t1 = n_tok - t0 < 8 ? n_tok : t0 + 8, t2 = n_tok - t1 < 8 ? n_tok : t1 + 8;
        if (ahead > 0 && t0 == 0) ask_for_rows(rows, t1, ahead);
        for (int ib = 0; ib < nb; ++ib) {
            // a line further on in each of these tokens, and at their end the first ones of the next tokens
            if (ib + ahead < nb) {
                if (ahead > 0) for (int t = t0; t < t1; ++t) _mm_prefetch(rows[t] + 64*(size_t)(ib + ahead), _MM_HINT_T0);
            } else {
                for (int t = t1; t < t2; ++t) _mm_prefetch(rows[t] + 64*(size_t)(ib + ahead - nb), _MM_HINT_T0);
            }
            char * o = (char *)out + 2048*(size_t)ib;
            for (int t = t0; t < t1; ++t) _mm512_storeu_si512((__m512i *)(o + 64*t), _mm512_loadu_si512((const __m512i *)(rows[t] + 64*(size_t)ib)));
        }
    }
}

void iqk_amx_experts16_product(int n, int n_units, const void * const * weights, int n_tok, const void * tokens, int depth, float * const * out, int add, const struct iqk_amx_next * next_lot) {
    const int    nb = n/32, step = depth > 0 && nb > depth + depth/2 ? depth : nb;
    const size_t panel = 1024*(size_t)nb;
    const char * a = (const char *)tokens;
    const int    n0 = n_tok < 16 ? n_tok : 16, n1 = n_tok - n0, tiles = tiles_ahead();
    experts16_tiles(n0, n1);
    AskAhead ask;
    if (next_lot && lots_ahead()) {
        for (int i = 0; i < next_lot->n_rows; ++i) ask.add(next_lot->rows[i], nb);
        ask.add((const char *)next_lot->sums, (int)(next_lot->n_sums/16));
        ask.spread((long)((nb + step - 1)/step)*(n1 > 0 ? n_units : (n_units + 1)/2));
    }
    for (int b0 = 0; b0 < nb; b0 += step) {
        const int    n_blocks = nb - b0 < step ? nb - b0 : step;
        const char * ab = a + 2048*(size_t)b0;
        if (n1 > 0) {
            for (int u = 0; u < n_units; ++u) {
                const char * w = (const char *)weights[u] + 1024*(size_t)b0;
                const char * next = u + 1 < n_units ? (const char *)weights[u + 1] + 1024*(size_t)b0
                    : (const char *)weights[0] + 1024*(size_t)(b0 + n_blocks < nb ? b0 + n_blocks : 0);
                experts16_two_lots(ab, w, w + panel, n_blocks, out[u], add || b0 > 0, tiles, next);
                ask.some();
            }
        } else {
            for (int u = 0; u < n_units; u += 2) {
                const bool two = u + 1 < n_units;
                experts16_one_lot(ab, (const char *)weights[u] + 1024*(size_t)b0, two ? (const char *)weights[u + 1] + 1024*(size_t)b0 : nullptr,
                        panel, n_blocks, out[u], two ? out[u + 1] : nullptr, add || b0 > 0, tiles);
                ask.some();
            }
        }
    }
    _tile_release();
}

// ----------------------------------------------------------------------------------------------------------
// The scores of the experts, see iqk_amx.h
//
// The weights are bf16 values as they are. x is x1 and a rest, x1 the nearest bf16 values, and the tiles give x1 . w. With u = 2^-24:
//   - what is left out, (x - x1) . w, is |x - x1|*|w| at most;
//   - the tiles add up n/2 pairs, with under 3 roundings each on the way of any of them, and the product in fp32 makes n/16
//     fused additions and the 4 of its 16 sums: (1.5n + n/16 + 16)*u*|x|*|w| for both;
//   - the norms are computed in fp32, 1.001 is more than they can be short of, but squares under 2^-126 are lost, of values under
//     2^-63: 2^-56 is more than these add to a norm for n up to 16384. That also covers the products that the tiles take for 0.
// ----------------------------------------------------------------------------------------------------------

namespace {

// 16 rows of 32*nb bf16 values as a panel for the tiles (see convert_q8_0_r8); rows past the last one are zeros. sq: the sums of their
// squares so far.
__attribute__((noinline))
void router_weights(const char * W, long strideW, int n_rows, int nb, char * o, __m512 * sq) {
    for (int ib = 0; ib < nb; ++ib, o += 1024) {
        __m512i r[16], t[16];
        for (int i = 0; i < 16; ++i) {
            if (i >= n_rows) { r[i] = _mm512_setzero_si512(); continue; }
            const char * p = W + (size_t)i*strideW + 64*(size_t)ib;
            r[i] = _mm512_loadu_si512((const __m512i *)p);
            sq[i] = _mm512_dpbf16_ps(sq[i], (__m512bh)r[i], (__m512bh)r[i]);
        }
        // the pairs of values, 4 bytes, from [row][pair] to [pair][row]
        for (int i = 0; i < 16; i += 2) {
            t[i]     = _mm512_unpacklo_epi32(r[i], r[i + 1]);
            t[i + 1] = _mm512_unpackhi_epi32(r[i], r[i + 1]);
        }
        for (int i = 0; i < 16; i += 4) {
            r[i]     = _mm512_unpacklo_epi64(t[i],     t[i + 2]);
            r[i + 1] = _mm512_unpackhi_epi64(t[i],     t[i + 2]);
            r[i + 2] = _mm512_unpacklo_epi64(t[i + 1], t[i + 3]);
            r[i + 3] = _mm512_unpackhi_epi64(t[i + 1], t[i + 3]);
        }
        for (int e = 0; e < 4; ++e) {
            const __m512i lo_a = _mm512_shuffle_i32x4(r[e],     r[4 + e],  0x88), hi_a = _mm512_shuffle_i32x4(r[e],     r[4 + e],  0xdd);
            const __m512i lo_b = _mm512_shuffle_i32x4(r[8 + e], r[12 + e], 0x88), hi_b = _mm512_shuffle_i32x4(r[8 + e], r[12 + e], 0xdd);
            _mm512_storeu_si512((__m512i *)(o + 64*(e)),      _mm512_shuffle_i32x4(lo_a, lo_b, 0x88));
            _mm512_storeu_si512((__m512i *)(o + 64*(8 + e)),  _mm512_shuffle_i32x4(lo_a, lo_b, 0xdd));
            _mm512_storeu_si512((__m512i *)(o + 64*(4 + e)),  _mm512_shuffle_i32x4(hi_a, hi_b, 0x88));
            _mm512_storeu_si512((__m512i *)(o + 64*(12 + e)), _mm512_shuffle_i32x4(hi_a, hi_b, 0xdd));
        }
    }
}

// 32*nb values of a token as bf16, for product_packed: 64 bytes of every 2048. sq: the sums of the squares of the values, and of what
// they lose.
__attribute__((noinline))
void router_token(const float * x, int nb, char * o, __m512 * sq) {
    __m512 all = sq[0], rest = sq[1];
    for (int ib = 0; ib < nb; ++ib, x += 32, o += 2048) {
        const __m512  a = _mm512_loadu_ps(x), b = _mm512_loadu_ps(x + 16);
        const __m512i h = (__m512i)_mm512_cvtne2ps_pbh(b, a);
        _mm512_storeu_si512((__m512i *)o, h);
        const __m512 ra = _mm512_sub_ps(a, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(h)), 16)));
        const __m512 rb = _mm512_sub_ps(b, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(h, 1)), 16)));
        all  = _mm512_fmadd_ps(b, b, _mm512_fmadd_ps(a, a, all));
        rest = _mm512_fmadd_ps(rb, rb, _mm512_fmadd_ps(ra, ra, rest));
    }
    sq[0] = all;
    sq[1] = rest;
}

inline float router_norm(__m512 sq) {
    return 1.001f*_mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(_mm512_reduce_add_ps(sq)))) + 0x1p-56f;
}

}

void iqk_amx_router(int n, int n_expert, const void * W, long strideW, int n_tok, const float * x, long stride_x,
        float * out, long stride_out, float * norm, float * err) {
    const int nu = (n_expert + 31)/32, n_lots = (n_tok + 31)/32;
    // the weights of some columns, 1 MB at most, stay in the L2 cache while the tokens go by
    const int nb_max = std::max(1, std::min(n/32, (1 << 20)/(2048*nu)));
    auto & buf = buffers();
    char  * w      = grow(buf.w, (size_t)2048*nu*nb_max + sizeof(__m512)*(32*(size_t)nu + 2*(size_t)n_tok));
    auto    sq_w   = (__m512 *)(w + (size_t)2048*nu*nb_max), sq_x = sq_w + 32*(size_t)nu;
    char  * packed = grow(buf.a, (size_t)2048*nb_max + (size_t)4096*nu*n_lots);
    float * acc    = (float *)(packed + (size_t)2048*nb_max);
    for (int i = 0; i < 32*nu + 2*n_tok; ++i) sq_w[i] = _mm512_setzero_ps();
    configure_tiles();
    for (int k0 = 0; k0 < n/32; k0 += nb_max) {
        const int nb = std::min(nb_max, n/32 - k0);
        for (int p = 0; p < 2*nu; ++p) {
            router_weights((const char *)W + (size_t)16*p*strideW + 64*(size_t)k0, strideW, n_expert - 16*p, nb, w + (size_t)1024*nb*p, sq_w + 16*p);
        }
        for (int l = 0; l < n_lots; ++l) {
            const int nt = std::min(32, n_tok - 32*l);
            if (nt < 32) memset(packed, 0, (size_t)2048*nb);
            for (int t = 0; t < nt; ++t) {
                router_token((const float *)((const char *)x + (size_t)(32*l + t)*stride_x) + 32*(size_t)k0, nb, packed + 64*t, sq_x + 2*(32*l + t));
            }
            for (int u = 0; u < nu; ++u) {
                float * c = acc + (size_t)1024*(nu*l + u);
                const char * wu = w + (size_t)2048*nb*u;
                product_packed(packed, wu, wu + (size_t)1024*nb, nb, k0 > 0 ? c : nullptr, 32, c, 32, 0, wu);
            }
        }
    }
    _tile_release();
    for (int e = 0; e < n_expert; ++e) norm[e] = router_norm(sq_w[e]);
    const float u = (1.5f*n + n/16 + 16)*0x1p-24f*1.01f;
    for (int t = 0; t < n_tok; ++t) {
        err[t] = 1.001f*(router_norm(sq_x[2*t + 1]) + u*router_norm(sq_x[2*t]));
        float * to = (float *)((char *)out + (size_t)t*stride_out);
        for (int e = 0; e < n_expert; e += 32) {
            memcpy(to + e, acc + (size_t)1024*(nu*(t/32) + e/32) + 32*(t%32), std::min(32, n_expert - e)*sizeof(float));
        }
    }
}

void iqk_router_exact(int n, const void * W, long strideW, const float * x, const int * ids, int n_ids, float * out) {
    const auto widen = [] (const uint16_t * p) {
        return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)p)), 16));
    };
    for (int j0 = 0; j0 < n_ids; j0 += 8) {
        const int m = std::min(8, n_ids - j0);
        const uint16_t * w[8];
        __m512 acc[8];
        for (int j = 0; j < 8; ++j) w[j] = (const uint16_t *)((const char *)W + (size_t)ids[j0 + (j < m ? j : 0)]*strideW);
        const __m512 x0 = _mm512_loadu_ps(x);
        for (int j = 0; j < 8; ++j) acc[j] = _mm512_mul_ps(x0, widen(w[j]));
        for (int i = 16; i < n; i += 16) {
            const __m512 xi = _mm512_loadu_ps(x + i);
            for (int j = 0; j < 8; ++j) acc[j] = _mm512_fmadd_ps(xi, widen(w[j] + i), acc[j]);
        }
        for (int j = 0; j < m; ++j) out[ids[j0 + j]] = _mm512_reduce_add_ps(acc[j]);
    }
}

void iqk_amx_store_row(const float * from, float * to, int n, int stream) {
    if (stream && ((uintptr_t)to & 63) == 0) {
        for (int i = 0; i < n; i += 16) _mm512_stream_ps(to + i, _mm512_loadu_ps(from + i));
        t_streamed += n*sizeof(float);
    } else {
        for (int i = 0; i < n; i += 16) _mm512_storeu_ps(to + i, _mm512_loadu_ps(from + i));
    }
}

void iqk_amx_stream_end(void) {
    _mm_sfence();
    count_streamed();
}

#pragma GCC pop_options

void iqk_amx_lots_ahead(int on) {
    g_lots_ahead.store(on, std::memory_order_relaxed);
}

void iqk_amx_queries_ahead(int on) {
    g_queries_ahead.store(on, std::memory_order_relaxed);
}

void iqk_amx_tokens_ahead(int lines) {
    g_tokens_ahead = lines;
}

void iqk_amx_stream(int mode) {
    g_stream = mode;
}

void iqk_amx_result_bytes(size_t bytes) {
    t_result_bytes = bytes;
}

int iqk_amx_streams(void) {
    return streams(true);
}

long long iqk_amx_streamed(void) {
    return g_streamed.load(std::memory_order_relaxed);
}

long iqk_amx_experts16_size(int n) {
    return (long)64*n;
}

static std::atomic<int> g_experts16{-1};

void iqk_amx_experts16_enable(int depth) {
    g_experts16 = depth;
}

int iqk_amx_experts16(void) {
    // GGML_AMX_EXPERTS_BF16: 1 for the usual depth, or a number of blocks from 2 on
    static const int env_depth = [] {
        const char * env = getenv("GGML_AMX_EXPERTS_BF16");
        const int want = env && env[0] ? atoi(env) : 0;
        return want <= 0 ? 0 : want == 1 ? 8 : want;
    }();
    const int set = g_experts16.load(std::memory_order_relaxed);
    const int depth = set >= 0 ? set : env_depth;
    return depth > 0 && iqk_amx_bf16() && iqk_amx_experts() > 0 ? depth : 0;
}

static std::atomic<int> g_experts16_passes{-1};

void iqk_amx_experts16_passes_enable(int n) {
    g_experts16_passes = n;
}

static std::atomic<long long> g_experts16_tokens[2];

void iqk_amx_experts16_count(int n_tok, int several_passes) {
    g_experts16_tokens[several_passes ? 1 : 0].fetch_add(n_tok, std::memory_order_relaxed);
}

long long iqk_amx_experts16_counted(int all) {
    return g_experts16_tokens[1].load(std::memory_order_relaxed) + (all ? g_experts16_tokens[0].load(std::memory_order_relaxed) : 0);
}

int iqk_amx_experts16_passes(void) {
    static const int env = [] { const char * e = getenv("GGML_AMX_EXPERTS_PASSES"); return e && e[0] ? atoi(e) : 1; }();
    const int set = g_experts16_passes.load(std::memory_order_relaxed);
    return set >= 0 ? set : env > 0 ? env : 0;
}

int iqk_amx_experts(void) {
    return experts_tokens();
}

int iqk_amx_phases_on(void) {
    return phases_on();
}

void iqk_amx_phases_add(int first, const uint64_t * ticks, int n, long n_tok) {
    for (int i = 0; i < n; ++i) g_phase[first + i].fetch_add(ticks[i], std::memory_order_relaxed);
    for (int k = 0; k < k_n_phase_kinds; ++k) {
        if (k_phase_kinds[k].first == first) g_phase_tokens[k].fetch_add(n_tok, std::memory_order_relaxed);
    }
}

void iqk_amx_phases_report(void) {
    if (!phases_on()) return;
    const double us = 1e-3*(clock_ns() - g_clock_ns.load())/(double)(__builtin_ia32_rdtsc() - g_clock_ticks.load());   // of a tick
    for (int k = 0; k < k_n_phase_kinds; ++k) {
        const int first = k_phase_kinds[k].first, end = k_phase_kinds[k].end;
        const double tokens = (double)g_phase_tokens[k].load();
        double all = 0;
        for (int i = first; i < end; ++i) all += (double)g_phase[i].load();
        if (all <= 0 || tokens <= 0) continue;
        fprintf(stderr, "ggml_profile:\nggml_profile: %s%s, time of a thread, by phase:\n", k_phase_kinds[k].what,
                k_phase_kinds[k].tiles ? " through AMX" : k_phase_kinds[k].more);
        fprintf(stderr, "ggml_profile:  %s   share  phase\n", k_phase_kinds[k].unit);
        for (int i = first; i < end; ++i) {
            const double t = (double)g_phase[i].load();
            fprintf(stderr, "ggml_profile: %10.3f  %5.1f%%  %s\n", us*t/tokens, 100*t/all, k_phase_names[i]);
        }
        fprintf(stderr, "ggml_profile: %10.3f  100.0%%  all\n", us*all/tokens);
        if (first == IQK_AMX_EXPERT_PHASES && iqk_amx_experts16_counted(1) > 0) {
            fprintf(stderr, "ggml_profile: %.0f%% of these tokens with the columns in several passes (GGML_AMX_EXPERTS_PASSES)\n",
                    100.0*(double)iqk_amx_experts16_counted(0)/(double)iqk_amx_experts16_counted(1));
        }
    }
    if (stream_mode() > 0) {
        fprintf(stderr, "ggml_profile:\nggml_profile: results of the batches written past the caches (GGML_AMX_STREAM): %.1f GB\n", 1e-9*iqk_amx_streamed());
    }
}

long iqk_amx_experts_weights_size(int n, int n_rows) {
    return (long)k_x_block*(n/32)*(n_rows/16);
}

long iqk_amx_experts_tokens_size(int n) {
    return (512L + 2*64)*(n/32);
}

int iqk_amx_bf16(void) {
    return enabled();
}

void iqk_amx_enable(int on) {
    g_forced.store(on ? 1 : 0, std::memory_order_relaxed);
}

void iqk_amx_thread_nodes(int nth, int n_nodes) {
    t_nodes.nth     = nth;
    t_nodes.n_nodes = n_nodes;
}

int iqk_amx_nodes(int nth) {
    return nodes_of(nth);
}

int iqk_amx_thread_rank(int ith, int nth) {
    const int n = nodes_of(nth);
    return ith%n*(nth/n) + ith/n;
}

void iqk_amx_token_order(long n_tok, int unit, int nth, int * order) {
    const int  n = nodes_of(nth);
    const long n_units = (n_tok + unit - 1)/unit, per_thread = (n_tok + nth - 1)/nth;
    long k = 0;
    for (int node = 0; node < n; ++node) {
        for (long u = 0; u < n_units; ++u) {
            if ((u*unit/per_thread)%n == node) order[k++] = (int)u;
        }
    }
}

void iqk_amx_large_pages(int on) {
    g_large_pages = on;
}

void iqk_amx_tiles_ahead(int blocks) {
    g_tiles_ahead = blocks > 16 ? 16 : blocks;
}

static std::atomic<int> g_results16{-1};

void iqk_amx_results16_enable(int on) {
    g_results16 = on;
}

int iqk_amx_results16(void) {
    static const bool env_on = [] { const char * env = getenv("GGML_RESULTS_BF16"); return !(env && env[0] == '0'); }();
    const int set = g_results16.load(std::memory_order_relaxed);
    return set >= 0 ? set != 0 : env_on;
}

void iqk_amx_queries16_enable(int on) {
    g_queries16.store(on, std::memory_order_relaxed);
}

int iqk_amx_queries16(int typeA, long Nx, long Ny, long ne00, int nth) {
    static const bool env_on = [] { const char * env = getenv("GGML_AMX_QUERIES_BF16"); return !(env && env[0] == '0'); }();
    const int set = g_queries16.load(std::memory_order_relaxed);
    return (set >= 0 ? set != 0 : env_on) && iqk_amx_wanted(typeA, Nx, Ny, ne00) && mul_mode() > 0 && mul_plan(Nx, Ny, ne00, nth, nodes_of(nth)).kc >= ne00;
}

void iqk_amx_result_pieces(int piece, int plain) {
    t_piece = piece;
    t_plain = plain;
}

char * iqk_amx_buffer(size_t size) {
    return grow(buffers().w, size);
}

void iqk_amx_buffers_pages(long * bytes, long * large) {
    *bytes = *large = 0;
    std::lock_guard<std::mutex> lock(large_mutex());
    FILE * f = fopen("/proc/self/smaps", "r");
    if (!f) return;
    char line[512];
    bool ours = false;
    while (fgets(line, sizeof(line), f)) {
        unsigned long from, to, kb;
        if (sscanf(line, "%lx-%lx ", &from, &to) == 2) {
            ours = false;
            for (const auto & b : large_buffers()) ours = ours || (from == (uintptr_t)b.p && to == (uintptr_t)b.p + b.size);
        } else if (ours && sscanf(line, "Rss: %lu kB", &kb) == 1) {
            *bytes += (long)kb*1024;
        } else if (ours && sscanf(line, "AnonHugePages: %lu kB", &kb) == 1) {
            *large += (long)kb*1024;
        }
    }
    fclose(f);
}

void iqk_amx_mul_blocks(long w_bytes, int depth) {
    g_mul_w_bytes.store(w_bytes > 0 ? w_bytes : k_mul_w_bytes, std::memory_order_relaxed);
    g_mul_depth.store(depth > 0 ? depth : 0, std::memory_order_relaxed);
}

const char * iqk_amx_expert_kernel(int k) {
    g_expert_kernel.store(k, std::memory_order_relaxed);
    return k < 0 ? expert_kernel().name : k < k_n_expert_kernels ? k_expert_kernels[k].name : nullptr;
}

void iqk_amx_indexer_ahead(int ahead) {
    g_indexer_ahead.store(ahead, std::memory_order_relaxed);
}

void iqk_amx_mul_mode(int mode) {
    g_mul_forced.store(mode, std::memory_order_relaxed);
}

int iqk_amx_attn(void) {
    return attn_enabled();
}

void iqk_amx_attn_enable(int on) {
    g_attn_forced.store(on < 0 ? -1 : on ? 1 : 0, std::memory_order_relaxed);
}

void iqk_amx_attn_reuse(int on) {
    g_attn_reuse.store(on < 0 ? -1 : on ? 1 : 0, std::memory_order_relaxed);
}

int iqk_amx_attn_fits(int type_k, int type_v, int same_rows, int Dk, int Dv, float softcap) {
    return type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16 && same_rows && Dk == Dv && Dk >= 32 && Dk%32 == 0 && !(softcap > 0);
}

int iqk_amx_indexer_fits(int d, int n_head) {
    return d >= 32 && d%32 == 0 && d <= 1024 && n_head > 0 && n_head <= 1024;
}

long iqk_amx_indexer_query_size(int d, int n_head) {
    return 2L*(2*((n_head + 31)/32))*32*d;
}

long iqk_amx_indexer_keys_size(int d) {
    return 2L*64*d;
}

double iqk_amx_indexer_bound(int d, int n_head) {
    // With b = 2^-8, half a unit in the last place of bf16, and u = 2^-24, that of fp32. For a head and a row,
    // |x|.|q| bounds the sum of the |x_i q_i|, and so what each of these does to x . q, relative to it:
    //   - q is Q1 + Q2 to within b*b, and K2 is under 2b of the key (under b(1 + 2b) with K1 the nearest value, as now): the
    //     product K2.Q2 that is left out is under 2b*b(1 + b), and what Q1 + Q2 lacks of q is b*b;
    //   - the three products add up 3d terms of a sum of absolute values under 1.02, with under 4d roundings on the
    //     way of any of them, those of the additions of the tiles counted; the AVX-512 kernel makes d.
    // relu and the weights pass a difference of dots on as |w[h]| times as much at most. The weighted sums of the two
    // kernels make under n_head + 48 roundings each on the way of a term, and what compares the scores a few.
    // The norm of a row is computed in fp32: 1.001 is more than it can be short of, and covers the squares of the
    // small terms above.
    const double b = 1.0/256, u = 1.0/16777216;
    return 1.001*(b*b*(3 + 2*b) + 1.02*u*(5.0*d + 2.0*(n_head + 48) + 16));
}

int iqk_amx_wanted(int typeA, long nx, long ny, long ne00) {
    if (typeA != GGML_TYPE_Q8_0_R8) return 0;
    if (ny < k_min_tokens || nx < 32 || nx%8 != 0 || ne00 < 64 || ne00%32 != 0) return 0;
    return enabled();
}

#else

int  iqk_amx_bf16(void) { return 0; }
int  iqk_amx_wanted(int, long, long, long) { return 0; }
void iqk_amx_enable(int) {}
void iqk_amx_mul_mode(int) {}
void iqk_amx_thread_nodes(int, int) {}
int  iqk_amx_nodes(int) { return 1; }
int  iqk_amx_thread_rank(int ith, int) { return ith; }
void iqk_amx_token_order(long, int, int, int *) {}
void iqk_amx_from_float(const float *, void *, int64_t) {}
bool iqk_amx_mul_mat(long, long, long, int, const void *, long, const void *, long, float *, long, int, int) { return false; }
void iqk_amx_mul_share_enable(int) {}
int  iqk_amx_mul_share_on(void) { return 0; }
int64_t iqk_amx_share_waited(void) { return 0; }
bool iqk_amx_mul_share_init(void *, int, long, long, long, int, int, int) { return false; }
void iqk_amx_mul_share_run(void *, int, int, long, long, long, const void *, long, long, const void *, long, long, float *, long, long, int, int) {}
int  iqk_amx_attn(void) { return 0; }
void iqk_amx_attn_enable(int) {}
void iqk_amx_attn_reuse(int) {}
long iqk_amx_attn_rows(int) { return 0; }
int  iqk_amx_experts(void) { return 0; }
int  iqk_amx_phases_on(void) { return 0; }
void iqk_amx_phases_add(int, const uint64_t *, int, long) {}
void iqk_amx_phases_report(void) {}
long iqk_amx_experts_weights_size(int, int) { return 0; }
long iqk_amx_experts_tokens_size(int) { return 0; }
void iqk_amx_experts_weights(int, int, const void *, long, int, int, void *) {}
void iqk_amx_experts_weights_q8(int, int, const void *, long, int, void *) {}
void iqk_amx_experts_tokens(int, int, const char * const *, void *) {}
void iqk_amx_experts_product(int, int, int, const void *, const void *, int, float *) {}
int  iqk_amx_experts16(void) { return 0; }
void iqk_amx_experts16_enable(int) {}
int  iqk_amx_shared16(void) { return 0; }
void iqk_amx_shared16_enable(int) {}
void iqk_amx_up_gate16(void *, long, long, long, const void *, const void *, long, const void *, long, int, int, iqk_amx_up_gate_finish, void *) {}
long iqk_amx_experts16_size(int n) { return (long)64*n; }
void iqk_amx_experts16_weights(int, int, const void *, long, int, void *) {}
void iqk_amx_to_bf16(const float *, void *, long) {}
void iqk_amx_experts16_tokens(int, int, const char * const *, void *) {}
void iqk_amx_experts16_product(int, int, const void * const *, int, const void *, int, float * const *, int, const struct iqk_amx_next *) {}
int  iqk_amx_experts16_passes(void) { return 0; }
void iqk_amx_experts16_passes_enable(int) {}
void iqk_amx_experts16_count(int, int) {}
long long iqk_amx_experts16_counted(int) { return 0; }
void iqk_amx_router(int, int, const void *, long, int, const float *, long, float *, long, float *, float *) {}
void iqk_router_exact(int, const void *, long, const float *, const int *, int, float *) {}
int  iqk_amx_attn_fits(int, int, int, int, int, float) { return 0; }
int    iqk_amx_indexer_fits(int, int) { return 0; }
double iqk_amx_indexer_bound(int, int) { return 0; }
void   iqk_amx_indexer_query_norms(int, int, const float *, long, double *, double *) {}
long   iqk_amx_indexer_query_size(int, int) { return 0; }
long   iqk_amx_indexer_keys_size(int) { return 0; }
void   iqk_amx_indexer_query(int, int, const float *, long, void *) {}
void   iqk_amx_indexer_keys(int, const uint16_t * const *, void *, float *, float *, int, const uint16_t * const *) {}
void   iqk_amx_indexer_scores(int, int, const void *, int, const void * const *, const float * const *, float * const *, int) {}
void   iqk_amx_indexer_ahead(int) {}
void   iqk_amx_indexer_query_heads(int, int, const float *, long, void *) {}
void   iqk_amx_indexer_keys_pairs(int, const uint16_t * const *, void *, float *, float *) {}
void   iqk_amx_indexer_scores_heads(int, int, int, const void *, int, const void * const *, const float * const *, const uint8_t *, float * const *) {}
const char * iqk_amx_expert_kernel(int k) { return k < 0 ? "" : nullptr; }
void   iqk_amx_mul_blocks(long, int) {}
void   iqk_amx_large_pages(int) {}
void   iqk_amx_tiles_ahead(int) {}
void   iqk_amx_tokens_ahead(int) {}
void   iqk_amx_lots_ahead(int) {}
void   iqk_amx_queries_ahead(int) {}
void   iqk_amx_stream(int) {}
void   iqk_amx_result_bytes(size_t) {}
int    iqk_amx_streams(void) { return 0; }
void   iqk_amx_store_row(const float * from, float * to, int n, int) { memcpy(to, from, n*sizeof(float)); }
void   iqk_amx_stream_end(void) {}
long long iqk_amx_streamed(void) { return 0; }
int    iqk_amx_results16(void) { return 0; }
void   iqk_amx_results16_enable(int) {}
int    iqk_amx_queries16(int, long, long, long, int) { return 0; }
void   iqk_amx_queries16_enable(int) {}
void   iqk_amx_result_pieces(int, int) {}
char * iqk_amx_buffer(size_t) { return nullptr; }
void   iqk_amx_buffers_pages(long * bytes, long * large) { *bytes = *large = 0; }
void   iqk_amx_tiles_begin(void) {}
void   iqk_amx_tiles_end(void) {}
void iqk_amx_flash_attn(int, int, int, const float *, long, const void *, long, const int *, const uint16_t *, const float *,
                        float, float *, long) {}
void iqk_amx_flash_attn_tokens(int, int, int, int, const float *, long, long, const void *, long, int, const void *, long,
                               const int *, long, const uint16_t *, long,
                               const float *, float, float *, long, long, const struct iqk_fa_rows *, int, const struct iqk_fa_more *) {}

#endif
