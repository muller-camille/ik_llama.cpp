// INDEXER_TOPK with AVX-512, for index keys in f16.
//
// The scores. A key row is multiplied with all the heads of a token at once: the query of the token is laid out
// with its heads side by side ([dimension][head], 16 heads in a register), a value of the key row is broadcast,
// and one register per 16 heads collects the dot products of the row with them. No shuffle is needed, so the
// two multiply-add units of the CPU are all that limits it. The keys are converted to f32 in units of 32 rows
// that stay in the L1 cache, once for a tile of tokens instead of once per token.
//
// The selection. The key of the n-th highest score is found bit by bit, each bit by counting the scores that
// are at least a value, 16 at a time; the rows over that key are then written out, and as many of those at it
// as are still wanted. That is 34 short passes over the scores whatever their order, where a partial sort
// takes long when the scores grow with the row, and it gives the rows in no particular order: what reads them
// either sorts them by row or sums over them.
//
// A batch with at least as many tokens as threads: a thread takes whole tokens, in tiles. With fewer tokens
// the threads share the rows of every token and wait for each other once. Each token is then finished by one
// thread, or, with few tokens and many rows (one token of a decode, the few of a draft to verify), by all the
// threads together, each over the rows it scored: they agree on the key of the n-th highest score four bits
// at a time, eight rounds of one wait each, and write their rows where one thread alone would have put them.
// GGML_INDEXER_PAR=0 finishes every token on one thread, as before; 2 takes the shared way whenever there are
// fewer tokens than threads (for the tests).
//
// With the tiles of AMX (iqk_amx.h), the scores of all the rows come from them, for a batch and, from two tokens on,
// for those that all the threads finish together. A score is then known to within a bound that holds for whatever the keys
// and the queries are, and most rows are over the n-th highest score, or under it, by more than that. The rows
// that the bound leaves undecided get the score of the AVX-512 kernel, and the selection goes on with the scores
// so mended: the same rows as without the tiles, in the same order (see "The rows to compute again").
// GGML_INDEXER_AMX=0 leaves the tiles out.
//
// These scores take three products of the parts of keys and queries. Where rows are chosen, and not groups of them, the first
// product alone comes first: it is off by 0.3% of the largest score that the row could have, and that rules most rows out. In a
// batch those that are left get the three products, then the few that are still undecided the exact score; with few tokens they
// get the exact score at once. GGML_INDEXER_ROUGH=0: the three products for every row, as up to rhel8-b5489.
//
// In a batch a thread then goes through the keys once for all of its tokens, and keeps the rows that can still be among the highest
// instead of the scores of all of them (see "One pass over the keys"). GGML_INDEXER_ONE_PASS=0: a pass for every 13 to 16 tokens, as
// up to rhel8-b5500. In this pass the heads of a query are the rows of the tiles, and not the keys: the products are the same, and
// the scores of 16 rows add up side by side. The query of a token, 8 kB for 32 heads of 128 values, comes from the L2 cache once for
// 64 rows. GGML_INDEXER_TOGETHER=0: the keys as the rows of the tiles, 32 at a time, as up to rhel8-b5503.
//
// With fewer tokens than threads, the rows are cut among the threads so that each has as much to compute (see idx512_share): where
// the tokens keep only some blocks of rows, those are not spread evenly over the cache, and with as many rows for every thread all
// of them waited for the one with the most. GGML_INDEXER_SHARES=0: as many rows for every thread, as up to rhel8-b5497.

#include "iqk_indexer_512.h"
#include "iqk_amx.h"

#if defined IQK_IMPLEMENT && defined __AVX512F__

#include "ggml.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int k_unit      = 32;      // key rows converted and multiplied together
constexpr int k_tile_max  = 8;       // tokens a thread computes the scores of together
constexpr int k_tile_rows = 131072;  // rows x tokens of a tile: its scores stay in the L2 cache
constexpr int k_par_min_kv = 8192;   // rows from which all the threads finish the tokens together
constexpr int k_cnt       = 32;      // counters of a token and a thread in a round: 17 used, two cache lines
// With the tiles the keys of a unit are multiplied fast enough for the memory to be what limits it, so a thread
// goes over the keys once for more tokens, and the scores are allowed to leave the L2 cache.
constexpr int k_amx_tile_max  = 16;
constexpr int k_amx_tile_rows = 1 << 20;
constexpr int k_rough_shift   = 12;  // the cut of scores that are not exact leaves so many of the 32 bits open
constexpr int k_pass_max      = 64;  // tokens of a pass over the keys: their queries stay in the L2 cache
constexpr int k_score_max     = 1024; // tokens scored together otherwise: a tile, or fewer than there are threads
constexpr int k_pass_least    = 4096; // rows from which on one pass is worth it
constexpr int k_together_max  = 4;   // units of rows that such a pass takes at a time, at most
constexpr int k_together      = 2;   // their keys and the queries of two tokens fit in the L1 cache with room to spare

inline bool idx512_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_INDEXER_512"); return !(e && e[0] == '0'); }();
    return on;
}

// 0: every token finished by one thread; 1: by all the threads when there are few tokens and many rows; 2: by
// all the threads whenever there are fewer tokens than threads
inline int idx512_par_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_INDEXER_PAR");
        return e && e[0] == '0' ? 0 : e && e[0] == '2' ? 2 : 1;
    }();
    return mode;
}

inline bool idx512_amx_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_INDEXER_AMX"); return !(e && e[0] == '0'); }();
    return on && iqk_amx_bf16();
}

std::atomic<int> idx512_rough_forced{-1};
inline bool idx512_rough_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_INDEXER_ROUGH"); return !(e && e[0] == '0'); }();
    const int forced = idx512_rough_forced.load(std::memory_order_relaxed);
    return forced < 0 ? on : forced != 0;
}

std::atomic<int> idx512_one_pass_forced{-1};
inline bool idx512_one_pass_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_INDEXER_ONE_PASS"); return !(e && e[0] == '0'); }();
    const int forced = idx512_one_pass_forced.load(std::memory_order_relaxed);
    return forced < 0 ? on : forced != 0;
}

std::atomic<int> idx512_together_forced{-1};
inline int idx512_together() {
    static const int units = [] {
        const char * e = getenv("GGML_INDEXER_TOGETHER");
        const int n = e && e[0] ? atoi(e) : k_together;
        return n < 0 || n > k_together_max ? k_together : n;
    }();
    const int forced = idx512_together_forced.load(std::memory_order_relaxed);
    return forced < 0 || forced > k_together_max ? units : forced;
}

std::atomic<int> g_idx512_keys_ahead{-1};
inline bool idx512_keys_ahead() {
    static const bool on = [] { const char * e = getenv("GGML_INDEXER_KEYS_AHEAD"); return !(e && e[0] == '0'); }();
    const int set = g_idx512_keys_ahead.load(std::memory_order_relaxed);
    return set >= 0 ? set != 0 : on;
}

// 0: the first round of the choice by all the threads starts from nothing, not near where the cut was the last time
std::atomic<int> g_idx512_guess{-1};
inline bool idx512_guess_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_INDEXER_GUESS"); return !(e && e[0] == '0'); }();
    const int set = g_idx512_guess.load(std::memory_order_relaxed);
    return set >= 0 ? set != 0 : on;
}

inline bool idx512_shares_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_INDEXER_SHARES"); return !(e && e[0] == '0'); }();
    return on;
}

// With the tiles: the score of a row of norm n is within e*n + a of that of the AVX-512 kernel. For a rough score n is not the
// norm of the row, but that and `ratio` times the norm of the part of the row that the first product leaves out.
struct idx512_tok {
    float e, a;
    bool  usable;   // false if the values are too large for the bound to hold, or not numbers
    bool  wanted;   // whether the token has a row in view in the unit at hand
};

// What a thread has to finish a token whose scores come from the tiles
struct idx512_mend {
    const struct ggml_tensor * k;
    const char  * q;          // the query of the token and its weights
    size_t        stride;
    const float * w;
    idx512_tok    tok;
    const float * norm;       // of every row; 0 where no token of the tile sees the row
    float         max_norm;
    char        * slice;
    bool          have_qt;    // qt and wt in the slice are those of this token
    bool          rough;      // the scores, tok and norm are those of the first product alone
    float         fine_e;     // tok.e for the three products, with the norms of the rows
    const char  * aq;         // the query for the tiles
    const float * aw;
};

// What a thread knows of a token once the threads agree on its cut: the key of the n-th highest value, how
// many values are over it, and the places where this thread writes its values.
struct idx512_cut {
    uint32_t thr;
    int      n_over;        // values over thr, all threads
    int      n_at;          // values at thr that are taken
    int      over_before;   // values over thr in the rows of the threads before this one
    int      eq_before;     // values at thr in the rows of the threads before this one
};

struct idx512_plan {
    int    d, n_head, n_chunk, n_kv, n_tok, n_top;
    int    group_size, n_b, n_top_out;   // group_size > 0: groups of rows are chosen first
    int    tile;
    bool   batch;                         // a thread takes whole tokens
    bool   par;                           // fewer tokens than threads, finished by all the threads together
    const struct ggml_tensor * bk;        // the blocks each token keeps (ggml_indexer_topk_set_block_keep), or NULL
    int    bk_block, bk_words;            // rows of a block, words of a token's bitmap of blocks
    bool   amx;                           // the scores come from the tiles
    bool   rough;                         // and first from one product of the three
    int    n_list;                        // with amx: room for the rows that may be among the highest
    int    n_pass;                        // tokens of a pass over the keys that keeps such rows only, 0: all the scores are kept
    int    n_keep;                        // and room for the rows of each of these tokens
    // the slice of a thread, in bytes from its start
    size_t off_qt, off_w, off_kf, off_keys, off_tmp, off_out, off_group, off_kept, off_score, off_bk, off_cut;
    size_t off_tok, off_mend, off_aq, off_aw, off_ak, off_norm, off_gnorm, off_ls, off_ln, off_lr;   // with amx
    size_t off_keep, keep_size;           // with n_pass: the rows kept for each token, their scores, norms and places
    size_t off_ah, ah_size;               // and its query with the heads as the rows of the tiles
    size_t per_thread;
    size_t shared;                        // the scores of every token, when the threads share the rows
    size_t off_sh_group, off_sh_cnt;      // with par: the best row of every group, and the counts of a round
};

inline size_t idx512_pad(size_t n) {
    return (n + 63) & ~size_t(63);
}

bool idx512_make_plan(const struct ggml_tensor * dst, int nth, idx512_plan & p) {
    if (!idx512_enabled() || dst->op != GGML_OP_INDEXER_TOPK || dst->op_params[0] != (int32_t) GGML_UNARY_OP_RELU) {
        return false;
    }
    auto k = dst->src[0];
    auto q = dst->src[1];
    auto w = dst->src[2];
    auto m = dst->src[3];
    const bool select_groups = dst->op_params[2] != 0;
    auto top_k_out = dst->src[5];
    if (!select_groups && (dst->src[4] || top_k_out)) return false;   // rows given by a list: the other way
    if (k->type != GGML_TYPE_F16 || q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32) return false;
    if (m->type != GGML_TYPE_F32 && m->type != GGML_TYPE_F16 && m->type != GGML_TYPE_I32) return false;
    if (k->ne[2] != 1 || k->ne[3] != 1 || k->ne[0] != q->ne[0]) return false;
    if (q->ne[2] != m->ne[1] || q->ne[1] != w->ne[0] || q->ne[2] != w->ne[1]) return false;
    if (m->type != GGML_TYPE_I32 && m->ne[0] != k->ne[1]) return false;
    if (k->ne[0] <= 0 || k->ne[0] % 16 != 0 || k->ne[1] <= 0 || k->ne[1] % k_unit != 0) return false;
    if (q->ne[1] <= 0 || q->ne[2] <= 0 || k->ne[1] > INT32_MAX/2) return false;

    p.d          = (int) k->ne[0];
    p.n_head     = (int) q->ne[1];
    p.n_chunk    = (p.n_head + 31)/32;
    p.n_kv       = (int) k->ne[1];
    p.n_tok      = (int) q->ne[2];
    p.n_top      = (int) dst->ne[0];
    p.group_size = 0;
    p.n_b        = 0;
    p.n_top_out  = 0;
    if (select_groups) {
        const int group_size = (int) dst->op_params[1];
        if (group_size <= 1 || k_unit % group_size != 0) return false;
        p.group_size = group_size;
        p.n_b        = p.n_kv/group_size;
        if (p.n_top <= 0 || p.n_top > p.n_b) return false;
        if (top_k_out) {
            if (top_k_out->type != GGML_TYPE_I32 || top_k_out->ne[0] <= 0 || top_k_out->ne[0] > p.n_kv ||
                    top_k_out->ne[1] != q->ne[2]) return false;
            p.n_top_out = (int) top_k_out->ne[0];
        }
    } else if (p.n_top <= 0 || p.n_kv <= p.n_top) {
        return false;
    }
    p.bk       = dst->src[7];
    p.bk_block = p.bk ? (int) dst->op_params[3] : 0;
    p.bk_words = 0;
    if (p.bk) {
        if (select_groups || p.bk->type != GGML_TYPE_I32 || p.bk_block <= 0 || p.bk->ne[1] != q->ne[2]) return false;
        p.bk_words = ((p.n_kv + p.bk_block - 1)/p.bk_block + 31)/32;
    }

    p.batch = p.n_tok >= nth;
    const int par_mode = idx512_par_mode();
    p.par   = !p.batch && nth >= 2 && par_mode != 0 &&
              (par_mode == 2 || (4*p.n_tok <= nth && p.n_kv >= k_par_min_kv));
    // a mask of counts: a row is in view, and its score is the sum over the heads, or it is not
    // Not for a token alone: its rows are converted for it only, which takes longer than the products save. Measured on
    // 2 x 16 cores after 318,961 tokens, for the 8 layers with an indexer: 3.56 ms with the tiles and 3.32 without for
    // one token, 10.4 and 18.4 for 6.5 tokens.
    p.amx   = (p.batch || (p.par && p.n_tok > 1)) && m->type == GGML_TYPE_I32 && iqk_amx_indexer_fits(p.d, p.n_head) && idx512_amx_enabled();
    p.tile  = !p.batch ? 1 : p.amx ? std::max(1, std::min(k_amx_tile_max, k_amx_tile_rows/p.n_kv))
                                   : std::max(1, std::min(k_tile_max,     k_tile_rows/p.n_kv));
    p.rough = p.amx && p.group_size == 0 && idx512_rough_enabled();
    p.n_list = std::min(p.n_kv, std::max(4096, std::max(8*std::max(p.n_top, p.n_top_out), p.n_top*p.group_size)));
    // more rows are left after rough scores. The same room without them: a test goes from one to the other with the same memory
    if (p.amx && p.group_size == 0) p.n_list = std::max(p.n_list, p.n_kv/8);
    p.n_pass = p.batch && p.rough && p.n_kv >= k_pass_least && p.n_kv/8 >= p.n_top && idx512_one_pass_enabled() ? std::min(k_pass_max, (p.n_tok + nth - 1)/nth) : 0;
    p.n_keep = p.n_pass ? std::min(p.n_kv, std::max(4096, 8*p.n_top) + p.n_kv/32) : 0;
    p.n_list = std::max(p.n_list, p.n_keep);

    size_t off = 0;
    const int n_qt = p.amx ? 1 : p.tile;
    p.off_qt    = off; off += idx512_pad(sizeof(float)*n_qt*p.n_chunk*p.d*32);
    p.off_w     = off; off += idx512_pad(sizeof(float)*n_qt*p.n_chunk*32);
    p.off_kf    = off; off += idx512_pad(sizeof(float)*k_unit*p.d);
    p.off_keys  = off; off += idx512_pad(sizeof(uint32_t)*(p.n_kv + 16));
    p.off_tmp   = off; off += idx512_pad(sizeof(int32_t)*(p.n_kv + 16));
    p.off_out   = off; off += idx512_pad(sizeof(int32_t)*(std::max(p.n_top, p.n_top_out) + 16));
    p.off_group = off; off += idx512_pad(sizeof(float)*(p.n_b + 16));
    p.off_kept  = off; off += idx512_pad(sizeof(uint32_t)*((p.n_b + 31)/32));
    p.off_score = off; off += p.batch ? idx512_pad(sizeof(float)*p.tile*p.n_kv) : 0;
    p.off_bk    = off; off += idx512_pad(sizeof(uint32_t)*(p.batch ? std::max(p.tile, p.n_pass) : p.n_tok)*p.bk_words);
    p.off_cut   = off; off += p.par ? idx512_pad(sizeof(idx512_cut)*p.n_tok) : 0;
    if (p.amx) {
        const size_t nt = p.par ? p.n_tok : std::max(p.tile, p.n_pass);
        p.off_tok   = off; off += p.par ? idx512_pad(sizeof(int)*nt) : 0;
        p.off_mend  = off; off += p.par ? idx512_pad(sizeof(idx512_mend)*nt) : 0;
        p.off_aq    = off; off += (size_t) iqk_amx_indexer_query_size(p.d, p.n_head)*nt;
        p.off_aw    = off; off += idx512_pad(sizeof(float)*p.n_chunk*32)*nt;
        p.off_ak    = off; off += std::max((size_t) iqk_amx_indexer_keys_size(p.d), p.n_pass ? (size_t) 64*p.d*k_together_max : 0);
        p.off_norm  = off; off += idx512_pad(sizeof(float)*p.n_kv);
        p.off_gnorm = off; off += idx512_pad(sizeof(float)*(p.n_b + 16));
        p.off_ls    = off; off += idx512_pad(sizeof(float)*(p.n_list + 32));
        p.off_ln    = off; off += idx512_pad(sizeof(float)*(p.n_list + 32));
        p.off_lr    = off; off += idx512_pad(sizeof(int32_t)*(p.n_list + 32));
        p.keep_size = idx512_pad(sizeof(float)*(p.n_keep + 32));
        p.off_keep  = off; off += 3*p.keep_size*p.n_pass;
        p.ah_size   = (size_t) 64*p.d*p.n_chunk;
        p.off_ah    = off; off += p.ah_size*p.n_pass;
    }
    p.per_thread = off;
    size_t sh = p.batch ? 0 : idx512_pad(sizeof(float)*p.n_tok*p.n_kv);
    p.off_sh_group = sh; sh += p.par ? idx512_pad(sizeof(float)*(size_t) p.n_tok*p.n_b) : 0;
    p.off_sh_cnt   = sh; sh += p.par ? 2*sizeof(uint32_t)*k_cnt*(size_t) p.n_tok*nth : 0;
    p.shared     = sh;
    return true;
}

// r[j] holds 16 values of row j; after the call it holds the j-th value of the 16 rows
inline void idx512_transpose16(__m512 * r) {
    __m512 t[16], u[16];
    for (int i = 0; i < 16; i += 2) {
        t[i]   = _mm512_unpacklo_ps(r[i], r[i+1]);
        t[i+1] = _mm512_unpackhi_ps(r[i], r[i+1]);
    }
    for (int i = 0; i < 16; i += 4) {
        u[i]   = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(t[i]),   _mm512_castps_pd(t[i+2])));
        u[i+1] = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(t[i]),   _mm512_castps_pd(t[i+2])));
        u[i+2] = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(t[i+1]), _mm512_castps_pd(t[i+3])));
        u[i+3] = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(t[i+1]), _mm512_castps_pd(t[i+3])));
    }
    // u[4g+e] holds, in its 128-bit lane L, the values 4L+e of the rows 4g .. 4g+3
    for (int e = 0; e < 4; ++e) {
        const __m512 lo_a = _mm512_shuffle_f32x4(u[e],   u[4+e],  0x88);
        const __m512 hi_a = _mm512_shuffle_f32x4(u[e],   u[4+e],  0xdd);
        const __m512 lo_b = _mm512_shuffle_f32x4(u[8+e], u[12+e], 0x88);
        const __m512 hi_b = _mm512_shuffle_f32x4(u[8+e], u[12+e], 0xdd);
        r[e]      = _mm512_shuffle_f32x4(lo_a, lo_b, 0x88);
        r[8+e]    = _mm512_shuffle_f32x4(lo_a, lo_b, 0xdd);
        r[4+e]    = _mm512_shuffle_f32x4(hi_a, hi_b, 0x88);
        r[12+e]   = _mm512_shuffle_f32x4(hi_a, hi_b, 0xdd);
    }
}

// The query of a token, [head][d] with `stride` bytes from a head to the next, as [chunk of 32 heads][d][32]:
// the heads side by side. The heads a chunk does not have are zeros, and so are their weights.
void idx512_token(const idx512_plan & p, const char * q, size_t stride, const float * w, float * qt, float * wt) {
    for (int c = 0; c < p.n_chunk; ++c) {
        for (int v = 0; v < 2; ++v) {
            const int h0 = 32*c + 16*v;
            const int nh = std::max(0, std::min(16, p.n_head - h0));
            for (int j = 0; j < 16; ++j) {
                wt[32*c + 16*v + j] = j < nh ? w[h0 + j] : 0.0f;
            }
            float * out = qt + (size_t) c*p.d*32 + 16*v;
            for (int i0 = 0; i0 < p.d; i0 += 16) {
                __m512 r[16];
                for (int j = 0; j < 16; ++j) {
                    r[j] = j < nh ? _mm512_loadu_ps((const float *)(q + (size_t)(h0 + j)*stride) + i0) : _mm512_setzero_ps();
                }
                idx512_transpose16(r);
                for (int j = 0; j < 16; ++j) {
                    _mm512_storeu_ps(out + (size_t)(i0 + j)*32, r[j]);
                }
            }
        }
    }
}

inline void idx512_keys_f32(const char * k, size_t nb, int d, float * kf) {
    for (int r = 0; r < k_unit; ++r) {
        const __m256i * x = (const __m256i *)(k + r*nb);
        for (int i = 0; i < d/16; ++i) {
            _mm512_storeu_ps(kf + (size_t) r*d + 16*i, _mm512_cvtph_ps(_mm256_loadu_si256(x + i)));
        }
    }
}

// the sums of 4 registers, in one
inline __m128 idx512_hsum4(__m512 a, __m512 b, __m512 c, __m512 d) {
    const auto half = [] (__m512 x) {
        return _mm256_add_ps(_mm512_castps512_ps256(x), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(x), 1)));
    };
    const __m256 ab = _mm256_hadd_ps(half(a), half(b));
    const __m256 cd = _mm256_hadd_ps(half(c), half(d));
    const __m256 s  = _mm256_hadd_ps(ab, cd);
    return _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
}

// 8 key rows x of d values with the heads of a chunk, 16*nv of them:
//   score[r] += sum over the heads of w[h] * relu(x[r] . q[h])
// The score of a row does not depend on the 7 others. Not inlined: every score comes from the same instructions,
// that of a row computed again after the tiles as well.
template <int nv> __attribute__((noinline)) void idx512_rows8(int d, const float * x, const float * qt, const float * w, float * score) {
    __m512 acc[8*nv];
    for (int i = 0; i < 8*nv; ++i) acc[i] = _mm512_setzero_ps();
    const float * xr[8];
    for (int r = 0; r < 8; ++r) xr[r] = x + (size_t) r*d;
    for (int i = 0; i < d; ++i) {
        __m512 qv[nv];
        for (int v = 0; v < nv; ++v) qv[v] = _mm512_loadu_ps(qt + 32*(size_t) i + 16*v);
        for (int r = 0; r < 8; ++r) {
            const __m512 b = _mm512_set1_ps(xr[r][i]);
            for (int v = 0; v < nv; ++v) acc[nv*r + v] = _mm512_fmadd_ps(qv[v], b, acc[nv*r + v]);
        }
    }
    const __m512 zero = _mm512_setzero_ps();
    __m512 wv[nv];
    for (int v = 0; v < nv; ++v) wv[v] = _mm512_loadu_ps(w + 16*v);
    __m512 s[8];
    for (int r = 0; r < 8; ++r) {
        s[r] = _mm512_mul_ps(_mm512_max_ps(acc[nv*r], zero), wv[0]);
        for (int v = 1; v < nv; ++v) s[r] = _mm512_fmadd_ps(_mm512_max_ps(acc[nv*r + v], zero), wv[v], s[r]);
    }
    const __m256 sums = _mm256_set_m128(idx512_hsum4(s[4], s[5], s[6], s[7]), idx512_hsum4(s[0], s[1], s[2], s[3]));
    _mm256_storeu_ps(score, _mm256_add_ps(_mm256_loadu_ps(score), sums));
}

// the scores of the unit of rows in kf for one token, added to what the mask put there
inline void idx512_unit(const idx512_plan & p, const float * kf, const float * qt, const float * wt, float * score) {
    for (int c = 0; c < p.n_chunk; ++c) {
        const float * qc = qt + (size_t) c*p.d*32;
        const float * wc = wt + 32*c;
        if (p.n_head - 32*c > 16) {
            for (int r = 0; r < k_unit; r += 8) idx512_rows8<2>(p.d, kf + (size_t) r*p.d, qc, wc, score + r);
        } else {
            for (int r = 0; r < k_unit; r += 8) idx512_rows8<1>(p.d, kf + (size_t) r*p.d, qc, wc, score + r);
        }
    }
}

// the bitmap of the blocks token iq keeps (ggml_indexer_topk_set_block_keep)
inline void idx512_block_bits(const idx512_plan & p, int iq, uint32_t * bits) {
    std::memset(bits, 0, sizeof(uint32_t)*p.bk_words);
    const int n_blocks = (p.n_kv + p.bk_block - 1)/p.bk_block;
    const int32_t * ids = (const int32_t *)((const char *) p.bk->data + (size_t) iq*p.bk->nb[1]);
    for (int j = 0; j < (int) p.bk->ne[0]; ++j) {
        const int b = ids[j];
        if (b >= 0 && b < n_blocks) bits[b >> 5] |= 1u << (b & 31);
    }
}

// which of the rows ik .. ik+31 are in kept blocks, one bit per row
inline uint32_t idx512_kept_rows(const idx512_plan & p, const uint32_t * bits, int ik) {
    auto kept = [bits](int b) { return (bits[b >> 5] >> (b & 31)) & 1u; };
    const int block = p.bk_block;
    if (block % k_unit == 0) {
        return kept(ik/block) ? 0xffffffffu : 0u;   // the unit is in one block
    }
    if (k_unit % block == 0) {
        // the blocks of the unit are side by side in one word of the bitmap (ik is a multiple of 32)
        const int nb = k_unit/block, b0 = ik/block;
        const uint32_t blk = (uint32_t) ((bits[b0 >> 5] >> (b0 & 31)) & ((1ull << nb) - 1));
        if (blk == 0) return 0u;
        if (blk == (uint32_t) ((1ull << nb) - 1)) return 0xffffffffu;
        uint32_t rows = 0;
        for (int j = 0; j < nb; ++j) {
            if ((blk >> j) & 1u) rows |= (uint32_t) (((1ull << block) - 1) << (j*block));
        }
        return rows;
    }
    uint32_t rows = 0;
    for (int r = 0; r < k_unit; ++r) {
        rows |= kept((ik + r)/block) << r;
    }
    return rows;
}

// The units of rows [u0, u1) of thread ith, for tokens that all the threads compute together: every thread gets as much to do, by an
// estimate that every thread makes alike. A unit has its keys to be converted if a token looks at it, then the products of each
// token that does, and whatever the tokens look at, their scores are gone through a few times to choose among them. bits: the
// blocks that each token keeps, idx512_block_bits() for all of them, if they do not look at all the rows.
struct idx512_share_words {
    const idx512_plan & p;
    const uint32_t * bits;
    int per_block;         // units of a block, or 1 with several blocks in a unit
    int in_unit;           // blocks in a unit, or 1
    uint32_t first;        // the bit of the first block of every unit in a word
    // units of a word of the bitmap: with 32 blocks of b rows, b
    int units() const { return p.bk_block; }
    uint32_t looked_at(int t, int w) const {
        uint32_t x = bits[(size_t) t*p.bk_words + w];
        for (int s = 1; s < in_unit; s *= 2) x |= x >> s;
        return x & first;
    }
};
constexpr int64_t k_share_keys = 16, k_share_token = 7, k_share_row = 1;   // measured per unit: about 2, 0.8 and 0.15 us (rhel8-b5497)

void idx512_share(const idx512_plan & p, const struct ggml_tensor * m, const uint32_t * bits, int ith, int nth, int & u0, int & u1) {
    const int n_unit = p.n_kv/k_unit;
    u0 = (int)((int64_t) n_unit*ith/nth);
    u1 = (int)((int64_t) n_unit*(ith + 1)/nth);
    if (!idx512_shares_enabled() || m->type != GGML_TYPE_I32) return;
    const int64_t row = k_share_row*p.n_tok;
    if (!p.bk) {
        // the rows up to the last one in view
        int n_visible = 0;
        for (int t = 0; t < p.n_tok; ++t) n_visible = std::max(n_visible, *(const int32_t *)((const char *) m->data + (size_t) t*m->nb[1]));
        const int64_t seen = std::min<int64_t>(n_unit, ((int64_t) std::max(0, n_visible) + k_unit - 1)/k_unit);
        const int64_t full = k_share_keys + k_share_token*p.n_tok + row, all = seen*full + (n_unit - seen)*row;
        auto cut = [&](int i) {
            const int64_t want = all*i/nth;
            return (int) (want <= seen*full ? (want + full - 1)/full : seen + (want - seen*full + row - 1)/row);
        };
        u0 = cut(ith);
        u1 = cut(ith + 1);
        return;
    }
    const int b = p.bk_block;
    if ((b & (b - 1)) != 0) return;   // blocks that do not go with the units
    const idx512_share_words s = { p, bits, std::max(1, b/k_unit), std::max(1, k_unit/b),
        b >= k_unit ? 0xffffffffu : b == 16 ? 0x55555555u : b == 8 ? 0x11111111u : b == 4 ? 0x01010101u : b == 2 ? 0x00010001u : 1u };
    auto word = [&](int w) {
        uint32_t any = 0;
        int64_t  tokens = 0;
        for (int t = 0; t < p.n_tok; ++t) {
            const uint32_t x = s.looked_at(t, w);
            any    |= x;
            tokens += __builtin_popcount(x);
        }
        return s.per_block*(k_share_keys*__builtin_popcount(any) + k_share_token*tokens) + row*std::min(s.units(), n_unit - w*s.units());
    };
    const int n_word = (n_unit + s.units() - 1)/s.units();
    int64_t all = 0;
    for (int w = 0; w < n_word; ++w) all += word(w);
    // the first unit with so much before it
    const int64_t want[2] = { all*ith/nth, all*(ith + 1)/nth };
    int * const out[2] = { &u0, &u1 };
    int64_t before = 0;
    int k = 0;
    for (int w = 0; w < n_word && k < 2; ++w) {
        const int64_t here = word(w);
        while (k < 2 && want[k] <= before + here) {
            int u = w*s.units();
            for (int64_t sum = before; sum < want[k]; ++u) {
                const int bit = u % s.units()/s.per_block*s.in_unit;
                int looking = 0;
                for (int t = 0; t < p.n_tok; ++t) looking += s.looked_at(t, w) >> bit & 1;
                sum += (looking ? k_share_keys : 0) + k_share_token*looking + row;
            }
            *out[k++] = std::min(u, n_unit);   // the last block may have fewer rows than the others
        }
        before += here;
    }
    for (; k < 2; ++k) *out[k] = n_unit;
}

// The mask of the rows ik .. ik+31 of token iq into s. False when it hides them all: their scores are -inf
// whatever the keys hold, so nothing has to be multiplied. Rows outside the kept rows (one bit each) are hidden.
inline bool idx512_mask_unit(const struct ggml_tensor * m, int iq, int ik, float * s, uint32_t kept = 0xffffffffu) {
    const char * row = (const char *) m->data + (size_t) iq*m->nb[1];
    const __m512 ninf = _mm512_set1_ps(-INFINITY);
    if (kept == 0) {
        _mm512_storeu_ps(s, ninf);
        _mm512_storeu_ps(s + 16, ninf);
        return false;
    }
    if (kept != 0xffffffffu) {
        // the mask as for every row, then -inf over the rows of the blocks that are not kept
        idx512_mask_unit(m, iq, ik, s);
        const __m512 a = _mm512_mask_blend_ps((__mmask16) (kept & 0xffff), ninf, _mm512_loadu_ps(s));
        const __m512 b = _mm512_mask_blend_ps((__mmask16) (kept >> 16),    ninf, _mm512_loadu_ps(s + 16));
        _mm512_storeu_ps(s, a);
        _mm512_storeu_ps(s + 16, b);
        return (_mm512_cmp_ps_mask(a, ninf, _CMP_EQ_OQ) & _mm512_cmp_ps_mask(b, ninf, _CMP_EQ_OQ)) != 0xffff;
    }
    if (m->type == GGML_TYPE_I32) {
        const int n_visible = *(const int32_t *) row;
        if (ik >= n_visible) {
            _mm512_storeu_ps(s, ninf);
            _mm512_storeu_ps(s + 16, ninf);
            return false;
        }
        const __m512i first = _mm512_add_epi32(_mm512_set1_epi32(ik), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
        const __m512i nv    = _mm512_set1_epi32(n_visible);
        _mm512_storeu_ps(s,      _mm512_mask_blend_ps(_mm512_cmplt_epi32_mask(first, nv), ninf, _mm512_setzero_ps()));
        _mm512_storeu_ps(s + 16, _mm512_mask_blend_ps(_mm512_cmplt_epi32_mask(_mm512_add_epi32(first, _mm512_set1_epi32(16)), nv),
                    ninf, _mm512_setzero_ps()));
        return true;
    }
    __m512 a, b;
    if (m->type == GGML_TYPE_F32) {
        a = _mm512_loadu_ps((const float *) row + ik);
        b = _mm512_loadu_ps((const float *) row + ik + 16);
    } else {
        a = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)((const ggml_fp16_t *) row + ik)));
        b = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)((const ggml_fp16_t *) row + ik + 16)));
    }
    _mm512_storeu_ps(s, a);
    _mm512_storeu_ps(s + 16, b);
    return (_mm512_cmp_ps_mask(a, ninf, _CMP_EQ_OQ) & _mm512_cmp_ps_mask(b, ninf, _CMP_EQ_OQ)) != 0xffff;
}

// how many of the n keys are at least t; n is a multiple of 16
inline uint32_t idx512_count_ge(const uint32_t * keys, int n, uint32_t t) {
    const __m512i tv  = _mm512_set1_epi32((int) t);
    const __m512i one = _mm512_set1_epi32(1);
    __m512i acc = _mm512_setzero_si512();
    for (int j = 0; j < n; j += 16) {
        const __mmask16 ge = _mm512_cmpge_epu32_mask(_mm512_loadu_si512((const void *)(keys + j)), tv);
        acc = _mm512_mask_add_epi32(acc, ge, acc, one);
    }
    return (uint32_t) _mm512_reduce_add_epi32(acc);
}

// The keys of n scores, in the order of the scores: negative values have their bits turned, the others get the top
// bit. What is after the n scores, up to a multiple of 16, gets the key 0, which is under every value asked for.
// Returns that multiple.
inline int idx512_make_keys(int n, const float * score, uint32_t * keys) {
    const int n16 = (n + 15) & ~15;
    const __m512i top = _mm512_set1_epi32((int) 0x80000000u);
    for (int j = 0; j < n16; j += 16) {
        const __mmask16 valid = n - j >= 16 ? (__mmask16) 0xffff : (__mmask16) ((1u << (n - j)) - 1);
        const __m512i x = _mm512_castps_si512(_mm512_maskz_loadu_ps(valid, score + j));
        const __m512i key = _mm512_xor_si512(x, _mm512_or_si512(_mm512_srai_epi32(x, 31), top));
        _mm512_storeu_si512((void *)(keys + j), _mm512_maskz_mov_epi32(valid, key));
    }
    return n16;
}

// the key of the n_top-th highest score: the highest value that n_top keys reach
inline uint32_t idx512_nth_key(const uint32_t * keys, int n16, int n_top) {
    uint32_t thr = 0;
    for (uint32_t bit = 0x80000000u; bit != 0; bit >>= 1) {
        if (idx512_count_ge(keys, n16, thr | bit) >= (uint32_t) n_top) {
            thr |= bit;
        }
    }
    return thr;
}

// The n_top highest of the n scores: their places, in no particular order, into out, which has room for 16
// more. keys and tmp have room for n + 16. With equal scores at the limit, the first ones are taken.
void idx512_select(int n, int n_top, const float * score, int32_t * out, uint32_t * keys, int32_t * tmp) {
    if (n_top >= n) {
        for (int j = 0; j < n; ++j) out[j] = j;
        return;
    }
    const int      n16 = idx512_make_keys(n, score, keys);
    const uint32_t thr = idx512_nth_key(keys, n16, n_top);
    const uint32_t n_over = thr == 0xffffffffu ? 0 : idx512_count_ge(keys, n16, thr + 1);
    const int      n_at   = n_top - (int) n_over;   // of the keys equal to thr, the first ones are taken
    // the rows over thr, then those at it. The padding is masked out of the latter: thr is its key, 0, when
    // rows that score a NaN with the sign set have to be taken.
    const __m512i tv = _mm512_set1_epi32((int) thr);
    __m512i idx = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    int n_out = 0, n_eq = 0;
    for (int j = 0; j < n16; j += 16) {
        const __mmask16 valid = n - j >= 16 ? (__mmask16) 0xffff : (__mmask16) ((1u << (n - j)) - 1);
        const __m512i key = _mm512_loadu_si512((const void *)(keys + j));
        const __mmask16 over = _mm512_cmpgt_epu32_mask(key, tv);
        _mm512_storeu_si512((void *)(out + n_out), _mm512_maskz_compress_epi32(over, idx));
        n_out += __builtin_popcount((unsigned) over);
        if (n_eq < n_at) {
            const __mmask16 at = _mm512_cmpeq_epu32_mask(key, tv) & valid;
            _mm512_storeu_si512((void *)(tmp + n_eq), _mm512_maskz_compress_epi32(at, idx));
            n_eq += __builtin_popcount((unsigned) at);
        }
        idx = _mm512_add_epi32(idx, _mm512_set1_epi32(16));
    }
    for (int j = 0; j < n_at; ++j) out[n_out + j] = tmp[j];
}

// the highest score of every group of rows
void idx512_group_max(int n_b, int group_size, const float * score, float * group) {
    if (group_size == 8) {
        for (int b = 0; b < n_b; ++b) {
            const __m256 v = _mm256_loadu_ps(score + 8*b);
            __m128 mx = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
            mx = _mm_max_ps(mx, _mm_movehl_ps(mx, mx));
            mx = _mm_max_ss(mx, _mm_movehdup_ps(mx));
            group[b] = _mm_cvtss_f32(mx);
        }
        return;
    }
    for (int b = 0; b < n_b; ++b) {
        const float * s = score + (size_t) b*group_size;
        float mx = s[0];
        for (int i = 1; i < group_size; ++i) mx = std::max(mx, s[i]);
        group[b] = mx;
    }
}

// What is given for token iq once its scores are known. The scores are changed when rows are chosen inside
// the groups.
void idx512_finish(const idx512_plan & p, struct ggml_tensor * dst, int iq, float * score, char * slice) {
    auto keys  = (uint32_t *)(slice + p.off_keys);
    auto tmp   = (int32_t  *)(slice + p.off_tmp);
    auto out   = (int32_t  *)(slice + p.off_out);
    auto ids   = (char *) dst->data + (size_t) iq*dst->nb[1];
    if (p.group_size == 0) {
        idx512_select(p.n_kv, p.n_top, score, out, keys, tmp);
        std::memcpy(ids, out, sizeof(int32_t)*p.n_top);
        return;
    }
    // the groups with the best row; the last group with a row in view is always among them
    auto group = (float *)(slice + p.off_group);
    idx512_group_max(p.n_b, p.group_size, score, group);
    for (int b = p.n_b - 1; b >= 0; --b) {
        if (group[b] > -INFINITY) {
            group[b] = FLT_MAX;
            break;
        }
    }
    idx512_select(p.n_b, p.n_top, group, out, keys, tmp);
    std::memcpy(ids, out, sizeof(int32_t)*p.n_top);
    auto top_k_out = dst->src[5];
    if (!top_k_out) {
        return;
    }
    // then the best rows of these groups
    if (p.n_top < p.n_b) {
        auto kept = (uint32_t *)(slice + p.off_kept);
        std::memset(kept, 0, sizeof(uint32_t)*((p.n_b + 31)/32));
        for (int j = 0; j < p.n_top; ++j) {
            kept[out[j] >> 5] |= 1u << (out[j] & 31);
        }
        for (int b = 0; b < p.n_b; ++b) {
            if ((kept[b >> 5] & (1u << (b & 31))) == 0) {
                float * s = score + (size_t) b*p.group_size;
                for (int i = 0; i < p.group_size; ++i) s[i] = -INFINITY;
            }
        }
    }
    idx512_select(p.n_kv, p.n_top_out, score, out, keys, tmp);
    std::memcpy((char *) top_k_out->data + (size_t) iq*top_k_out->nb[1], out, sizeof(int32_t)*p.n_top_out);
}

// ------------------------------------------------------------------------------------------------------------
// The rows to compute again
//
// The tiles give a score s for a row whose score on the AVX-512 kernel, S, is between lo = s - (e*norm + a) and
// hi = s + (e*norm + a). Let T be the n-th highest S, the one the selection turns on.
//   - L = the lowest lo of n rows or more: these rows have S >= L, so T >= L;
//   - U = the highest hi of all the rows but n - 1 at most: only the others can have S > U, so T <= U.
// The n rows with the highest s give the one, and the rows that are not over the n-th highest s the other. A row
// with hi < L is then under T, and one with lo > U over it, whatever their S. Once the rest have their S in place
// of s, the n-th highest value is T, the rows over it are those with S > T and the rows at it those with S = T:
// the selection takes the same rows, and as it goes through them in the same order, it writes them in the same
// order. The same goes for the best rows of the groups, with the largest norm of a group.
// ------------------------------------------------------------------------------------------------------------

constexpr float k_amx_max_norm = 1e7f;   // no row of 1024 finite f16 values has a norm over it

// The key of a value, as idx512_select orders them
inline __m512i idx512_key(__m512 x) {
    const __m512i xi = _mm512_castps_si512(x);
    return _mm512_xor_si512(xi, _mm512_or_si512(_mm512_srai_epi32(xi, 31), _mm512_set1_epi32((int) 0x80000000u)));
}

inline uint32_t idx512_key1(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u ^ ((uint32_t) ((int32_t) u >> 31) | 0x80000000u);
}

inline float idx512_unkey(uint32_t key) {
    const uint32_t u = key & 0x80000000u ? key ^ 0x80000000u : ~key;
    float x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

// what the bound needs to know of a token: its queries and its weights
idx512_tok idx512_tok_bound(const idx512_plan & p, const char * q, size_t stride, const float * w) {
    double sum = 0, sum_w = 0, max_q = 0;
    for (int h = 0; h < p.n_head; ++h) {
        // in double precision: no square is too large or too small
        const float * x = (const float *)(q + (size_t) h*stride);
        __m512d acc = _mm512_setzero_pd();
        for (int i = 0; i < p.d; i += 8) {
            const __m512d v = _mm512_cvtps_pd(_mm256_loadu_ps(x + i));
            acc = _mm512_fmadd_pd(v, v, acc);
        }
        const double nq = std::sqrt(_mm512_reduce_add_pd(acc)), aw = std::fabs((double) w[h]);
        sum   += aw*nq;
        sum_w += aw;
        max_q  = nq > max_q ? nq : nq == nq ? max_q : INFINITY;
    }
    idx512_tok t;
    // far from the largest float, so that nothing on the way to a score is infinite
    t.usable = sum < 1e25 && sum_w < 1e25 && max_q < 1e25;
    t.wanted = false;
    t.e = t.usable ? (float) (1.000001*iqk_amx_indexer_bound(p.d, p.n_head)*sum) : 0.0f;
    t.a = t.usable ? (float) (1.000001*(1 + sum_w)*0x1p-96) : 0.0f;
    return t;
}

// The bound of a token for its rough scores, see iqk_amx_indexer_query_norms: with x a row and x2 its second part, and the sums
// over the heads, they are off by  sum |w|*|Q1| * |x2|  +  sum |w|*|q - Q1| * |x|  at most, and by what the bound of the three
// products allows for the roundings. As e*(|x| + ratio*|x2|), with e here and the ratio returned; a larger ratio will do too.
float idx512_tok_rough(const idx512_plan & p, idx512_mend & c) {
    double q1[1024], rest[1024], first = 0, second = 1.0000001*c.fine_e;
    iqk_amx_indexer_query_norms(p.d, p.n_head, (const float *) c.q, c.stride, q1, rest);
    for (int h = 0; h < p.n_head; ++h) {
        const double aw = std::fabs((double) c.w[h]);
        first  += aw*q1[h];
        second += aw*rest[h];
    }
    // the norms of the rows are computed in fp32: 1.002 is more than they can be short of
    c.tok.e = (float) (1.002*second);
    return second > 0 ? (float) (1.0001*first/second) : 0.0f;
}

// The scores of the AVX-512 kernel for n rows that are in view, eight at a time: put(j, score) for the row rows[j]
template <typename F>
void idx512_exact_rows(const idx512_plan & p, const struct ggml_tensor * k, const float * qt, const float * wt,
        const int32_t * rows, int n, float * kf, F && put) {
    for (int j0 = 0; j0 < n; j0 += 8) {
        const int nr = std::min(8, n - j0);
        for (int r = 0; r < 8; ++r) {
            const int row = rows[j0 + std::min(r, nr - 1)];
            const __m256i * x = (const __m256i *)((const char *) k->data + (size_t) row*k->nb[1]);
            for (int i = 0; i < p.d/16; ++i) {
                _mm512_storeu_ps(kf + (size_t) r*p.d + 16*i, _mm512_cvtph_ps(_mm256_loadu_si256(x + i)));
            }
        }
        float s8[8] = {};
        for (int c = 0; c < p.n_chunk; ++c) {
            const float * qc = qt + (size_t) c*p.d*32;
            if (p.n_head - 32*c > 16) idx512_rows8<2>(p.d, kf, qc, wt + 32*c, s8);
            else                      idx512_rows8<1>(p.d, kf, qc, wt + 32*c, s8);
        }
        for (int r = 0; r < nr; ++r) put(j0 + r, s8[r]);
    }
}

// L and U of the n scores: the rows whose key is at least k0 give L, those whose key is at most k1 give U
inline void idx512_bracket(int n, const float * score, const float * norm, const idx512_tok & t, uint32_t k0, uint32_t k1,
        float & L, float & U) {
    const __m512 e = _mm512_set1_ps(t.e), a = _mm512_set1_ps(t.a);
    const __m512i v0 = _mm512_set1_epi32((int) k0), v1 = _mm512_set1_epi32((int) k1);
    __m512 lo = _mm512_set1_ps(INFINITY), hi = _mm512_set1_ps(-INFINITY);
    for (int j = 0; j < n; j += 16) {
        const __mmask16 valid = n - j >= 16 ? (__mmask16) 0xffff : (__mmask16) ((1u << (n - j)) - 1);
        const __m512  s   = _mm512_maskz_loadu_ps(valid, score + j);
        const __m512  err = _mm512_fmadd_ps(e, _mm512_maskz_loadu_ps(valid, norm + j), a);
        const __m512i key = idx512_key(s);
        lo = _mm512_mask_min_ps(lo, _mm512_mask_cmpge_epu32_mask(valid, key, v0), lo, _mm512_sub_ps(s, err));
        hi = _mm512_mask_max_ps(hi, _mm512_mask_cmple_epu32_mask(valid, key, v1), hi, _mm512_add_ps(s, err));
    }
    L = _mm512_reduce_min_ps(lo);
    U = _mm512_reduce_max_ps(hi);
}

// The places of the scores that [L, U] leaves undecided, into out, which has room for 16 more. Rows out of view
// and the group that is always chosen (FLT_MAX) are what they are.
inline int idx512_undecided(int n, const float * score, const float * norm, const idx512_tok & t, float L, float U, int32_t * out) {
    const __m512 e = _mm512_set1_ps(t.e), a = _mm512_set1_ps(t.a), l = _mm512_set1_ps(L), u = _mm512_set1_ps(U);
    const __m512 none = _mm512_set1_ps(-INFINITY), always = _mm512_set1_ps(FLT_MAX);
    __m512i idx = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    int n_out = 0;
    for (int j = 0; j < n; j += 16) {
        const __mmask16 valid = n - j >= 16 ? (__mmask16) 0xffff : (__mmask16) ((1u << (n - j)) - 1);
        const __m512 s   = _mm512_maskz_loadu_ps(valid, score + j);
        const __m512 err = _mm512_fmadd_ps(e, _mm512_maskz_loadu_ps(valid, norm + j), a);
        __mmask16 in = _mm512_mask_cmp_ps_mask(valid, _mm512_add_ps(s, err), l, _CMP_GE_OQ);
        in = _mm512_mask_cmp_ps_mask(in, _mm512_sub_ps(s, err), u, _CMP_LE_OQ);
        in = _mm512_mask_cmp_ps_mask(in, s, none, _CMP_GT_OQ);
        in = _mm512_mask_cmp_ps_mask(in, s, always, _CMP_LT_OQ);
        if (in) {
            _mm512_storeu_si512((void *)(out + n_out), _mm512_maskz_compress_epi32(in, idx));
            n_out += __builtin_popcount((unsigned) in);
        }
        idx = _mm512_add_epi32(idx, _mm512_set1_epi32(16));
    }
    return n_out;
}

// The scores that are at least cut, with their norms and their rows: ls, ln, lr have room for cap + 32. Returns
// how many there are, or cap + 1 if they are more than cap.
inline int idx512_list(int n, const float * score, const float * norm, float cut, int cap, float * ls, float * ln, int32_t * lr) {
    const __m512 c = _mm512_set1_ps(cut);
    __m512i idx = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    int n_out = 0;
    for (int j = 0; j < n; j += 16) {
        const __m512 s = _mm512_loadu_ps(score + j);   // n is a multiple of 32
        const __mmask16 in = _mm512_cmp_ps_mask(s, c, _CMP_GE_OQ);
        if (in) {
            _mm512_storeu_ps(ls + n_out, _mm512_maskz_compress_ps(in, s));
            _mm512_storeu_ps(ln + n_out, _mm512_maskz_compress_ps(in, _mm512_loadu_ps(norm + j)));
            _mm512_storeu_si512((void *)(lr + n_out), _mm512_maskz_compress_epi32(in, idx));
            n_out += __builtin_popcount((unsigned) in);
            if (n_out > cap) return cap + 1;
        }
        idx = _mm512_add_epi32(idx, _mm512_set1_epi32(16));
    }
    return n_out;
}

// The n scores that are at least cut, with their places i0 + j: ls and lr have room for cap + 32. Returns how many there are, or
// cap + 1 if they are more than cap.
inline int idx512_at_least(int n, int i0, const float * score, float cut, int cap, float * ls, int32_t * lr) {
    const __m512 c = _mm512_set1_ps(cut);
    __m512i idx = _mm512_add_epi32(_mm512_set1_epi32(i0), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
    int n_out = 0;
    for (int j = 0; j < n; j += 16) {
        const __m512 s = _mm512_loadu_ps(score + j);   // n is a multiple of 32
        const __mmask16 in = _mm512_cmp_ps_mask(s, c, _CMP_GE_OQ);
        if (in) {
            _mm512_storeu_ps(ls + n_out, _mm512_maskz_compress_ps(in, s));
            _mm512_storeu_si512((void *)(lr + n_out), _mm512_maskz_compress_epi32(in, idx));
            n_out += __builtin_popcount((unsigned) in);
            if (n_out > cap) return cap + 1;
        }
        idx = _mm512_add_epi32(idx, _mm512_set1_epi32(16));
    }
    return n_out;
}

// A score that a little more than n_top of the n are likely to reach, from 4096 of them; -infinity for no idea
inline float idx512_guess(int n, int n_top, const float * score, float * sample, uint32_t * keys) {
    constexpr int m = 4096;
    if (n < 2*m) return -INFINITY;
    const double f = (double) n_top/n*m;             // how many of the sample are expected among the n_top highest
    const int    r = (int) (1.25*f + 4*std::sqrt(f) + 4);
    if (r > m/2) return -INFINITY;
    for (int j = 0; j < m; ++j) sample[j] = score[(size_t) ((double) n/m*j)];
    return idx512_unkey(idx512_nth_key(keys, idx512_make_keys(m, sample, keys), r));
}

// For the profile: rows that were scored, that the first product left undecided, and that got the exact score
std::atomic<int64_t> idx512_n_scored{0}, idx512_n_rough{0}, idx512_n_exact{0};
// tokens finished after one pass over the keys, and those that had to be computed again the other way
std::atomic<int64_t> idx512_n_passes{0}, idx512_n_left{0};

// the scores of the rows rows[0..n), exact, through put(j, score)
template <typename F>
void idx512_mend_rows(const idx512_plan & p, idx512_mend & c, const int32_t * rows, int n, F && put) {
    idx512_n_exact.fetch_add(n, std::memory_order_relaxed);
    auto qt = (float *)(c.slice + p.off_qt);
    auto wt = (float *)(c.slice + p.off_w);
    if (n > 0 && !c.have_qt) {
        idx512_token(p, c.q, c.stride, c.w, qt, wt);
        c.have_qt = true;
    }
    idx512_exact_rows(p, c.k, qt, wt, rows, n, (float *)(c.slice + p.off_kf), put);
}

constexpr int k_refine_min = 48;   // undecided rows from which on the tiles are worth it, before the exact scores

// The n rows of a list whose rough scores are undecided, at the places at[], get the scores of the three products, and c their
// bound. The others are decided: the scores of those that are among the highest whatever the undecided ones turn out to be
// become FLT_MAX, those of the rest -infinity.
void idx512_refine_list(const idx512_plan & p, idx512_mend & c, int n_list, float * ls, float * ln, const int32_t * lr,
        const int32_t * at, int n, float L, float U) {
    const __m512 e = _mm512_set1_ps(c.tok.e), a = _mm512_set1_ps(c.tok.a), l = _mm512_set1_ps(L), u = _mm512_set1_ps(U);
    for (int j = 0; j < n_list; j += 16) {
        const __mmask16 valid = n_list - j >= 16 ? (__mmask16) 0xffff : (__mmask16) ((1u << (n_list - j)) - 1);
        const __m512 s   = _mm512_maskz_loadu_ps(valid, ls + j);
        const __m512 err = _mm512_fmadd_ps(e, _mm512_maskz_loadu_ps(valid, ln + j), a);
        const __mmask16 out = _mm512_mask_cmp_ps_mask(valid, _mm512_add_ps(s, err), l, _CMP_LT_OQ);
        const __mmask16 in  = _mm512_mask_cmp_ps_mask(valid, _mm512_sub_ps(s, err), u, _CMP_GT_OQ);
        _mm512_mask_storeu_ps(ls + j, out, _mm512_set1_ps(-INFINITY));
        _mm512_mask_storeu_ps(ls + j, in,  _mm512_set1_ps(FLT_MAX));
    }
    iqk_amx_tiles_begin();
    for (int j0 = 0; j0 < n; j0 += k_unit) {
        const int nr = std::min(k_unit, n - j0);
        const uint16_t * rows[k_unit];
        for (int r = 0; r < k_unit; ++r) {
            rows[r] = (const uint16_t *)((const char *) c.k->data + (size_t) lr[at[j0 + std::min(r, nr - 1)]]*c.k->nb[1]);
        }
        alignas(64) float norm[k_unit], score[k_unit] = {};
        float * ps = score;
        const void * pq = c.aq;
        iqk_amx_indexer_keys(p.d, rows, c.slice + p.off_ak, norm, nullptr, 2, nullptr);
        iqk_amx_indexer_scores(p.d, p.n_head, c.slice + p.off_ak, 1, &pq, &c.aw, &ps, 0);
        for (int r = 0; r < nr; ++r) {
            ls[at[j0 + r]] = score[r];
            ln[at[j0 + r]] = norm[r];
        }
    }
    iqk_amx_tiles_end();
    c.tok.e = c.fine_e;
    c.rough = false;
}

// The n_top highest of the n_list rows of the list, n_list >= n_top, into ids. Every row that is not in the list
// scores less than `below`. False, and nothing done, if such a row could be among the highest.
bool idx512_finish_list(const idx512_plan & p, idx512_mend & c, int n_list, int n_top, float below, int32_t * ids) {
    auto keys = (uint32_t *)(c.slice + p.off_keys);
    auto tmp  = (int32_t  *)(c.slice + p.off_tmp);
    auto out  = (int32_t  *)(c.slice + p.off_out);
    auto ls   = (float    *)(c.slice + p.off_ls);
    auto ln   = (float    *)(c.slice + p.off_ln);
    auto lr   = (int32_t  *)(c.slice + p.off_lr);
    const uint32_t thr = idx512_nth_key(keys, idx512_make_keys(n_list, ls, keys), n_top);
    float L, U;
    idx512_bracket(n_list, ls, ln, c.tok, thr, thr, L, U);
    if (below >= L) return false;
    int n = idx512_undecided(n_list, ls, ln, c.tok, L, U, tmp);
    if (c.rough) {
        idx512_n_rough.fetch_add(n, std::memory_order_relaxed);
        if (n > k_refine_min) {
            idx512_refine_list(p, c, n_list, ls, ln, lr, tmp, n, L, U);
            const uint32_t fine = idx512_nth_key(keys, idx512_make_keys(n_list, ls, keys), n_top);
            idx512_bracket(n_list, ls, ln, c.tok, fine, fine, L, U);
            n = idx512_undecided(n_list, ls, ln, c.tok, L, U, tmp);
        }
    }
    // keys is free here: the rows of these places
    auto rows = (int32_t *) keys;
    for (int j = 0; j < n; ++j) rows[j] = lr[tmp[j]];
    idx512_mend_rows(p, c, rows, n, [&](int j, float x) { ls[tmp[j]] = x; });
    ls[n_list] = -INFINITY;   // never taken: with it there are more than n_top, and the rows at the cut come last
    idx512_select(n_list + 1, n_top, ls, out, keys, tmp);
    for (int j = 0; j < n_top; ++j) ids[j] = lr[out[j]];
    return true;
}

// The scores that decide which are the n_top highest of all the rows of a token, made exact in place
void idx512_mend_scores(const idx512_plan & p, idx512_mend & c, int n_top, float * score) {
    auto keys = (uint32_t *)(c.slice + p.off_keys);
    auto tmp  = (int32_t  *)(c.slice + p.off_tmp);
    const uint32_t thr = idx512_nth_key(keys, idx512_make_keys(p.n_kv, score, keys), n_top);
    if (thr <= idx512_key1(-INFINITY)) return;   // fewer rows in view than wanted: all of them are taken
    float L, U;
    idx512_bracket(p.n_kv, score, c.norm, c.tok, thr, thr, L, U);
    const int n = idx512_undecided(p.n_kv, score, c.norm, c.tok, L, U, tmp);
    if (c.rough) idx512_n_rough.fetch_add(n, std::memory_order_relaxed);
    idx512_mend_rows(p, c, tmp, n, [&](int j, float x) { score[tmp[j]] = x; });
}

// The rows in view of the groups ids[0..n) of [0, n_b), and then the best of each of these groups, exact.
// rows has room for the rows of the groups.
void idx512_mend_groups(const idx512_plan & p, idx512_mend & c, const int32_t * ids, int n, float * score, float * group, int32_t * rows) {
    const int gs = p.group_size;
    int n_rows = 0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < gs; ++i) {
            const int row = ids[j]*gs + i;
            if (score[row] > -INFINITY) rows[n_rows++] = row;
        }
    }
    idx512_mend_rows(p, c, rows, n_rows, [&](int j, float x) { score[rows[j]] = x; });
    for (int j = 0; j < n; ++j) {
        idx512_group_max(1, gs, score + (size_t) ids[j]*gs, group + ids[j]);
    }
}

// idx512_finish with scores from the tiles
void idx512_mend_finish(const idx512_plan & p, struct ggml_tensor * dst, int iq, float * score, idx512_mend & c) {
    auto keys = (uint32_t *)(c.slice + p.off_keys);
    auto tmp  = (int32_t  *)(c.slice + p.off_tmp);
    auto out  = (int32_t  *)(c.slice + p.off_out);
    auto ls   = (float    *)(c.slice + p.off_ls);
    auto ln   = (float    *)(c.slice + p.off_ln);
    auto lr   = (int32_t  *)(c.slice + p.off_lr);
    auto ids  = (int32_t *)((char *) dst->data + (size_t) iq*dst->nb[1]);
    if (p.group_size == 0) {
        // most rows are far under the cut: with a score that is a little under it, they are out in one pass
        float cut = idx512_guess(p.n_kv, p.n_top, score, ls, keys);
        // rough scores: a little further, or rows that are left out could be among the highest
        if (c.rough) cut -= 2.01f*(c.tok.e*c.max_norm + c.tok.a);
        if (cut > -INFINITY) {
            const int n_list = idx512_list(p.n_kv, score, c.norm, cut, p.n_list, ls, ln, lr);
            if (n_list >= p.n_top && n_list <= p.n_list &&
                    idx512_finish_list(p, c, n_list, p.n_top, cut + (c.tok.e*c.max_norm + c.tok.a), ids)) {
                return;
            }
        }
        idx512_mend_scores(p, c, p.n_top, score);
        idx512_select(p.n_kv, p.n_top, score, out, keys, tmp);
        std::memcpy(ids, out, sizeof(int32_t)*p.n_top);
        return;
    }

    const int gs = p.group_size;
    auto group = (float *)(c.slice + p.off_group);
    auto gnorm = (float *)(c.slice + p.off_gnorm);
    idx512_group_max(p.n_b, gs, score, group);
    for (int b = p.n_b - 1; b >= 0; --b) {
        if (group[b] > -INFINITY) {
            group[b] = FLT_MAX;
            break;
        }
    }
    if (p.n_top < p.n_b) {
        const uint32_t thr = idx512_nth_key(keys, idx512_make_keys(p.n_b, group, keys), p.n_top);
        if (thr > idx512_key1(-INFINITY)) {
            float L, U;
            idx512_group_max(p.n_b, gs, c.norm, gnorm);
            idx512_bracket(p.n_b, group, gnorm, c.tok, thr, thr, L, U);
            const int n = idx512_undecided(p.n_b, group, gnorm, c.tok, L, U, tmp);
            idx512_mend_groups(p, c, tmp, n, score, group, (int32_t *) keys);
        }
    }
    idx512_select(p.n_b, p.n_top, group, out, keys, tmp);
    std::memcpy(ids, out, sizeof(int32_t)*p.n_top);
    auto top_k_out = dst->src[5];
    if (!top_k_out) {
        return;
    }
    auto top_rows = (int32_t *)((char *) top_k_out->data + (size_t) iq*top_k_out->nb[1]);
    auto kept = (uint32_t *)(c.slice + p.off_kept);
    std::memset(kept, 0, sizeof(uint32_t)*((p.n_b + 31)/32));
    for (int j = 0; j < p.n_top; ++j) {
        kept[out[j] >> 5] |= 1u << (out[j] & 31);
    }
    // the rows in view of the chosen groups, in order
    int n_list = 0;
    for (int b = 0; b < p.n_b; ++b) {
        const size_t r0 = (size_t) b*gs;
        if (kept[b >> 5] & (1u << (b & 31))) {
            for (int i = 0; i < gs && n_list <= p.n_list; ++i) {
                if (score[r0 + i] > -INFINITY) {
                    ls[n_list] = score[r0 + i];
                    ln[n_list] = c.norm[r0 + i];
                    lr[n_list] = (int32_t) (r0 + i);
                    ++n_list;
                }
            }
        } else {
            for (int i = 0; i < gs; ++i) score[r0 + i] = -INFINITY;
        }
    }
    if (p.n_top_out < p.n_kv && n_list >= p.n_top_out && n_list <= p.n_list) {
        idx512_finish_list(p, c, n_list, p.n_top_out, -INFINITY, top_rows);
        return;
    }
    if (p.n_top_out < p.n_kv) idx512_mend_scores(p, c, p.n_top_out, score);
    idx512_select(p.n_kv, p.n_top_out, score, out, keys, tmp);
    std::memcpy(top_rows, out, sizeof(int32_t)*p.n_top_out);
}

// cnt[v], v = 0..16: how many keys of the n values reach base + (v << shift). With d = (key - base) >> shift for
// the keys that reach base, that is how many have d >= v; d is held at 16 at most, and is under 16 for every key
// when base + (16 << shift) does not fit in 32 bits.
inline void idx512_count_digits(const float * x, int n, uint32_t base, int shift, uint32_t * cnt) {
    __m512i acc[17];
    for (int v = 0; v < 17; ++v) acc[v] = _mm512_setzero_si512();
    const __m512i vb  = _mm512_set1_epi32((int) base);
    const __m512i one = _mm512_set1_epi32(1);
    const __m512i top = _mm512_set1_epi32(16);
    const __m128i sh  = _mm_cvtsi32_si128(shift);
    for (int j = 0; j < n; j += 16) {
        const __mmask16 valid = n - j >= 16 ? (__mmask16) 0xffff : (__mmask16) ((1u << (n - j)) - 1);
        const __m512i key = idx512_key(_mm512_maskz_loadu_ps(valid, x + j));
        const __mmask16 in = _mm512_mask_cmpge_epu32_mask(valid, key, vb);
        const __m512i d = _mm512_min_epu32(_mm512_srl_epi32(_mm512_sub_epi32(key, vb), sh), top);
        acc[0] = _mm512_mask_add_epi32(acc[0], in, acc[0], one);
        for (int v = 1; v < 17; ++v) {
            acc[v] = _mm512_mask_add_epi32(acc[v], _mm512_mask_cmpge_epu32_mask(in, d, _mm512_set1_epi32(v)), acc[v], one);
        }
    }
    for (int v = 0; v < 17; ++v) cnt[v] = (uint32_t) _mm512_reduce_add_epi32(acc[v]);
}

// What the threads share while they finish the tokens together
struct idx512_par {
    uint32_t  * cnt;       // two buffers of k_cnt words per token and thread
    barrier_t   barrier;
    void      * barrier_data;
    int         ith, nth;
    int         turn;      // the buffer of the next exchange: the same one for every thread
    uint64_t  * ticks;     // for the profile, or NULL: of the clock, by phase
    uint64_t    last;
    bool        pending;   // the threads have not told each other yet whether their scores from the tiles are to be used:
    bool        ok;        // this one's are. It goes with the first exchange.
    int         n_wrong;   // rough cuts that started from a wrong guess

    uint32_t * next(const idx512_plan & p) { return cnt + (size_t) (turn++ & 1)*k_cnt*p.n_tok*nth; }
    void lap(int phase) {
        if (!ticks) return;
        const uint64_t now = __builtin_ia32_rdtsc();
        ticks[phase] += now - last;
        last = now;
    }
    void wait() {
        lap(3);
        barrier(barrier_data);
        lap(pending ? 2 : 5);
    }
    // after the first wait: whether every thread has ok[thread*k_cnt] set
    bool all_ok(const uint32_t * ok) {
        bool all = true;
        for (int j = 0; j < nth && pending; ++j) all = all && ok[(size_t) j*k_cnt];
        pending = false;
        return all;
    }
};

// The values of a token that can still be among the highest, and their places: what the last rounds go through
struct idx512_short {
    int             n;     // -1: all the values of the thread
    const float   * x;
    const int32_t * at;
};

// The cut of every token for the n_top highest of its n values (n > n_top), the threads sharing the values:
// the values of token iq are at xs + iq*x_stride, this thread has [i0, i1) of them. The key of the n_top-th
// highest is the highest key that n_top keys reach, as in idx512_select, found four bits at a time: in a round
// every thread counts its keys at least base + (v << shift) for v = 0..16, and every thread adds up the counts of
// all of them and takes the highest v that n_top keys reach. The counts of a round go to one of two buffers in
// turn (idx512_par::next): a thread writes those of the next round only after every thread got past the wait of
// this one, and so after it read the counts of the round before.
// The first round has the shift shift0, each one after it 4 bits less, down to shift1; with 0 the cut is exact, and the places are known.
// thr is where the first round starts: n_top keys reach it, and fewer reach thr + (16 << shift0). If its counts say otherwise, or if the
// threads do not start from the same place, all of them see it and start again from 0, 28: whatever thr was, there are n_top places.
// False if the scores of a thread are not to be used (idx512_par::pending).
//
// few[iq], if few is not NULL and that is not -1 values: what has to be counted for token iq instead of all of the thread's. What
// is left out is under a value that n_top values reach, so the counts from there on are what they were, and the others at least n_top.
bool idx512_par_cut(const idx512_plan & p, idx512_par & t, const float * xs, size_t x_stride, int n_top, int i0, int i1,
        idx512_cut * cut, int shift0, int shift1, const idx512_short * few = nullptr) {
    enum { w_ok = 17, w_thr, w_shift };   // the words of a token and a thread after its 17 counts
    const int ith = t.ith, nth = t.nth;
    int shift = shift0;
    for (bool first = true;;) {
        uint32_t * buf = t.next(p);
        for (int iq = 0; iq < p.n_tok; ++iq) {
            const bool all = !few || few[iq].n < 0;
            uint32_t * mine = buf + ((size_t) iq*nth + ith)*k_cnt;
            idx512_count_digits(all ? xs + (size_t) iq*x_stride + i0 : few[iq].x, all ? i1 - i0 : few[iq].n, cut[iq].thr, shift, mine);
            mine[w_ok]    = t.ok;
            mine[w_thr]   = cut[iq].thr;
            mine[w_shift] = shift;
        }
        t.wait();
        if (!t.all_ok(buf + w_ok)) return false;
        if (first) {
            first = false;
            bool there = true;
            for (int iq = 0; iq < p.n_tok; ++iq) {
                const uint32_t * c = buf + (size_t) iq*nth*k_cnt;
                uint32_t n_from = 0, n_past = 0;
                for (int j = 0; j < nth; ++j, c += k_cnt) {
                    n_from += c[0];
                    n_past += c[16];
                    there = there && c[w_thr] == buf[(size_t) iq*nth*k_cnt + w_thr] && c[w_shift] == buf[w_shift];
                }
                there = there && n_from >= (uint32_t) n_top && n_past < (uint32_t) n_top;
            }
            if (!there) {
                if (shift1 > 0 && ith == 0) t.n_wrong++;
                for (int iq = 0; iq < p.n_tok; ++iq) cut[iq].thr = 0;
                shift = 28;
                continue;
            }
        }
        for (int iq = 0; iq < p.n_tok; ++iq) {
            const uint32_t * c = buf + (size_t) iq*nth*k_cnt;
            uint32_t tot[17] = {};
            for (int j = 0; j < nth; ++j) {
                for (int v = 0; v < 17; ++v) tot[v] += c[(size_t) j*k_cnt + v];
            }
            int vs = 0;   // tot[0] >= n_top: the keys reach the base of the round
            for (int v = 15; v > 0; --v) {
                if (tot[v] >= (uint32_t) n_top) { vs = v; break; }
            }
            cut[iq].thr += (uint32_t) vs << shift;
            if (shift == 0) {
                // the counts at thr and thr + 1 of every thread give the places
                cut[iq].n_over = (int) tot[vs + 1];
                cut[iq].n_at   = n_top - cut[iq].n_over;
                int over = 0, eq = 0;
                for (int j = 0; j < ith; ++j) {
                    over += (int) c[(size_t) j*k_cnt + vs + 1];
                    eq   += (int) (c[(size_t) j*k_cnt + vs] - c[(size_t) j*k_cnt + vs + 1]);
                }
                cut[iq].over_before = over;
                cut[iq].eq_before   = eq;
            }
        }
        if (shift <= shift1) return true;
        shift = std::max(shift1, shift - 4);
    }
}

// Where the cuts of the rough scores of a node were the last time it was computed, the lowest and the highest key of its tokens: 0, none.
// From one step to the next they move little, and the first round looks between half of the one and twice the other. Another node at
// the same place, or another graph at the same time, makes the guess a wrong one and nothing worse (idx512_par_cut).
constexpr int k_guess_nodes = 512;
std::atomic<long> idx512_n_cuts[3];   // for the profile and the tests: rough cuts by all the threads, from a guess, and from a wrong one
std::atomic<uint64_t> idx512_last_cut[k_guess_nodes];

inline std::atomic<uint64_t> & idx512_last_cut_of(const struct ggml_tensor * dst, bool rows) {
    uint32_t h = rows ? 2166136261u : 84696351u;
    for (const char * c = dst->name; *c; ++c) h = (h ^ (uint8_t) *c)*16777619u;
    return idx512_last_cut[(h ^ h >> 15) % k_guess_nodes];
}

// The places of this thread's values among the n_top highest, into out, where idx512_select puts them: the
// values over the cut in increasing order, then the first ones at it. chosen(i, yes) is told for every value.
template <typename F>
inline void idx512_par_write(const float * x, int i0, int i1, const idx512_cut & cut, int32_t * out, F && chosen) {
    int pos_over = cut.over_before;
    int pos_eq   = cut.n_over + cut.eq_before;
    int eq_left  = cut.n_at - cut.eq_before;
    for (int i = i0; i < i1; ++i) {
        const uint32_t key = idx512_key1(x[i]);
        if (key > cut.thr) {
            out[pos_over++] = i;
            chosen(i, true);
        } else if (key == cut.thr && eq_left > 0) {
            out[pos_eq++] = i;
            --eq_left;
            chosen(i, true);
        } else {
            chosen(i, false);
        }
    }
}

// The same for n values x and nothing to be told: value j is at at[j], or at i0 + j if at is NULL
inline void idx512_par_write(const float * x, int n, int i0, const int32_t * at, const idx512_cut & cut, int32_t * out) {
    int pos_over = cut.over_before;
    int pos_eq   = cut.n_over + cut.eq_before;
    int eq_left  = cut.n_at - cut.eq_before;
    const __m512i thr = _mm512_set1_epi32((int) cut.thr);
    __m512i idx = _mm512_add_epi32(_mm512_set1_epi32(i0), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
    for (int j = 0; j < n; j += 16) {
        const __mmask16 valid = n - j >= 16 ? (__mmask16) 0xffff : (__mmask16) ((1u << (n - j)) - 1);
        const __m512i key  = idx512_key(_mm512_maskz_loadu_ps(valid, x + j));
        const __mmask16 over = _mm512_mask_cmpgt_epu32_mask(valid, key, thr);
        __mmask16 at_it = eq_left > 0 ? _mm512_mask_cmpeq_epi32_mask(valid, key, thr) : (__mmask16) 0;
        if (over | at_it) {
            const __m512i place = at ? _mm512_maskz_loadu_epi32(valid, at + j) : idx;
            // the places next to these belong to the other threads
            _mm512_mask_compressstoreu_epi32(out + pos_over, over, place);
            pos_over += __builtin_popcount((unsigned) over);
            if (at_it) {
                // the first ones at the cut, eq_left > 0 of them; for the threads before this one there may have been enough
                while (__builtin_popcount((unsigned) at_it) > eq_left) at_it &= (__mmask16) ~(0x80000000u >> __builtin_clz((unsigned) at_it));
                _mm512_mask_compressstoreu_epi32(out + pos_eq, at_it, place);
                pos_eq  += __builtin_popcount((unsigned) at_it);
                eq_left -= __builtin_popcount((unsigned) at_it);
            }
        }
        idx = _mm512_add_epi32(idx, _mm512_set1_epi32(16));
    }
}

// The scores of the tiles of every token, exact where they decide which are the n_top highest of its n values:
// L and U (see "The rows to compute again") are agreed on by the threads, after a cut that leaves k_rough_shift bits open, and
// each thread mends the values it has. mend(iq, L, U) does that. Returns the shift that the exact cut can start with, and where in
// cut[].thr: the cut is between L and U. -1 if the scores of a thread are not to be used. last: idx512_last_cut_of() the node.
template <typename F>
int idx512_par_mend(const idx512_plan & p, idx512_par & t, const float * xs, size_t x_stride, const float * norm,
        const idx512_mend * c, int n_top, int i0, int i1, idx512_cut * cut, std::atomic<uint64_t> & last, F && mend) {
    uint32_t base = 0;
    int shift = 28;
    if (const uint64_t l = idx512_guess_enabled() ? last.load(std::memory_order_relaxed) : 0) {
        // 2^23 is a factor of 2 for a key; with as much to spare on both sides
        const uint32_t lo = (uint32_t) (l >> 32), hi = (uint32_t) l;
        shift = 20;
        while (shift < 28 && (uint64_t) (hi - lo) + (1u << 23) > (uint64_t) 16 << shift) ++shift;
        const uint64_t spare = (((uint64_t) 16 << shift) - (hi - lo))/2;
        base = lo > spare ? (uint32_t) (lo - spare) : 0;
    }
    for (int iq = 0; iq < p.n_tok; ++iq) cut[iq].thr = base;
    if (!idx512_par_cut(p, t, xs, x_stride, n_top, i0, i1, cut, shift, k_rough_shift)) return -1;
    if (t.ith == 0) {
        uint32_t lo = cut[0].thr, hi = lo;
        for (int iq = 1; iq < p.n_tok; ++iq) { lo = std::min(lo, cut[iq].thr); hi = std::max(hi, cut[iq].thr); }
        last.store((uint64_t) lo << 32 | hi, std::memory_order_relaxed);
        idx512_n_cuts[0].fetch_add(1, std::memory_order_relaxed);
        if (base > 0) idx512_n_cuts[1].fetch_add(1, std::memory_order_relaxed);
        idx512_n_cuts[2].fetch_add(t.n_wrong, std::memory_order_relaxed);
        t.n_wrong = 0;
    }
    // n_top keys reach thr, and fewer reach thr + step
    const uint32_t step = 1u << k_rough_shift;
    uint32_t * buf = t.next(p);
    for (int iq = 0; iq < p.n_tok; ++iq) {
        float lim[2];
        idx512_bracket(i1 - i0, xs + (size_t) iq*x_stride + i0, norm + i0, c[iq].tok, cut[iq].thr, cut[iq].thr + (step - 1), lim[0], lim[1]);
        std::memcpy(buf + ((size_t) iq*t.nth + t.ith)*k_cnt, lim, sizeof(lim));
    }
    t.wait();
    shift = 0;
    for (int iq = 0; iq < p.n_tok; ++iq) {
        float L = INFINITY, U = -INFINITY;
        for (int j = 0; j < t.nth; ++j) {
            float lim[2];
            std::memcpy(lim, buf + ((size_t) iq*t.nth + j)*k_cnt, sizeof(lim));
            L = std::min(L, lim[0]);
            U = std::max(U, lim[1]);
        }
        // fewer values in view than wanted: L is -infinity, and every one of them is taken as it is
        t.lap(3);
        if (L > -INFINITY) mend(iq, L, U);
        t.lap(4);
        // from the key of L on, in steps that reach past that of U; zeros of either sign apart
        const uint32_t kl = L == 0 ? idx512_key1(-0.0f) : idx512_key1(L), ku = U == 0 ? idx512_key1(0.0f) : idx512_key1(U);
        cut[iq].thr = kl;
        if (ku > kl && ku - kl >= 16) shift = std::max(shift, 28 - __builtin_clz(ku - kl));
    }
    return shift;
}

// idx512_finish for every token, by all the threads: this one scored the rows [r0, r1) of every token, and the
// scores are in `scores`, n_kv per token. The rows and groups it gives are those of idx512_finish, in its order.
// c: what is known of every token if the scores come from the tiles, or NULL. False if those of a thread are not to be used: nothing is
// written then that the scores computed again do not write over.
bool idx512_par_finish(const idx512_plan & p, struct ggml_tensor * dst, float * scores, void * work_buffer, char * slice,
        int r0, int r1, idx512_par & t, idx512_mend * c) {
    auto cut  = (idx512_cut *)(slice + p.off_cut);
    auto tmp  = (int32_t    *)(slice + p.off_tmp);
    auto keys = (uint32_t   *)(slice + p.off_keys);
    auto ids_of = [dst](int iq) { return (int32_t *)((char *) dst->data + (size_t) iq*dst->nb[1]); };

    // the n_top highest rows of every token, to out(token)
    auto choose_rows = [&](int n_top, auto && out) {
        int shift = 28;
        // for up to 32 tokens, the rows that can still be among the highest: far fewer than the thread has
        constexpr int k_max_few = 32;
        idx512_short few[k_max_few];
        for (auto & f : few) f = { -1, nullptr, nullptr };
        int n_few = 0;
        if (c) {
            shift = idx512_par_mend(p, t, scores, p.n_kv, c->norm, c, n_top, r0, r1, cut, idx512_last_cut_of(dst, true), [&](int iq, float L, float U) {
                float * x = scores + (size_t) iq*p.n_kv + r0;
                const int n = idx512_undecided(r1 - r0, x, c->norm + r0, c[iq].tok, L, U, tmp);
                if (c[iq].rough) idx512_n_rough.fetch_add(n, std::memory_order_relaxed);
                for (int j = 0; j < n; ++j) tmp[j] += r0;
                c[iq].have_qt = false;   // one place for the queries of all the tokens
                idx512_mend_rows(p, c[iq], tmp, n, [&](int j, float v) { x[tmp[j] - r0] = v; });
                // n_top rows or more have a score of L at least, and so has every row that is taken
                if (iq < k_max_few && n_few < p.n_list) {
                    auto ls = (float   *)(slice + p.off_ls) + n_few;
                    auto lr = (int32_t *)(slice + p.off_lr) + n_few;
                    const int cap = p.n_list - n_few, n_in = idx512_at_least(r1 - r0, r0, x, L, cap, ls, lr);
                    if (n_in <= cap) {
                        few[iq] = { n_in, ls, lr };
                        n_few  += n_in;
                    }
                }
            });
            if (shift < 0) return false;
        } else {
            for (int iq = 0; iq < p.n_tok; ++iq) cut[iq].thr = 0;
        }
        idx512_par_cut(p, t, scores, p.n_kv, n_top, r0, r1, cut, shift, 0, p.n_tok <= k_max_few ? few : nullptr);
        for (int iq = 0; iq < p.n_tok; ++iq) {
            const idx512_short f = iq < k_max_few && p.n_tok <= k_max_few ? few[iq] : idx512_short{ -1, nullptr, nullptr };
            if (f.n >= 0) idx512_par_write(f.x, f.n, 0, f.at, cut[iq], out(iq));
            else          idx512_par_write(scores + (size_t) iq*p.n_kv + r0, r1 - r0, r0, nullptr, cut[iq], out(iq));
        }
        t.lap(3);
        return true;
    };

    if (p.group_size == 0) return choose_rows(p.n_top, ids_of);

    // the best row of every group of this thread, and its last group with a row in view
    const int gs = p.group_size, g0 = r0/gs, g1 = r1/gs;
    auto groups = (float *)((char *) work_buffer + p.off_sh_group);
    uint32_t * last = t.next(p);
    for (int iq = 0; iq < p.n_tok; ++iq) {
        float * group = groups + (size_t) iq*p.n_b;
        idx512_group_max(g1 - g0, gs, scores + (size_t) iq*p.n_kv + r0, group + g0);
        int b_last = -1;
        for (int b = g1 - 1; b >= g0; --b) {
            if (group[b] > -INFINITY) { b_last = b; break; }
        }
        last[((size_t) iq*t.nth + t.ith)*k_cnt]     = (uint32_t) (b_last + 1);
        last[((size_t) iq*t.nth + t.ith)*k_cnt + 1] = t.ok;
    }
    t.wait();
    if (!t.all_ok(last + 1)) return false;
    // the last group with a row in view of all the threads is always among the chosen ones
    for (int iq = 0; iq < p.n_tok; ++iq) {
        int b_last = -1;
        for (int j = 0; j < t.nth; ++j) b_last = std::max(b_last, (int) last[((size_t) iq*t.nth + j)*k_cnt] - 1);
        if (b_last >= g0 && b_last < g1) groups[(size_t) iq*p.n_b + b_last] = FLT_MAX;
    }

    auto top_k_out = dst->src[5];
    if (p.n_top >= p.n_b) {
        for (int iq = 0; iq < p.n_tok; ++iq) {
            int32_t * ids = ids_of(iq);
            for (int b = g0; b < g1; ++b) ids[b] = b;
        }
    } else {
        int shift = 28;
        if (c) {
            auto gnorm = (float *)(slice + p.off_gnorm);
            idx512_group_max(g1 - g0, gs, c->norm + r0, gnorm + g0);
            shift = idx512_par_mend(p, t, groups, p.n_b, gnorm, c, p.n_top, g0, g1, cut, idx512_last_cut_of(dst, false), [&](int iq, float L, float U) {
                float * group = groups + (size_t) iq*p.n_b;
                const int n = idx512_undecided(g1 - g0, group + g0, gnorm + g0, c[iq].tok, L, U, tmp);
                for (int j = 0; j < n; ++j) tmp[j] += g0;
                c[iq].have_qt = false;
                idx512_mend_groups(p, c[iq], tmp, n, scores + (size_t) iq*p.n_kv, group, (int32_t *) keys);
            });
        } else {
            for (int iq = 0; iq < p.n_tok; ++iq) cut[iq].thr = 0;
        }
        idx512_par_cut(p, t, groups, p.n_b, p.n_top, g0, g1, cut, shift, 0);
        for (int iq = 0; iq < p.n_tok; ++iq) {
            float * score = scores + (size_t) iq*p.n_kv;
            // the rows of the groups that are not chosen are out of the rows chosen next
            idx512_par_write(groups + (size_t) iq*p.n_b, g0, g1, cut[iq], ids_of(iq), [&](int b, bool yes) {
                if (!yes && top_k_out) {
                    float * s = score + (size_t) b*gs;
                    for (int i = 0; i < gs; ++i) s[i] = -INFINITY;
                }
            });
        }
    }
    if (!top_k_out) return true;
    // then the best rows of the chosen groups
    auto rows_of = [top_k_out](int iq) { return (int32_t *)((char *) top_k_out->data + (size_t) iq*top_k_out->nb[1]); };
    if (p.n_top_out >= p.n_kv) {
        for (int iq = 0; iq < p.n_tok; ++iq) {
            int32_t * rows = rows_of(iq);
            for (int i = r0; i < r1; ++i) rows[i] = i;
        }
        return true;
    }
    return choose_rows(p.n_top_out, rows_of);
}

// The scores of the units [u0, u1) of rows for a token, all from the AVX-512 kernel, into score[0 .. n_kv)
// kept_blocks: idx512_block_bits() of the token, or NULL
void idx512_score_token(const idx512_plan & p, const struct ggml_tensor * dst, int iq, int u0, int u1, float * score, char * slice,
        const uint32_t * kept_blocks = nullptr) {
    auto k = dst->src[0];
    auto q = dst->src[1];
    auto w = dst->src[2];
    auto m = dst->src[3];
    auto qt   = (float *)(slice + p.off_qt);
    auto wt   = (float *)(slice + p.off_w);
    auto kf   = (float *)(slice + p.off_kf);
    const uint32_t * bits = kept_blocks;
    bool have_token = false;
    if (p.bk && !kept_blocks && u1 > u0) {
        idx512_block_bits(p, iq, (uint32_t *)(slice + p.off_bk));
        bits = (const uint32_t *)(slice + p.off_bk);
    }
    for (int u = u0; u < u1; ++u) {
        const int ik = u*k_unit;
        const uint32_t kept = p.bk ? idx512_kept_rows(p, bits, ik) : 0xffffffffu;
        if (!idx512_mask_unit(m, iq, ik, score + ik, kept)) {
            continue;
        }
        if (!have_token) {
            idx512_token(p, (const char *) q->data + (size_t) iq*q->nb[2], q->nb[1],
                    (const float *)((const char *) w->data + (size_t) iq*w->nb[1]), qt, wt);
            have_token = true;
        }
        idx512_keys_f32((const char *) k->data + (size_t) ik*k->nb[1], k->nb[1], p.d, kf);
        idx512_unit(p, kf, qt, wt, score + ik);
    }
}

// The nt tokens tok[] made ready for the tiles: their queries, weights and bounds, c[t] for tok[t], and the blocks that they keep.
// ratios[t]: for rough scores, see idx512_tok_rough. False if the values of one are too large.
bool idx512_amx_tokens(const idx512_plan & p, const struct ggml_tensor * dst, const int * tok, int nt, char * slice, idx512_mend * c, float * ratios,
        bool have_blocks) {
    auto q = dst->src[1];
    auto w = dst->src[2];
    auto bits = (uint32_t *)(slice + p.off_bk);
    const size_t aq_size = (size_t) iqk_amx_indexer_query_size(p.d, p.n_head), aw_size = (size_t) p.n_chunk*32;
    bool all = true;
    for (int t = 0; t < nt; ++t) {
        auto aq = slice + p.off_aq + t*aq_size;
        auto aw = (float *)(slice + p.off_aw) + t*aw_size;
        c[t].k       = dst->src[0];
        c[t].q       = (const char *) q->data + (size_t) tok[t]*q->nb[2];
        c[t].stride  = q->nb[1];
        c[t].w       = (const float *)((const char *) w->data + (size_t) tok[t]*w->nb[1]);
        c[t].tok     = idx512_tok_bound(p, c[t].q, c[t].stride, c[t].w);
        c[t].norm    = (const float *)(slice + p.off_norm);
        c[t].slice   = slice;
        c[t].have_qt = false;
        c[t].rough   = p.rough;
        c[t].fine_e  = c[t].tok.e;
        c[t].aq      = aq;
        c[t].aw      = aw;
        ratios[t] = 0;
        all = all && c[t].tok.usable;
        if (!c[t].tok.usable) continue;
        if (p.rough) ratios[t] = idx512_tok_rough(p, c[t]);
        iqk_amx_indexer_query(p.d, p.n_head, (const float *) c[t].q, c[t].stride, aq);
        std::memset(aw, 0, sizeof(float)*aw_size);
        std::memcpy(aw, c[t].w, sizeof(float)*p.n_head);
    }
    // the rows of the blocks that a token does not keep are out of its view
    if (p.bk && !have_blocks) {
        for (int t = 0; t < nt; ++t) idx512_block_bits(p, tok[t], bits + (size_t) t*p.bk_words);
    }
    return all;
}

// The scores of the units [u0, u1) of rows from the tiles, for the nt tokens tok[]: scores + t*n_kv for tok[t].
// c[t] is made ready for the finish. False if the scores of a token are not to be used, c[t].tok.usable then says
// which: what the bound rests on does not hold for the values of the token, or for a key.
// ticks: of the clock, for the profile: the keys, then the products and sums. have_blocks: the blocks that the tokens keep are
// already in the slice.
bool idx512_amx_score(const idx512_plan & p, const struct ggml_tensor * dst, const int * tok, int nt, int u0, int u1,
        float * scores, char * slice, idx512_mend * c, uint64_t * ticks, bool have_blocks = false) {
    auto k = dst->src[0];
    auto m = dst->src[3];
    auto bits = (uint32_t *)(slice + p.off_bk);
    auto keys = slice + p.off_ak;
    auto norm = (float *)(slice + p.off_norm);
    float ratios[k_score_max];
    GGML_ASSERT(nt <= k_score_max);
    const bool all = idx512_amx_tokens(p, dst, tok, nt, slice, c, ratios, have_blocks);
    // of the two norms of a row, with rough scores: one for all the tokens, the largest
    const float ratio = nt > 0 ? *std::max_element(ratios, ratios + nt) : 0.0f;
    float max_norm = 0;
    bool  numbers  = true;
    int64_t n_scored = 0;
    const bool keys_ahead = idx512_keys_ahead();
    const bool prof = iqk_amx_phases_on();
    uint64_t last = prof ? __builtin_ia32_rdtsc() : 0;
    const auto lap = [&] (int phase) {
        if (!prof) return;
        const uint64_t now = __builtin_ia32_rdtsc();
        ticks[phase] += now - last;
        last = now;
    };
    iqk_amx_tiles_begin();
    for (int u = u0; u < u1; ++u) {
        const int ik = u*k_unit;
        bool any = false;
        for (int t = 0; t < nt; ++t) {
            c[t].tok.wanted = false;
            if (!c[t].tok.usable) continue;
            const uint32_t kept = p.bk ? idx512_kept_rows(p, bits + (size_t) t*p.bk_words, ik) : 0xffffffffu;
            c[t].tok.wanted = idx512_mask_unit(m, tok[t], ik, scores + (size_t) t*p.n_kv + ik, kept);
            any = any || c[t].tok.wanted;
            n_scored += c[t].tok.wanted;
        }
        if (!any) {
            std::memset(norm + ik, 0, sizeof(float)*k_unit);
            continue;
        }
        const uint16_t * rows[k_unit];
        for (int r = 0; r < k_unit; ++r) rows[r] = (const uint16_t *)((const char *) k->data + (size_t) (ik + r)*k->nb[1]);
        // The next rows that a token looks at, which are in no cache: often they are not the ones after these, but 8 here and 8 there
        // (GGML_INDEXER_KEYS_AHEAD=0: not asked for)
        const uint16_t * next[k_unit];
        int un = u + 1;
        for (bool looked = false; keys_ahead && p.bk && nt <= k_amx_tile_max && un < u1; ++un) {
            for (int t = 0; t < nt && !looked; ++t) looked = c[t].tok.usable && idx512_kept_rows(p, bits + (size_t) t*p.bk_words, un*k_unit) != 0;
            if (looked) break;
        }
        const bool goes_on = keys_ahead && un < u1;
        if (goes_on) for (int r = 0; r < k_unit; ++r) next[r] = (const uint16_t *)((const char *) k->data + (size_t) (un*k_unit + r)*k->nb[1]);
        float norm2[k_unit];
        iqk_amx_indexer_keys(p.d, rows, keys, norm + ik, norm2, p.rough ? 1 : 2, goes_on ? next : nullptr);
        for (int r = 0; r < k_unit; ++r) {
            numbers  = numbers && norm[ik + r] <= k_amx_max_norm;   // false for a NaN
            if (p.rough) norm[ik + r] += ratio*norm2[r];
            max_norm = std::max(max_norm, norm[ik + r]);
        }
        lap(0);
        for (int t = 0; t < nt; ) {
            const void  * query[k_amx_tile_max];
            const float * weight[k_amx_tile_max];
            float       * score[k_amx_tile_max];
            int n = 0;
            for (; t < nt && n < k_amx_tile_max; ++t) {
                if (!c[t].tok.wanted) continue;
                query[n]   = c[t].aq;
                weight[n]  = c[t].aw;
                score[n++] = scores + (size_t) t*p.n_kv + ik;
            }
            iqk_amx_indexer_scores(p.d, p.n_head, keys, n, query, weight, score, p.rough);
        }
        lap(1);
    }
    iqk_amx_tiles_end();
    if (prof) idx512_n_scored.fetch_add(k_unit*n_scored, std::memory_order_relaxed);
    for (int t = 0; t < nt; ++t) {
        c[t].max_norm   = max_norm;
        c[t].tok.usable = c[t].tok.usable && numbers;
    }
    return all && numbers;
}

// ------------------------------------------------------------------------------------------------------------
// One pass over the keys
//
// For rough scores a unit of 32 rows is converted, and then multiplied by the queries of 16 tokens in a fraction of that time. The
// scores of all the rows of 16 tokens are what a thread had room for, so it went through the keys 4 to 5 times in a batch, and then
// through the scores (rhel8-b5497: 24% and 13% of the indexer of a batch). Here it goes once, for all of its tokens, and a token
// keeps the rows that can still be among its n_top highest. As above, S is a score on the AVX-512 kernel and lies within
// [lo, hi] = s -+ (e*norm + a). Let L be the n_top-th highest lo of the rows seen so far. n_top rows have S >= L, so the n_top-th
// highest S of all the rows is L or more, now and at the end: a row with hi < L is under it, and is left out for good, while those
// that are taken, and those as high as the last one taken, are all kept. What is kept is then finished as the list of the rows
// over a guess was: exact scores where they decide, the rows in the order of the cache.
//
// The rows are not seen in the order of the cache: every 8th comes first, for L to be near its last value early, whatever the
// order of the scores is. What is kept is in two runs therefore, each in the order of the cache, and they are merged at the end.
// ------------------------------------------------------------------------------------------------------------

struct idx512_kept {
    float   * s, * norm;    // the rough scores, and the norms that their bound goes by
    int32_t * row;
    int       n, n_first;   // rows kept, and those of them from the first run
    int       next;         // how many of them it takes for L to be computed again
    float     L;
    bool      full;         // too many rows that can be among the highest: the token goes the other way
};

// L again, and without the rows that are under it now. lo has room for the rows.
void idx512_kept_cut(const idx512_plan & p, const idx512_tok & t, idx512_kept & k, float * lo, uint32_t * keys) {
    const __m512 e = _mm512_set1_ps(t.e), a = _mm512_set1_ps(t.a);
    if (k.n >= p.n_top) {
        for (int j = 0; j < k.n; j += 16) {
            const __m512 err = _mm512_fmadd_ps(e, _mm512_loadu_ps(k.norm + j), a);
            _mm512_storeu_ps(lo + j, _mm512_sub_ps(_mm512_loadu_ps(k.s + j), err));
        }
        k.L = std::max(k.L, idx512_unkey(idx512_nth_key(keys, idx512_make_keys(k.n, lo, keys), p.n_top)));
        const __m512 l = _mm512_set1_ps(k.L);
        int n = 0, n_first = 0;
        for (int j = 0; j < k.n; j += 16) {
            __mmask16 valid = k.n - j >= 16 ? (__mmask16) 0xffff : (__mmask16) ((1u << (k.n - j)) - 1);
            const __m512  s = _mm512_loadu_ps(k.s + j), norm = _mm512_loadu_ps(k.norm + j);
            const __m512i r = _mm512_loadu_si512((const void *)(k.row + j));
            const __mmask16 in = _mm512_mask_cmp_ps_mask(valid, _mm512_add_ps(s, _mm512_fmadd_ps(e, norm, a)), l, _CMP_GE_OQ);
            // to places that were read already
            _mm512_storeu_ps(k.s + n,    _mm512_maskz_compress_ps(in, s));
            _mm512_storeu_ps(k.norm + n, _mm512_maskz_compress_ps(in, norm));
            _mm512_storeu_si512((void *)(k.row + n), _mm512_maskz_compress_epi32(in, r));
            const int first = k.n_first - j;
            n_first += __builtin_popcount((unsigned) in & (first >= 16 ? 0xffffu : first > 0 ? (1u << first) - 1 : 0u));
            n       += __builtin_popcount((unsigned) in);
        }
        k.n = n;
        k.n_first = n_first;
    }
    k.full = k.n > p.n_keep - p.n_keep/8;
    k.next = std::min(p.n_keep - k_unit, k.n + std::max(1024, k.n/2));
}

// The nt tokens tok[] of a batch, by one thread. Returns how many are left to be computed the other way, and puts them first in tok[].
int idx512_one_pass(const idx512_plan & p, struct ggml_tensor * dst, int * tok, int nt, char * slice) {
    auto k = dst->src[0];
    auto m = dst->src[3];
    auto bits = (const uint32_t *)(slice + p.off_bk);
    auto keys = slice + p.off_ak;
    auto sort_keys = (uint32_t *)(slice + p.off_keys);
    auto ls = (float   *)(slice + p.off_ls);
    auto ln = (float   *)(slice + p.off_ln);
    auto lr = (int32_t *)(slice + p.off_lr);
    idx512_mend c[k_pass_max];
    idx512_kept kept[k_pass_max];
    float ratios[k_pass_max];
    idx512_amx_tokens(p, dst, tok, nt, slice, c, ratios, false);
    for (int t = 0; t < nt; ++t) {
        char * at = slice + p.off_keep + 3*p.keep_size*t;
        kept[t] = { (float *) at, (float *)(at + p.keep_size), (int32_t *)(at + 2*p.keep_size), 0, 0, std::min(p.n_keep - k_unit, std::max(1024, 2*p.n_top)),
            -INFINITY, !c[t].tok.usable };
    }
    const bool prof = iqk_amx_phases_on();
    uint64_t ticks[3] = {}, last = prof ? __builtin_ia32_rdtsc() : 0;
    const auto lap = [&](int phase) {
        if (!prof) return;
        const uint64_t now = __builtin_ia32_rdtsc();
        ticks[phase] += now - last;
        last = now;
    };
    int64_t n_scored = 0;
    bool numbers = true;
    const __m512 none = _mm512_set1_ps(-INFINITY);
    const __m512i places = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const int together = idx512_together(), at_a_time = std::max(1, together);
    for (int t = 0; together && t < nt; ++t) {
        if (c[t].tok.usable) iqk_amx_indexer_query_heads(p.d, p.n_head, (const float *) c[t].q, c[t].stride, slice + p.off_ah + t*p.ah_size);
    }
    const auto row_of = [&](int row) { return (const char *) k->data + (size_t) row*k->nb[1]; };
    iqk_amx_tiles_begin();
    // the units u0 .. u0 + nu - 1, at_a_time at most. next, n_next: those that come after them
    const auto units = [&](int u0, int nu, int next, int n_next) {
        alignas(64) float score[k_amx_tile_max][k_together_max*k_unit], norm[k_together_max*k_unit], norm2[k_together_max*k_unit];
        bool have_keys = false;
        const size_t ahead = together ? (size_t) n_next*k_unit*k->nb[1] : 0;   // bytes
        for (int t0 = 0; t0 < nt; ) {
            const void  * query[k_amx_tile_max];
            const float * weight[k_amx_tile_max];
            float       * to[k_amx_tile_max];
            uint8_t wanted[k_amx_tile_max];
            int of[k_amx_tile_max], n = 0;
            const int first = t0;
            for (; t0 < nt && n < k_amx_tile_max; ++t0) {
                if (kept[t0].full) continue;
                wanted[n] = 0;
                for (int u = 0; u < nu; ++u) {
                    const int ik = (u0 + u)*k_unit;
                    const uint32_t in_blocks = p.bk ? idx512_kept_rows(p, bits + (size_t) t0*p.bk_words, ik) : 0xffffffffu;
                    if (idx512_mask_unit(m, tok[t0], ik, score[n] + (size_t) u*k_unit, in_blocks)) wanted[n] |= (uint8_t) (1u << u);
                }
                if (!wanted[n]) continue;
                n_scored += __builtin_popcount(wanted[n]);
                query[n]  = together ? slice + p.off_ah + t0*p.ah_size : c[t0].aq;
                weight[n] = c[t0].aw;
                to[n]     = score[n];
                of[n++]   = t0;
            }
            if (n == 0) continue;
            if (!have_keys) {
                for (int u = 0; u < nu; ++u) {
                    const uint16_t * rows[k_unit];
                    for (int r = 0; r < k_unit; ++r) rows[r] = (const uint16_t *) row_of((u0 + u)*k_unit + r);
                    if (together) iqk_amx_indexer_keys_pairs(p.d, rows, keys + (size_t) 64*p.d*u, norm + (size_t) u*k_unit, norm2 + (size_t) u*k_unit);
                    else          iqk_amx_indexer_keys(p.d, rows, keys, norm, norm2, 1, nullptr);
                }
                for (int r = 0; r < nu*k_unit; ++r) numbers = numbers && norm[r] <= k_amx_max_norm;   // false for a NaN
                have_keys = true;
                lap(0);
            }
            if (together) {
                // meanwhile the next rows come from the memory, some for every few tokens
                constexpr int k_few = 4;
                for (int i = 0; i < n; i += k_few) {
                    const int ni = std::min(k_few, n - i);
                    const size_t b0 = ahead*std::min(nt, first + i)/nt & ~size_t(63), b1 = ahead*std::min(nt, first + i + k_few)/nt;
                    for (size_t b = b0; b < b1; b += 64) _mm_prefetch(row_of(next*k_unit) + b, _MM_HINT_T1);
                    iqk_amx_indexer_scores_heads(p.d, p.n_head, nu, keys, ni, query + i, weight + i, wanted + i, to + i);
                }
            } else {
                iqk_amx_indexer_scores(p.d, p.n_head, keys, n, query, weight, to, 1);
            }
            for (int i = 0; i < n; ++i) {
                auto & kt = kept[of[i]];
                const auto & tk = c[of[i]].tok;
                const __m512 e = _mm512_set1_ps(tk.e), a = _mm512_set1_ps(tk.a), ratio = _mm512_set1_ps(ratios[of[i]]);
                for (int u = 0; u < nu && !kt.full; ++u) {
                    if (!(wanted[i] >> u & 1)) continue;
                    const __m512 l = _mm512_set1_ps(kt.L);
                    for (int g = u*k_unit; g < (u + 1)*k_unit; g += 16) {
                        const __m512 s  = _mm512_load_ps(score[i] + g);
                        const __m512 nr = _mm512_fmadd_ps(ratio, _mm512_load_ps(norm2 + g), _mm512_load_ps(norm + g));
                        const __mmask16 in = _mm512_mask_cmp_ps_mask(_mm512_cmp_ps_mask(s, none, _CMP_GT_OQ),
                                _mm512_add_ps(s, _mm512_fmadd_ps(e, nr, a)), l, _CMP_GE_OQ);
                        if (!in) continue;
                        _mm512_storeu_ps(kt.s + kt.n,    _mm512_maskz_compress_ps(in, s));
                        _mm512_storeu_ps(kt.norm + kt.n, _mm512_maskz_compress_ps(in, nr));
                        _mm512_storeu_si512((void *)(kt.row + kt.n), _mm512_maskz_compress_epi32(in, _mm512_add_epi32(places, _mm512_set1_epi32(u0*k_unit + g))));
                        kt.n += __builtin_popcount((unsigned) in);
                    }
                    if (kt.n >= kt.next) idx512_kept_cut(p, tk, kt, ls, sort_keys);
                }
            }
        }
        lap(1);
    };
    // two units of every 16, then the others
    const int n_unit = p.n_kv/k_unit;
    const auto run = [&](int from, int to) {
        // the units of [from, to) of every 16, at_a_time or fewer side by side
        int u0 = from, before = -1, n_before = 0;
        while (before >= 0 || u0 < n_unit) {
            int nu = 0;
            if (u0 < n_unit) nu = std::min(std::min(at_a_time, to - u0 % 16), n_unit - u0);
            if (before >= 0) units(before, n_before, nu ? u0 : 0, nu);
            before   = nu ? u0 : -1;
            n_before = nu;
            u0 += nu;
            if (nu && u0 % 16 == to % 16) u0 += 16 - (to - from);
            if (!nu) break;
        }
    };
    run(0, 2);
    for (int t = 0; t < nt; ++t) {
        kept[t].n_first = kept[t].n;
        if (!kept[t].full) idx512_kept_cut(p, c[t].tok, kept[t], ls, sort_keys);
    }
    run(2, 16);
    iqk_amx_tiles_end();
    if (prof) idx512_n_scored.fetch_add(k_unit*n_scored, std::memory_order_relaxed);

    int n_left = 0;
    for (int t = 0; t < nt; ++t) {
        auto & kt = kept[t];
        if (!kt.full && numbers) idx512_kept_cut(p, c[t].tok, kt, ls, sort_keys);
        // fewer rows in view than wanted, or more that can be among the highest than there is room for
        if (kt.full || !numbers || kt.n < p.n_top) {
            tok[n_left++] = tok[t];
            continue;
        }
        for (int i = 0, a = 0, b = kt.n_first; i < kt.n; ++i) {
            const int from = b == kt.n || (a < kt.n_first && kt.row[a] < kt.row[b]) ? a++ : b++;
            ls[i] = kt.s[from];
            ln[i] = kt.norm[from];
            lr[i] = kt.row[from];
        }
        auto ids = (int32_t *)((char *) dst->data + (size_t) tok[t]*dst->nb[1]);
        idx512_finish_list(p, c[t], kt.n, p.n_top, -INFINITY, ids);
    }
    lap(2);
    if (prof) iqk_amx_phases_add(IQK_AMX_INDEXER_PHASES, ticks, 3, nt - n_left);
    idx512_n_passes.fetch_add(nt - n_left, std::memory_order_relaxed);
    idx512_n_left.fetch_add(n_left, std::memory_order_relaxed);
    return n_left;
}

}

bool iqk_indexer512_usable(const struct ggml_tensor * dst) {
    idx512_plan p;
    return idx512_make_plan(dst, 1, p);
}

size_t iqk_indexer512_work_size(const struct ggml_tensor * dst, int nth) {
    idx512_plan p;
    if (!idx512_make_plan(dst, nth, p)) {
        return 0;
    }
    return p.shared + p.per_thread*nth;
}

void iqk_indexer512(struct ggml_tensor * dst, void * work_buffer, barrier_t barrier, void * barrier_data, int ith, int nth) {
    idx512_plan p;
    if (!idx512_make_plan(dst, nth, p)) {
        GGML_ABORT("iqk_indexer512 called for a node it cannot compute");
    }
    auto k = dst->src[0];
    auto q = dst->src[1];
    auto w = dst->src[2];
    auto m = dst->src[3];

    auto slice = (char *) work_buffer + p.shared + p.per_thread*ith;
    auto qt    = (float *)(slice + p.off_qt);
    auto wt    = (float *)(slice + p.off_w);
    auto kf    = (float *)(slice + p.off_kf);
    const size_t qt_size = (size_t) p.n_chunk*p.d*32;
    const size_t wt_size = (size_t) p.n_chunk*32;

    if (p.batch && p.amx) {
        auto score = (float *)(slice + p.off_score);
        const auto by_tiles = [&](const int * tok, int nt) {
            idx512_mend c[k_amx_tile_max];
            uint64_t ticks[3] = {};
            idx512_amx_score(p, dst, tok, nt, 0, p.n_kv/k_unit, score, slice, c, ticks);
            const uint64_t t0 = iqk_amx_phases_on() ? __builtin_ia32_rdtsc() : 0;
            for (int t = 0; t < nt; ++t) {
                float * s = score + (size_t) t*p.n_kv;
                if (c[t].tok.usable) {
                    idx512_mend_finish(p, dst, tok[t], s, c[t]);
                } else {
                    idx512_score_token(p, dst, tok[t], 0, p.n_kv/k_unit, s, slice);
                    idx512_finish(p, dst, tok[t], s, slice);
                }
            }
            if (t0) {
                ticks[2] = __builtin_ia32_rdtsc() - t0;
                iqk_amx_phases_add(IQK_AMX_INDEXER_PHASES, ticks, 3, nt);
            }
        };
        const int most = p.n_pass ? p.n_pass : p.tile;
        for (int i0 = ith; i0 < p.n_tok; i0 += nth*most) {
            int tok[k_pass_max];
            int nt = 0;
            for (int iq = i0; iq < p.n_tok && nt < most; iq += nth) tok[nt++] = iq;
            // the tokens that one pass could not finish, if any
            if (p.n_pass) nt = idx512_one_pass(p, dst, tok, nt, slice);
            for (int t = 0; t < nt; t += p.tile) by_tiles(tok + t, std::min(p.tile, nt - t));
        }
        return;
    }

    if (p.batch) {
        auto score = (float *)(slice + p.off_score);
        auto bits  = (uint32_t *)(slice + p.off_bk);
        for (int i0 = ith; i0 < p.n_tok; i0 += nth*p.tile) {
            int tok[k_tile_max];
            int nt = 0;
            for (int iq = i0; iq < p.n_tok && nt < p.tile; iq += nth) {
                idx512_token(p, (const char *) q->data + (size_t) iq*q->nb[2], q->nb[1],
                        (const float *)((const char *) w->data + (size_t) iq*w->nb[1]), qt + nt*qt_size, wt + nt*wt_size);
                if (p.bk) {
                    idx512_block_bits(p, iq, bits + (size_t) nt*p.bk_words);
                }
                tok[nt++] = iq;
            }
            for (int ik = 0; ik < p.n_kv; ik += k_unit) {
                bool wanted[k_tile_max];
                bool any = false;
                for (int t = 0; t < nt; ++t) {
                    const uint32_t kept = p.bk ? idx512_kept_rows(p, bits + (size_t) t*p.bk_words, ik) : 0xffffffffu;
                    wanted[t] = idx512_mask_unit(m, tok[t], ik, score + (size_t) t*p.n_kv + ik, kept);
                    any = any || wanted[t];
                }
                if (!any) {
                    continue;
                }
                idx512_keys_f32((const char *) k->data + (size_t) ik*k->nb[1], k->nb[1], p.d, kf);
                for (int t = 0; t < nt; ++t) {
                    if (wanted[t]) {
                        idx512_unit(p, kf, qt + t*qt_size, wt + t*wt_size, score + (size_t) t*p.n_kv + ik);
                    }
                }
            }
            for (int t = 0; t < nt; ++t) {
                idx512_finish(p, dst, tok[t], score + (size_t) t*p.n_kv, slice);
            }
        }
        return;
    }

    // fewer tokens than threads: this thread takes a part of the rows, for every token
    auto scores = (float *) work_buffer;
    auto blocks = (uint32_t *)(slice + p.off_bk);
    if (p.bk) {
        for (int iq = 0; iq < p.n_tok; ++iq) idx512_block_bits(p, iq, blocks + (size_t) iq*p.bk_words);
    }
    int u0, u1;
    idx512_share(p, m, blocks, ith, nth, u0, u1);
    idx512_par shared = { (uint32_t *)((char *) work_buffer + p.off_sh_cnt), barrier, barrier_data, ith, nth, 0, nullptr, 0, false, true, 0 };
    if (p.amx) {
        // every token at once: a row of keys is read once for all of them
        auto tok = (int *)(slice + p.off_tok);
        auto c   = (idx512_mend *)(slice + p.off_mend);
        for (int iq = 0; iq < p.n_tok; ++iq) tok[iq] = iq;
        uint64_t ticks[6] = {};
        const bool ok = idx512_amx_score(p, dst, tok, p.n_tok, u0, u1, scores, slice, c, ticks, true);
        const bool prof = iqk_amx_phases_on();
        if (prof) {
            shared.ticks = ticks;
            shared.last  = __builtin_ia32_rdtsc();
        }
        shared.pending = true;
        shared.ok      = ok;
        if (idx512_par_finish(p, dst, scores, work_buffer, slice, u0*k_unit, u1*k_unit, shared, c)) {
            if (prof) iqk_amx_phases_add(IQK_AMX_INDEXER_FEW_PHASES, ticks, 6, p.n_tok);
            return;
        }
        // the values of a token or of a key are not for the tiles: all of it again without them
    }
    for (int iq = 0; iq < p.n_tok; ++iq) {
        idx512_score_token(p, dst, iq, u0, u1, scores + (size_t) iq*p.n_kv, slice, p.bk ? blocks + (size_t) iq*p.bk_words : nullptr);
    }
    barrier(barrier_data);
    if (p.par) {
        // by all the threads together, each over the rows it scored
        idx512_par_finish(p, dst, scores, work_buffer, slice, u0*k_unit, u1*k_unit, shared, nullptr);
        return;
    }
    // and the tokens are finished one per thread
    for (int iq = ith; iq < p.n_tok; iq += nth) {
        idx512_finish(p, dst, iq, scores + (size_t) iq*p.n_kv, slice);
    }
}

extern "C" IQK_API bool iqk_indexer512_rows_of(const struct ggml_tensor * dst, int ith, int nth, int * first, int * end) {
    idx512_plan p;
    if (!idx512_make_plan(dst, nth, p) || p.batch) return false;
    std::vector<uint32_t> bits((size_t) p.n_tok*p.bk_words);
    if (p.bk) for (int iq = 0; iq < p.n_tok; ++iq) idx512_block_bits(p, iq, bits.data() + (size_t) iq*p.bk_words);
    idx512_share(p, dst->src[3], bits.data(), ith, nth, *first, *end);
    *first *= k_unit;
    *end   *= k_unit;
    return true;
}

extern "C" IQK_API void iqk_indexer512_guess(int on) {
    g_idx512_guess.store(on, std::memory_order_relaxed);
}

extern "C" IQK_API void iqk_indexer512_keys_ahead(int on) {
    g_idx512_keys_ahead.store(on, std::memory_order_relaxed);
}

extern "C" IQK_API long iqk_indexer512_cuts(int kind) {
    return idx512_n_cuts[kind].load(std::memory_order_relaxed);
}

extern "C" IQK_API void iqk_indexer512_one_pass(int on) {
    idx512_one_pass_forced.store(on < 0 ? -1 : on ? 1 : 0, std::memory_order_relaxed);
}

extern "C" IQK_API void iqk_indexer512_together(int units) {
    idx512_together_forced.store(units, std::memory_order_relaxed);
}

extern "C" IQK_API long iqk_indexer512_passes(int left) {
    return (long) (left ? idx512_n_left : idx512_n_passes).load();
}

extern "C" IQK_API void iqk_indexer512_rough(int on) {
    idx512_rough_forced.store(on < 0 ? -1 : on ? 1 : 0, std::memory_order_relaxed);
}

void iqk_indexer512_report(void) {
    const double rows = (double) idx512_n_scored.load(), rough = (double) idx512_n_rough.load(), exact = (double) idx512_n_exact.load();
    if (rows <= 0) return;
    fprintf(stderr, "ggml_profile:\nggml_profile: indexer through AMX: %.0f million scores", 1e-6*rows);
    if (rough > 0) fprintf(stderr, ", %.2f%% of them left undecided by the first product", 100*rough/rows);
    fprintf(stderr, "; %.3f%% of them computed exactly\n", 100*exact/rows);
    if (const double passes = (double) idx512_n_passes.load(), left = (double) idx512_n_left.load(); passes + left > 0) {
        fprintf(stderr, "ggml_profile: tokens of the batches with one pass over the keys: %.0f, %.3f%% of them computed again the other way\n",
                passes + left, 100*left/(passes + left));
    }
    if (const long cuts = idx512_n_cuts[0].load(); cuts > 0) {
        fprintf(stderr, "ggml_profile: choices by all the threads together: %ld, %.0f%% of them started from where the cut was before, %.1f%% in vain\n",
                cuts, 100.0*idx512_n_cuts[1].load()/cuts, 100.0*idx512_n_cuts[2].load()/cuts);
    }
}

#else

extern "C" IQK_API bool iqk_indexer512_rows_of(const struct ggml_tensor *, int, int, int *, int *) {
    return false;
}

extern "C" IQK_API void iqk_indexer512_rough(int) {
}

extern "C" IQK_API void iqk_indexer512_guess(int) {
}

extern "C" IQK_API void iqk_indexer512_keys_ahead(int) {
}

extern "C" IQK_API long iqk_indexer512_cuts(int) {
    return 0;
}

extern "C" IQK_API void iqk_indexer512_one_pass(int) {
}

extern "C" IQK_API void iqk_indexer512_together(int) {
}

extern "C" IQK_API long iqk_indexer512_passes(int) {
    return 0;
}

void iqk_indexer512_report(void) {
}

bool iqk_indexer512_usable(const struct ggml_tensor *) {
    return false;
}

size_t iqk_indexer512_work_size(const struct ggml_tensor *, int) {
    return 0;
}

void iqk_indexer512(struct ggml_tensor *, void *, barrier_t, void *, int, int) {
}

#endif
