// The indexer top-k with its scores from the tiles of Intel AMX (iqk_indexer_512.cpp, iqk_amx_indexer_* in
// ggml/src/iqk/iqk_amx.cpp) against the same operation without them (GGML_INDEXER_AMX=0).
//   - The bound: a score from the tiles is within iqk_amx_indexer_bound of the exact one, on random values and on
//     values chosen for all the roundings to add up. The rows to compute again are chosen with this bound. The same for the
//     rough score, from one product of the three, and its own bound; the one with the heads as the rows of the tiles
//     is within it too, for one unit of rows or several at once, whichever of them a token wants.
//   - The rows: the same ones in the same order with and without the tiles, for a batch and for a few tokens that
//     all the threads finish together, with and without groups of rows and blocks to keep, on keys that make the
//     choice hard: rows that differ by one bit, rows with equal scores, rows that only the last bits of their
//     scores tell apart, scores that grow with the row, norms that are far apart, values too large for the tiles,
//     infinite ones.
//
// Results only: nothing is timed here.

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

extern "C" {
int    iqk_amx_bf16(void);
double iqk_amx_indexer_bound(int d, int n_head);
long   iqk_amx_indexer_query_size(int d, int n_head);
long   iqk_amx_indexer_keys_size(int d);
void   iqk_amx_indexer_query(int d, int n_head, const float * q, long stride, void * out);
void   iqk_amx_indexer_query_norms(int d, int n_head, const float * q, long stride, double * q1, double * rest);
void   iqk_amx_indexer_keys(int d, const uint16_t * const * rows, void * out, float * norm, float * norm2, int parts, const uint16_t * const * next);
void   iqk_amx_indexer_scores(int d, int n_head, const void * keys, int n_tok, const void * const * query, const float * const * w, float * const * score,
        int rough);
void   iqk_amx_indexer_query_heads(int d, int n_head, const float * q, long stride, void * out);
void   iqk_amx_indexer_keys_pairs(int d, const uint16_t * const * rows, void * out, float * norm, float * norm2);
void   iqk_amx_indexer_scores_heads(int d, int n_head, int n_unit, const void * keys, int n_tok, const void * const * query, const float * const * w,
        const uint8_t * wanted, float * const * score);
void   iqk_amx_indexer_ahead(int ahead);
void   iqk_amx_tiles_begin(void);
void   iqk_amx_tiles_end(void);
long   iqk_indexer512_passes(int left);
}

using rng_t = std::mt19937;

static float gauss(rng_t & rng) {
    return std::normal_distribution<float>(0.0f, 1.0f)(rng);
}

// ----------------------------------------------------------------------------------------------- the bound

enum { VALUES_RANDOM, VALUES_POSITIVE, VALUES_ALIGNED, VALUES_SCALES, VALUES_TINY, VALUES_N };
static const char * values_name[] = { "random", "positive", "all roundings one way", "scales far apart", "tiny" };

static int test_bound() {
    int n_fail = 0;
    double worst[VALUES_N] = {}, worst_rough[VALUES_N] = {};
    for (int d : { 32, 64, 128, 256, 1024 }) {
        for (int n_head : { 1, 16, 17, 32, 40, 64 }) {
            for (int kind = 0; kind < VALUES_N; ++kind) {
                for (int rep = 0; rep < (d > 256 ? 2 : 12); ++rep) {
                    rng_t rng(1000*d + 10*n_head + kind + 100000*rep);
                    std::vector<uint16_t> k((size_t) 32*d);
                    std::vector<float>    q((size_t) n_head*d), w((n_head + 31) & ~31, 0.0f);
                    for (auto & v : k) {
                        float x = gauss(rng);
                        if (kind == VALUES_POSITIVE) x = std::fabs(x);
                        // the largest part that the first bf16 value of a key leaves out, always of the same sign
                        if (kind == VALUES_ALIGNED)  x = 1.0f + (7.0f + 8.0f*(rng() % (rep + 1)))/1024.0f;
                        if (kind == VALUES_SCALES)   x *= std::ldexp(1.0f, (int) (rng() % 24) - 14);
                        if (kind == VALUES_TINY)     x *= 1e-7f;
                        v = ggml_fp32_to_fp16(x);
                    }
                    for (auto & v : q) {
                        float x = gauss(rng);
                        if (kind == VALUES_POSITIVE) x = std::fabs(x);
                        // just under half a unit over a bf16 value, and again for what is left over
                        if (kind == VALUES_ALIGNED)  x = rep % 2 ? 1.0f + 0.99f/256 : 1.0f + (1.0f + 0.99f/256)/512;
                        if (kind == VALUES_SCALES)   x *= std::ldexp(1.0f, (int) (rng() % 40) - 20);
                        if (kind == VALUES_TINY)     x *= 1e-30f;
                        v = x;
                    }
                    for (int h = 0; h < n_head; ++h) w[h] = kind == VALUES_ALIGNED ? 1.0f : gauss(rng);
                    std::vector<char> bk(iqk_amx_indexer_keys_size(d) + 64), bq(iqk_amx_indexer_query_size(d, n_head) + 64);
                    float norm[32], norm2[32], score[32] = {}, rough[32] = {};
                    const uint16_t * rows[32];
                    for (int r = 0; r < 32; ++r) rows[r] = k.data() + (size_t) r*d;
                    iqk_amx_tiles_begin();
                    iqk_amx_indexer_query(d, n_head, q.data(), d*sizeof(float), bq.data());
                    iqk_amx_indexer_keys(d, rows, bk.data(), norm, norm2, 2, nullptr);
                    const void  * pq = bq.data();
                    const float * pw = w.data();
                    float       * ps = score;
                    iqk_amx_indexer_scores(d, n_head, bk.data(), 1, &pq, &pw, &ps, 0);
                    ps = rough;
                    iqk_amx_indexer_scores(d, n_head, bk.data(), 1, &pq, &pw, &ps, 1);
                    // several tokens at once, whose products are taken up later: the same scores, for each of them
                    for (int n_tok : { 1, 2, 3, 7 }) for (int ahead = 0; ahead < 3; ++ahead) for (int one_product : { 0, 1 }) {
                        std::vector<float> many((size_t) 32*n_tok, 0.5f), w2(w.size(), 0.0f), one(32, 0.5f), other(32, 0.5f);
                        for (int h = 0; h < n_head; ++h) w2[h] = 2*w[h] - 1;
                        const float * pw2 = w2.data();
                        ps = one.data();
                        iqk_amx_indexer_ahead(0);
                        iqk_amx_indexer_scores(d, n_head, bk.data(), 1, &pq, &pw, &ps, one_product);
                        ps = other.data();
                        iqk_amx_indexer_scores(d, n_head, bk.data(), 1, &pq, &pw2, &ps, one_product);
                        const void * qs[7]; const float * ws[7]; float * ss[7];
                        for (int t = 0; t < n_tok; ++t) { qs[t] = pq; ws[t] = t%3 == 1 ? pw2 : pw; ss[t] = many.data() + 32*t; }
                        iqk_amx_indexer_ahead(ahead);
                        iqk_amx_indexer_scores(d, n_head, bk.data(), n_tok, qs, ws, ss, one_product);
                        iqk_amx_indexer_ahead(-1);
                        for (int t = 0; t < n_tok; ++t) {
                            if (memcmp(ss[t], t%3 == 1 ? other.data() : one.data(), 32*sizeof(float)) != 0 && n_fail++ < 5) {
                                fprintf(stderr, "FAILED: %d values, %d heads: token %d of %d has other scores, %d taken up later\n", d, n_head, t, n_tok, ahead);
                            }
                        }
                    }
                    // the other way round: units of these rows, each one starting a row later than the one before it
                    std::vector<char> heads((size_t) 64*d*((n_head + 31)/32)), pairs((size_t) 4*64*d);
                    float turned[32];
                    iqk_amx_indexer_query_heads(d, n_head, q.data(), d*sizeof(float), heads.data());
                    for (int u = 0; u < 4; ++u) {
                        const uint16_t * from[32];
                        float n1[32], n2[32];
                        for (int r = 0; r < 32; ++r) from[r] = rows[(r + u)%32];
                        iqk_amx_indexer_keys_pairs(d, from, pairs.data() + (size_t) 64*d*u, n1, n2);
                        for (int r = 0; r < 32; ++r) {
                            if ((n1[r] != norm[(r + u)%32] || n2[r] != norm2[(r + u)%32]) && n_fail++ < 5) fprintf(stderr, "FAILED: %d values: another norm of row %d\n", d, r);
                        }
                    }
                    for (int n_unit : { 1, 2, 3, 4 }) {
                        constexpr int n_tok = 3;
                        uint8_t wanted[n_tok];
                        std::vector<float> to((size_t) n_tok*32*n_unit, 0.0f);
                        const void * qs[n_tok]; const float * ws[n_tok]; float * ss[n_tok];
                        for (int t = 0; t < n_tok; ++t) {
                            wanted[t] = (uint8_t) (t == 0 ? (1 << n_unit) - 1 : rng() % (1 << n_unit));
                            qs[t] = heads.data(); ws[t] = pw; ss[t] = to.data() + (size_t) t*32*n_unit;
                        }
                        iqk_amx_indexer_scores_heads(d, n_head, n_unit, pairs.data(), n_tok, qs, ws, wanted, ss);
                        if (n_unit == 1) memcpy(turned, to.data(), sizeof(turned));
                        for (int t = 0; t < n_tok; ++t) for (int u = 0; u < n_unit; ++u) for (int r = 0; r < 32; ++r) {
                            const float want = wanted[t] >> u & 1 ? turned[(r + u)%32] : 0.0f;
                            if (ss[t][32*u + r] != want && n_fail++ < 5) {
                                fprintf(stderr, "FAILED: %d values, %d heads: row %d of unit %d of %d is %g, not %g\n", d, n_head, r, u, n_unit, ss[t][32*u + r], want);
                            }
                        }
                    }
                    iqk_amx_tiles_end();
                    double sum = 0, sum_w = 0, first = 0, second = 0;
                    std::vector<double> q1(n_head), rest(n_head);
                    iqk_amx_indexer_query_norms(d, n_head, q.data(), d*sizeof(float), q1.data(), rest.data());
                    for (int h = 0; h < n_head; ++h) {
                        first  += std::fabs((double) w[h])*q1[h];
                        second += std::fabs((double) w[h])*rest[h];
                        double n2 = 0;
                        for (int i = 0; i < d; ++i) n2 += (double) q[h*d + i]*q[h*d + i];
                        sum   += std::fabs((double) w[h])*std::sqrt(n2);
                        sum_w += std::fabs((double) w[h]);
                    }
                    for (int r = 0; r < 32; ++r) {
                        // exact, and as the other kernel adds up: one value after the other in fp32
                        double exact = 0, plain = 0;
                        for (int h = 0; h < n_head; ++h) {
                            double a = 0;
                            float  b = 0;
                            for (int i = 0; i < d; ++i) {
                                const float x = ggml_fp16_to_fp32(k[(size_t) r*d + i]);
                                a += (double) x*q[(size_t) h*d + i];
                                b  = std::fma(x, q[(size_t) h*d + i], b);
                            }
                            exact += w[h]*std::max(a, 0.0);
                            plain += (double) w[h]*std::max(b, 0.0f);
                        }
                        const double lim = iqk_amx_indexer_bound(d, n_head)*norm[r]*sum + (1 + sum_w)*std::ldexp(1.0, -96);
                        // as idx512_tok_rough, without its room for the norms in fp32
                        const double lim_rough = lim + first*norm2[r] + second*norm[r];
                        const double err_rough = std::max(std::max(std::fabs(rough[r] - exact), std::fabs(rough[r] - plain)),
                                                          std::max(std::fabs(turned[r] - exact), std::fabs(turned[r] - plain)));
                        worst_rough[kind] = std::max(worst_rough[kind], err_rough/lim_rough);
                        if (!(err_rough <= 1.00001*lim_rough) && n_fail++ < 5) {
                            fprintf(stderr, "FAILED: %d values, %d heads, %s: the rough score of row %d is %g from the exact one, the bound is %g\n",
                                    d, n_head, values_name[kind], r, err_rough, lim_rough);
                        }
                        const double err = std::max(std::fabs(score[r] - exact), std::fabs(score[r] - plain));
                        worst[kind] = std::max(worst[kind], err/lim);
                        if (!(err <= lim)) {
                            if (n_fail++ < 5) {
                                fprintf(stderr, "FAILED: %d values, %d heads, %s: row %d is %g from the exact score, the bound is %g\n",
                                        d, n_head, values_name[kind], r, err, lim);
                            }
                        }
                    }
                }
            }
        }
    }
    for (int kind = 0; kind < VALUES_N; ++kind) {
        printf("%-7s the bound, values %s: the largest distance is %.3f of it, and %.3f for the rough scores\n",
                worst[kind] <= 1 && worst_rough[kind] <= 1.00001 ? "ok" : "FAILED", values_name[kind], worst[kind], worst_rough[kind]);
    }
    // a bound that nothing comes near would hide a mistake in the products
    if (worst[VALUES_ALIGNED] < 0.05) {
        printf("FAILED  the values chosen for it stay far from the bound\n");
        ++n_fail;
    }
    return n_fail;
}

// ------------------------------------------------------------------------------------------------ the rows

enum { KEYS_RANDOM, KEYS_NEAR, KEYS_EQUAL, KEYS_SAME_SUM, KEYS_GROWING, KEYS_NORMS, KEYS_ZEROS, KEYS_ROUGH, KEYS_ROUGH_Q, KEYS_INF, KEYS_NAN, KEYS_N };
static const char * keys_name[] = { "random", "one bit apart", "equal", "with the same sums", "growing", "norms far apart", "many zeros", "that the first product puts in the wrong order", "the same by the query", "an infinite one", "one that is no number" };

struct rows_case {
    int d, n_head, n_kv, n_tok, n_top, n_threads;
    int group_size, n_top_out;   // groups of rows, and the best rows of the chosen ones
    int block, n_keep;           // blocks to keep
    int keys, q_scale;
    bool positive, few_visible;
};

// 2: batches with many tokens for a thread, which goes through the keys once for all of them
static std::vector<rows_case> make_cases(int large) {
    rng_t rng(large == 2 ? 11 : large ? 7 : 5);
    auto pick = [&rng](std::initializer_list<int> l) { return *(l.begin() + rng() % l.size()); };
    std::vector<rows_case> cases;
    for (int i = 0; large == 2 && i < 56; ++i) {
        rows_case c = {};
        c.keys      = i % KEYS_N;
        c.d         = pick({ 64, 128, 128 });
        c.n_head    = pick({ 16, 32, 32 });
        c.n_kv      = pick({ 4096, 8192, 12000/32*32, 20000/32*32 });
        c.n_threads = pick({ 1, 2, 3 });
        c.n_tok     = pick({ 5, 17, 40, 70 })*c.n_threads + (int) (rng() % c.n_threads);
        c.positive  = rng() % 3 != 0;
        c.few_visible = rng() % 9 == 0;
        c.q_scale   = rng() % 5 ? 0 : pick({ -40, 20, 90 });
        c.n_top     = pick({ 1, 40, 256, 512 });
        if (rng() % 2) {
            c.block  = pick({ 8, 8, 32 });
            c.n_keep = std::max(1, c.n_kv/c.block/pick({ 2, 4 }));
        }
        cases.push_back(c);
    }
    if (large == 2) return cases;
    for (int i = 0; i < (large ? 260 : 2400); ++i) {
        rows_case c = {};
        c.keys      = i % KEYS_N;
        c.d         = large ? 128 : pick({ 32, 64, 128, 128 });
        c.n_head    = large ? 32 : pick({ 1, 16, 17, 32, 40, 64 });
        c.n_kv      = large ? pick({ 8192, 12000/32*32, 20000/32*32 }) : pick({ 32, 64, 288, 1024, 2080 });
        c.n_threads = large ? 4 : pick({ 1, 2, 3, 4 });
        c.n_tok     = large ? pick({ 2, 3, 6 }) : pick({ 1, 2, 3, 5, 9, 21 });
        c.positive  = rng() % 3 != 0;
        c.few_visible = rng() % 6 == 0;
        c.q_scale   = rng() % 4 ? 0 : pick({ -100, -40, 20, 60, 90, 120 });   // a power of two
        const int mode = rng() % 3;
        auto top = [&](int n) { return std::max(1, std::min(n - 1, pick({ 1, n/100, n/20, n/5, n/2, n - 1 }))); };
        c.n_top = top(c.n_kv);
        if (mode == 1) {
            c.group_size = pick({ 2, 4, 8, 8, 16, 32 });
            const int n_b = c.n_kv/c.group_size;
            c.n_top     = rng() % 8 == 0 ? n_b : std::max(1, std::min(n_b, pick({ 1, n_b/50, n_b/10, n_b/3, n_b - 1 })));
            c.n_top_out = rng() % 6 == 0 ? 0 : rng() % 8 == 0 ? c.n_kv : top(c.n_kv);
        } else if (mode == 2) {
            c.block  = pick({ 1, 4, 8, 8, 32, 64 });
            const int n_blocks = (c.n_kv + c.block - 1)/c.block;
            c.n_keep = std::max(1, n_blocks/pick({ 1, 2, 4, 20 }));
        }
        cases.push_back(c);
    }
    return cases;
}

static std::vector<int32_t> run_case(const rows_case & c, int seed) {
    rng_t rng(seed);
    ggml_init_params ip = { (size_t) 16 << 20, nullptr, false };
    ip.mem_size += (size_t) c.d*c.n_kv*2 + (size_t) c.d*c.n_head*c.n_tok*4 + (size_t) c.n_kv*c.n_tok*16;
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.d, c.n_head, c.n_tok);
    const float qs = std::ldexp(1.0f, c.q_scale);
    std::vector<float> dir(c.d);   // what the heads have in common
    for (auto & v : dir) v = gauss(rng);
    for (int64_t i = 0; i < ggml_nelements(q); ++i) {
        const float x = (0.5f*dir[i % c.d] + gauss(rng))*qs;
        // two values in a row are the same for the keys with the same sums
        ((float *) q->data)[i] = c.keys == KEYS_SAME_SUM && i % 2 ? ((float *) q->data)[i - 1] : x;
        // a query that is its first part, or one whose first part leaves out as much as it can, up or down by turns
        if (c.keys == KEYS_ROUGH)   ((float *) q->data)[i] = qs;
        if (c.keys == KEYS_ROUGH_Q) ((float *) q->data)[i] = qs*(1 + (i % 2 ? -0.98f : 0.98f)/256);
    }
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.n_head, c.n_tok);
    for (int64_t i = 0; i < ggml_nelements(w); ++i) {
        const float x = gauss(rng);
        ((float *) w->data)[i] = c.positive ? std::fabs(x) : x;
    }

    ggml_tensor * k = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.d, c.n_kv);
    auto kd = (ggml_fp16_t *) k->data;
    const int n_base = c.keys == KEYS_EQUAL ? 1 : 3;
    for (int r = 0; r < c.n_kv; ++r) {
        ggml_fp16_t * x = kd + (size_t) r*c.d;
        if ((c.keys == KEYS_NEAR || c.keys == KEYS_EQUAL) && r >= n_base) {
            // a copy of one of the first rows, with the last bit of a few values changed
            std::memcpy(x, kd + (size_t) (rng() % n_base)*c.d, sizeof(ggml_fp16_t)*c.d);
            if (c.keys == KEYS_NEAR) for (int j = rng() % 4; j > 0; --j) x[rng() % c.d] ^= 1;
            continue;
        }
        if (c.keys == KEYS_SAME_SUM) {
            // What one value of a pair gains the other one loses, exactly: every row has the same score but for the
            // last bits, where the two parts of the values, and so what the tiles leave out, change from row to row.
            // No row is decided by the bound.
            for (int i = 0; i < c.d; i += 2) {
                const int move = (int) (rng() % 401) - 200;
                x[i]     = 0x3c00 + 300 + 7*(i % 60) + move;   // 1 + n/1024
                x[i + 1] = 0x3c00 + 700 - 5*(i % 60) - move;
            }
            continue;
        }
        if (c.keys == KEYS_ROUGH) {
            // In units of 1/1024, of which the first part of a value has the multiples of 8: rows of 2 and 3, that is 0 for the
            // first product, and rows that are by halves 4 and 5, that is 8, and 0 and 1. Their sums are about the same.
            const bool up = rng() % 2;
            for (int i = 0; i < c.d; ++i) {
                x[i] = 0x3c00 + 8*(10 + i*7 % 90) + (up ? (i % 2 ? 4 : 0) + rng() % 2 : 2 + rng() % 2);
            }
            continue;
        }
        if (c.keys == KEYS_ROUGH_Q) {
            // Large values where the query is more than its first part, or where it is less and then a few that are a little
            // larger: the first product prefers the second kind, the whole query the first one. All are their first parts.
            const bool more = rng() % 2;
            for (int i = 0; i < c.d; ++i) {
                x[i] = (i % 2 == 0) == more ? 0x4000 + (!more && rng() % 4 == 0 ? 8 : 0) : 0x3c00;
            }
            continue;
        }
        const float scale = c.keys == KEYS_NORMS ? std::ldexp(1.0f, (int) (rng() % 20) - 10) : 1.0f;
        const float grow  = c.keys == KEYS_GROWING ? 2.0f*r/c.n_kv : 0.0f;
        const bool  zero  = c.keys == KEYS_ZEROS && rng() % 3 != 0;
        for (int i = 0; i < c.d; ++i) {
            // values of all sizes, so that the last bit of one weighs from nothing to 1/1000 of the score
            const float size = c.keys == KEYS_NEAR ? std::ldexp(1.0f, -(int) (rng() % 14)) : 1.0f;
            x[i] = ggml_fp32_to_fp16(zero ? 0.0f : (gauss(rng) + grow*dir[i])*scale*size);
        }
    }
    if (c.keys == KEYS_INF) kd[rng() % ((size_t) c.n_kv*c.d)] = 0x7c00 | (rng() % 2 << 15);
    if (c.keys == KEYS_NAN) kd[rng() % ((size_t) c.n_kv*c.d)] = 0x7e00;

    ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, c.n_tok);
    for (int t = 0; t < c.n_tok; ++t) {
        ((int32_t *) m->data)[t] = c.few_visible ? rng() % std::max(2, c.n_top) : c.n_kv - rng() % std::max(1, c.n_kv/3);
    }
    ggml_tensor * top_out = c.n_top_out > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_top_out, c.n_tok) : nullptr;
    ggml_tensor * y = ggml_indexer_topk(ctx, k, q, w, m, nullptr, GGML_UNARY_OP_RELU, c.n_top, c.group_size, c.group_size > 0, top_out);
    if (c.n_keep > 0) {
        const int n_blocks = (c.n_kv + c.block - 1)/c.block;
        ggml_tensor * blk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_keep, c.n_tok);
        std::vector<int> all(n_blocks);
        for (int t = 0; t < c.n_tok; ++t) {
            for (int b = 0; b < n_blocks; ++b) all[b] = b;
            std::shuffle(all.begin(), all.end(), rng);
            std::memcpy((int32_t *) blk->data + (size_t) t*c.n_keep, all.data(), sizeof(int32_t)*c.n_keep);
        }
        ggml_indexer_topk_set_block_keep(y, blk, c.block);
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_graph_compute_with_ctx(ctx, gf, c.n_threads);
    std::vector<int32_t> res((const int32_t *) y->data, (const int32_t *) y->data + ggml_nelements(y));
    if (top_out) res.insert(res.end(), (const int32_t *) top_out->data, (const int32_t *) top_out->data + ggml_nelements(top_out));
    ggml_free(ctx);
    return res;
}

// what every case gives, computed in a process of its own with this environment, into a file
static pid_t start(const std::vector<rows_case> & cases, FILE * f, const char * amx, const char * par, const char * rough) {
    fflush(stdout);
    fflush(stderr);
    const pid_t pid = fork();
    if (pid == 0) {
        setenv("GGML_INDEXER_AMX", amx, 1);
        setenv("GGML_INDEXER_PAR", par, 1);
        setenv("GGML_INDEXER_ROUGH", rough, 1);
        for (size_t i = 0; i < cases.size(); ++i) {
            const auto res = run_case(cases[i], (int) i + 1);
            if (fwrite(res.data(), sizeof(int32_t), res.size(), f) != res.size()) _exit(2);
        }
        const long passes = iqk_indexer512_passes(0), left = iqk_indexer512_passes(1);
        if (passes + left > 0) {
            fprintf(stderr, "%ld tokens done in one pass over the keys, %ld computed again the other way\n", passes, left);
        }
        // where the threads have many tokens each, they are to go that way
        if (cases[0].n_tok >= 5*cases[0].n_threads && *amx == '1' && iqk_amx_bf16() && passes == 0 && cases.size() == 56) _exit(3);
        _exit(fflush(f) == 0 ? 0 : 2);
    }
    return pid;
}

static int test_rows(int large, const char * par, const char * rough) {
    const auto cases = make_cases(large);
    FILE * f[2] = { tmpfile(), tmpfile() };
    if (!f[0] || !f[1]) { perror("tmpfile"); return 1; }
    for (int j = 0; j < 2; ++j) {
        // one after the other: the threads of both would be too many for the cores
        int status = 0;
        const pid_t pid = start(cases, f[j], j ? "1" : "0", par, rough);
        if (pid < 0 || waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            fprintf(stderr, "FAILED: the run %s the tiles stopped\n", j ? "with" : "without");
            return 1;
        }
        rewind(f[j]);
    }
    int n_fail = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        const rows_case & c = cases[i];
        std::vector<int32_t> a((size_t) (c.n_top + c.n_top_out)*c.n_tok), b(a.size());
        const bool read = fread(a.data(), sizeof(int32_t), a.size(), f[0]) == a.size() && fread(b.data(), sizeof(int32_t), b.size(), f[1]) == b.size();
        if (read && a == b) continue;
        size_t j = 0;
        while (j < a.size() && a[j] == b[j]) ++j;
        if (n_fail++ < 10) {
            fprintf(stderr, "FAILED: %d rows of %d values, %d heads, %d token(s), top %d, %d thread(s), groups of %d (top %d), blocks of %d (%d kept), keys %s,"
                    " queries * 2^%d, %s weights%s: entry %zu is %d without the tiles, %d with them\n",
                    c.n_kv, c.d, c.n_head, c.n_tok, c.n_top, c.n_threads, c.group_size, c.n_top_out, c.block, c.n_keep, keys_name[c.keys],
                    c.q_scale, c.positive ? "positive" : "signed", c.few_visible ? ", few rows in view" : "", j, j < a.size() ? a[j] : -1, j < b.size() ? b[j] : -1);
        }
    }
    fclose(f[0]);
    fclose(f[1]);
    printf("%-7s the rows, %s, GGML_INDEXER_PAR=%s, GGML_INDEXER_ROUGH=%s: %zu of %zu cases give the same rows in the same order with and without the tiles\n",
            n_fail ? "FAILED" : "ok", large == 2 ? "batches" : large ? "8192 rows or more" : "up to 2080 rows", par, rough, cases.size() - n_fail, cases.size());
    return n_fail;
}

// without arguments everything; with a number, 0 to 13, one part, to run them side by side
int main(int argc, char ** argv) {
    int n_fail = 0, k = 0;
    const int only = argc > 1 ? atoi(argv[1]) : -1;
    const auto part = [&] { return only < 0 || k++ == only; };
    // the processes of the rows first: they start before this one has threads or tiles
    for (const char * rough : { "1", "0" }) {
        if (part()) n_fail += test_rows(false, "1", rough);
        if (part()) n_fail += test_rows(false, "2", rough);
        if (part()) n_fail += test_rows(true,  "2", rough); // 2 or 3 tokens for the 4 threads together, as in a draft
        if (part()) n_fail += test_rows(true,  "0", rough);
    }
    // a batch: as usual, then the rows of keys of a pass taken otherwise
    for (const char * together : { "", "0", "1", "3", "4" }) {
        if (!part()) continue;
        if (*together) printf("GGML_INDEXER_TOGETHER=%s\n", together);
        setenv("GGML_INDEXER_TOGETHER", together, 1);
        n_fail += test_rows(2, "1", "1");
    }
    if (!iqk_amx_bf16()) {
        printf("no AMX-BF16 here: the tiles were not used, and their scores are not checked\n");
        return n_fail ? 1 : 0;
    }
    ggml_init_params ip = { (size_t) 1 << 20, nullptr, false };
    ggml_free(ggml_init(ip));   // fills the table that ggml_fp16_to_fp32 reads
    GGML_ASSERT(ggml_fp16_to_fp32(ggml_fp32_to_fp16(1.5f)) == 1.5f);
    if (part()) n_fail += test_bound();
    printf(n_fail ? "%d failure(s)\n" : "all passed\n", n_fail);
    return n_fail ? 1 : 0;
}
