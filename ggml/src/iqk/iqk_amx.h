//
// Matrix products of a batch of tokens with the tiles of Intel AMX (Sapphire Rapids and later)
//
// The activations and the weights go through the tiles as bf16: TDPBF16PS multiplies 16 x 32 values by
// 32 x 16 values in one instruction, some 6 times what the AVX-512 kernels of the quantized types reach when
// the weights of a matrix serve many tokens. For Q8_0 weights nothing is lost on the way: the product of an 8-bit
// quant and its block scale is rounded to 8 significant bits, less than the half step Q8_0 already rounds each
// weight by, and the activations keep 8 significant bits each where the usual path gives a block of 32 one
// 8-bit scale.
//
// GGML_AMX=0 in the environment turns it off.
//
// The attention of a batch of tokens can go the same way (GGML_AMX_ATTN=1, see iqk_amx_flash_attn below). The experts of
// a mixture in MXFP4 go through the tiles as the small integers they are, with the same results as without them
// (iqk_amx_experts below).
//

#pragma once

#include "iqk_config.h"

#include <stddef.h>
#include <stdint.h>

struct ggml_tensor;

#ifdef __cplusplus
extern "C" {
#endif

// 1 if the tile products can be used: the processor has AMX-BF16 and AVX512-BF16, the system saves the tiles
// and gave this process the permission to use them, and GGML_AMX is not 0
IQK_API int iqk_amx_bf16(void);

// 1 if the product of ny columns (tokens) by a matrix of this type, nx rows of ne00 values, goes through the
// tiles. The caller then hands the activations over as GGML_TYPE_BF16.
IQK_API int iqk_amx_wanted(int typeA, long nx, long ny, long ne00);

// n activations as bf16, for a product that goes through the tiles (only where iqk_amx_bf16() is 1)
IQK_API void iqk_amx_from_float(const float * x, void * y, int64_t n);

// for the tests: 0 = not from now on, 1 = again (where iqk_amx_bf16() was 1 at the start)
IQK_API void iqk_amx_enable(int on);

// How the threads share a product: 0 = by rows, 1 = by rows and tokens, 2 = and by blocks of columns; -1 = as
// GGML_AMX_MUL in the environment says, 2 if it says nothing. The results are the same bit for bit.
IQK_API void iqk_amx_mul_mode(int mode);
// Whether the threads take tokens from each other in the products of a batch: 1, 0, or -1 = as GGML_AMX_MUL_SHARE in the
// environment says, 1 if it says nothing. The results are the same bit for bit.
IQK_API void iqk_amx_mul_share_enable(int on);
IQK_API int  iqk_amx_mul_share_on(void);
// The nanoseconds that this thread waited inside a product, for the others to get to what they can share, since it last asked
IQK_API int64_t iqk_amx_share_waited(void);

// for llama-amx-bench: bytes of converted weights kept in the L2 cache, and blocks of 32 columns at a time; 0 = the usual ones
IQK_API void iqk_amx_mul_blocks(long w_bytes, int depth);

// Both for the tests and llama-amx-bench, -1 = as the environment says; the results are the same bit for bit.
//  - the working memory of the threads in pages of 2 MB, 1, or of 4 kB, 0 (GGML_AMX_LARGE_PAGES, 1 if it says nothing);
//  - how many blocks of 32 columns ahead the tile kernels ask for their data (GGML_AMX_TILES_AHEAD, 0 = not at all)
IQK_API void iqk_amx_large_pages(int on);
IQK_API void iqk_amx_tiles_ahead(int blocks);
// How many lines of 64 bytes ahead the tokens are asked for when they are put side by side for the tiles, 8 of them at a time: the
// tokens of an expert lie anywhere among those of the batch, in the caches of the threads that prepared them (GGML_AMX_TOKENS_AHEAD,
// 0 = not at all, as up to rhel8-b5500). -1 = as the environment says; the results are the same bit for bit.
IQK_API void iqk_amx_tokens_ahead(int lines);
// Whether the 32 tokens that come next, and the sums that wait for them, are asked for while the tiles compute with the ones at hand,
// in the matrix products and in the experts (GGML_AMX_LOTS_AHEAD, 1 if it says nothing; 0 = not, as up to rhel8-b5510). The same.
IQK_API void iqk_amx_lots_ahead(int on);
// Whether a thread asks for the queries of its next token while it computes the scores of the one at hand, in the attention of a batch
// (GGML_AMX_QUERIES_AHEAD, 1 if it says nothing; 0 = not, as up to rhel8-b5517). The same.
IQK_API void iqk_amx_queries_ahead(int on);

// The queries of the attention of a batch. attn_q_b gives 512 values a head, of which the rotation changes the last 64; the attention
// then rounds them all to bf16. The others can be written as bf16 right away, in the first half of their room, those that are to be
// rotated as floats where they always were: 18 lines of a head written and read instead of 32. The same bit for bit.
// GGML_AMX_QUERIES_BF16=0 in the environment: all of them as floats, as up to rhel8-b5517.
// 1 if the product of a matrix of this type with Nx rows by Ny tokens can give its results so for nth threads: through the tiles,
// with all the columns in one pass, for a sum that waits for the next pass is a float
IQK_API int  iqk_amx_queries16(int typeA, long Nx, long Ny, long ne00, int nth);
// for the tests: 1, 0, or -1 = as the environment says
IQK_API void iqk_amx_queries16_enable(int on);
// The calling thread is about to compute a part of such a result: pieces of `piece` values, the first `plain` of each as bf16, both
// multiples of 32. 0, 0: of one in floats
IQK_API void iqk_amx_result_pieces(int piece, int plain);

// Results written past the caches. A store into a line that is in no cache reads it from the memory first; what a batch of 2048 tokens
// gives, up to 268 MB for a matrix, is in none, and every byte of these lines is written. The large results of a batch are written
// without this read, those of 64 MB or more, which do not stay in the caches either way, where that was measured to be faster: the
// experts and the matrices with more rows than columns, not the attention and the matrices after it. GGML_AMX_STREAM=2 in the
// environment: all the large ones, as with GGML_AMX_STREAM=1 up to rhel8-b5504; 0: none, as before without it.
// Only where a result starts on a cache line, which in the server was a matter of chance up to rhel8-b5497 (ggml_backend_cpu_malloc).
// iqk_amx_stream: for the tests and llama-amx-bench: 0, 1 = where it is faster, 2 = all the large ones, 3 = all of them whatever
// their size, 4 = where it is faster whatever their size, -1 = as the environment says.
IQK_API void iqk_amx_stream(int mode);
// the calling thread is about to compute a part of a result of so many bytes
IQK_API void iqk_amx_result_bytes(size_t bytes);
// whether the experts are to write theirs so
IQK_API int  iqk_amx_streams(void);
// n values, a multiple of 16, to a place on a cache line: past the caches if stream is set. Then, after the last ones, iqk_amx_stream_end
IQK_API void iqk_amx_store_row(const float * from, float * to, int n, int stream);
IQK_API void iqk_amx_stream_end(void);
// how many bytes were written so since the start, by all the threads: the profile tells it, for the option not to be on and do nothing
IQK_API long long iqk_amx_streamed(void);

// Working memory of the calling thread, on a page boundary: what was in it is lost at the next call of any function here
IQK_API char * iqk_amx_buffer(size_t size);

// The bytes of the threads' working memory that was asked for in pages of 2 MB, and of those the ones that the system gave so
IQK_API void iqk_amx_buffers_pages(long * bytes, long * large);

// The calling thread is one of nth, and thread i of them is on NUMA node i%n_nodes. A product for which these nth threads
// form a grid gives the threads of a node the tokens which that node prepared: thread i those from i*ceil(n_tok/nth) on.
IQK_API void iqk_amx_thread_nodes(int nth, int n_nodes);
// the nodes that nth threads are spread over, thread i on node i % n, as the calling thread was told; 1 if it was told nothing
IQK_API int  iqk_amx_nodes(int nth);
// the place of thread ith among the nth when those of the first node come first, then those of the next one
IQK_API int  iqk_amx_thread_rank(int ith, int nth);
// the tokens in units of `unit`, those which the first node prepared first: order[0 .. ceil(n_tok/unit))
IQK_API void iqk_amx_token_order(long n_tok, int unit, int nth, int * order);

// 1 if the attention of a batch of tokens goes through the tiles (iqk_amx_flash_attn below): iqk_amx_bf16() is 1
// and GGML_AMX_ATTN=1 is in the environment. It is off unless asked for.
IQK_API int iqk_amx_attn(void);

// for the tests: -1 = as the environment says, 0 = not from now on, 1 = from now on (where iqk_amx_bf16() is 1)
IQK_API void iqk_amx_attn_enable(int on);

// The attention of one token through the tiles: its nq query rows (heads, D floats each, stride_q bytes apart) on
// the rows of its list. K and V are the same rows of D f16 values: row idx[j] of the cache is at
// kv + idx[j]*stride_kv, and idx[j] < 0 names no row. mask: one f16 per row of the cache, a row is seen where it is
// 0; nullptr if all the rows of the list are seen. sinks: one value per query row, or nullptr.
// out: nq rows of D floats, stride_out bytes apart. No soft cap of the scores.
// The scores are scale * q.k with q and k rounded to bf16, the weights exp(score - max) are rounded to bf16 and
// multiply V rounded to bf16; the sums are in fp32.
// Only where iqk_amx_attn_fits() is 1; nothing is written if the list names no row, as without the tiles.
IQK_API void iqk_amx_flash_attn(int D, int nq, int n, const float * q, long stride_q, const void * kv, long stride_kv,
                                const int * idx, const uint16_t * mask, const float * sinks, float scale,
                                float * out, long stride_out);

// What a thread does to the query rows it has of a token right before it reads them, and to their results right after it wrote
// them: n rows, stride bytes apart, which it may change. Either can be NULL. For the rotations of DeepSeek-V4, see
// ggml_attn_joined() in ggml.c.
struct iqk_fa_rows {
    void (*before)(const void * ctx, int token, float * rows, long stride, int n);
    void (*after )(const void * ctx, int token, float * rows, long stride, int n);
    const void * ctx_before, * ctx_after;
    // 1: the results are wanted as bf16, rounded after what `after` does to them. The rows of a token are then half as far apart,
    // from the same place on. A token whose list names no row gets zeros.
    int bf16;
    // For a few tokens, not through the tiles: 1, `after` is asked for if the threads go by the plan (iqk_flash_attn.cpp), which
    // leaves 2 here when it was done for every row.
    int few;
    // the first `plain` values of a query row are bf16 already (iqk_amx_result_pieces), and `before` leaves them alone
    int plain;
};

// Whether the attention of a batch, and the copies that ask for it, write their results as bf16 where only a product through the
// tiles reads them (GGML_TENSOR_FLAG_READ_ONCE): 1, or 0 with GGML_RESULTS_BF16=0 in the environment. The products are the same.
IQK_API int  iqk_amx_results16(void);
// for the tests and llama-amx-bench: 1, 0, or -1 = as the environment says
IQK_API void iqk_amx_results16_enable(int on);

// The same for n_tok tokens, one after the other: the queries, the list, the mask and the result of a token are token_q,
// token_idx, token_mask and token_out bytes after those of the token before it. The cache may be in two parts: row r is
// at kv + r*stride_kv for r < n_first, else at kv_rest + (r - n_first)*stride_rest. A row that is in the lists of two
// tokens in a row is read from the cache and converted once, and the rows that are to come are asked for while the tiles
// compute. The results are bit for bit those of a call for each token.
// rows: NULL, or what to do to the rows of token first_token + t before and after.
// more: NULL, or how many of the tokens that follow are the caller's too, asked for when the last one is at hand; 0: none, and it is
// not asked again.
struct iqk_fa_more {
    int (*tokens)(void * ctx);
    void * ctx;
};
IQK_API void iqk_amx_flash_attn_tokens(int D, int nq, int n, int n_tok, const float * q, long stride_q, long token_q,
                                       const void * kv, long stride_kv, int n_first, const void * kv_rest, long stride_rest,
                                       const int * idx, long token_idx, const uint16_t * mask, long token_mask,
                                       const float * sinks, float scale, float * out, long stride_out, long token_out,
                                       const struct iqk_fa_rows * rows, int first_token, const struct iqk_fa_more * more);

// 0 (or GGML_AMX_ATTN_REUSE=0 in the environment): every token reads and converts all its rows. 1 = share them, -1 = as
// the environment says
IQK_API void iqk_amx_attn_reuse(int on);

// how many rows the tokens read since the start, or how many of them were converted, for the profile
IQK_API long iqk_amx_attn_rows(int converted);

// The scores of the indexer (iqk_indexer_512.cpp) through the tiles. The score of row x of the index keys for a token
// is the sum over its heads h of w[h]*relu(x . q[h]). The keys, in f16, are written as the sum of two bf16 values,
// which is exact; the queries as the sum of two, which leaves out 2^-16 of a value. Three of the four products are
// computed. The result is not the one of the AVX-512 kernel, but the two differ by at most
//      iqk_amx_indexer_bound(d, n_head) * |x| * (sum over the heads of |w[h]| * |q[h]|)
// (the norms are Euclidean) plus what the values too small for a float lose: 2^-96 * (1 + the sum of the |w[h]|).

// 1 if keys of d values and n_head heads can go through the tiles
IQK_API int iqk_amx_indexer_fits(int d, int n_head);

// See above. It counts every rounding of both kernels, whatever the order of their sums.
IQK_API double iqk_amx_indexer_bound(int d, int n_head);

// The first of the three products alone, K1.Q1, a rough score: from the two parts of a row, x = K1 + K2, and of a query, q = Q1 +
// what is left of it, x.q - K1.Q1 = K2.Q1 + x.(q - Q1), so for a head it is off by |K2|*|Q1| + |x|*|q - Q1| at most, besides the
// roundings that the bound above counts. With the norms as they are, and not the largest that rounding allows, this is some 3.5
// times less than what holds for any values. q1, rest: |Q1| and |q - Q1| of each head.
IQK_API void iqk_amx_indexer_query_norms(int d, int n_head, const float * q, long stride, double * q1, double * rest);

// bytes that iqk_amx_indexer_query and iqk_amx_indexer_keys write (multiples of 64)
IQK_API long iqk_amx_indexer_query_size(int d, int n_head);
IQK_API long iqk_amx_indexer_keys_size(int d);

// The query of a token, n_head rows of d floats stride bytes apart, as the tiles take it
IQK_API void iqk_amx_indexer_query(int d, int n_head, const float * q, long stride, void * out);

// 32 rows of the index keys, d f16 values each, as the tiles take them, their norms, and those of their second parts (norm2 may
// be NULL)
// parts: 2, or 1 for the first parts alone, for scores that are rough. next: NULL, or the 32 rows that are read after these, which are
// asked for meanwhile.
IQK_API void iqk_amx_indexer_keys(int d, const uint16_t * const * rows, void * out, float * norm, float * norm2, int parts, const uint16_t * const * next);

// For a few tokens, whose rows all the threads choose together: whether the first round looks near where the cut was the last time
// (GGML_INDEXER_GUESS), and whether the keys that come next are asked for (GGML_INDEXER_KEYS_AHEAD). For the tests and llama-amx-bench,
// -1 = as the environment says, 1 if it says nothing. The rows are the same.
IQK_API void iqk_indexer512_guess(int on);
IQK_API void iqk_indexer512_keys_ahead(int on);
// how many choices there were since the start (0), how many started from a guess (1), and from a wrong one (2)
IQK_API long iqk_indexer512_cuts(int kind);

// For each of the n_tok tokens t: score[t][r] += the score of row r, for the 32 rows of iqk_amx_indexer_keys. w[t]: n_head
// weights, with zeros after them up to a multiple of 32. Between iqk_amx_tiles_begin and iqk_amx_tiles_end, on the same thread.
// rough: with the first of the three products alone.
IQK_API void iqk_amx_indexer_scores(int d, int n_head, const void * keys, int n_tok, const void * const * query, const float * const * w, float * const * score,
        int rough);
// The rough scores of many tokens, for a pass over the keys that has the queries at hand: the same products with the heads as the rows
// of the tiles. The sums over the heads are added up in another order, which the bound allows for.
//   query_heads: 64*d bytes for every 32 heads, the last ones filled up with zeros
//   keys_pairs:  32 rows as the tiles take them so, 64*d bytes, and their norms as those of iqk_amx_indexer_keys
//   scores_heads: n_unit times 32 rows, 8 at most, one unit after the other in keys; score[t][32*u + r] += the score of row r of unit
//     u for token t, if bit u of wanted[t] is set. The query of a token goes by once for all of them.
IQK_API void iqk_amx_indexer_query_heads(int d, int n_head, const float * q, long stride, void * out);
IQK_API void iqk_amx_indexer_keys_pairs(int d, const uint16_t * const * rows, void * out, float * norm, float * norm2);
IQK_API void iqk_amx_indexer_scores_heads(int d, int n_head, int n_unit, const void * keys, int n_tok, const void * const * query,
        const float * const * w, const uint8_t * wanted, float * const * score);
// for the tests and llama-amx-bench: how many tokens later the products of a token are taken up, 0 to 2; -1 = as
// GGML_AMX_INDEXER_AHEAD says, 0 if it says nothing. The scores are the same bit for bit.
IQK_API void iqk_amx_indexer_ahead(int ahead);
// for llama-amx-bench (iqk_indexer_512.cpp): 1 = the first product of every row comes first, 0 = all three; -1 = as
// GGML_INDEXER_ROUGH says, 1 if it says nothing. The rows chosen are the same.
IQK_API void iqk_indexer512_rough(int on);
// Whether a thread goes through the keys once for all its tokens of a batch, -1: as GGML_INDEXER_ONE_PASS says. It is not to change
// between the plan of a graph and its computation.
IQK_API void iqk_indexer512_one_pass(int on);
// How many times 32 rows such a pass takes at a time, 1 to 4, or 0: the keys are the rows of the tiles, 32 at a time, as up to
// rhel8-b5503. -1: as GGML_INDEXER_TOGETHER says, 2 if it says nothing. The rows chosen are the same.
IQK_API void iqk_indexer512_together(int units);
// tokens of batches that one pass over the keys was enough for, since the start; with left != 0 those that it was not enough for
IQK_API long iqk_indexer512_passes(int left);
// For the tests: the rows [first, end) of the keys that thread ith of nth computes for an INDEXER_TOPK node with fewer tokens than
// threads. False if the node goes another way.
IQK_API bool iqk_indexer512_rows_of(const struct ggml_tensor * dst, int ith, int nth, int * first, int * end);

// the tiles of this thread: 8 of 16 rows of 64 bytes
IQK_API void iqk_amx_tiles_begin(void);
IQK_API void iqk_amx_tiles_end(void);

// The experts through the tiles, with the integers of AMX-INT8: MXFP4_R8 weights by activations in Q8_2_X4. For a block
// of 32 values both are small integers and a scale. The kernels of the type sum the products of the integers exactly,
// and add the sums up in fp32, a block after the other, with their scales. Here the sums of 16 rows by 16 tokens come
// from one instruction, and what follows is done as those kernels do it, in their order: the results are the same,
// bit for bit. There are two of them (iqk_mul_mat.cpp, is_dequant_better):
//   from 128 tokens on      acc += sum(v*y) * (d_w*d_y)
//   with fewer tokens       acc += sum((v + 12)*y) * (d_w*d_y),  acc_y += d_w * (d_y*sum(y)),  acc - 12*acc_y at the end

//
// The shared expert, up and gate matrices in Q8_0_R8 by the same activations, goes the same way: from 32 tokens on its
// kernel adds sum(v*y)*(d_w*d_y) up too (GGML_AMX_SHARED_EXPERT=0 leaves it to that kernel).

// The experts of a batch with bf16 values instead of small integers, on request: GGML_AMX_EXPERTS_BF16=1. An MXFP4 weight is a
// bf16 value as it is; an activation is rounded to one, which keeps 8 bits of it where Q8_2 has one scale for 32 of them. The
// sums stay in the tiles from one block of 32 columns to the next, where the integers of a block have to be taken out and
// multiplied by their scales. The results are not those of the other kernels: they are nearer to the exact ones (0.17% off with
// random numbers instead of 0.56%), and the text generated after a prompt is another one.
// 0 = off, else the blocks of 32 columns that are taken for all the rows at hand before the next ones
IQK_API int  iqk_amx_experts16(void);
// for the tests and llama-amx-bench: that number, -1 = as the environment says
IQK_API void iqk_amx_experts16_enable(int depth);

// bytes of 32 rows of n weights, and of up to 32 tokens of n values, as the functions below write them (multiples of 64)
IQK_API long iqk_amx_experts16_size(int n);

// 16 or 32 rows of MXFP4_R8 weights, n values each (the second 16 are zeros if there are only 16)
IQK_API void iqk_amx_experts16_weights(int n, int n_rows, const void * A, long strideA, int prefetch, void * out);

// n values to the nearest bf16
IQK_API void iqk_amx_to_bf16(const float * x, void * y, long n);

// 1 to 32 tokens, each a row of n bf16 values
IQK_API void iqk_amx_experts16_tokens(int n, int n_tok, const char * const * rows, void * out);

// The products of these tokens by n_units times 32 rows: out[u][token*32 + row]. depth: see iqk_amx_experts16
// add: 1 on top of what is in out, the sums of the columns before these
// next: NULL, or what the call after this one reads, which is asked for meanwhile: rows of n bf16 values, and n_sums sums one after the other
struct iqk_amx_next {
    const char * const * rows;
    int                  n_rows;
    const float        * sums;
    long                 n_sums;
};
IQK_API void iqk_amx_experts16_product(int n, int n_units, const void * const * weights, int n_tok, const void * tokens, int depth, float * const * out, int add,
        const struct iqk_amx_next * next);

// How the columns of an expert with bf16 values are taken (iqk_mul_mat.cpp): 1, in as many passes as should be the fastest for its
// tokens; 0, all of them at once; more: in that many passes. GGML_AMX_EXPERTS_PASSES in the environment, 1 if it says nothing. The
// results are the same bit for bit.
IQK_API int  iqk_amx_experts16_passes(void);
// for the tests and llama-amx-bench: that number, -1 = as the environment says
IQK_API void iqk_amx_experts16_passes_enable(int n);
// What the kernel says of the tokens of an expert that it computes for some of its rows, and whether it takes several passes; for the
// profile and the tests: how many it did with several passes since the start, or how many in all (all = 1)
IQK_API void iqk_amx_experts16_count(int n_tok, int several_passes);
IQK_API long long iqk_amx_experts16_counted(int all);

// The shared expert of a batch the same way, on request: GGML_AMX_SHARED_BF16=1. Its weights are Q8_0_R8: the tiles take them as bf16
// values, as they do for the other Q8_0 matrices of a batch, and the activations too. Another text again.
IQK_API int  iqk_amx_shared16(void);
// for the tests and llama-amx-bench: 1 or 0, -1 = as the environment says
IQK_API void iqk_amx_shared16_enable(int on);

// The up and gate matrices, Nx rows of ne00 Q8_0_R8 weights each (Nx a multiple of 8, ne00 of 32), by Ny tokens, rows of bf16 values
// (strideB bytes apart). finish gets the products of the tokens [t, t + nt) by the rows [x, x + nx), both 32 at most, for a token and
// a row at [32*token + row], and makes the result of them. The part of thread ith of nth.
// slots: NULL, or a slot for each thread (iqk_share_open), opened as (0, 0, 0) by each of them before a barrier: a thread that is done
// then takes tokens from the others, whose sums are not to be touched until all the threads are done.
typedef void (*iqk_amx_up_gate_finish)(void * ctx, long t, int nt, long x, int nx, float * gate, float * up);
IQK_API void iqk_amx_up_gate16(void * slots, long Nx, long Ny, long ne00, const void * up, const void * gate, long strideA, const void * B, long strideB,
        int ith, int nth, iqk_amx_up_gate_finish finish, void * ctx);

// The scores of the experts for a batch, x . w for every token and expert, roughly. W: n_expert rows of n bf16 values, n a multiple of
// 32. x: n_tok rows of n floats. The score that the product in fp32 gives (iqk_router_exact) is within err[t]*norm[e] of
// out[t][e], unless that or the bound is not a number. The strides are in bytes.
IQK_API void iqk_amx_router(int n, int n_expert, const void * W, long strideW, int n_tok, const float * x, long stride_x,
        float * out, long stride_out, float * norm, float * err);
// out[ids[j]] = x . w for the n_ids rows ids[j] of W, to the last bit what a product of floats gives (mul_mat_fX_fY_T)
IQK_API void iqk_router_exact(int n, const void * W, long strideW, const float * x, const int * ids, int n_ids, float * out);

// For the profile (GGML_PROFILE=1): where the time of the threads goes in the attention of a batch, in the experts, in the
// shared expert and in the other matrix products.
// iqk_amx_phases_add: the ticks of the processor's clock that n phases took from phase `first` on, for n_tok tokens
enum { IQK_AMX_ATTN_PHASES = 0, IQK_AMX_EXPERT_PHASES = 7, IQK_AMX_SHARED_PHASES = 11, IQK_AMX_MUL_PHASES = 15,
       IQK_AMX_INDEXER_PHASES = 18, IQK_AMX_INDEXER_FEW_PHASES = 21,
       // not through the tiles, but told in the same way: the attention of a few tokens (fa_grid_run in iqk_flash_attn.cpp)
       IQK_FA_LISTED_PHASES = 27, IQK_FA_SEEN_PHASES = 32, IQK_AMX_N_PHASES = 37 };
IQK_API int  iqk_amx_phases_on(void);
IQK_API void iqk_amx_phases_add(int first, const uint64_t * ticks, int n, long n_tok);
IQK_API void iqk_amx_phases_report(void);

// The number of tokens from which on an expert goes through the tiles. 0 = never: iqk_amx_bf16() is 0, the processor
// has no AMX-INT8, or GGML_AMX_EXPERTS=0 is in the environment (another number there replaces the usual one)
IQK_API int iqk_amx_experts(void);

// For the tests and llama-amx-bench: way k to compute the products of the experts from now on, -1 = as GGML_AMX_EXPERT_KERNEL
// says, the usual one if it says nothing. Gives its name, nullptr if there is none. The results are the same bit for bit.
IQK_API const char * iqk_amx_expert_kernel(int k);

// bytes that the functions below write, and floats of iqk_amx_experts_product (multiples of 64 bytes)
IQK_API long iqk_amx_experts_weights_size(int n, int n_rows);
IQK_API long iqk_amx_experts_tokens_size(int n);

// n_rows rows of MXFP4_R8 weights (a multiple of 16), n values each, as the tiles take them. offset: 12 is added to the
// values, for fewer than 128 tokens. prefetch: how far ahead the weights are asked for, in bytes
IQK_API void iqk_amx_experts_weights(int n, int n_rows, const void * A, long strideA, int offset, int prefetch, void * out);

// The same for Q8_0_R8 weights
IQK_API void iqk_amx_experts_weights_q8(int n, int n_rows, const void * A, long strideA, int prefetch, void * out);

// 1 to 16 tokens, each a row of n values in Q8_2_X4, as the tiles take them
IQK_API void iqk_amx_experts_tokens(int n, int n_tok, const char * const * rows, void * out);

// The product of n_rows rows (16, 32, 48 or 64) by these tokens: out[(row/16)*256 + token*16 + row%16]. With the tokens
// up to the next multiple of 4, for which it writes values that mean nothing
IQK_API void iqk_amx_experts_product(int n, int n_rows, int n_tok, const void * weights, const void * tokens, int offset, float * out);

// 1 if iqk_amx_flash_attn can compute this attention: K and V are the same f16 rows of D values, D a multiple of 32
IQK_API int iqk_amx_attn_fits(int type_k, int type_v, int same_rows, int Dk, int Dv, float softcap);

#ifdef __cplusplus
}

// C[y*stride_C + x] = sum_j A[x][j] * B[y][j], the share of thread ith of nth. B is Ny rows of ne00 bf16 values,
// strideB bytes apart. False if this is not a product for the tiles (then nothing was computed).
bool iqk_amx_mul_mat(long Nx, long Ny, long ne00, int typeA, const void * A, long strideA,
                     const void * B, long strideB, float * C, long stride_C, int ith, int nth);

// The same product with threads that take tokens from each other, called as iqk_mul_mat_share_init() and _run() are: each thread
// opens its own part, false for all of them if this product is not shared; and, after a barrier, computes its own with steal = 0,
// then with steal = 1 what others have not begun.
// n_groups: 1, or the matrix is so many times Nx rows, each with its own Ny tokens and results: step_A, step_B (bytes) and step_C
// (values) from one to the next. nth is a multiple of it, and thread i belongs to group i%n_groups, as in iqk_mul_mat_4d().
bool iqk_amx_mul_share_init(void * slots, int n_groups, long Nx, long Ny, long ne00, int typeA, int ith, int nth);
void iqk_amx_mul_share_run(void * slots, int steal, int n_groups, long Nx, long Ny, long ne00, const void * A, long strideA, long step_A,
                           const void * B, long strideB, long step_B, float * C, long stride_C, long step_C, int ith, int nth);
#endif
