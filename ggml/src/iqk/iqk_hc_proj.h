//
// The hyper-connection nodes of DeepSeek-V4 for a batch of tokens, see iqk_hc_proj.cpp
//

#pragma once

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// true if iqk_hc_proj_tokens() can take S streams of ne0 values and a matrix of M rows: AVX-512, 4 streams, and
// GGML_HC_BATCH is not 0 (another number, up to 256: how many tokens a thread takes at a time)
bool iqk_hc_proj_tokens_fits(int64_t ne0, int64_t S, int64_t M);

// bytes of the work buffer of a thread, which has to start on a multiple of 64
size_t iqk_hc_proj_tokens_work_size(void);

// The inputs of a ggml_hc_post() whose result is what iqk_hc_proj_tokens() reads. For stream i of token t:
//   x[k, i, t] = in[k, t]*post[i, t] + sum over the streams j of comb[i, j, t]*res[k, j, t]
// res may be x itself.
struct iqk_hc_streams {
    const char * in,   * post, * comb, * res;
    size_t       in_nb1, post_nb1, comb_nb2, res_nb1, res_nb2;   // from a token to the next one; res_nb1: from a stream to the next
};

// How many tokens a thread takes at a time, for the comparisons of llama-amx-bench: 0 for the usual number
void iqk_hc_batch(int n_tokens);

// Thread ith of nth computes its tokens t of T:
//   mixes[M*t + m] = row m of fn . rms_norm(x of token t, S*ne0 values)
//   sum[ne0*t + k] = sum over the streams s of pre[s, t] * x[k, s, t]       (if sum is not NULL)
// With make it writes the streams x of its tokens first, a few tokens at a time.
void iqk_hc_proj_tokens(int ne0, int S, int64_t T, const char * fn, size_t fn_nb1, float * x, const char * pre, size_t pre_nb1,
        float eps, float * mixes, float * sum, void * work, int ith, int nth, const struct iqk_hc_streams * make);

// The same for the few tokens of a decode, where the threads share the elements of every token: this one has the elements
// [first, last) of each stream, multiples of 16. part holds M + 2 doubles for each token: what these elements give for the
// products with the M rows, their sum of squares, and that of the elements of sum; the caller adds up those of all the threads.
// sum gets the elements of the thread. The results are those of the loops with ggml_vec_dot_f32() in ggml.c, bit for bit.
bool iqk_hc_proj_parts_fits(int64_t ne0, int64_t S, int64_t M);
void iqk_hc_proj_parts(int ne0, int first, int last, int64_t T, const char * fn, size_t fn_nb1, float * x, const char * pre, size_t pre_nb1,
        double * part, float * sum, const struct iqk_hc_streams * make);

// For the tests: 0, those loops instead; 1, not them; -1, as GGML_HC_PARTS in the environment says (not them)
void iqk_hc_parts(int on);

#ifdef __cplusplus
}
#endif
