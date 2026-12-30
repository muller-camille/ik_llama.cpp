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
// GGML_HC_BATCH is not 0 (another number: how many tokens a thread takes at a time)
bool iqk_hc_proj_tokens_fits(int64_t ne0, int64_t S, int64_t M);

// bytes of the work buffer of a thread, which has to start on a multiple of 64
size_t iqk_hc_proj_tokens_work_size(void);

// Thread ith of nth computes its tokens t of T:
//   mixes[M*t + m] = row m of fn . rms_norm(x of token t, S*ne0 values)
//   sum[ne0*t + k] = sum over the streams s of pre[s, t] * x[k, s, t]       (if sum is not NULL)
void iqk_hc_proj_tokens(int ne0, int S, int64_t T, const char * fn, size_t fn_nb1, const float * x, const char * pre, size_t pre_nb1,
        float eps, float * mixes, float * sum, void * work, int ith, int nth);

#ifdef __cplusplus
}
#endif
