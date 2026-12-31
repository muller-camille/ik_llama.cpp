//
// Copyright (C) 2024-2025 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#pragma once

#include <cstdint>

bool iqk_flash_attn_impl(int type_k,             // type of k
                         int type_v,             // type of v
                         int Dk,                 // K head size
                         int Dv,                 // V head size
                         int nq,                 // number of columns in q
                         int nk,                 // number of rows in k
                         int stride_q,           // distance between q columns in bytes
                         int stride_k,           // distance between k rows in bytes
                         int stride_v,           // distance between v rows in bytes
                         int stride_m,           // distance between mask rows (in bytes
                         int stride_qkv,         // distance between rows in mask (in bytes)
                         const float * q,        // q matrix.
                         const void  * k,        // k matrix. Assumed to be fp16, nq x nk elements
                         const void  * v,        // v matrix. Assumed to be fp16, nq x nk elements
                         const void  * mask,     // mask. If not null, assumed to be fp16. nq x nk elements
                         const float * sinksf,   // attention sinks
                         int           sink_stride, // stride between sinks
                         float         scale,    // scale applied before softmax
                         float         softcap,  // if > 0, a "soft-cap" operation is applied before softmax
                         float       * qkv,      // v*softmax(scale*(k*q))
                         float       * M,
                         float       * S);

// false with GGML_FA_SKIP_MASKED=0: the cache rows that no query row sees are gone through like the others
bool iqk_fa_skip_masked();
// what the kernels leave out: 0 = nothing, 1 = parts of 32 rows that 8 query rows do not see, 128 = blocks that none of a group sees
int iqk_fa_skip_mode();
// For the profile, from the kernels called with 8 query rows or more: query rows times cache rows, all of them and those
// that were gone through
void iqk_fa_count_rows(int64_t all, int64_t done);

// For the profile: where the kernels of this thread add the ticks of the processor's clock that they take, for the scores and
// the softmax at [0] and for the sums at [1]. nullptr: nowhere
uint64_t *& iqk_fa_kernel_ticks();
inline uint64_t iqk_fa_clock() {
#if defined(__x86_64__) && defined(__GNUC__)
    return __builtin_ia32_rdtsc();
#else
    return 0;
#endif
}

void * iqk_repack_k(int type_k, int nek0, int nek1, int nek2, int nek3, long nbk1, long nbk2, long nbk3,
        const void * k, void * work, int ith, int nth, int& repacked_type, uint64_t& row_size);
