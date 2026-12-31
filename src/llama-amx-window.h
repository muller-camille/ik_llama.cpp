#pragma once

#include "../ggml/src/iqk/iqk_amx.h"

#include <cstdint>
#include <cstdlib>

// Layers without compressed rows, 0 and 1 of DeepSeek-V4.1, see the rows of the sliding window alone. They have no list of rows, and in
// a batch their attention does not go through the tiles of AMX as that of the other layers does (GGML_AMX_ATTN=1). With
// GGML_AMX_WINDOW=1 they get one, made from the mask: the scores and the sums are then rounded as in the other layers, and
// the text after a prompt is another one. n_swa: the rows of the window. The rows of the list, or -1 for none.
static inline int llama_amx_window_rows(uint32_t n_swa, int64_t n_tokens) {
    static const bool on = [] { const char * env = std::getenv("GGML_AMX_WINDOW"); return env && std::atoi(env) > 0; }();
    return on && n_tokens >= 32 && n_swa > 0 && iqk_amx_attn() ? (int) n_swa : -1;
}
