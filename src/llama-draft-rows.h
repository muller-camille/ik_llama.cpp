#pragma once

#include "ggml.h"
#include "llama.h"

#include <cstdint>
#include <cstring>

// How sure a drafter is of its tokens takes an exponential of each of its logits, 129280 for a token. One thread did it after the
// graph, 0.2 ms at each step of a draft while the others waited (rhel8-b5489); as a node of the graph it takes the time of one row,
// each one computed by a thread of its own, with the same function: the same value bit for bit.

// what a row of n logits is worth, given the largest of them
typedef float (*llama_draft_row_fn)(const float * logits, int32_t n, float max);

static void llama_draft_rows_compute(struct ggml_tensor * dst, const struct ggml_tensor * tokens, const struct ggml_tensor * logits, int ith, int nth, void * fn) {
    const int64_t n = logits->ne[0];
    for (int64_t r = ith; r < logits->ne[1]; r += nth) {
        const float * row = (const float *) ((const char *) logits->data + r*logits->nb[1]);
        const float value = (*(const llama_draft_row_fn *) fn)(row, (int32_t) n, row[((const int32_t *) tokens->data)[r]]);
        memcpy((char *) dst->data + r*sizeof(float), &value, sizeof(value));
    }
}

// What a drafter proposes at a place where it is not its most likely token: fn is asked, by one thread, with the logits of this place.
// The next token of a DSpark drafter depends on this one, so it is asked within the graph. See llama_set_dflash_pick_fn().
struct llama_draft_picker {
    llama_token (*fn)(void * data, int32_t place, const float * logits, int32_t n_vocab, llama_token most_likely);
    void * data;
    int32_t place;
};

static void llama_draft_pick_compute(struct ggml_tensor * dst, const struct ggml_tensor * token, const struct ggml_tensor * logits, int ith, int nth, void * picker) {
    if (ith != 0) return;
    (void) nth;
    const auto * p = (const llama_draft_picker *) picker;
    *(int32_t *) dst->data = p->fn(p->data, p->place, (const float *) logits->data, (int32_t) logits->ne[0], *(const int32_t *) token->data);
}

// token: the most likely one of the row of logits. picker has to stay where it is as long as the graph is used.
static inline struct ggml_tensor * llama_draft_pick(struct ggml_context * ctx, struct ggml_tensor * token, struct ggml_tensor * logits, llama_draft_picker * picker) {
    if (token->type != GGML_TYPE_I32 || logits->type != GGML_TYPE_F32 || !ggml_is_contiguous(logits) || ggml_nelements(token) != 1 ||
        ggml_nelements(logits) != logits->ne[0]) return token;
    return ggml_map_custom2(ctx, token, logits, llama_draft_pick_compute, 1, picker);
}

// tokens: the place of the largest value of each row of logits (ggml_argmax). fn has to stay where it is as long as the graph is
// used. The result has the type of tokens, I32, and holds floats. NULL if the tensors are not of this kind.
static inline struct ggml_tensor * llama_draft_rows(struct ggml_context * ctx, struct ggml_tensor * tokens, struct ggml_tensor * logits, llama_draft_row_fn * fn) {
    if (tokens->type != GGML_TYPE_I32 || logits->type != GGML_TYPE_F32 || logits->nb[0] != sizeof(float) || logits->ne[2] != 1 || logits->ne[3] != 1 ||
        !ggml_is_contiguous(tokens) || ggml_nelements(tokens) != logits->ne[1]) return nullptr;
    struct ggml_tensor * rows = ggml_map_custom2(ctx, tokens, logits, llama_draft_rows_compute, GGML_N_TASKS_MAX, fn);
    ggml_set_name(rows, "draft_rows");
    return rows;
}
