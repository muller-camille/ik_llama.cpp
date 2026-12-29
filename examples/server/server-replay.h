#pragma once

#include <algorithm>
#include <cstdint>

// Where the batches of a prompt end, and which of them can leave out the decoder layers of DeepSeek-V4.1.
//
// A batch of more than keep tokens (llama_replay_keep) runs these layers on its last keep tokens only and reads none of
// the rows they have of the tokens before it; a smaller one does read them. So they can be left out of a large batch
// when another large one follows. A sequence whose last batch was read that way, or a checkpoint made there, can only go
// on with a large batch.
//
// Only counts here: what batch_pending_prompt() and apply_checkpoint() go by, and tests/test-replay-cuts checks.

struct server_prompt_cuts {
    int32_t n_prompt;            // tokens of the prompt
    int32_t run_end;             // the first token from here on that is not text (an image), or n_prompt
    int32_t n_batch;             // tokens a batch has room for
    int32_t n_past_lcp = -1;     // a batch ends here for a root checkpoint: where the prompt leaves the cached one,
    int32_t n_past_msg = -1;     //   or before its last chat message (-1: none)
    int32_t tolerance  = -1;     // a batch ends that many tokens before the end of the prompt, for a checkpoint (-1: none)
    bool    last_alone = false;  // the last token is a batch of its own (the rewind checkpoint of the banned phrases)
};

// Where the batch that starts at n_past ends. The sequence may need a batch of at least n_min tokens: a cut for a root
// checkpoint that would leave it fewer is not made. The others cannot be moved: the batch may still be too small.
static inline int32_t server_prompt_batch_end(const server_prompt_cuts & c, int32_t n_past, int32_t n_min) {
    int32_t end = std::min(c.run_end, n_past + c.n_batch);
    for (const int32_t cut : { c.n_past_lcp, c.n_past_msg }) {
        if (cut > n_past && cut - n_past >= n_min) {
            end = std::min(end, cut);
        }
    }
    if (c.tolerance >= 0 && c.n_prompt - c.tolerance > n_past) {
        end = std::min(end, c.n_prompt - c.tolerance);
    }
    if (c.last_alone && c.n_prompt - 1 > n_past) {
        end = std::min(end, c.n_prompt - 1);
    }
    return end;
}

// The most tokens the next batch can have if the prompt goes on at n_past.
static inline int32_t server_prompt_batch_room(const server_prompt_cuts & c, int32_t n_past) {
    return server_prompt_batch_end(c, n_past, INT32_MAX) - n_past;
}

// Whether a batch that ends at n_past can leave out the decoder layers: the n_ahead batches after it all have more than
// keep tokens. One is enough for the model; a drafter that reads the last n rows of the decoder layers, keep per batch,
// needs n/keep of them.
static inline bool server_prompt_leave_out(const server_prompt_cuts & c, int32_t n_past, int32_t keep, int32_t n_ahead) {
    if (keep <= 0) {
        return false;
    }
    for (int32_t i = 0; i < std::max(1, n_ahead); ++i) {
        const int32_t end = server_prompt_batch_end(c, n_past, 1);
        if (end - n_past <= keep) {
            return false;
        }
        n_past = end;
    }
    return true;
}
