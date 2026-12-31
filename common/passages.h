#pragma once

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

// Passages of a conversation that are being written a second time: a file sent back with a few lines changed, a name, a
// path, the result of a tool. The tokens that followed the first time are a draft that costs nothing to make, and one
// that can be longer than what a drafter is sure of.
//
// The last tokens are looked up in the conversation. The more of them are found, the longer the draft:
//
//      found            proposed
//      match_min        7 tokens
//      match_min * 2    11
//      match_min * 4    15
//
// With the token before them these make 8, 12 and 16 tokens to verify: few numbers, and multiples of the 4 positions
// that DeepSeek-V4 compresses into one row, so that the graphs of the model are of few shapes. n_max limits them.
//
// A copy with changes: when a proposed token is refused, the model has written something else in its place, and most of
// the time goes on with the same passage right after. match_near tokens are then enough, close to where it was left, and
// the tokens that this passage has given so far count among those found, half of them after each change.
//
// Where a passage occurs several times and does not go on the same way each time, only what they have in common is
// proposed. After two drafts in a row that were refused for the most part, twice as many tokens have to be found, for a
// while.
struct common_passages_config {
    int match_min  = 12;
    int match_near = 4;
    int near_before = 16;   // how far from where the passage was left
    int near_after  = 48;
    int near_tokens = 64;   // and for how many tokens
    int max_places  = 64;   // places looked at, the last ones first
};

class common_passages {
public:
    explicit common_passages(const common_passages_config & config = {});

    // The conversation as it is now. What it has in common with the last one is kept.
    void set(const llama_token * tokens, size_t n);

    // The same, when it can only have grown since: looks at the last tokens alone to know, and at all of them if not.
    void grow(const llama_token * tokens, size_t n);

    // The tokens to propose after the conversation and `last`, the token written after it. LLAMA_TOKEN_NULL, the place
    // of an image, is never looked up nor proposed, and a token that `stop` is true for ends a passage: that of the end
    // of an answer, after which nothing more may be written. Empty: nothing found, or nothing long enough to be worth it.
    std::vector<llama_token> propose(llama_token last, int n_max, const std::function<bool(llama_token)> & stop = {});

    // How many tokens of the last proposal were kept.
    void accept(int n_accepted);

    size_t size() const { return tokens.size(); }

    // of the last proposal, for the tests: the tokens found, and where the first one proposed comes from
    int    found_length() const { return last_found; }
    size_t found_at()     const { return last_from; }

private:
    common_passages_config config;

    std::vector<llama_token> tokens;
    // the places where match_min tokens end, by their hash: the last one of each hash, and before each place the one
    // before. Taking away the last tokens undoes what adding them did, in the opposite order.
    std::vector<uint32_t> head;   // place + 1, 0: none
    std::vector<uint32_t> before;

    int    refused      = 0;      // drafts in a row that were refused for the most part
    int    strict       = 1;      // so many times more tokens have to be found then
    size_t strict_since = 0;      // tokens.size() then
    bool   has_place    = false;  // where the token that came after the last draft was, the first time
    size_t place        = 0;
    size_t place_since  = 0;      // tokens.size() when that token is the last one written
    int    given        = 0;      // tokens kept of the passage at this place, half of them after a change

    int    last_found    = 0;
    size_t last_from     = 0;
    int    last_proposed = 0;
    bool   last_goes_on  = false; // it came from the passage at hand

    uint32_t hash_ending_at(size_t end) const;
    void     add(const llama_token * more, size_t n);
    void     drop_after(size_t n);
    int      length_at(size_t end, llama_token last, int most) const;
};
