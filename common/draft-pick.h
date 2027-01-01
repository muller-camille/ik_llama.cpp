#pragma once

// Which token a drafter proposes, above temperature 0, and whether it is kept.
//
// The model draws its token from its probabilities p. A drafter that proposes its most likely token has it kept as often as p says,
// p(x). It can also draw its token, from probabilities q that are known here: kept with probability min(1, p(x)/q(x)), and if it is not,
// another one drawn from what p has more than q, the text has the probabilities of the model exactly, whatever q is, and the token is
// kept as often as p and q have in common, the sum of min(p, q) (speculative sampling: Leviathan et al. 2022, Chen et al. 2023).
//
// Which is more depends on the place. Where several words would do and the drafter knows it, the second; where the model is sure
// and the drafter is not, the first. So both are worked out at every place where the model's probabilities are there, for several
// temperatures of the drafter, and the one that would have kept more so far is taken, by how sure the drafter is. Nothing of that
// depends on the token that is drawn, which is what the above asks for.

#include "llama.h"

#include <array>
#include <cstdint>
#include <map>
#include <random>
#include <string>
#include <vector>

class common_draft_pick {
public:
    static constexpr int   k_ways = 5;      // 0: the most likely token; the others: one drawn, at the temperature times k_factor
    static constexpr float k_factor[k_ways] = { 0.0f, 0.4f, 0.6f, 0.8f, 1.0f };
    static constexpr int   k_bins = 8;      // by how sure the drafter is of its most likely token
    static constexpr int   k_least = 200;   // places of a bin before anything but the most likely token is proposed there

    // Before a draft: how the model draws its tokens. temp <= 0: the most likely token, as if this was not here.
    void begin(float temp, int top_k, float top_p, float min_p);
    void seed(uint32_t seed) { rng.seed(seed); }
    bool on() const { return temp > 0.0f; }

    // The token to propose at a place, 0 for the first one, from the logits of the drafter, whose largest is most_likely's
    llama_token pick(int place, const float * logits, int n_vocab, llama_token most_likely);
    static llama_token pick_fn(void * self, int32_t place, const float * logits, int32_t n_vocab, llama_token most_likely) {
        return static_cast<common_draft_pick *>(self)->pick(place, logits, n_vocab, most_likely);
    }
    int places() const { return n_places; }

    // How likely it is that the token of this place will be kept, given that those before it are. It does not depend on which token
    // was drawn: a draft may be cut by it.
    float expected(int place) const;

    // The token that the model writes at a place: `drawn`, which it has drawn from the candidates, or the proposed one, or another.
    // candidates: what it was drawn from, by their logits, as llama_sample_token() does.
    llama_token accept(int place, const llama_token_data_array & candidates, llama_token drawn, std::mt19937 & rng);

    // The same place after the last token of a draft, where nothing was proposed: only what it says about the ways
    void observe(int place, const llama_token_data_array & candidates);

    // For the log: the tokens that were checked, and the part of them that is kept with the most likely token and as they were proposed.
    // Both are worked out from the probabilities, not counted. Empty if there were none.
    std::string summary() const;
    int64_t checked() const { return n_checked; }
    double  kept_most_likely() const { return n_checked ? sum_most_likely/n_checked : 0.0; }
    double  kept_as_picked()   const { return n_checked ? sum_picked/n_checked : 0.0; }

private:
    struct place_state {
        std::vector<llama_token> ids;       // what the drafter takes into account, the most likely first
        std::vector<float>       below;     // how far below the largest logit
        llama_token token = LLAMA_TOKEN_NULL;
        float top = 1.0f;                   // the probability of the most likely token
        int   bin = 0, way = 0;
    };
    struct bin_state {
        double n = 0, top = 0, kept[k_ways] = {};
    };
    using bins = std::array<bin_state, k_bins>;

    float temp = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int   top_k = 0;
    std::mt19937 rng{std::random_device{}()};
    int n_places = 0;
    std::vector<place_state> state;
    std::map<int, bins> by_temp;            // by the temperature in steps of 0.05
    bins * now = nullptr;
    int64_t n_checked = 0;
    double  sum_most_likely = 0, sum_picked = 0;

    // of the place at hand, filled by compare()
    std::vector<float> p, q_of_p;           // the probabilities of the candidates, and what the drafter drew them with
    double kept[k_ways] = {};

    int  way_of(const bin_state & b) const;
    void compare(const place_state & s, const llama_token_data_array & candidates);
    void learn(const place_state & s);
};
