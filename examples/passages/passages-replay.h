#pragma once

// A conversation written again, step by step, as the server would with the passages (common/passages.h) before a drafter: what would have
// been proposed is compared with what the model wrote. No model is needed for that, but for the drafter, which is not there: where no
// passage is found, a step gives as many tokens as the drafter gives on average.

#include "llama.h"
#include "passages.h"
#include "../server/server-prompt-store.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

struct passages_way {
    int match_min = 12;     // tokens that have to be found
    int with_drafter = 0;   // > 0: where that many are not found but so many are, the passage is proposed if the drafter says the same for
                            // the first 4 tokens. How often it would is not known here: taken is that it does where the passage is right
};

struct passages_count {
    int64_t steps = 0, verified = 0, proposed = 0, kept = 0;   // steps with a passage; the tokens verified in them: those proposed and one more
    int64_t with_steps = 0, with_extra = 0, with_kept = 0;     // with the drafter: the tokens beyond its 4, and those of them that were kept
};

struct passages_answers {
    struct range { size_t first, last; };   // the first token the model wrote and the last one, which can be the end of the answer
    std::vector<range> list;
    int64_t written = 0;
};

// The answers of a conversation: from the token after each `assistant` to the next `end`. seen: the conversations up to the end of an
// answer that were counted already; several files can begin with the same conversation.
inline passages_answers passages_find_answers(const std::vector<llama_token> & tokens, llama_token assistant, llama_token end, std::set<uint64_t> & seen) {
    passages_answers out;
    uint64_t h = 1469598103934665603ull;
    size_t first = 0;
    bool   open  = false;
    const auto close = [&] (size_t last) {
        if (open && last > first && seen.insert(h).second) {
            out.list.push_back({ first, last });
            out.written += last - first + 1;
        }
        open = false;
    };
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] == assistant) { close(i - 1); open = true; first = i + 1; }
        h = (h ^ (uint32_t) tokens[i])*1099511628211ull;
        h ^= h >> 29;
        if (tokens[i] == end) close(i);
    }
    if (!tokens.empty()) close(tokens.size() - 1);
    return out;
}

// per_step: the tokens that a step with the drafter gives
inline void passages_replay(const std::vector<llama_token> & tokens, const passages_answers & answers, llama_token end, int n_max, double per_step,
        const passages_way & way, passages_count & count) {
    const auto config_of = [] (int match_min) { common_passages_config c; c.match_min = match_min; return c; };
    const auto stop = [end] (llama_token t) { return t == end; };
    common_passages passages(config_of(way.match_min)), more(config_of(std::max(2, way.with_drafter)));
    double owed = 0;
    for (const auto & a : answers.list) {
        passages.set(tokens.data(), a.first);
        if (way.with_drafter > 0) more.set(tokens.data(), a.first);
        // the token at `at` was written last; those before it are the conversation
        for (size_t at = a.first; at < a.last; ) {
            const auto right = [&] (const std::vector<llama_token> & draft) {
                size_t n = 0;
                while (n < draft.size() && at + 1 + n <= a.last && draft[n] == tokens[at + 1 + n]) ++n;
                return (int) n;
            };
            passages.grow(tokens.data(), at);
            const auto draft = passages.propose(tokens[at], n_max, stop);
            if (!draft.empty()) {
                const int kept = right(draft);
                passages.accept(kept);
                ++count.steps;
                count.verified += draft.size() + 1;
                count.proposed += draft.size();
                count.kept     += kept;
                at += kept + 1;
                continue;
            }
            if (way.with_drafter > 0) {
                more.grow(tokens.data(), at);
                const auto other = more.propose(tokens[at], n_max, stop);
                const int  kept  = right(other);
                if (other.size() > 4 && kept >= 4) {
                    more.accept(kept);
                    ++count.with_steps;
                    count.with_extra += other.size() - 4;
                    count.with_kept  += kept - 4;
                    at += kept + 1;
                    continue;
                }
            }
            owed += per_step;
            const int n = std::max(1, (int) owed);
            owed -= n;
            at += n;
        }
    }
}

// The tokens of a conversation: of its file only the beginning is read
inline bool passages_tokens_of_file(const std::string & path, std::vector<llama_token> & tokens) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return false;
    server_prompt_store::header h;
    std::string meta;
    bool ok = fread(&h, sizeof(h), 1, f) == 1 && h.magic == server_prompt_store::k_magic && h.version == server_prompt_store::k_version &&
        h.meta_size > 0 && h.meta_size < ((uint64_t) 1 << 32) && sizeof(h) + h.meta_size <= h.state_off;
    if (ok) {
        meta.resize(h.meta_size);
        ok = fread(&meta[0], 1, meta.size(), f) == meta.size();
    }
    fclose(f);
    if (!ok) return false;
    try {
        tokens = nlohmann::json::parse(meta).at("tokens").at("tokens").get<std::vector<llama_token>>();
    } catch (const std::exception &) {
        return false;
    }
    return true;
}

// The time that writing takes, in ms. Measured with rhel8-b5504 on the server of this fork (docs/deepseek/measurements.md): a step with
// 13.6 tokens to verify 150.5 ms and with 4.6, the drafter's included, 80.7; the drafter alone gives a token in 1000/54.6 ms where a file is
// written again. slow: what a token takes with the drafter elsewhere, in ms.
struct passages_time {
    static constexpr double ms_token = (150.5 - 80.7)/9, ms_fast = 1000/54.63;
    static double of_step(double verified) { return 150.5 - ms_token*(13.6 - verified); }
    // how much less than with the drafter alone. written_at: what the drafter takes for a token of a passage, ms_fast at best, `slow` at worst
    static double saved(const passages_count & c, double written_at) {
        return (c.kept + c.steps + c.with_kept)*written_at - (c.steps*of_step(0) + c.verified*ms_token) - c.with_extra*ms_token;
    }
};
