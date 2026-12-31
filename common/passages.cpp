#include "passages.h"

#include <algorithm>

static constexpr int k_hash_bits = 20;

// the lengths of a draft, less than n_max + 1: with the token before it, a multiple of 4
static int passage_length(int found, int match_min, int n_max) {
    const int n = found >= 4*match_min ? 15 : found >= 2*match_min ? 11 : 7;
    return std::min(n, n_max);
}

common_passages::common_passages(const common_passages_config & config) : config(config), head(size_t(1) << k_hash_bits, 0) {
    this->config.match_min  = std::max(2, config.match_min);
    this->config.match_near = std::max(1, std::min(config.match_near, this->config.match_min));
}

// of n tokens, the last one first
template <typename TokenBack>
static uint32_t passage_hash(int n, TokenBack token_back) {
    uint64_t h = 0x9e3779b97f4a7c15ull;
    for (int i = 0; i < n; ++i) {
        h = (h ^ (uint32_t) token_back(i))*0xff51afd7ed558ccdull;
        h ^= h >> 32;
    }
    return (uint32_t) (h & ((uint64_t(1) << k_hash_bits) - 1));
}

// of the match_min tokens that end at this place; the caller knows that there are as many
uint32_t common_passages::hash_ending_at(size_t end) const {
    return passage_hash(config.match_min, [&](int i) { return tokens[end - i]; });
}

void common_passages::add(const llama_token * more, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const size_t at = tokens.size();
        tokens.push_back(more[i]);
        before.push_back(0);
        if (at + 1 >= (size_t) config.match_min) {
            uint32_t & last = head[hash_ending_at(at)];
            before[at] = last;
            last = (uint32_t) at + 1;
        }
    }
}

void common_passages::drop_after(size_t n) {
    while (tokens.size() > n) {
        const size_t at = tokens.size() - 1;
        if (at + 1 >= (size_t) config.match_min) {
            head[hash_ending_at(at)] = before[at];
        }
        tokens.pop_back();
        before.pop_back();
    }
}

void common_passages::set(const llama_token * now, size_t n) {
    const size_t most = std::min(n, tokens.size());
    const size_t same = std::mismatch(now, now + most, tokens.begin()).first - now;
    if (same < tokens.size()) {
        has_place = false;
    }
    drop_after(same);
    add(now + same, n - same);
    strict = 1;
    refused = 0;
}

void common_passages::grow(const llama_token * now, size_t n) {
    const size_t have = tokens.size(), look = std::min<size_t>(have, 16);
    if (n < have || !std::equal(tokens.end() - look, tokens.end(), now + (have - look))) {
        set(now, n);
        return;
    }
    add(now + have, n - have);
}

// how many of the last tokens, `last` included, are also the ones that end at this place
int common_passages::length_at(size_t end, llama_token last, int most) const {
    if (tokens[end] != last) {
        return 0;
    }
    int n = 1;
    while (n < most && (size_t) n <= end) {
        const llama_token t = tokens[end - n];
        if (t == LLAMA_TOKEN_NULL || t != tokens[tokens.size() - n]) {
            break;
        }
        ++n;
    }
    return n;
}

std::vector<llama_token> common_passages::propose(llama_token last, int n_max, const std::function<bool(llama_token)> & stop) {
    last_found = last_proposed = 0;
    std::vector<llama_token> draft;
    const size_t n = tokens.size();
    if (last == LLAMA_TOKEN_NULL || n < 2 || n_max < 1) {
        return draft;
    }
    if (strict > 1 && n > strict_since + 256) {
        strict /= 2;
        strict_since = n;
    }
    const int most = 4*config.match_min; // more of them do not make a longer draft

    struct found_place { size_t end; int length; bool near_by; };
    std::vector<found_place> places;

    if (has_place && (n < place_since || n - place_since > (size_t) config.near_tokens)) {
        has_place = false;
    }
    if (has_place) {
        // where the passage should go on is the first one looked at, then further and further from there
        const int64_t middle = (int64_t) (place + (n - place_since));
        for (int d = 0; d <= std::max(config.near_before, config.near_after); ++d) {
            for (const int64_t end : { middle + d, middle - d }) {
                if (end < 0 || end >= (int64_t) n || (end > middle && d > config.near_after) ||
                    (end < middle && d > config.near_before) || (d == 0 && !places.empty())) {
                    continue;
                }
                const int length = length_at((size_t) end, last, most);
                if (length >= config.match_near*strict) {
                    places.push_back({ (size_t) end, length, true });
                }
            }
        }
    }
    if (n + 1 >= (size_t) config.match_min) {
        uint32_t at = head[passage_hash(config.match_min, [&](int i) { return i == 0 ? last : tokens[n - i]; })];
        for (int k = 0; k < config.max_places && at != 0; ++k, at = before[at - 1]) {
            const int length = length_at(at - 1, last, most);
            if (length >= config.match_min*strict) {
                places.push_back({ (size_t) at - 1, length, false });
            }
        }
    }
    if (places.empty()) {
        return draft;
    }

    // the longest one; of several, the first: where the passage was, or the last place in the conversation
    size_t best = 0;
    for (size_t i = 1; i < places.size(); ++i) {
        if (places[i].length > places[best].length) best = i;
    }
    const found_place & from = places[best];

    // The tokens that come after. A passage that has caught up with the end goes on in the draft itself.
    auto token_after = [&](size_t end, int i) {
        const size_t at = end + 1 + i;
        return at < n ? tokens[at] : at == n ? last : draft[at - n - 1];
    };
    int length = passage_length(from.length + (from.near_by ? given : 0), config.match_min, n_max);
    for (int i = 0; i < length; ++i) {
        const llama_token t = token_after(from.end, i);
        if (t == LLAMA_TOKEN_NULL || (stop && stop(t))) {
            break;
        }
        draft.push_back(t);
    }
    if (!from.near_by) {
        // the other places as good as this one have to go on the same way
        for (const auto & other : places) {
            if (other.length < from.length || other.end == from.end) continue;
            for (size_t i = 0; i < draft.size(); ++i) {
                if (token_after(other.end, (int) i) != draft[i]) {
                    draft.resize(i);
                    break;
                }
            }
        }
    }
    // a multiple of 4 with the token before; a shorter draft than that is the drafter's
    length = (int) draft.size();
    if (length < std::min(7, n_max)) {
        draft.clear();
        return draft;
    }
    if (length >= 7) {
        draft.resize((length + 1)/4*4 - 1);
    }
    last_found    = from.length;
    last_from     = from.end + 1;
    last_proposed = (int) draft.size();
    last_goes_on  = from.near_by;
    return draft;
}

void common_passages::accept(int n_accepted) {
    if (last_proposed == 0) {
        return;
    }
    n_accepted = std::min(n_accepted, last_proposed);
    // The model wrote one more token, itself: in the place of the one that comes next in the passage, or the same.
    // (`last` of the next proposal; it is looked up at its place.)
    has_place   = true;
    place       = last_from + n_accepted;
    place_since = tokens.size() + 1 + n_accepted;
    given       = std::min(1000, (last_goes_on ? given : 0) + n_accepted);
    if (n_accepted < last_proposed) {
        given /= 2;
    }
    if (2*n_accepted >= last_proposed) {
        refused = 0;
        if (n_accepted == last_proposed) {
            strict = std::max(1, strict/2);
        }
    } else if (++refused >= 2) {
        strict = std::min(4, 2*strict);
        strict_since = place_since;
    }
    last_proposed = 0;
}
