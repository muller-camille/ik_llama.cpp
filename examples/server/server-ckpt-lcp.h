#pragma once

// The lcp eviction of context checkpoints (--ctx-checkpoints-eviction lcp, from ikawrakow/ik_llama.cpp#3215 and
// ikawrakow/ik_llama.cpp#3294): which checkpoint of a slot goes when there is no room for a new one.
//
// The checkpoints at the end of a prompt (prompt_end) and those at a point where prompts part (is_lcp_root) are kept
// while another one can go. Among the others, the one whose removal leaves the smallest gap goes, a gap counting for
// more the nearer it is to the end of the cache (pos_now): a request goes back to the checkpoint before the point
// where its prompt leaves the cached one, and that point is more often near the end. When every checkpoint is
// kept, the root with the smallest gap before it goes.
//
// Ckpts is a list of entries in the order of their positions with pos_max, prompt_end and is_lcp_root.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <list>
#include <vector>

// eligible(c): whether c may be picked (the spill of checkpoints picks only those still in memory); every checkpoint
// counts for the gaps
struct server_ckpt_lcp_any { template <typename C> bool operator()(const C &) const { return true; } };

template <typename Ckpts, typename Eligible = server_ckpt_lcp_any>
typename Ckpts::iterator server_ckpt_lcp_victim(Ckpts & ckpts, int32_t pos_now, Eligible eligible = Eligible()) {
    auto it_victim = ckpts.end();
    auto it_root   = ckpts.end();
    float   score_min = INFINITY;
    int64_t gap_root  = INT64_MAX;
    int32_t pos_prev  = -1;
    for (auto cur = ckpts.begin(); cur != ckpts.end(); pos_prev = cur->pos_max, ++cur) {
        const int64_t gap = (int64_t) cur->pos_max - pos_prev;
        if (!eligible(*cur)) {
            continue;
        }
        if (cur->is_lcp_root && gap < gap_root) {
            gap_root = gap;
            it_root  = cur;
        }
        if (cur->prompt_end || cur->is_lcp_root) {
            continue;
        }
        const auto    next      = std::next(cur);
        const int32_t pos_after = next == ckpts.end() ? pos_now : next->pos_max;
        // the gap before it, weighed by how much nearer to the end it is than the one after it
        const float far   = (float) std::max<int64_t>(2, (int64_t) pos_now - cur->pos_max);
        const float after = (float) std::max<int64_t>(1, (int64_t) pos_now - pos_after);
        const float score = (float) gap * std::log(far / after);
        if (score < score_min) {
            score_min = score;
            it_victim = cur;
        }
    }
    if (it_victim != ckpts.end()) {
        return it_victim;
    }
    if (it_root != ckpts.end()) {
        return it_root;
    }
    for (auto cur = ckpts.begin(); cur != ckpts.end(); ++cur) {
        if (eligible(*cur)) {
            return cur; // only prompt-end checkpoints: the oldest
        }
    }
    return ckpts.end();
}

// A checkpoint is made at the end of the prompt: the one of the prompt before stays kept too with 4 of them or more, for a
// request that drops the thinking of the last answer to go back to; older ones can go like the others.
template <typename Ckpts>
void server_ckpt_lcp_new_prompt_end(Ckpts & ckpts, size_t cap) {
    size_t keep_prev = cap >= 4 ? 1 : 0;
    for (auto rit = ckpts.rbegin(); rit != ckpts.rend(); ++rit) {
        if (rit->prompt_end) {
            if (keep_prev > 0) {
                keep_prev--;
            } else {
                rit->prompt_end = false;
            }
        }
    }
}

// Whether no checkpoint is made at an interval right after the one at the end of the prompt, because the list is full and an older
// one would go for nothing (ikawrakow/ik_llama.cpp#3294)
template <typename Ckpts>
bool server_ckpt_lcp_too_close(const Ckpts & ckpts, size_t cap, int64_t n_since_last, int32_t interval) {
    return ckpts.size() >= cap && !ckpts.empty() && ckpts.back().prompt_end && (cap == 2 || n_since_last < interval);
}

// ---- Only the checkpoints that stay ----
//
// While a long prompt is read there is one after every batch, and all but some 30 of them are thrown out again before its
// end: 156 of a text of 318,961 tokens, 17 ms each on the 2-socket server (rhel8-b5497). Where the batches will end is known from
// the start, and so is what the rule above throws out: it is applied to the positions alone first.

struct server_ckpt_mark {
    int32_t pos_max;
    bool    prompt_end  = false;
    bool    is_lcp_root = false;
};

struct server_ckpt_plan {
    std::vector<int32_t> to_come;   // where the batches of the prompt end that a checkpoint is due after, in order
    std::vector<int32_t> stays;     // the checkpoints that are there at the end of the prompt, old and new, in order

    static bool has(const std::vector<int32_t> & v, int32_t pos) { return std::binary_search(v.begin(), v.end(), pos); }
    bool knows(int32_t pos) const { return has(to_come, pos); }
    bool keeps(int32_t pos) const { return has(stays, pos); }
};

// now: the checkpoints there are; to_come: those that would be made, in the order of their positions
template <typename Ckpts>
server_ckpt_plan server_ckpt_lcp_plan(const Ckpts & now, const std::vector<server_ckpt_mark> & to_come, size_t cap, int32_t interval) {
    server_ckpt_plan plan;
    std::list<server_ckpt_mark> ckpts;
    for (const auto & c : now) {
        ckpts.push_back({ (int32_t) c.pos_max, c.prompt_end, c.is_lcp_root });
    }
    for (const auto & c : to_come) {
        plan.to_come.push_back(c.pos_max);
        if (!ckpts.empty() && c.pos_max <= ckpts.back().pos_max) {
            continue;
        }
        if (!c.prompt_end && !c.is_lcp_root && server_ckpt_lcp_too_close(ckpts, cap, (int64_t) c.pos_max - (ckpts.empty() ? 0 : ckpts.back().pos_max), interval)) {
            continue;
        }
        if (c.prompt_end) {
            server_ckpt_lcp_new_prompt_end(ckpts, cap);
        }
        while (!ckpts.empty() && ckpts.size() >= cap) {
            ckpts.erase(server_ckpt_lcp_victim(ckpts, c.pos_max));
        }
        ckpts.push_back(c);
    }
    for (const auto & c : ckpts) {
        plan.stays.push_back(c.pos_max);
    }
    return plan;
}

// Which one goes: one that the plan does not keep if there is any, by the rule above
template <typename Ckpts>
typename Ckpts::iterator server_ckpt_lcp_victim_by(Ckpts & ckpts, int32_t pos_now, const server_ckpt_plan & plan) {
    const auto it = server_ckpt_lcp_victim(ckpts, pos_now, [&plan](const auto & c) { return !plan.keeps((int32_t) c.pos_max); });
    return it != ckpts.end() ? it : server_ckpt_lcp_victim(ckpts, pos_now);
}
