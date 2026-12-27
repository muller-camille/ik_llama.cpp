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

#include <cmath>
#include <cstdint>
#include <iterator>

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
