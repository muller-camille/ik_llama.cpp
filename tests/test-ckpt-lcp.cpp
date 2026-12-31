// The lcp eviction of context checkpoints (examples/server/server-ckpt-lcp.h): on random lists, the checkpoint that
// goes is never a kept one (prompt end, root) while another can go, and is the one whose gap, weighed by its
// distance from the end of the cache, is smallest, worked out again here; the spill picks only those in memory.
// And the checkpoints of a long prompt that are not made because they would not stay (server_ckpt_lcp_plan): the list at the
// end of the prompt is the one there is when they are all made, one after every batch.

#include "../examples/server/server-ckpt-lcp.h"

#include <cmath>
#include <cstdio>
#include <list>
#include <random>
#include <vector>

struct ckpt {
    int32_t pos_max;
    bool    prompt_end  = false;
    bool    is_lcp_root = false;
    bool    resident    = true;
};

static int n_fail = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "%s:%d: FAILED: %s\n", __FILE__, __LINE__, #cond); \
        n_fail++; \
    } \
} while (0)

// the expected victim, by the definition: smallest gap * log((now - pos) / (now - pos_after)) among the eligible
// unprotected ones; else the eligible root with the smallest gap before it; else the oldest eligible
static int expected(const std::list<ckpt> & l, int32_t now, bool resident_only) {
    int idx = 0, best = -1, best_root = -1;
    double best_score = INFINITY;
    long long best_gap = -1;
    int32_t prev = -1;
    std::vector<ckpt> v(l.begin(), l.end());
    for (size_t i = 0; i < v.size(); ++i, ++idx) {
        const long long gap = (long long) v[i].pos_max - prev;
        prev = v[i].pos_max;
        if (resident_only && !v[i].resident) continue;
        if (v[i].is_lcp_root && (best_root < 0 || gap < best_gap)) { best_root = (int) i; best_gap = gap; }
        if (v[i].prompt_end || v[i].is_lcp_root) continue;
        const int32_t after = i + 1 < v.size() ? v[i + 1].pos_max : now;
        const double far = std::max<long long>(2, (long long) now - v[i].pos_max);
        const double a   = std::max<long long>(1, (long long) now - after);
        const double score = (double) (float) ((float) gap * std::log((float) far / (float) a));
        if (score < best_score) { best_score = score; best = (int) i; }
    }
    if (best >= 0) return best;
    if (best_root >= 0) return best_root;
    for (size_t i = 0; i < v.size(); ++i) if (!resident_only || v[i].resident) return (int) i;
    return -1;
}

// One after every batch, as the server did it: the rule for the one that goes is worked out here
static void make_all(std::list<ckpt> & l, const std::vector<ckpt> & to_come, size_t cap, int interval, int & n_made) {
    for (const auto & c : to_come) {
        if (!c.prompt_end && !c.is_lcp_root && l.size() >= cap && l.back().prompt_end && (cap == 2 || c.pos_max - l.back().pos_max < interval)) continue;
        if (c.prompt_end) {
            int kept = 0;
            for (auto it = l.rbegin(); it != l.rend(); ++it) if (it->prompt_end && ++kept > (cap >= 4 ? 1 : 0)) it->prompt_end = false;
        }
        while (l.size() >= cap) l.erase(std::next(l.begin(), expected(l, c.pos_max, false)));
        l.push_back(c);
        ++n_made;
    }
}

static int test_plan(std::mt19937 & rng) {
    long made = 0, made_all = 0;
    int n_cases = 0;
    for (int t = 0; t < 3000; ++t) {
        const size_t cap = t % 4 == 0 ? 32 : 1 + rng() % 40;
        const int interval = 512, n_batch = rng() % 3 ? 2048 : 256 + (int) (rng() % 4096);
        // the checkpoints of the conversation so far
        std::list<ckpt> now;
        int32_t pos = 0;
        for (int i = (int) (rng() % (cap + 1)); i > 0; --i) {
            ckpt c;
            c.pos_max     = pos += 1 + (int32_t) (rng() % 9000);
            c.prompt_end  = rng() % 7 == 0;
            c.is_lcp_root = rng() % 9 == 0;
            now.push_back(c);
        }
        std::vector<ckpt> to_come;
        for (int i = (int) (rng() % 200); i > 0; --i) {
            ckpt c;
            c.pos_max     = pos += rng() % 12 ? n_batch : interval + (int32_t) (rng() % n_batch);
            c.is_lcp_root = rng() % 60 == 0;
            c.prompt_end  = i == 1 && rng() % 5;
            to_come.push_back(c);
        }
        std::list<ckpt> all = now, some = now;
        int n_all = 0, n_some = 0;
        make_all(all, to_come, cap, interval, n_all);

        std::vector<server_ckpt_mark> marks;
        for (const auto & c : to_come) marks.push_back({ c.pos_max, c.prompt_end, c.is_lcp_root });
        const server_ckpt_plan plan = server_ckpt_lcp_plan(now, marks, cap, interval);
        for (const auto & c : to_come) {
            CHECK(plan.knows(c.pos_max));
            // those for the end of the prompt and where prompts part are asked for, whatever becomes of them
            if (!c.prompt_end && !c.is_lcp_root && !plan.keeps(c.pos_max)) continue;
            if (!c.prompt_end && !c.is_lcp_root && server_ckpt_lcp_too_close(some, cap, some.empty() ? 0 : c.pos_max - some.back().pos_max, interval)) continue;
            if (c.prompt_end) server_ckpt_lcp_new_prompt_end(some, cap);
            while (some.size() >= cap) some.erase(server_ckpt_lcp_victim_by(some, c.pos_max, plan));
            some.push_back(c);
            ++n_some;
        }
        bool same = all.size() == some.size();
        for (auto a = all.begin(), b = some.begin(); same && a != all.end(); ++a, ++b) {
            same = a->pos_max == b->pos_max && a->prompt_end == b->prompt_end && a->is_lcp_root == b->is_lcp_root;
        }
        CHECK(same);
        CHECK(n_some <= n_all);
        made += n_some; made_all += n_all; ++n_cases;
    }
    // a text of 318,961 tokens from its start, in batches of 2048
    std::vector<server_ckpt_mark> marks;
    for (int n = 2048; n < 318956; n += 2048) marks.push_back({ n - 1 });
    marks.push_back({ 318955, true });
    const server_ckpt_plan plan = server_ckpt_lcp_plan(std::list<ckpt>(), marks, 32, 512);
    printf("%d prompts: the same checkpoints at the end with %ld made instead of %ld; for a text of 318,961 tokens %zu instead of %zu\n",
        n_cases, made, made_all, plan.stays.size(), marks.size());
    CHECK(plan.stays.size() == 32);
    return n_cases;
}

int main() {
    std::mt19937 rng(41);
    test_plan(rng);
    int n_cases = 0, n_protected_kept = 0;
    for (int t = 0; t < 20000; ++t) {
        std::list<ckpt> l;
        const int n = 1 + (int) (rng() % 40);
        int32_t pos = 0;
        for (int i = 0; i < n; ++i) {
            pos += 1 + (int32_t) (rng() % 4096);
            ckpt c;
            c.pos_max     = pos;
            c.prompt_end  = rng() % 7 == 0;
            c.is_lcp_root = rng() % 6 == 0;
            c.resident    = rng() % 3 != 0;
            l.push_back(c);
        }
        const int32_t now = pos + (int32_t) (rng() % 3000);
        for (bool resident_only : { false, true }) {
            auto it = resident_only
                ? server_ckpt_lcp_victim(l, now, [](const ckpt & c) { return c.resident; })
                : server_ckpt_lcp_victim(l, now);
            const int got = it == l.end() ? -1 : (int) std::distance(l.begin(), it);
            const int want = expected(l, now, resident_only);
            ++n_cases;
            CHECK(got == want);
            if (got >= 0) {
                // a kept checkpoint goes only when no other eligible one could
                const bool kept = it->prompt_end || it->is_lcp_root;
                bool other = false;
                for (const auto & c : l) other = other || ((!resident_only || c.resident) && !c.prompt_end && !c.is_lcp_root);
                CHECK(!(kept && other));
                n_protected_kept += kept ? 0 : 1;
                if (resident_only) CHECK(it->resident);
            } else {
                bool any = false;
                for (const auto & c : l) any = any || !resident_only || c.resident;
                CHECK(!any);
            }
        }
    }
    printf("%d random lists: the expected checkpoint each time, %d of them an unprotected one\n", n_cases, n_protected_kept);
    printf(n_fail ? "%d check(s) FAILED\n" : "OK\n", n_fail);
    return n_fail ? 1 : 0;
}
