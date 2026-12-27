// The lcp eviction of context checkpoints (examples/server/server-ckpt-lcp.h): on random lists, the checkpoint that
// goes is never a kept one (prompt end, root) while another can go, and is the one whose gap, weighed by its
// distance from the end of the cache, is smallest, worked out again here; the spill picks only those in memory.

#include "../examples/server/server-ckpt-lcp.h"

#include <cmath>
#include <cstdio>
#include <list>
#include <random>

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

int main() {
    std::mt19937 rng(41);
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
