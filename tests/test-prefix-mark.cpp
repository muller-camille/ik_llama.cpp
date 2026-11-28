// The mark of a sequence (src/llama-prefix-mark.h): the same for the same tokens at the same positions, in any
// order of the cells, and another one as soon as a token, a position or the count differs. No model is needed.

#include "../src/llama-prefix-mark.h"

#include <climits>
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

static int n_fail = 0, n_checks = 0;

static void check(bool ok, const char * what) {
    ++n_checks;
    if (!ok) ++n_fail;
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
}

struct cell { int32_t pos, tok; };

static llama_prefix_mark mark_of(const std::vector<cell> & cells, int32_t pos_limit = INT32_MAX) {
    llama_prefix_mark m;
    for (const auto & c : cells) {
        if (c.pos <= pos_limit) m.add(c.pos, c.tok);
    }
    return m;
}

int main() {
    std::mt19937 rng(41);
    const int n = 50000;
    std::vector<cell> seq(n);
    for (int i = 0; i < n; ++i) seq[i] = { i, (int32_t)(rng()%129280) };
    const llama_prefix_mark base = mark_of(seq);

    check(base.n == (uint32_t) n && base.pos_max == n - 1, "the mark counts the positions and knows the last one");

    {
        auto shuffled = seq;
        std::shuffle(shuffled.begin(), shuffled.end(), rng);
        check(mark_of(shuffled) == base, "the order of the cells does not matter");
    }
    {
        // the cells of a longer sequence, up to the last position of the shorter one
        auto longer = seq;
        for (int i = n; i < n + 5000; ++i) longer.push_back({ i, (int32_t)(rng()%129280) });
        std::shuffle(longer.begin(), longer.end(), rng);
        check(mark_of(longer, n - 1) == base, "a longer sequence gives the same mark up to the same position");
        check(mark_of(longer) != base, "and another one with what follows");
    }
    {
        bool ok = true;
        for (int t = 0; ok && t < 20000; ++t) {
            auto other = seq;
            const int i = (int)(rng()%n);
            other[i].tok = (other[i].tok + 1 + (int32_t)(rng()%1000)) % 129280;
            ok = mark_of(other) != base;
        }
        check(ok, "one other token anywhere gives another mark (20000 tries)");
    }
    {
        bool ok = true;
        for (int t = 0; ok && t < 2000; ++t) {
            auto other = seq;
            const int i = (int)(rng()%(n - 1)), j = i + 1 + (int)(rng()%(n - 1 - i));
            if (other[i].tok == other[j].tok) continue;
            std::swap(other[i].tok, other[j].tok);
            ok = mark_of(other) != base;
        }
        check(ok, "two tokens that change places give another mark (2000 tries)");
    }
    {
        auto other = seq;
        other.erase(other.begin() + n/2);
        check(mark_of(other) != base, "a position that is missing gives another mark");
        other = seq;
        other.pop_back();
        check(mark_of(other) != base, "a sequence that stops one position earlier gives another mark");
        other = seq;
        other[7].tok = -1; // a cell whose token is not known
        check(mark_of(other) != base, "a token that is not known is not taken for the one that was there");
    }
    {
        // the tokens of an image: the same token at every position of the image, as the cells hold them
        std::vector<cell> a, b;
        for (int i = 0; i < 300; ++i) { a.push_back({ i, 7 }); b.push_back({ i, 7 }); }
        check(mark_of(a) == mark_of(b), "what the cells cannot tell apart (two images of the same size) has the same mark: the server's own rule covers it");
    }
    {
        const llama_prefix_mark empty = mark_of({});
        check(empty.n == 0 && empty.pos_max == -1 && empty != base, "an empty sequence has its own mark");
    }

    printf("%d of %d checks failed\n", n_fail, n_checks);
    return n_fail ? 1 : 0;
}
