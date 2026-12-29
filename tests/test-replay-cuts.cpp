// The decoder layers of DeepSeek-V4.1 left out of the batches of a prompt that another large batch follows
// (examples/server/server-replay.h): on random conversations, no batch reads rows of these layers that were never
// computed. What is there is kept here position by position, apart from the flags the server and the engine go by.
//
// A conversation is a series of requests: each keeps a part of what is cached, goes back to a checkpoint for it (some
// of them lost at random), reads its new tokens with the cuts of the server, may be interrupted between two batches, and
// writes some tokens one by one. Prompts hold images, which are batches of their own that run every layer.
//
// And the mark by which a saved state says that it lacks these rows is read where the engine writes it.

#include "../examples/server/server-replay.h"

#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <list>
#include <random>
#include <vector>

static int n_fail = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        if (n_fail++ < 20) fprintf(stderr, "%s:%d: FAILED: %s\n", __FILE__, __LINE__, #cond); \
    } \
} while (0)

static std::mt19937 rng(57);
static int rnd(int a, int b) { return a + (int) (rng() % (unsigned) (b - a + 1)); }

constexpr int IMAGE = -1;

struct params {
    int keep, n_swa, n_batch, tolerance, window;
    bool leave_out;
};

// the engine: the rows of the decoder layers, one per position, and the flag it refuses batches by
struct engine {
    params p;
    std::vector<char> rows;       // 1: computed
    std::vector<int>  features;   // the positions the drafter has got rows of the decoder layers for, in order
    bool left_out   = false;
    int  n_left_out = 0, n_batches = 0;

    void decode(int n, bool leave) {
        const int start = (int) rows.size();
        ++n_batches;
        if (n > p.keep) {
            rows.resize(start + n, 0);                       // reads nothing before its last tokens
            left_out = leave;
            n_left_out += leave;
            if (!leave) {
                std::fill(rows.end() - p.keep, rows.end(), 1);
                for (int i = start + n - p.keep; i < start + n; ++i) features.push_back(i);
            }
            return;
        }
        CHECK(!left_out);                                    // llama_decode would refuse it
        for (int i = std::max(0, start - (p.n_swa - 1)); i < start; ++i) CHECK(rows[i] == 1);
        rows.resize(start + n, 1);
        for (int i = start; i < start + n; ++i) features.push_back(i);
    }
};

struct ckpt {
    int  n;                   // tokens before it
    bool needs_replay;
    std::vector<char> rows;   // of the window before it
};

struct server {
    params p;
    engine e;
    std::vector<int> cache;
    std::list<ckpt>  ckpts;
    int n_reset = 0;

    server_prompt_cuts cuts(const std::vector<int> & prompt, int n_past, int lcp, int msg) const {
        int run = n_past;
        while (run < (int) prompt.size() && prompt[run] != IMAGE) ++run;
        return { (int) prompt.size(), run, p.n_batch, lcp, msg, p.tolerance, false };
    }

    void make_ckpt() {
        const int n = (int) cache.size();
        if (n < 64 || (!ckpts.empty() && ckpts.back().n >= n)) return;
        ckpts.push_back({ n, e.left_out, std::vector<char>(e.rows.end() - std::min(n, p.n_swa), e.rows.end()) });
        if (ckpts.size() > 8) ckpts.erase(std::next(ckpts.begin(), rnd(0, 8)));  // any of them, kept ones too
    }

    void cut_to(int n, const ckpt * c) {
        cache.resize(n);
        e.rows.resize(n);
        if (c) {
            std::copy(c->rows.begin(), c->rows.end(), e.rows.end() - c->rows.size());
            e.left_out = c->needs_replay;
        } else {
            e.left_out = false;
        }
        while (!ckpts.empty() && ckpts.back().n > n) ckpts.pop_back();
    }

    // apply_checkpoint(): the cached part of the prompt is n_past tokens
    int resume(const std::vector<int> & prompt, int n_past) {
        const auto room = [&](int n) { return server_prompt_batch_room(cuts(prompt, n, -1, -1), n); };
        const bool too_short = e.left_out && room(n_past) <= p.keep;
        if (n_past == 0 || (n_past == (int) cache.size() && !too_short)) {
            const ckpt as_it_is = { n_past, e.left_out, {} };
            cut_to(n_past, n_past ? &as_it_is : nullptr);
            return n_past;
        }
        for (auto it = ckpts.rbegin(); it != ckpts.rend(); ++it) {
            if (it->n <= n_past && it->n < (int) prompt.size() && (!it->needs_replay || room(it->n) > p.keep)) {
                const ckpt c = *it;
                cut_to(c.n, &c);
                return c.n;
            }
        }
        ++n_reset;
        cut_to(0, nullptr);
        ckpts.clear();
        return 0;
    }

    // returns false if it was interrupted
    bool request(const std::vector<int> & prompt, int n_write, int interrupt_after) {
        int n_past = 0;
        while (n_past < (int) std::min(cache.size(), prompt.size()) && cache[n_past] == prompt[n_past]) ++n_past;
        const int n_common = n_past;
        if (n_past == (int) prompt.size()) --n_past;
        n_past = resume(prompt, n_past);
        int lcp = n_common >= 64 && n_common < (int) prompt.size() ? n_common : -1;
        int msg = n_past == 0 && prompt.size() > 100 ? rnd(64, (int) prompt.size() - 1) : -1;

        while (n_past < (int) prompt.size()) {
            if (interrupt_after-- == 0) return false;
            if (prompt[n_past] == IMAGE) {
                // an image: a batch of its own, which runs every layer when it is not large
                e.decode(1, false);
                cache.push_back(IMAGE);
                ++n_past;
                continue;
            }
            const int n_min = e.left_out ? p.keep + 1 : 1;
            const auto c = cuts(prompt, n_past, lcp, msg);
            const int end = server_prompt_batch_end(c, n_past, n_min);
            CHECK(end > n_past && end - n_past <= p.n_batch && end <= c.run_end);
            CHECK(end - n_past >= n_min);
            const bool root = end == lcp || end == msg;
            const bool last = (int) prompt.size() - end == p.tolerance;
            if (lcp > 0 && lcp <= end) lcp = -1;
            if (msg > 0 && msg <= end) msg = -1;
            const bool leave = p.leave_out && !root && !last && end < (int) prompt.size() &&
                server_prompt_leave_out(cuts(prompt, end, lcp, msg), end, p.keep, (p.window + p.keep - 1)/p.keep);
            e.decode(end - n_past, leave);
            cache.insert(cache.end(), prompt.begin() + n_past, prompt.begin() + end);
            n_past = end;
            // the last batch before a kept checkpoint has the decoder layers: any request can go back to it
            if (root || last) CHECK(!e.left_out);
            make_ckpt();
        }
        CHECK(!e.left_out);
        for (int i = 0; i < n_write; ++i) {
            e.decode(1, false);
            cache.push_back(rnd(0, 1 << 20));
        }
        return true;
    }
};

static std::vector<int> last(const std::vector<int> & v, int n) {
    return std::vector<int>(v.end() - std::min<size_t>(n, v.size()), v.end());
}

int main() {
    long long n_left_out = 0, n_batches = 0, n_requests = 0, n_reset = 0, n_interrupted = 0, n_flagged = 0;
    for (int it = 0; it < 4000; ++it) {
        params p;
        p.n_swa     = rnd(0, 3) ? 128 : 32;
        p.keep      = rnd(0, 3) ? 2*p.n_swa : p.n_swa + 6;
        p.n_batch   = std::max(p.keep + 1, rnd(0, 1) ? 2048 : rnd(p.keep + 1, 1200));
        p.tolerance = rnd(0, 3) ? 5 : rnd(-1, 8);
        p.window    = rnd(0, 2) ? 0 : rnd(1, 3*p.keep);
        p.leave_out = true;
        server a{}; a.p = p; a.e.p = p;
        for (int r = 0, nr = rnd(1, 8); r < nr; ++r) {
            // the new prompt: a part of the cached tokens, all of them more often than not, and new ones
            std::vector<int> prompt(a.cache.begin(), a.cache.begin() + (rnd(0, 2) ? (int) a.cache.size() : rnd(0, (int) a.cache.size())));
            const int n_new = rnd(0, 3) == 0 ? rnd(1, 20) : rnd(0, 1) ? rnd(1, 2*p.keep + 20) : rnd(1, 9000);
            for (int i = 0; i < n_new; ++i) prompt.push_back(rnd(0, 1 << 20));
            if (rnd(0, 4) == 0) for (int i = 0; i < rnd(1, 4); ++i) prompt[rnd((int) prompt.size() - n_new, (int) prompt.size() - 1)] = IMAGE;
            const bool whole = a.request(prompt, rnd(0, 40), rnd(0, 3) == 0 ? rnd(0, 6) : -1);
            n_interrupted += !whole;
            ++n_requests;
            for (const auto & c : a.ckpts) n_flagged += c.needs_replay;
        }
        n_left_out += a.e.n_left_out; n_batches += a.e.n_batches; n_reset += a.n_reset;
    }
    printf("%lld requests, %lld interrupted, %lld read again from the start; %lld batches, %lld without the decoder layers; %lld times a checkpoint made after one\n",
            n_requests, n_interrupted, n_reset, n_batches, n_left_out, n_flagged);
    CHECK(n_left_out > 1000 && n_interrupted > 1000 && n_flagged > 1000);

    // a prompt read in one go: what a drafter has in its window in the end is what it has without this
    for (int it = 0; it < 2000; ++it) {
        params p;
        p.n_swa = 128; p.keep = rnd(0, 1) ? 256 : rnd(134, 400); p.n_batch = rnd(p.keep + 1, 2048); p.tolerance = 5;
        p.window = rnd(1, 4*p.keep);
        std::vector<int> prompt(rnd(1, 20000));
        for (auto & t : prompt) t = rnd(0, 1 << 20);
        std::vector<int> got[2];
        const auto seed = rng();
        for (int leave = 0; leave < 2; ++leave) {
            rng.seed(seed);
            server s{}; s.p = p; s.p.leave_out = leave; s.e.p = s.p;
            s.request(prompt, 3, -1);
            got[leave] = last(s.e.features, p.window);
        }
        CHECK(got[0] == got[1]);
    }

    // a state starts with the layout of its window, after the mark of the sequence (a word, then 24 bytes) when
    // its compressed rows were left in place
    {
        const auto state = [](std::vector<uint32_t> words) {
            const auto * p = (const uint8_t *) words.data();
            return std::vector<uint8_t>(p, p + words.size()*sizeof(uint32_t));
        };
        const auto needs = [](const std::vector<uint8_t> & s) { return llama_state_seq_needs_replay(s.data(), s.size()); };
        const uint32_t pfxi = 0x49584650u, swac = 0x53574143u, swan = 0x5357414eu;
        CHECK( needs(state({ swan, 1, 2, 3 })));
        CHECK(!needs(state({ swac, 1, 2, 3 })));
        CHECK(!needs(state({ 1234, swan, 2, 3 })));
        CHECK(!needs({}) && !llama_state_seq_needs_replay(nullptr, 100));
        // the size of the mark: the only place where the word is found
        int n_found = 0;
        for (size_t at = 1; at < 16; ++at) {
            std::vector<uint32_t> w(16, 7);
            w[0] = pfxi; w[at] = swan;
            if (needs(state(w))) { ++n_found; CHECK(at == 7); }
            w[at] = swac;
            CHECK(!needs(state(w)));
        }
        CHECK(n_found == 1);
        CHECK(!needs(state({ pfxi, 7 })));
    }

    // the text of the measurements: every batch but the last large one
    {
        params p = { 256, 128, 2048, 5, 128, true };
        server s{}; s.p = p; s.e.p = p;
        std::vector<int> prompt(318961, 7);
        int n_past = 0, n = 0, n_out = 0;
        while (n_past < (int) prompt.size()) {
            const int end = server_prompt_batch_end(s.cuts(prompt, n_past, -1, -1), n_past, 1);
            n_out += end < (int) prompt.size() && server_prompt_leave_out(s.cuts(prompt, end, -1, -1), end, p.keep, 1);
            n_past = end;
            ++n;
        }
        printf("318961 tokens: %d batches, %d without the decoder layers\n", n, n_out);
        CHECK(n == 157 && n_out == 155);
    }

    printf(n_fail ? "%d check(s) FAILED\n" : "OK\n", n_fail);
    return n_fail ? 1 : 0;
}
