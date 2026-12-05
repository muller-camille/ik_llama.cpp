// The comparison of two token lists as text (examples/server/server-text-prefix.h): text_prefix(), which reads the
// beginnings of both lists, gives the same result as text_prefix_full(), which reads all of them, as the server did.
//
// No model is needed: a small vocabulary of pieces stands in for the model's, and its detokenizer does what
// llama_vocab::impl::detokenize() does with them: the pieces one after the other, the leading space of the first one
// taken off where the vocabulary adds one (SentencePiece), and the three passes of "clean_spaces" copied from it.

#include "../examples/server/server-text-prefix.h"

#include <cstdio>
#include <random>
#include <string>
#include <vector>

static int n_fail = 0, n_checks = 0;

static void check(bool ok, const char * what) {
    ++n_checks;
    if (!ok) ++n_fail;
    if (!ok || n_checks % 4000 == 0) {
        printf("%s %s (%d checks)\n", ok ? "ok  " : "FAIL", what, n_checks);
    }
}

// the three passes of llama_vocab::impl::detokenize() when clean_spaces is set, on text[0..total)
static int32_t clean_spaces(char * text, int32_t total) {
    // first pass: characters ?!.,
    const int32_t total1 = total;
    total = total ? 1 : 0;
    for (int32_t i = 1; i < total1; ++i) {
        const char x = text[i];
        if (text[i - 1] == ' ') {
            if (x == '?' || x == '!' || x == '.' || x == ',') {
                total--;
            }
        }
        text[total++] = x;
    }
    // second pass: strip single apostrophe between spaces
    const int32_t total2 = total;
    total = total ? 1 : 0;
    for (int32_t i = 1; i < total2; ++i) {
        const char x = text[i];
        if (x == '\'' && i + 1 < total2 && text[i - 1] == ' ' && text[i + 1] == ' ') {
            total--;
            text[++i] = '\0';
        }
        text[total++] = x;
    }
    // third pass: apostrophe contractions
    const int32_t total3 = total;
    total = total ? 1 : 0;
    for (int32_t i = 1; i < total3; ++i) {
        const char x = text[i];
        if (text[i - 1] == ' ') {
            if (x == '\'' && i + 1 < total3) {
                const char x1 = text[i + 1];
                if (x1 == 't' || x1 == 'd') {
                } else if (x1 == 's' || x1 == 'm') {
                    total--;
                } else if (i + 2 < total3) {
                    const char x2 = text[i + 2];
                    if ((x1 == 'l' && x2 == 'l')) {
                    } else if ((x1 == 'r' && x2 == 'e') || (x1 == 'v' && x2 == 'e')) {
                        total--;
                    }
                }
            }
        }
        text[total++] = x;
    }
    return total;
}

struct fake_vocab {
    std::vector<std::string> pieces;
    bool strip_first = false; // the leading space of the first piece is taken off (add_space_prefix)
    bool clean       = false; // clean_spaces

    std::string piece(int32_t t) const { return pieces[(size_t) t]; }

    std::string detokenize(const text_prefix_tokens & tokens) const {
        std::string text;
        for (size_t i = 0; i < tokens.size(); ++i) {
            std::string p = pieces[(size_t) tokens[i]];
            if (i == 0 && strip_first && !p.empty() && p[0] == ' ') {
                p.erase(0, 1);
            }
            text += p;
        }
        if (clean && !text.empty()) {
            const int32_t n = clean_spaces(&text[0], (int32_t) text.size());
            text.resize((size_t) n);
        }
        return text;
    }
};

// a text cut into pieces of the vocabulary, at random: the same text comes out as other tokens each time
static void cut(const fake_vocab & v, const std::string & text, std::mt19937 & rng, text_prefix_tokens & out) {
    size_t at = 0;
    while (at < text.size()) {
        std::vector<int32_t> fits;
        for (size_t t = 0; t < v.pieces.size(); ++t) {
            const std::string & p = v.pieces[t];
            if (!p.empty() && text.compare(at, p.size(), p) == 0) {
                fits.push_back((int32_t) t);
            }
        }
        const int32_t t = fits[std::uniform_int_distribution<size_t>(0, fits.size() - 1)(rng)];
        out.push_back(t);
        at += v.pieces[(size_t) t].size();
    }
}

static std::string random_text(std::mt19937 & rng, size_t n) {
    // letters, spaces, line ends and the characters the cleaning of spaces looks at
    static const char chars[] = "aabbcdeelmrstv     \n\r?!.,''";
    std::string s;
    for (size_t i = 0; i < n; ++i) {
        s += chars[std::uniform_int_distribution<size_t>(0, sizeof(chars) - 2)(rng)];
    }
    return s;
}

int main() {
    std::mt19937 rng(42);

    fake_vocab v;
    // every character alone, so any text can be cut; then longer pieces, some with spaces before what the
    // cleaning of spaces removes
    for (const char c : std::string("abcdelmrstv \n\r?!.,'")) {
        v.pieces.push_back(std::string(1, c));
    }
    for (const char * p : { "ab", "abc", "bc", " a", " b", "  ", "   ", " ?", " !", " .", " ,", " '", " 's", " 're",
                            " 've", " 'll", " 't", "'s", "\r\n", "\n\n", " \n", "es", "st", "le", "ve", "re" }) {
        v.pieces.push_back(p);
    }

    text_prefix_ops ops;
    ops.detokenize = [&v](const text_prefix_tokens & t) { return v.detokenize(t); };
    ops.piece      = [&v](int32_t t) { return v.piece(t); };

    const size_t first_parts[] = { 1, 4, 16, 256 };

    for (int round = 0; round < 6000; ++round) {
        v.strip_first = (round % 4) >= 2;
        v.clean       = (round % 2) == 1;

        // a text both lists share, then a tail of each; sometimes no tail, sometimes the same tail
        const size_t n_common = std::uniform_int_distribution<size_t>(0, round % 3 == 0 ? 3000 : 300)(rng);
        const std::string common = random_text(rng, n_common);
        std::string ta = random_text(rng, std::uniform_int_distribution<size_t>(0, 200)(rng));
        std::string tb = random_text(rng, std::uniform_int_distribution<size_t>(0, 200)(rng));
        if (round % 7 == 0) tb = ta;
        if (round % 11 == 0) ta.clear();
        if (round % 13 == 0) tb.clear();

        text_prefix_tokens a;
        text_prefix_tokens b;
        cut(v, common + ta, rng, a);
        cut(v, common + tb, rng, b);
        // the same first tokens, as the server gives them (they are compared token by token before)
        const size_t n_same = std::uniform_int_distribution<size_t>(0, 20)(rng);
        text_prefix_tokens head;
        cut(v, random_text(rng, n_same), rng, head);
        a.insert(a.begin(), head.begin(), head.end());
        b.insert(b.begin(), head.begin(), head.end());
        const size_t start = round % 5 == 0 ? head.size() + 1 : head.size();

        for (const bool exact : { false, true }) {
            std::pair<size_t, size_t> want = { 0, 0 };
            if (a.size() > start && b.size() > start) {
                const text_prefix_tokens as(a.begin() + start, a.end());
                const text_prefix_tokens bs(b.begin() + start, b.end());
                want = text_prefix_full(ops, as, bs, exact);
            }
            for (const size_t fp : first_parts) {
                const auto got = text_prefix(ops, a, b, start, exact, fp);
                check(got == want, exact ? "exact: the beginnings give what the whole lists give"
                                         : "text: the beginnings give what the whole lists give");
                if (got != want) {
                    printf("  round %d, first part %zu, start %zu, %zu and %zu tokens, clean %d, strip %d: %zu,%zu instead of %zu,%zu\n",
                           round, fp, start, a.size(), b.size(), (int) v.clean, (int) v.strip_first,
                           got.first, got.second, want.first, want.second);
                }
            }
        }
    }

    // the server's case: a saved conversation that differs early from a long prompt is read only at its beginning
    {
        v.strip_first = false;
        v.clean       = true;
        text_prefix_tokens a;
        text_prefix_tokens b;
        cut(v, "abc" + random_text(rng, 200000), rng, a);
        cut(v, "abd" + random_text(rng, 200000), rng, b);
        size_t n_read = 0;
        text_prefix_ops counting = ops;
        counting.detokenize = [&](const text_prefix_tokens & t) { n_read += t.size(); return v.detokenize(t); };
        const auto got  = text_prefix(counting, a, b, 0, false);
        const size_t n_windowed = n_read;
        const auto want = text_prefix_full(counting, a, b, false);
        check(got == want, "a long pair that differs early: the same result");
        check(n_windowed <= 512, "a long pair that differs early: only the beginnings are turned into text");
        printf("     tokens turned into text: %zu instead of %zu\n", n_windowed, n_read - n_windowed);
    }

    printf("%d of %d checks failed\n", n_fail, n_checks);
    return n_fail == 0 ? 0 : 1;
}
