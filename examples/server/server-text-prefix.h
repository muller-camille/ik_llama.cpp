#pragma once

// How far two token lists say the same text, for the choice of a slot and of a prompt of the prompt cache.
//
// Two lists can hold the same text in other tokens: an answer the model wrote comes back in the next request,
// tokenized again. After the tokens that are the same, the server compares the text of what follows, and counts
// the tokens of each list that hold the text both have.
//
// text_prefix_full() is that comparison as the server made it until now: it turned all of both rests into text,
// whatever their length. Against a saved conversation that differs early, that was the whole conversation and
// the whole new prompt, for each saved conversation, on every request (0.3 s per request with five saved
// conversations of 100k to 800k tokens). text_prefix() gives the same result from the beginnings of both rests:
// it reads 256 tokens of each, and four times as many each time that was not enough to know.
//
// Why the beginnings are enough. The text of a part of a list is the start of the text of the whole list, except
// for its last few characters: turning tokens into text puts their pieces one after the other, and the vocabularies
// that clean spaces up ("tokenizer.ggml.clean_spaces") remove a space by looking at most two characters ahead. So
// when the comparison stops on two characters that differ, more than `margin` characters before the end of the text
// of a part, the text of the whole list has the same characters up to there, and the comparison of the whole lists
// stops at the same place. A list whose part is the whole of it needs no margin. The tokens counted are those whose
// pieces end before that place, all within the part: each piece is at least as long as what it puts in the text.
//
// Only this header and the server use it; tests/test-text-prefix checks text_prefix() against text_prefix_full().

#include <cstddef>
#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <utility>
#include <vector>

using text_prefix_tokens = std::vector<int32_t>;

struct text_prefix_ops {
    // the text of tokens, as common_detokenize(ctx, tokens, true)
    std::function<std::string(const text_prefix_tokens &)> detokenize;
    // the piece of one token, as llama_token_to_piece(model, token, true)
    std::function<std::string(int32_t)> piece;
};

// where two texts stop being the same, spaces and line ends not counted (find_common_string_prefix)
inline std::pair<size_t, size_t> text_prefix_string(const std::string & a, const std::string & b, const std::set<char> & ignore) {
    size_t i = 0;
    size_t j = 0;
    while (i < a.size() && j < b.size()) {
        const char ca = a[i];
        const char cb = b[j];
        if (ca == cb) {
            ++i;
            ++j;
        } else if (ignore.count(ca) && ignore.count(cb)) {
            ++i;
            ++j;
        } else if (ignore.count(ca)) {
            ++i;
        } else if (ignore.count(cb)) {
            ++j;
        } else {
            break;
        }
    }
    return { i, j };
}

// for each token whose pieces end within max_size characters, the length of the text up to its end; with ignore,
// the characters of the set are not counted in that length (find_n_tokens_from_string and its _with_ignore)
inline void text_prefix_ends(const text_prefix_ops & ops, const text_prefix_tokens & a, size_t max_size,
                             const std::set<char> * ignore, std::vector<size_t> & ends) {
    size_t len        = 0;
    size_t len_kept   = 0;
    for (size_t n = 0; n < a.size(); ++n) {
        const std::string p = ops.piece(a[n]);
        len += p.size();
        if (ignore && !ignore->empty()) {
            for (const char c : p) {
                if (!ignore->count(c)) {
                    ++len_kept;
                }
            }
        } else {
            len_kept += p.size();
        }
        if (len <= max_size) {
            ends.push_back(ignore ? len_kept : len);
        } else {
            break;
        }
    }
}

// the last place where both lists end a token at the same length of text (find_largest_common_number)
inline std::pair<size_t, size_t> text_prefix_last_common(const std::vector<size_t> & a, const std::vector<size_t> & b) {
    if (a.empty() || b.empty()) {
        return { 0, 0 };
    }
    size_t i = a.size();
    size_t j = b.size();
    while (i > 0 && j > 0) {
        if (a[i - 1] == b[j - 1]) {
            return { i, j };
        }
        if (a[i - 1] > b[j - 1]) {
            --i;
        } else {
            --j;
        }
    }
    return { 0, 0 };
}

// The comparison as the server made it: the whole of both lists. exact: the pieces are compared as they are;
// otherwise the texts are, spaces and line ends not counted.
inline std::pair<size_t, size_t> text_prefix_full(const text_prefix_ops & ops, const text_prefix_tokens & a,
                                                  const text_prefix_tokens & b, bool exact) {
    static const std::set<char> ignore = { ' ', '\n', '\r' };
    std::vector<size_t> a_ends;
    std::vector<size_t> b_ends;
    if (exact) {
        std::string as;
        std::string bs;
        for (const auto t : a) as += ops.piece(t);
        for (const auto t : b) bs += ops.piece(t);
        size_t lcp = 0;
        while (lcp < as.size() && lcp < bs.size() && as[lcp] == bs[lcp]) {
            ++lcp;
        }
        text_prefix_ends(ops, a, lcp, nullptr, a_ends);
        text_prefix_ends(ops, b, lcp, nullptr, b_ends);
    } else {
        const std::string as = ops.detokenize(a);
        const std::string bs = ops.detokenize(b);
        const auto sp = text_prefix_string(as, bs, ignore);
        text_prefix_ends(ops, a, sp.first,  &ignore, a_ends);
        text_prefix_ends(ops, b, sp.second, &ignore, b_ends);
    }
    return text_prefix_last_common(a_ends, b_ends);
}

// The same result as text_prefix_full() on a[start..] and b[start..], from their beginnings (see the top of this file).
inline std::pair<size_t, size_t> text_prefix(const text_prefix_ops & ops, const text_prefix_tokens & a, const text_prefix_tokens & b,
                                             size_t start, bool exact, size_t first_part = 256, size_t margin = 64) {
    if (a.size() <= start || b.size() <= start) {
        return { 0, 0 };
    }
    static const std::set<char> ignore = { ' ', '\n', '\r' };
    const size_t na = a.size() - start;
    const size_t nb = b.size() - start;
    for (size_t k = std::max<size_t>(first_part, 1); ; k *= 4) {
        const bool a_whole = k >= na;
        const bool b_whole = k >= nb;
        const text_prefix_tokens ap(a.begin() + start, a.begin() + start + (a_whole ? na : k));
        const text_prefix_tokens bp(b.begin() + start, b.begin() + start + (b_whole ? nb : k));
        if (a_whole && b_whole) {
            return text_prefix_full(ops, ap, bp, exact);
        }
        std::vector<size_t> a_ends;
        std::vector<size_t> b_ends;
        if (exact) {
            // the pieces one after the other: the text of a part is exactly the start of that of the whole
            std::string as;
            std::string bs;
            for (const auto t : ap) as += ops.piece(t);
            for (const auto t : bp) bs += ops.piece(t);
            size_t lcp = 0;
            while (lcp < as.size() && lcp < bs.size() && as[lcp] == bs[lcp]) {
                ++lcp;
            }
            if ((a_whole || lcp < as.size()) && (b_whole || lcp < bs.size())) {
                text_prefix_ends(ops, ap, lcp, nullptr, a_ends);
                text_prefix_ends(ops, bp, lcp, nullptr, b_ends);
                return text_prefix_last_common(a_ends, b_ends);
            }
        } else {
            const std::string as = ops.detokenize(ap);
            const std::string bs = ops.detokenize(bp);
            const auto sp = text_prefix_string(as, bs, ignore);
            if ((a_whole || sp.first + margin < as.size()) && (b_whole || sp.second + margin < bs.size())) {
                text_prefix_ends(ops, ap, sp.first,  &ignore, a_ends);
                text_prefix_ends(ops, bp, sp.second, &ignore, b_ends);
                return text_prefix_last_common(a_ends, b_ends);
            }
        }
    }
}
