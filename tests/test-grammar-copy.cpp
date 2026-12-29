// The copies of a grammar share its rules (llama_grammar_clone_impl). A copy has to go on as the grammar would, and as a
// grammar that is parsed anew and led to the same place: whatever is fed to either, the other is not touched, and it
// may outlive the grammar it was copied from. With a draft, the sampler is copied before each step and put back when a
// token is refused.

#include "../src/llama-grammar.h"

#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static int n_fail = 0;

static llama_grammar * parse(const std::string & g) {
    llama_grammar * r = llama_grammar_init_impl(nullptr, g.c_str(), "root", false, nullptr, 0, nullptr, 0);
    if (!r) throw std::runtime_error("the grammar does not parse");
    return r;
}

static bool feed(llama_grammar * g, const std::string & text) {
    try {
        llama_grammar_accept_str(*g, text);
    } catch (const std::runtime_error &) {
        return false;
    }
    return true;
}

// where a grammar is, in a form that does not depend on where its rules are in memory
static std::vector<std::vector<std::pair<int, uint32_t>>> place(llama_grammar * g) {
    std::vector<std::vector<std::pair<int, uint32_t>>> r;
    for (const auto & stack : llama_grammar_get_stacks(g)) {
        r.emplace_back();
        for (const llama_grammar_element * e : stack) {
            for (; e->type != LLAMA_GRETYPE_END; ++e) r.back().push_back({ (int) e->type, e->value }); // to the end of its rule
            r.back().push_back({ -1, 0 });
        }
    }
    return r;
}

static void expect(bool ok, const char * what, const std::string & text) {
    if (!ok && n_fail++ < 10) fprintf(stderr, "FAILED: %s, after \"%s\"\n", what, text.c_str());
}

int main() {
    const std::string g = R"(root ::= obj
obj ::= "{" ws ( pair ( "," ws pair )* )? "}" ws
pair ::= str ":" ws val
val ::= obj | arr | str | num | "true" ws | "null" ws
arr ::= "[" ws ( val ( "," ws val )* )? "]" ws
str ::= "\"" [a-z]* "\"" ws
num ::= "-"? [0-9]+ ( "." [0-9]+ )? ws
ws ::= " "?
)";
    const std::string letters = "{}[]\",: abz019-.truenl";
    std::mt19937 rng(3);
    int n_steps = 0, n_refused = 0;
    for (int walk = 0; walk < 60; ++walk) {
        llama_grammar * cur = parse(g);
        std::string text;
        for (int step = 0; step < 60; ++step, ++n_steps) {
            // the letters the grammar takes here, each tried on a copy
            const auto before = place(cur);
            std::vector<char> takes;
            for (char c : letters) {
                llama_grammar * copy  = llama_grammar_clone_impl(*cur);
                llama_grammar * fresh = parse(g);
                expect(feed(fresh, text) && place(fresh) == place(copy), "a copy is not where a grammar parsed anew is", text);
                const bool a = feed(copy, std::string(1, c)), b = feed(fresh, std::string(1, c));
                expect(a == b, "a copy takes other letters", text + c);
                if (a && b) {
                    expect(place(copy) == place(fresh), "a copy goes elsewhere", text + c);
                    takes.push_back(c);
                } else {
                    ++n_refused;
                }
                llama_grammar_free_impl(copy);
                llama_grammar_free_impl(fresh);
            }
            expect(place(cur) == before, "feeding a copy moved the grammar", text);
            if (takes.empty()) break;
            // go on with a copy of a copy, the ones before it gone
            const char c = takes[rng() % takes.size()];
            llama_grammar * one = llama_grammar_clone_impl(*cur);
            llama_grammar_free_impl(cur);
            cur = llama_grammar_clone_impl(*one);
            llama_grammar_free_impl(one);
            expect(feed(cur, std::string(1, c)), "a copy of a copy refuses a letter", text + c);
            text += c;
            if (n_fail) break;
        }
        llama_grammar_free_impl(cur);
        if (n_fail) break;
    }
    printf("%d places in the grammar, %d letters refused\n%s\n", n_steps, n_refused, n_fail ? "FAILED" : "OK");
    return n_fail ? 1 : 0;
}
