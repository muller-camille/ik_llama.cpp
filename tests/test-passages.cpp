// The passages of a conversation that are proposed when they are being written again (common/passages.h), and what the
// drafter has to catch up with after steps in which it was not asked (llama_dflash_add_to_window_change):
//  - what is proposed is what a plain search over the whole conversation finds, for random conversations that grow, lose
//    their end and change in the middle;
//  - a file written again with changes: the copy goes on after each of them;
//  - the cache of the drafter holds the rows of the window after any sequence of steps, with and without drafts;
//  - the server takes the options of deepseek.sh: the passages, then the drafter;
//  - what llama-passages counts when a conversation is written again (examples/passages), from the file that the server writes of it.

#include "common.h"
#include "passages.h"
#include "../examples/passages/passages-replay.h"
#include "../src/llama-spec-features-dflash.h"

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

static std::mt19937 rng(4711);
static int rnd(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }   // both included

static int n_cases = 0, n_fail = 0;

static bool check(bool ok, const char * what) {
    ++n_cases;
    if (!ok && ++n_fail <= 20) printf("FAILED: %s\n", what);
    return ok;
}

// ---- against a plain search ----

struct found { int length = 0; std::vector<llama_token> draft; };

// The rules of passages.h for a conversation without a passage at hand, written the simplest way.
static found plain_search(std::vector<llama_token> t, llama_token last, int match_min, int n_max) {
    found r;
    t.push_back(last);
    const int n = (int) t.size(), most = 4*match_min;
    auto length_at = [&](int end) {
        int k = 0;
        while (k < most && end - k >= 0 && t[end - k] == t[n - 1 - k] && t[end - k] != LLAMA_TOKEN_NULL) ++k;
        return k;
    };
    std::vector<int> ends;
    for (int end = n - 2; end >= 0; --end) {
        const int k = length_at(end);
        if (k < match_min || k < r.length) continue;
        if (k > r.length) ends.clear();
        r.length = k;
        ends.push_back(end);
    }
    if (ends.empty()) return r;
    const int want = std::min(n_max, r.length >= 4*match_min ? 15 : r.length >= 2*match_min ? 11 : 7);
    std::vector<llama_token> all = t;
    for (int i = 0; i < want; ++i) {
        const llama_token next = all[ends[0] + 1 + i];
        bool same = next != LLAMA_TOKEN_NULL;
        for (int end : ends) same = same && all[end + 1 + i] == next;
        if (!same) break;
        all.push_back(next);
        r.draft.push_back(next);
    }
    if ((int) r.draft.size() < std::min(7, n_max)) r.draft.clear();
    if (r.draft.size() >= 7) r.draft.resize((r.draft.size() + 1)/4*4 - 1);
    return r;
}

static void test_search() {
    int n_found = 0, n_long = 0, n_cut = 0;
    for (int round = 0; round < 60; ++round) {
        common_passages_config config;
        config.match_min  = rnd(3, 12);
        config.max_places = 1 << 20;
        common_passages passages(config);
        const int n_kinds = round % 3 == 0 ? 2 : round % 3 == 1 ? 6 : 1000; // few kinds of tokens: many places
        auto token = [&] { return rnd(0, 60) == 0 ? LLAMA_TOKEN_NULL : (llama_token) rnd(0, n_kinds - 1); };
        std::vector<llama_token> t;
        for (int step = 0; step < 150; ++step) {
            const int what = rnd(0, 9);
            if (what < 2 && t.size() > 30) {          // a part again, now and then with one token changed
                const int from = rnd(0, (int) t.size() - 20), n = rnd(10, 60);
                for (int i = 0; i < n; ++i) t.push_back(rnd(0, 40) == 0 ? token() : t[from + i]);
            } else if (what == 2) {                   // the end lost
                t.resize(t.size() - std::min<int>((int) t.size(), rnd(0, 40)));
            } else if (what == 3 && !t.empty()) {     // something else in the middle
                t[rnd(0, (int) t.size() - 1)] = token();
            } else {
                for (int i = rnd(1, 20); i > 0; --i) t.push_back(token());
            }
            // grow() looks at the last 16 tokens only, and is for a conversation that has only grown
            if (what >= 4 && rnd(0, 1)) {
                passages.grow(t.data(), t.size());
            } else {
                passages.set(t.data(), t.size());
            }
            if (t.size() < 30) continue;
            // the last token of a passage as the one just written
            std::vector<llama_token> before = t;
            llama_token last = token();
            if (rnd(0, 2)) {
                const int from = rnd(0, (int) t.size() - 14);
                for (int i = 0; i < 13; ++i) before.push_back(t[from + i]);
                last = before.back();
                before.pop_back();
            }
            passages.grow(before.data(), before.size());
            const int n_max = rnd(0, 3) ? 15 : rnd(1, 15);
            const auto want = plain_search(before, last, config.match_min, n_max);
            const auto got  = last == LLAMA_TOKEN_NULL ? std::vector<llama_token>() : passages.propose(last, n_max);
            check(got == (last == LLAMA_TOKEN_NULL ? std::vector<llama_token>() : want.draft), "not what a plain search proposes");
            if (!got.empty()) {
                check(passages.found_length() == want.length, "another length found");
                ++n_found;
                n_long += got.size() == 15;
            }
            n_cut += want.length > 0 && want.draft.empty();
            passages.set(t.data(), t.size());
        }
    }
    printf("search: %d proposed, %d of them of 15 tokens, %d left to the drafter\n", n_found, n_long, n_cut);
    check(n_found > 1000 && n_long > 100 && n_cut > 100, "the search was hardly tested");
}

// ---- a file written again with changes ----

struct outcome { int steps = 0, tokens = 0, proposed = 0, accepted = 0, drafts = 0; };

// The model writes `answer`: each step keeps what is right of the proposal, and one more token.
static outcome write_again(const std::vector<llama_token> & conversation, const std::vector<llama_token> & answer, int n_max) {
    outcome r;
    common_passages passages;
    passages.set(conversation.data(), conversation.size());
    std::vector<llama_token> t = conversation;
    size_t at = 0; // answer[at]: the last token written, not in t yet
    while (at + 1 < answer.size()) {
        passages.grow(t.data(), t.size());
        const auto draft = passages.propose(answer[at], n_max);
        check((int) draft.size() <= n_max, "more tokens than asked for");
        check(draft.empty() || (draft.size() + 1) % 4 == 0, "not a multiple of 4 tokens to verify");
        t.push_back(answer[at]);
        size_t kept = 0;
        while (kept < draft.size() && at + 1 + kept < answer.size() && draft[kept] == answer[at + 1 + kept]) {
            t.push_back(draft[kept++]);
        }
        passages.accept((int) kept);
        r.steps++;
        r.drafts   += !draft.empty();
        r.proposed += (int) draft.size();
        r.accepted += (int) kept;
        at += kept + 1;
    }
    r.tokens = (int) answer.size();
    return r;
}

static void test_copy() {
    for (int round = 0; round < 40; ++round) {
        std::vector<llama_token> file, conversation;
        const int n = rnd(400, 3000);
        for (int i = 0; i < n; ++i) file.push_back(rnd(0, 3) ? rnd(0, 20) : rnd(0, 5000)); // some tokens are frequent
        for (int i = rnd(0, 500); i > 0; --i) conversation.push_back(rnd(0, 5000));
        conversation.insert(conversation.end(), file.begin(), file.end());
        for (int i = rnd(20, 500); i > 0; --i) conversation.push_back(rnd(0, 5000));

        // as it is: two steps or so to find it, then 16 tokens per step
        const outcome same = write_again(conversation, file, 15);
        check(same.proposed - same.accepted <= 15, "a token refused before the end of an exact copy");
        check(same.steps <= n/16 + 30, "an exact copy takes too many steps");

        // a change every 100 tokens or so: another token, one more, one less
        std::vector<llama_token> changed;
        int n_changes = 0;
        for (int i = 0; i < n; ++i) {
            const int what = rnd(0, 299);
            n_changes += what < 3;
            if (what == 0) { changed.push_back(9000 + rnd(0, 3)); continue; }
            if (what == 1) { changed.push_back(9000 + rnd(0, 3)); }
            if (what == 2) { continue; }
            changed.push_back(file[i]);
        }
        const outcome edit = write_again(conversation, changed, 15);
        // after a change: at most 15 tokens refused, and few steps to be back in the passage
        check(edit.steps <= (int) changed.size()/16 + 30 + 8*n_changes, "the copy does not go on after a change");
        check(edit.proposed - edit.accepted <= 15*n_changes + 60, "too many tokens refused");
        if (round < 3) {
            printf("copy of %d tokens: %d steps; with %d changes: %d steps, %d of %d proposed tokens kept\n",
                n, same.steps, n_changes, edit.steps, edit.accepted, edit.proposed);
        }

        // nothing in common: nothing proposed
        std::vector<llama_token> other;
        for (int i = 0; i < 500; ++i) other.push_back(rnd(10000, 1000000));
        check(write_again(conversation, other, 15).drafts == 0, "a draft without a passage");
    }
    // the end of an answer is not proposed, nor what comes after it
    std::vector<llama_token> t;
    for (int i = 0; i < 40; ++i) t.push_back(100 + i);
    for (int i = 0; i < 12; ++i) t.push_back(100 + i);
    common_passages passages;
    passages.set(t.data(), t.size() - 1);
    check(passages.propose(t.back(), 15).size() == 7, "the passage was not found");
    check(passages.propose(t.back(), 15, [](llama_token x) { return x == 119; }).size() == 7, "stopped too early");
    check(passages.propose(t.back(), 15, [](llama_token x) { return x == 118; }).empty(), "went past the end of an answer");
    check(passages.propose(t.back(), 3).size() == 3, "not as many as there is room for");
    check(passages.propose(t.back(), 0).empty(), "more than there is room for");
}

// ---- the window of the drafter ----

static void test_window() {
    int n_rebuilt = 0, n_joined = 0;
    for (int round = 0; round < 400; ++round) {
        const int cross_ctx = rnd(4, 80);
        std::vector<int> window; // the rows that the drafter has to see, by their positions
        std::vector<int> cache(cross_ctx, -1);
        int  filled = 0, write = 0, next = 0;
        bool valid = false;
        uint64_t version = 0, taken = 0, applied = 0;
        llama_dflash_window_change change;
        for (int step = 0; step < 100; ++step) {
            const int n_rows = rnd(1, std::min(20, cross_ctx - 1));
            change = llama_dflash_add_to_window_change(change, version != taken, cross_ctx, (int) window.size(), n_rows);
            n_joined += !change.replace && change.append_rows > n_rows;
            for (int i = 0; i < n_rows; ++i) window.push_back(next++);
            if ((int) window.size() > cross_ctx) window.erase(window.begin(), window.end() - cross_ctx);
            ++version;
            if (rnd(0, 99) == 0) { valid = false; filled = write = 0; } // a new request
            if (rnd(0, 2)) continue;                                    // a passage was proposed: no draft

            const auto plan = llama_plan_dflash_kv_cache_transition(cross_ctx, filled, write, valid, applied, version,
                change.keep_rows, change.append_rows, change.replace, (int) window.size());
            check(!plan.cache_up_to_date, "new rows, and the cache is said to have them");
            const int n_new = plan.rebuild_cache ? (int) window.size() : plan.append_rows;
            n_rebuilt += plan.rebuild_cache;
            if (plan.rebuild_cache) { filled = write = 0; std::fill(cache.begin(), cache.end(), -1); }
            for (int i = 0; i < n_new; ++i) {
                cache[write] = window[window.size() - n_new + i];
                write = (write + 1) % cross_ctx;
            }
            filled = std::min(cross_ctx, filled + n_new);
            valid = true;
            taken = applied = version;

            std::vector<int> have(cache);
            std::sort(have.begin(), have.end());
            have.erase(have.begin(), std::find_if(have.begin(), have.end(), [](int x) { return x >= 0; }));
            check(have == window && filled == (int) window.size(), "the cache of the drafter misses rows");
        }
    }
    printf("window: %d times filled again, %d times the rows of several steps at once\n", n_rebuilt, n_joined);
    check(n_joined > 1000, "the window was hardly tested");
}

// ---- the options ----

static void test_options() {
    const auto parse = [] (std::vector<std::string> args, gpt_params & params) {
        args.insert(args.begin(), "llama-server");
        std::vector<char *> argv;
        for (auto & a : args) argv.push_back(&a[0]);
        return gpt_params_parse((int) argv.size(), argv.data(), params);
    };
    std::string error;
    gpt_params both, alone, no_file, other_way;
    check(parse({ "-md", "drafter.gguf", "--spec-type", "copy:n_max=15", "--spec-type", "dspark:n_max=4" }, both) &&
        common_speculative_validate_chain(both.speculative, &error), "the passages before the drafter are refused");
    const auto stages = both.speculative.get_resolved_stages();
    check(stages.size() == 2 && stages[0].type == COMMON_SPECULATIVE_TYPE_COPY && stages[0].n_max == 15 &&
        stages[1].type == COMMON_SPECULATIVE_TYPE_DSPARK && stages[1].n_max == 4, "not the stages that were asked for");
    check(both.speculative.get_max_stage_n_max() == 15 && both.speculative.uses_target_features() && both.speculative.has_composite_stage_chain(),
        "not what the server goes by");
    check(parse({ "--spec-type", "copy:n_max=15" }, alone) && common_speculative_validate_chain(alone.speculative, &error), "the passages alone are refused");
    gpt_params fewer;
    check(parse({ "-md", "drafter.gguf", "--spec-type", "copy:n_max=15,ngram_size_n=8", "--spec-type", "dspark:n_max=4" }, fewer) &&
        fewer.speculative.get_resolved_stages().size() == 2 && fewer.speculative.get_resolved_stages()[0].ngram_size_n == 8, "PASSAGES_MIN is refused");
    // these two are refused when they are read, with a line that says why
    check(!parse({ "--spec-type", "copy:n_max=15", "--spec-type", "dspark:n_max=4" }, no_file), "a drafter without its file is accepted");
    check(!parse({ "-md", "drafter.gguf", "--spec-type", "dspark:n_max=4", "--spec-type", "copy:n_max=15" }, other_way),
        "the drafter before the passages is accepted");
}

// A conversation of questions and answers. Each answer is a text of its own, then a passage of the question, then its own again.
static void test_replay() {
    const llama_token A = 70001, E = 70002, U = 70003;
    const int n_rounds = 12, n_own = 90, n_copy = 200;
    std::vector<llama_token> tokens;
    std::set<size_t> first, last;
    int64_t written = 0;
    for (int r = 0; r < n_rounds; ++r) {
        tokens.push_back(U);
        std::vector<llama_token> text(400);
        for (auto & t : text) t = rnd(1, 60000);
        tokens.insert(tokens.end(), text.begin(), text.end());
        tokens.push_back(A);
        first.insert(tokens.size());
        for (int i = 0; i < n_own; ++i) tokens.push_back(rnd(1, 60000));
        tokens.insert(tokens.end(), text.begin() + 50, text.begin() + 50 + n_copy);
        for (int i = 0; i < n_own; ++i) tokens.push_back(rnd(1, 60000));
        last.insert(tokens.size());
        tokens.push_back(E);
        written += 2*n_own + n_copy + 1;
    }
    // the last answer goes on
    tokens.push_back(U); tokens.push_back(A);
    first.insert(tokens.size());
    for (int i = 0; i < 30; ++i) tokens.push_back(rnd(1, 60000));
    last.insert(tokens.size() - 1);
    written += 30;

    std::set<uint64_t> seen;
    const auto answers = passages_find_answers(tokens, A, E, seen);
    std::set<size_t> f, l;
    for (const auto & a : answers.list) { f.insert(a.first); l.insert(a.last); }
    check(f == first && l == last && answers.written == written, "the answers are not found where they are");
    check(passages_find_answers(tokens, A, E, seen).list.empty(), "a conversation is counted twice");
    auto longer = tokens;
    longer.push_back(E); longer.push_back(U); longer.push_back(5); longer.push_back(A); longer.push_back(6); longer.push_back(7); longer.push_back(E);
    const auto rest = passages_find_answers(longer, A, E, seen);
    check(rest.list.size() == 2 && rest.list[1].last - rest.list[1].first == 2, "what a longer one has more of is not counted alone");

    int64_t before = 0;
    for (const int match_min : { 24, 12, 8, 4 }) {
        passages_count c;
        passages_replay(tokens, answers, E, 15, 2.33, { match_min, 0 }, c);
        // of each passage all but the tokens that have to be found, and what a step of the drafter goes beyond them; nothing of the rest
        const int64_t of_passages = (int64_t) n_rounds*n_copy;
        check(c.kept + c.steps >= of_passages - (int64_t) n_rounds*(match_min + 4) && c.kept + c.steps <= of_passages + n_rounds, "not the passages are proposed, or not only they");
        check(c.verified == c.proposed + c.steps && c.kept <= c.proposed && c.proposed - c.kept <= 15*n_rounds, "counts that do not agree");
        check(c.kept > before, "fewer tokens to be found do not give more of them");
        check(c.with_steps == 0, "the drafter is asked where it should not be");
        before = c.kept;
    }
    passages_count alone, with;
    passages_replay(tokens, answers, E, 15, 2.33, { 48, 0 }, alone);
    passages_replay(tokens, answers, E, 15, 2.33, { 48, 4 }, with);
    check(with.with_steps > 0 && with.with_kept <= with.with_extra, "nothing is proposed with the drafter");
    check(with.kept + with.steps + with.with_kept + 5*with.with_steps > alone.kept + alone.steps, "the drafter's word does not help");
    // half of the tokens of a passage changed: a step is not worth what it costs
    passages_count good, bad;
    good.steps = bad.steps = 100; good.proposed = bad.proposed = 700; good.verified = bad.verified = 800; good.kept = 700; bad.kept = 100;
    check(passages_time::saved(good, passages_time::ms_fast) > 0 && passages_time::saved(bad, 31.7) < 0, "the time is not worked out right");

#if SERVER_PROMPT_STORE_POSIX
    char dir[] = "/tmp/test-passages-XXXXXX";
    if (mkdtemp(dir)) {
        server_prompt_store store;
        server_prompt_store::entry e;
        nlohmann::json meta;
        meta["tokens"] = { { "has_mtmd", false }, { "map_idx_to_media", nlohmann::json::array() }, { "tokens", tokens } };
        check(store.open(dir, 1) && store.write(meta.dump(), 5000, [] (uint8_t * p) { memset(p, 1, 5000); return true; }, {}, e), "no file");
        std::vector<llama_token> got;
        check(passages_tokens_of_file(e.path, got) && got == tokens, "other tokens than those of the file");
        check(!passages_tokens_of_file(std::string(dir) + "/.lock", got), "an empty file is taken for a conversation");
        store.remove(e);
        unlink((std::string(dir) + "/.lock").c_str());
        rmdir(dir);
    }
#endif
}

int main() {
    test_options();
    test_replay();
    test_search();
    test_copy();
    test_window();
    printf("%d checks, %d failed\n", n_cases, n_fail);
    return n_fail ? 1 : 0;
}
