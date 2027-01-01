// The tokens of a draft above temperature 0 (common/draft-pick.h), with made-up probabilities of a model and of a drafter, no model:
//  - the text that is written with a draft has the probabilities of the model alone, whatever the drafter proposes, while it learns
//    which way keeps more and where a draft is cut;
//  - the same when the sampler goes back after each refused token, as in the server (common_sampler_go_back);
//  - as many tokens are kept as it says, and never fewer than with the most likely token each time;
//  - at temperature 0, and as long as nothing is known, the most likely token is proposed;
//  - the largest logits found without a table of all of them are those that the samplers find (common_top_logits);
//  - the node in the graph of the drafter asks place after place, with the token before it (llama_draft_pick).

#include "draft-pick.h"
#include "sampling.h"
#include "../src/llama-draft-rows.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

static int n_cases = 0, n_fail = 0;
static void check(bool ok, const char * what, const char * of = "") {
    ++n_cases;
    if (!ok && n_fail++ < 20) printf("FAILED: %s %s\n", what, of);
}

static constexpr int V = 24;
struct chain { float temp; int top_k; float top_p, min_p; };
struct scene { const char * name; float model_scale, drafter_scale, apart; chain c; float p_min; };   // scale: how far apart the logits are

static std::vector<llama_token_data> candidates_of(const float * logits, const chain & c) {
    std::vector<llama_token_data> cur(V);
    for (int i = 0; i < V; ++i) cur[i] = { i, logits[i], 0.0f };
    llama_token_data_array a = { cur.data(), cur.size(), false };
    llama_sample_top_k(nullptr, &a, c.top_k, 1);
    llama_sample_top_p(nullptr, &a, c.top_p, 1);
    llama_sample_min_p(nullptr, &a, c.min_p, 1);
    llama_sample_temp (nullptr, &a, c.temp);
    cur.resize(a.size);
    return cur;
}
static std::vector<double> probabilities(const std::vector<llama_token_data> & cur) {
    double sum = 0, top = -1e30;
    for (const auto & t : cur) top = std::max<double>(top, t.logit);
    std::vector<double> p(cur.size());
    for (size_t i = 0; i < p.size(); ++i) sum += p[i] = std::exp(cur[i].logit - top);
    for (auto & x : p) x /= sum;
    return p;
}

static void test_exact(const scene & s, int n_texts, std::mt19937 & rng, bool goes_back = false) {
    std::normal_distribution<float> g(0, 1);
    // the logits after each token, of the model and of the drafter: the same but for `apart`
    std::vector<float> model(V*V), drafter(V*V);
    for (int i = 0; i < V*V; ++i) {
        const float x = g(rng);
        model[i]   = s.model_scale*x;
        drafter[i] = s.drafter_scale*((1 - s.apart)*x + s.apart*g(rng));
    }
    std::vector<std::vector<llama_token_data>> cands(V);
    std::vector<std::vector<double>> probs(V);
    for (int i = 0; i < V; ++i) { cands[i] = candidates_of(&model[i*V], s.c); probs[i] = probabilities(cands[i]); }
    // the sampler of the server, which is as it was before the draft when a token is refused: only its random numbers are used here
    common_sampler sampler{}, before_draft{};
    sampler.rng.seed(rng());
    sampler.speculative_rng.seed(rng());
    const auto draw = [&] (int after) {
        double r = std::uniform_real_distribution<double>(0, 1)(goes_back ? sampler.rng : rng);
        for (size_t j = 0; j < probs[after].size(); ++j) if ((r -= probs[after][j]) < 0) return cands[after][j].id;
        return cands[after].back().id;
    };

    common_draft_pick pick;
    pick.seed(rng());
    std::mt19937 verifier(rng());
    std::vector<double> count(V*V, 0.0);
    int64_t proposed = 0, kept = 0;
    for (int n = 0; n < n_texts; ++n) {
        std::vector<int> text = { n%V };
        while (text.size() < 4) {
            pick.begin(s.c.temp, s.c.top_k, s.c.top_p, s.c.min_p);
            int draft[3], n_draft = 3, before = text.back();
            for (int i = 0; i < 3; ++i) {
                const float * row = &drafter[before*V];
                before = draft[i] = pick.pick(i, row, V, (int) (std::max_element(row, row + V) - row));
            }
            for (int i = 1; i < n_draft; ++i) if (pick.expected(i) < s.p_min) n_draft = i;
            if (goes_back) common_sampler_clone(&sampler, &before_draft);
            bool refused = false;
            for (int i = 0; i <= n_draft; ++i) {
                auto & c = cands[text.back()];
                const llama_token_data_array a = { c.data(), c.size(), true };
                int id = draw(text.back());
                if (i < n_draft) { id = pick.accept(i, a, id, goes_back ? sampler.speculative_rng : verifier); ++proposed; kept += id == draft[i]; }
                else             pick.observe(i, a);
                text.push_back(id);
                refused = i < n_draft && id != draft[i];
                if (refused) break;
            }
            if (goes_back && refused) common_sampler_go_back(&before_draft, &sampler);
        }
        if (text[0] == 0) count[text[1]*V + text[2]] += 1;
    }
    // against p(a) p(b after a), for the texts that begin with token 0
    const double n_all = (n_texts + V - 1)/V;
    std::vector<double> expected(V*V, 0.0);
    for (size_t j = 0; j < probs[0].size(); ++j) {
        const int a = cands[0][j].id;
        for (size_t k = 0; k < probs[a].size(); ++k) expected[a*V + cands[a][k].id] = n_all*probs[0][j]*probs[a][k];
    }
    double chi = 0, rest_e = 0, rest_n = 0;
    int cells = 0;
    bool outside = false;
    for (int i = 0; i < V*V; ++i) {
        outside = outside || (expected[i] == 0 && count[i] > 0);
        if (expected[i] < 8) { rest_e += expected[i]; rest_n += count[i]; continue; }
        chi += (count[i] - expected[i])*(count[i] - expected[i])/expected[i];
        ++cells;
    }
    if (rest_e >= 8) { chi += (rest_n - rest_e)*(rest_n - rest_e)/rest_e; ++cells; }
    const double df = std::max(1, cells - 1), part = (double) kept/proposed;
    printf("%-34s %9.1f of %4.0f expected (%3d kinds); kept: most likely %.3f, picked %.3f, counted %.3f\n", s.name, chi, df, cells,
        pick.kept_most_likely(), pick.kept_as_picked(), part);
    check(!outside, "a token that the model never writes:", s.name);
    check(chi < df + 5*std::sqrt(2*df) + 5, "the text has other probabilities than the model's:", s.name);
    check(std::fabs(part - pick.kept_as_picked()) < 4*std::sqrt(0.25/proposed), "not as many kept as it says:", s.name);
    check(pick.kept_as_picked() > pick.kept_most_likely() - 0.002, "fewer kept than with the most likely token:", s.name);
    check(pick.checked() == proposed, "not all the proposed tokens counted:", s.name);
}

static void test_ways(std::mt19937 & rng) {
    // a drafter as sure as the model is, several words that would do: much more is kept when it draws
    std::vector<float> flat(V, -20.0f);
    for (int i = 3; i < 9; ++i) flat[i] = 0.1f*i;
    std::vector<llama_token_data> cur(V);
    for (int i = 0; i < V; ++i) cur[i] = { i, flat[i]/0.8f, 0.0f };
    const llama_token_data_array a = { cur.data(), cur.size(), false };
    common_draft_pick pick;
    pick.seed(5);
    int others = 0;
    for (int n = 0; n < 3000; ++n) {
        pick.begin(0.8f, 0, 1.0f, 0.0f);
        const int x = pick.pick(0, flat.data(), V, 8);
        if (n < common_draft_pick::k_least) check(x == 8, "another token than the most likely one before anything is known");
        others += x != 8;
        pick.accept(0, a, 8, rng);
    }
    check(others > 1500, "it never draws");
    check(pick.kept_as_picked() > pick.kept_most_likely() + 0.3, "drawing does not help where it should");
    pick.begin(0.8f, 0, 1.0f, 0.0f);
    pick.pick(0, flat.data(), V, 8);
    check(pick.expected(0) > 0.9f, "what is expected there is not what was seen");
    // at another temperature nothing is known, and at 0 it is as if it was not there
    bool same = true;
    for (int n = 0; n < 50; ++n) {
        pick.begin(0.3f, 0, 1.0f, 0.0f);
        same = pick.pick(0, flat.data(), V, 8) == 8 && same;
    }
    check(same, "what was learnt at one temperature is used at another one");
    const int64_t before = pick.checked();
    pick.begin(0.0f, 40, 0.95f, 0.05f);
    check(!pick.on() && pick.pick(0, flat.data(), V, 8) == 8 && pick.accept(0, a, 4, rng) == 4 && pick.checked() == before, "it does something at temperature 0");
}

static void test_top_logits(std::mt19937 & rng) {
    std::normal_distribution<float> g(0, 3);
    for (const int n : { 129280, 129281, 129343, 5000, 2700 }) for (const int k : { 1, 2, 20, 40 }) for (int round = 0; round < 6; ++round) {
        std::vector<float> x(n);
        for (auto & v : x) v = g(rng);
        if (round == 3) std::sort(x.begin(), x.end());                       // all the large ones in one place
        if (round == 4) for (int i = 0; i < n; ++i) x[i] = -1e-3f*i;
        if (round == 5) { const int i = (int) (std::max_element(x.begin(), x.end()) - x.begin()); x[(i + 777)%n] = x[i]; }   // the largest twice
        std::vector<llama_token_data> all(n), top;
        for (int i = 0; i < n; ++i) all[i] = { i, x[i], 0.0f };
        llama_token_data_array a = { all.data(), all.size(), false };
        llama_sample_top_k(nullptr, &a, k, 1);
        const bool ok = common_top_logits(x.data(), n, k, top);
        if (round == 5) { check(!ok, "two equal logits are put in an order"); continue; }
        check(ok, "the largest logits are not found");
        if (!ok) continue;
        llama_token_data_array b = { top.data(), top.size(), false };
        llama_sample_top_k(nullptr, &b, k, 1);
        bool same = a.size == b.size;
        for (size_t i = 0; same && i < a.size; ++i) same = a.data[i].id == b.data[i].id && a.data[i].logit == b.data[i].logit;
        check(same, "others than the samplers find");
    }
    std::vector<float> few(100, 1.0f);
    std::vector<llama_token_data> top;
    check(!common_top_logits(few.data(), 100, 40, top), "too few logits are taken");
}

static std::vector<int> asked;
static llama_token ask(void * data, int32_t place, const float * logits, int32_t n, llama_token most_likely) {
    asked.push_back(place);
    asked.push_back(most_likely);
    check(data == (void *) &asked && n == 50 && logits[most_likely] == *std::max_element(logits, logits + n), "the node asks with something else");
    return (most_likely + 7)%n;
}

static void test_graph(std::mt19937 & rng) {
    ggml_context * ctx = ggml_init({ (size_t) 16 << 20, nullptr, false });
    const int n = 50, n_places = 4;
    ggml_tensor * base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n_places), * after = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n);
    for (int i = 0; i < n*n_places; ++i) ((float *) base->data)[i] = std::normal_distribution<float>(0, 1)(rng);
    for (int i = 0; i < n*n; ++i) ((float *) after->data)[i] = std::normal_distribution<float>(0, 1)(rng);
    ggml_tensor * previous = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1), * all = nullptr;
    ((int32_t *) previous->data)[0] = 11;
    llama_draft_picker pickers[n_places];
    for (int i = 0; i < n_places; ++i) {
        pickers[i] = { ask, &asked, i };
        ggml_tensor * row = ggml_add(ctx, ggml_view_2d(ctx, base, n, 1, base->nb[1], i*base->nb[1]), ggml_get_rows(ctx, after, previous));
        previous = llama_draft_pick(ctx, ggml_argmax(ctx, row), row, &pickers[i]);
        all = all ? ggml_concat(ctx, all, previous, 0) : previous;
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, all);
    for (int threads : { 1, 4, 8 }) {
        asked.clear();
        ggml_graph_compute_with_ctx(ctx, gf, threads);
        int before = 11;
        bool same = (int) asked.size() == 2*n_places;
        for (int i = 0; same && i < n_places; ++i) {
            int best = 0;
            const auto value = [&] (int j) { return ((float *) base->data)[i*n + j] + ((float *) after->data)[before*n + j]; };
            for (int j = 1; j < n; ++j) if (value(j) > value(best)) best = j;
            before = (best + 7)%n;
            same = asked[2*i] == i && asked[2*i + 1] == best && ((int32_t *) all->data)[i] == before;
        }
        check(same, "the places are not asked one after the other, each with the token before it");
    }
    ggml_free(ctx);
}

int main() {
    std::mt19937 rng(20270101);
    test_ways(rng);
    test_top_logits(rng);
    test_graph(rng);
    const int n = 1200000;
    for (const scene & s : std::vector<scene> {
            { "alike, several words would do",  1.5f, 1.5f, 0.10f, { 0.8f, 40, 0.95f, 0.05f }, 0.0f },
            { "alike, drafts cut",              2.5f, 2.5f, 0.10f, { 0.8f, 40, 0.95f, 0.05f }, 0.6f },
            { "the model sure, not the drafter", 8.0f, 1.5f, 0.30f, { 0.8f, 40, 0.95f, 0.05f }, 0.4f },
            { "the drafter sure, not the model", 1.5f, 8.0f, 0.30f, { 1.0f, 40, 0.95f, 0.00f }, 0.4f },
            { "nothing in common",              2.0f, 2.0f, 1.00f, { 1.0f,  0, 1.00f, 0.00f }, 0.0f },
            { "few candidates",                 2.0f, 2.0f, 0.20f, { 1.3f,  3, 1.00f, 0.00f }, 0.5f },
            { "no limits, low temperature",     3.0f, 2.0f, 0.20f, { 0.4f,  0, 1.00f, 0.00f }, 0.7f } }) {
        test_exact(s, n, rng);
    }
    test_exact({ "going back after a refused token", 1.5f, 1.5f, 0.50f, { 0.8f, 40, 0.95f, 0.05f }, 0.0f }, 400000, rng, true);
    printf("%d checks, %d failed\n", n_cases, n_fail);
    return n_fail ? 1 : 0;
}
