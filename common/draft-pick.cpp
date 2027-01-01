#include "draft-pick.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

constexpr float common_draft_pick::k_factor[];

static constexpr float k_far = 8.0f;     // logits so far below the largest one are left out: e^-8 of its probability
static constexpr double k_keep = 4000;   // places of a bin after which the older half counts half

static float draw01(std::mt19937 & rng) { return (float) (rng() >> 8)*(1.0f/16777216.0f); }   // [0, 1)

static int bin_of(float top) {
    static constexpr float edges[common_draft_pick::k_bins - 1] = { 0.2f, 0.35f, 0.5f, 0.65f, 0.8f, 0.9f, 0.97f };
    int b = 0;
    while (b < common_draft_pick::k_bins - 1 && top >= edges[b]) ++b;
    return b;
}

void common_draft_pick::begin(float temp_, int top_k_, float top_p_, float min_p_) {
    temp = temp_; top_k = top_k_; top_p = top_p_; min_p = min_p_;
    n_places = 0;
    now = on() ? &by_temp[(int) std::lround(std::min(temp, 100.0f)*20)] : nullptr;
}

int common_draft_pick::way_of(const bin_state & b) const {
    if (b.n < k_least) return 0;
    const int best = (int) (std::max_element(b.kept, b.kept + k_ways) - b.kept);
    return b.kept[best] - b.kept[0] > 0.005*b.n ? best : 0;
}

llama_token common_draft_pick::pick(int place, const float * logits, int n_vocab, llama_token most_likely) {
    if (!on() || place != n_places || most_likely < 0 || most_likely >= n_vocab) return most_likely;
    if ((size_t) place >= state.size()) state.resize(place + 1);
    place_state & s = state[place];
    ++n_places;

    const float largest = logits[most_likely], least = largest - k_far;
    s.ids.clear();
    s.below.clear();
    double mass = 0;
    for (int i = 0; i < n_vocab; i += 64) {
        const int n = std::min(64, n_vocab - i);
        float m = logits[i];
        for (int j = 1; j < n; ++j) m = m < logits[i + j] ? logits[i + j] : m;
        if (!(m >= least)) continue;
        for (int j = 0; j < n; ++j) {
            if (logits[i + j] >= least) {
                s.ids.push_back(i + j);
                s.below.push_back(largest - logits[i + j]);
                mass += std::exp(-(double) s.below.back());
            }
        }
    }
    if (s.ids.empty()) {   // not numbers
        s.ids.push_back(most_likely);
        s.below.push_back(0.0f);
        mass = 1;
    }
    s.top = (float) (1/mass);
    s.bin = bin_of(s.top);

    // as the model chooses among its own: top_k, top_p and min_p before the temperature
    std::vector<std::pair<float, llama_token>> order(s.ids.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = { s.below[i], s.ids[i] };
    size_t n = top_k > 0 ? std::min<size_t>(order.size(), top_k) : order.size();
    std::partial_sort(order.begin(), order.begin() + n, order.end());
    if (top_p < 1.0f) {
        double all = 0, sum = 0;
        for (size_t i = 0; i < n; ++i) all += std::exp(-(double) order[i].first);
        for (size_t i = 0; i < n; ++i) {
            sum += std::exp(-(double) order[i].first);
            if (sum >= top_p*all) { n = i + 1; break; }
        }
    }
    if (min_p > 0.0f) {
        const float far = -std::log(min_p);
        while (n > 1 && order[n - 1].first > far) --n;
    }
    s.ids.resize(n);
    s.below.resize(n);
    for (size_t i = 0; i < n; ++i) { s.below[i] = order[i].first; s.ids[i] = order[i].second; }

    s.way = way_of((*now)[s.bin]);
    s.token = most_likely;
    if (s.way > 0) {
        const float scale = 1.0f/(temp*k_factor[s.way]);
        float sum = 0;
        for (const float b : s.below) sum += std::exp(-b*scale);
        float r = draw01(rng)*sum;
        s.token = s.ids.back();
        for (size_t i = 0; i < n; ++i) {
            r -= std::exp(-s.below[i]*scale);
            if (r < 0) { s.token = s.ids[i]; break; }
        }
    }
    return s.token;
}

float common_draft_pick::expected(int place) const {
    if (!on() || place < 0 || place >= n_places) return 1.0f;
    const place_state & s = state[place];
    const bin_state   & b = (*now)[s.bin];
    if (b.n < k_least) return s.top;
    return std::min(1.0f, std::max(0.0f, s.top + (float) ((b.kept[s.way] - b.top)/b.n)));
}

// p, and q_of_p for the way of this place; what each way keeps
void common_draft_pick::compare(const place_state & s, const llama_token_data_array & candidates) {
    const size_t n = candidates.size, n_ids = s.ids.size();
    p.resize(n);
    q_of_p.assign(n, 0.0f);
    float largest = candidates.data[0].logit;
    for (size_t j = 1; j < n; ++j) largest = std::max(largest, candidates.data[j].logit);
    double sum = 0;
    for (size_t j = 0; j < n; ++j) sum += p[j] = std::exp(candidates.data[j].logit - largest);

    // the drafter's probabilities of its candidates, for each way
    std::vector<float> q(n_ids*k_ways, 0.0f);
    for (int w = 1; w < k_ways; ++w) {
        const float scale = 1.0f/(temp*k_factor[w]);
        double all = 0;
        for (size_t i = 0; i < n_ids; ++i) all += q[i*k_ways + w] = std::exp(-s.below[i]*scale);
        for (size_t i = 0; i < n_ids; ++i) q[i*k_ways + w] = (float) (q[i*k_ways + w]/all);
    }
    // place of an id among the drafter's: most of the model's candidates are not there if there are many
    std::vector<std::pair<llama_token, int>> where(n_ids);
    for (size_t i = 0; i < n_ids; ++i) where[i] = { s.ids[i], (int) i };
    std::sort(where.begin(), where.end());
    uint64_t seen[16] = {};
    for (const llama_token id : s.ids) seen[(id >> 6) & 15] |= (uint64_t) 1 << (id & 63);

    std::fill(kept, kept + k_ways, 0.0);
    for (size_t j = 0; j < n; ++j) {
        p[j] = (float) (p[j]/sum);
        const llama_token id = candidates.data[j].id;
        if (!(seen[(id >> 6) & 15] >> (id & 63) & 1)) continue;
        const auto at = std::lower_bound(where.begin(), where.end(), std::make_pair(id, 0));
        if (at == where.end() || at->first != id) continue;
        if (at->second == 0) kept[0] = p[j];
        for (int w = 1; w < k_ways; ++w) kept[w] += std::min(p[j], q[at->second*k_ways + w]);
        q_of_p[j] = s.way > 0 ? q[at->second*k_ways + s.way] : 0.0f;
    }
}

void common_draft_pick::learn(const place_state & s) {
    bin_state & b = (*now)[s.bin];
    if (b.n >= k_keep) {
        b.n *= 0.5; b.top *= 0.5;
        for (double & k : b.kept) k *= 0.5;
    }
    b.n   += 1;
    b.top += s.top;
    for (int w = 0; w < k_ways; ++w) b.kept[w] += kept[w];
}

void common_draft_pick::observe(int place, const llama_token_data_array & candidates) {
    if (!on() || place < 0 || place >= n_places || candidates.size < 1) return;
    compare(state[place], candidates);
    learn(state[place]);
}

llama_token common_draft_pick::accept(int place, const llama_token_data_array & candidates, llama_token drawn, std::mt19937 & verifier) {
    if (!on() || place < 0 || place >= n_places || candidates.size < 1) return drawn;
    const place_state & s = state[place];
    compare(s, candidates);
    learn(s);
    ++n_checked;
    sum_most_likely += kept[0];
    sum_picked      += kept[s.way];
    if (s.way == 0) return drawn;   // it is the proposed one as often as the model says

    for (size_t j = 0; j < candidates.size; ++j) {
        if (candidates.data[j].id != s.token) continue;
        if (draw01(verifier)*q_of_p[j] < p[j]) return s.token;
        break;
    }
    // what the model has more than the drafter
    double more = 0;
    for (size_t j = 0; j < candidates.size; ++j) more += std::max(0.0f, p[j] - q_of_p[j]);
    if (!(more > 0)) return drawn;
    double r = draw01(verifier)*more;
    llama_token last = drawn;
    for (size_t j = 0; j < candidates.size; ++j) {
        const float d = p[j] - q_of_p[j];
        if (d <= 0) continue;
        last = candidates.data[j].id;
        r -= d;
        if (r < 0) break;
    }
    return last;
}

std::string common_draft_pick::summary() const {
    if (n_checked == 0) return "";
    char line[200];
    snprintf(line, sizeof(line), "%lld proposed tokens checked above temperature 0: %.1f%% kept with the most likely one each time, %.1f%% as proposed",
        (long long) n_checked, 100*kept_most_likely(), 100*kept_as_picked());
    return line;
}
