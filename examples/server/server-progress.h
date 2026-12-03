#pragma once

// How far the requests of the server have got, for GET /progress.
//
// The main loop of the server publishes, after each task it handles and each pass over the slots (one batch of a
// prompt, or one step of generation), what it knows of each slot: server_progress_step() keeps that in a
// server_progress_slot. An HTTP thread reads those under a lock and makes the answer with server_progress_json(),
// without waiting for the main loop: the answer is the state of the last batch, and while a prompt is read the
// counts move by one batch at a time. Counts and times only, never any text of a request.

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

// What the main loop knows of a slot at one moment. Times are those of ggml_time_us() (monotonic), 0 when not
// reached yet.
struct server_progress_facts {
    bool    running     = false; // the slot holds a request: reading its prompt, or writing
    int     id_task     = -1;
    int32_t n_prompt    = 0;     // tokens of the prompt, 0 while it is not tokenized yet
    int32_t n_cached    = 0;     // of those, taken from the slot or the prompt cache (checkpoint restores included)
    int32_t n_processed = 0;     // read so far, the cached ones not counted
    int32_t n_decoded   = 0;     // tokens generated, reasoning included
    int64_t t_reading_us     = 0; // when the reading of the prompt started
    int64_t t_first_token_us = 0; // when the first token was generated
    // when not running: how the last request ended ("eos", "word", "limit", "context", "error" or "aborted")
    const char * stop = "aborted";
    // the X-Request-Id its client gave the request, or empty
    std::string request_id;
};

// the slot's request before the one it holds, or the last one
struct server_progress_last {
    bool        valid         = false;
    int64_t     ended_ms      = 0;  // wall clock
    int32_t     prompt_tokens = 0;
    int32_t     cached_tokens = 0;
    int64_t     reading_ms    = -1; // -1: not known
    int32_t     output_tokens = 0;
    std::string stop;
    std::string request_id;
};

struct server_progress_slot {
    int                   id         = 0;
    int64_t               started_ms = 0; // wall clock, when the running request entered the slot
    server_progress_facts facts;          // as of the last publication
    int64_t               t_published_us = 0;
    double                prompt_rate    = 0; // tokens/s read, as of the last publication (0: not known)
    double                output_rate    = 0; // tokens/s generated, idem
    server_progress_last  last;
};

// The slot as it was, what the main loop knows now: the slot as it is now. now_ms is the wall clock in ms, now_us
// the time of ggml_time_us().
inline void server_progress_step(server_progress_slot & s, const server_progress_facts & f, int64_t now_ms, int64_t now_us) {
    const server_progress_facts & was = s.facts;
    const bool ended   = was.running && (!f.running || f.id_task != was.id_task);
    const bool started = f.running && (!was.running || f.id_task != was.id_task);
    if (ended) {
        // the counts of the request that ended: those of now if the slot still has them, else those last published
        const bool same = f.id_task == was.id_task && !f.running;
        const server_progress_facts & e = same ? f : was;
        server_progress_last & l = s.last;
        l.valid         = true;
        l.ended_ms      = now_ms;
        l.prompt_tokens = e.n_prompt;
        l.cached_tokens = e.n_cached;
        l.output_tokens = e.n_decoded;
        if (e.t_reading_us > 0) {
            const int64_t t_end = e.t_first_token_us > 0 ? e.t_first_token_us : now_us;
            l.reading_ms = std::max<int64_t>(0, (t_end - e.t_reading_us) / 1000);
        } else {
            l.reading_ms = -1;
        }
        l.stop = same && f.stop ? f.stop : "aborted";
        l.request_id = e.request_id;
    }
    if (started) {
        s.started_ms = now_ms;
    }
    s.facts = f;
    if (!f.running) {
        s.facts.id_task = -1;
        s.facts.request_id.clear();
    }
    s.t_published_us = now_us;
    // the rates over this request so far
    s.prompt_rate = 0;
    if (f.running && f.t_reading_us > 0 && f.n_processed > 0) {
        const int64_t t_end = f.t_first_token_us > 0 ? f.t_first_token_us : now_us;
        if (t_end > f.t_reading_us) {
            s.prompt_rate = f.n_processed * 1e6 / (double) (t_end - f.t_reading_us);
        }
    }
    s.output_rate = 0;
    if (f.running && f.t_first_token_us > 0 && f.n_decoded > 1 && now_us > f.t_first_token_us) {
        // the first token comes with the end of the reading: the rate is that of the tokens after it
        s.output_rate = (f.n_decoded - 1) * 1e6 / (double) (now_us - f.t_first_token_us);
    }
}

// The X-Request-Id a client gives its request: 1 to 64 characters of [A-Za-z0-9_-]. Anything else is left out (empty),
// so that what /progress shows is never more than an opaque token.
inline std::string server_progress_request_id(const std::string & header) {
    if (header.empty() || header.size() > 64) {
        return std::string();
    }
    for (const char c : header) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
        if (!ok) {
            return std::string();
        }
    }
    return header;
}

// wall clock ms of a ggml_time_us() time, by the gap to now
inline int64_t server_progress_wall_ms(int64_t t_us, int64_t now_ms, int64_t now_us) {
    return now_ms - (now_us - t_us) / 1000;
}

inline nlohmann::ordered_json server_progress_json(const std::vector<server_progress_slot> & slots, int64_t now_ms, int64_t now_us,
                                                   int64_t n_ctx, size_t n_queued) {
    using json = nlohmann::ordered_json;
    json out_slots = json::array();
    for (const auto & s : slots) {
        const server_progress_facts & f = s.facts;
        const char * state = !f.running ? "idle" : f.n_decoded > 0 ? "writing" : "reading";
        json prompt = {
            { "total_tokens",      f.running ? json(f.n_prompt)    : json(nullptr) },
            { "cached_tokens",     f.running ? json(f.n_cached)    : json(nullptr) },
            { "processed_tokens",  f.running ? json(f.n_processed) : json(nullptr) },
            { "tokens_per_second", s.prompt_rate > 0 ? json(std::round(s.prompt_rate * 10) / 10) : json(nullptr) },
            { "eta_ms",            nullptr },
        };
        // the time left to read the prompt, at the rate so far, from the last publication on
        if (f.running && f.n_decoded == 0 && s.prompt_rate > 0 && f.n_prompt > 0) {
            const int64_t left = std::max<int64_t>(0, (int64_t) f.n_prompt - f.n_cached - f.n_processed);
            const int64_t eta  = (int64_t) (left / s.prompt_rate * 1000) - (now_us - s.t_published_us) / 1000;
            prompt["eta_ms"] = std::max<int64_t>(0, eta);
        }
        json output = {
            { "first_token_ms",    f.running && f.t_first_token_us > 0 ? json(server_progress_wall_ms(f.t_first_token_us, now_ms, now_us)) : json(nullptr) },
            { "tokens",            f.running ? json(f.n_decoded) : json(nullptr) },
            { "tokens_per_second", s.output_rate > 0 ? json(std::round(s.output_rate * 10) / 10) : json(nullptr) },
        };
        json last = nullptr;
        if (s.last.valid) {
            last = {
                { "ended_ms",      s.last.ended_ms },
                { "prompt_tokens", s.last.prompt_tokens },
                { "cached_tokens", s.last.cached_tokens },
                { "reading_ms",    s.last.reading_ms >= 0 ? json(s.last.reading_ms) : json(nullptr) },
                { "output_tokens", s.last.output_tokens },
                { "stop",          s.last.stop },
                { "request_id",    s.last.request_id.empty() ? json(nullptr) : json(s.last.request_id) },
            };
        }
        out_slots.push_back({
            { "id",            s.id },
            { "state",         state },
            { "request_id",    f.running && !f.request_id.empty() ? json(f.request_id) : json(nullptr) },
            { "started_ms",    f.running ? json(s.started_ms) : json(nullptr) },
            { "updated_ms",    s.t_published_us > 0 ? json(server_progress_wall_ms(s.t_published_us, now_ms, now_us)) : json(nullptr) },
            { "prompt",        prompt },
            { "output",        output },
            { "last",          last },
        });
    }
    return json{
        { "now_ms",          now_ms },
        { "n_ctx",           n_ctx },
        { "queued_requests", n_queued },
        { "slots",           out_slots },
    };
}
