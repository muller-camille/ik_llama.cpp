// GET /progress (examples/server/server-progress.h): what the answer says as a request goes through a slot,
// from publications made the way the main loop of the server makes them. No model is needed.

#include "../examples/server/server-progress.h"

#include <cstdio>
#include <string>
#include <vector>

static int n_fail = 0, n_checks = 0;

static void check(bool ok, const char * what) {
    ++n_checks;
    if (!ok) ++n_fail;
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
}

int main() {
    using json = nlohmann::ordered_json;
    // wall clock and monotonic clock, in step
    const int64_t wall0 = 1796300000000; // ms
    const int64_t mono0 = 5000000;       // us
    auto wall = [&](int64_t dt_ms) { return wall0 + dt_ms; };
    auto mono = [&](int64_t dt_ms) { return mono0 + dt_ms * 1000; };

    std::vector<server_progress_slot> slots(1);
    slots[0].id = 0;
    server_progress_facts f;

    // the server starts: one idle slot
    server_progress_step(slots[0], f, wall(0), mono(0));
    json j = server_progress_json(slots, wall(10), mono(10), 131072, 0);
    check(j["slots"].size() == 1 && j["slots"][0]["state"] == "idle" && j["slots"][0]["started_ms"].is_null() &&
          j["slots"][0]["last"].is_null() && j["n_ctx"] == 131072 && j["now_ms"] == wall(10),
          "an idle slot: no request, no previous one");

    // a request enters the slot (not tokenized yet)
    f.running = true; f.id_task = 7;
    server_progress_step(slots[0], f, wall(1000), mono(1000));
    j = server_progress_json(slots, wall(1000), mono(1000), 131072, 1);
    check(j["slots"][0]["state"] == "reading" && j["slots"][0]["started_ms"] == wall(1000) && j["queued_requests"] == 1 &&
          j["slots"][0]["prompt"]["tokens_per_second"].is_null() && j["slots"][0]["prompt"]["eta_ms"].is_null(),
          "a request enters: reading, started now, no rate yet");

    // its prompt: 118000 tokens, 2000 from the cache, reading started at 1.2 s
    f.n_prompt = 118000; f.n_cached = 2000; f.n_processed = 0; f.t_reading_us = mono(1200);
    server_progress_step(slots[0], f, wall(1300), mono(1300));
    // after 30 batches of 2048 tokens, 160 s later
    f.n_processed = 61440;
    server_progress_step(slots[0], f, wall(161200), mono(161200));
    j = server_progress_json(slots, wall(161200), mono(161200), 131072, 0);
    const json & p = j["slots"][0]["prompt"];
    // 61440 tokens in 160 s = 384 tokens/s; 54560 left = 142083 ms
    check(p["total_tokens"] == 118000 && p["cached_tokens"] == 2000 && p["processed_tokens"] == 61440,
          "the counts are those published");
    check(p["tokens_per_second"] == 384.0, "the rate is the tokens read over the time since the reading started");
    check(p["eta_ms"] == 142083, "the time left is what remains at that rate");
    check(j["slots"][0]["started_ms"] == wall(1000), "the start does not move");
    // asked 3 s later, between two batches: the time left goes down, the counts do not move
    j = server_progress_json(slots, wall(164200), mono(164200), 131072, 0);
    check(j["slots"][0]["prompt"]["eta_ms"] == 139083 && j["slots"][0]["prompt"]["processed_tokens"] == 61440 &&
          j["slots"][0]["updated_ms"] == wall(161200),
          "between two batches the time left counts down from the last publication");

    // the prompt is read at 310 s: the first token
    f.n_processed = 116000; f.n_decoded = 1; f.t_first_token_us = mono(310000);
    server_progress_step(slots[0], f, wall(310000), mono(310000));
    j = server_progress_json(slots, wall(310000), mono(310000), 131072, 0);
    check(j["slots"][0]["state"] == "writing" && j["slots"][0]["output"]["first_token_ms"] == wall(310000) &&
          j["slots"][0]["prompt"]["eta_ms"].is_null() && j["slots"][0]["output"]["tokens_per_second"].is_null(),
          "the first token: writing, no time left to read, no output rate on one token");
    // 1001 tokens 40 s later
    f.n_decoded = 1001;
    server_progress_step(slots[0], f, wall(350000), mono(350000));
    j = server_progress_json(slots, wall(350000), mono(350000), 131072, 0);
    check(j["slots"][0]["output"]["tokens"] == 1001 && j["slots"][0]["output"]["tokens_per_second"] == 25.0,
          "the output rate counts the tokens after the first one");
    check(j["slots"][0]["prompt"]["tokens_per_second"] == 375.6,
          "the reading rate stays that of the whole reading (116000 tokens in 308.8 s)");

    // the request ends on its end-of-text token, still in the slot
    f.running = false; f.n_decoded = 1500; f.stop = "eos";
    server_progress_step(slots[0], f, wall(370000), mono(370000));
    j = server_progress_json(slots, wall(370000), mono(370000), 131072, 0);
    const json & l = j["slots"][0]["last"];
    check(j["slots"][0]["state"] == "idle" && j["slots"][0]["started_ms"].is_null() && j["slots"][0]["prompt"]["total_tokens"].is_null(),
          "the request ends: the slot is idle and shows no counts");
    check(l["ended_ms"] == wall(370000) && l["prompt_tokens"] == 118000 && l["cached_tokens"] == 2000 &&
          l["reading_ms"] == 308800 && l["output_tokens"] == 1500 && l["stop"] == "eos",
          "the request that ended is the last one, with its final counts and how it ended");

    // a new request is cancelled while its prompt is read
    server_progress_facts g;
    g.running = true; g.id_task = 9; g.n_prompt = 5000; g.n_cached = 0; g.t_reading_us = mono(400000);
    server_progress_step(slots[0], g, wall(400000), mono(400000));
    g.n_processed = 2048;
    server_progress_step(slots[0], g, wall(405000), mono(405000));
    g.running = false; g.stop = "aborted";
    server_progress_step(slots[0], g, wall(406000), mono(406000));
    j = server_progress_json(slots, wall(406000), mono(406000), 131072, 0);
    check(j["slots"][0]["last"]["stop"] == "aborted" && j["slots"][0]["last"]["reading_ms"] == 6000 &&
          j["slots"][0]["last"]["output_tokens"] == 0,
          "a request stopped while reading: aborted, read for as long as it ran");

    // a request whose slot was taken by the next one before a publication: ended with what was last published
    server_progress_facts h;
    h.running = true; h.id_task = 11; h.n_prompt = 300; h.t_reading_us = mono(500000); h.n_processed = 300; h.n_decoded = 20; h.t_first_token_us = mono(501000);
    server_progress_step(slots[0], h, wall(502000), mono(502000));
    server_progress_facts k;
    k.running = true; k.id_task = 12;
    server_progress_step(slots[0], k, wall(503000), mono(503000));
    j = server_progress_json(slots, wall(503000), mono(503000), 131072, 0);
    check(j["slots"][0]["last"]["prompt_tokens"] == 300 && j["slots"][0]["last"]["output_tokens"] == 20 &&
          j["slots"][0]["last"]["stop"] == "aborted" && j["slots"][0]["started_ms"] == wall(503000) &&
          j["slots"][0]["state"] == "reading",
          "a request replaced before a publication: its last published counts, and the new one starts");

    // the X-Request-Id of a request: shown with the slot that holds it, then with the request that ended
    check(server_progress_request_id("dsh-summary_0042") == "dsh-summary_0042" &&
          server_progress_request_id(std::string(64, 'a')) == std::string(64, 'a'),
          "an id of 1 to 64 characters of [A-Za-z0-9_-] is kept");
    check(server_progress_request_id("").empty() && server_progress_request_id(std::string(65, 'a')).empty() &&
          server_progress_request_id("a b").empty() && server_progress_request_id("x\"}").empty() &&
          server_progress_request_id("caf\xc3\xa9").empty(),
          "an empty, longer or other id is left out");
    j = server_progress_json(slots, wall(503000), mono(503000), 131072, 0);
    check(j["slots"][0]["request_id"].is_null(), "a request sent without the header has no id");
    server_progress_facts r;
    r.running = true; r.id_task = 13; r.request_id = server_progress_request_id("dsh-7");
    server_progress_step(slots[0], r, wall(504000), mono(504000));
    j = server_progress_json(slots, wall(504000), mono(504000), 131072, 0);
    check(j["slots"][0]["request_id"] == "dsh-7" && j["slots"][0]["last"]["request_id"].is_null(),
          "a request sent with the header: its id with the slot, the previous one without");
    r.running = false; r.stop = "eos";
    server_progress_step(slots[0], r, wall(505000), mono(505000));
    j = server_progress_json(slots, wall(505000), mono(505000), 131072, 0);
    check(j["slots"][0]["request_id"].is_null() && j["slots"][0]["last"]["request_id"] == "dsh-7",
          "when it ends: the idle slot has no id, the last request has it");
    server_progress_facts q;
    q.running = true; q.id_task = 14; q.request_id = server_progress_request_id("bad id");
    server_progress_step(slots[0], q, wall(506000), mono(506000));
    j = server_progress_json(slots, wall(506000), mono(506000), 131072, 0);
    check(j["slots"][0]["request_id"].is_null() && j["slots"][0]["last"]["request_id"] == "dsh-7",
          "a request whose header was left out shows no id");

    // nothing of the text of a request can be in the answer: only these keys
    const std::string dumped = j.dump();
    check(dumped.find("\"content\"") == std::string::npos && dumped.find("\"prompt\":{\"total_tokens\"") != std::string::npos,
          "the answer holds counts and times only");

    printf("%d of %d checks failed\n", n_fail, n_checks);
    return n_fail ? 1 : 0;
}
