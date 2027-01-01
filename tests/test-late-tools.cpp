// Tools that a client adds during a conversation (--late-tools, examples/server/server-late-tools.h): with the templates of
// DeepSeek-V4.1, the prompt of each request goes on from the prompt and the answer of the one before, so that nothing is
// read again, every tool is declared once, and the model may call all of them. The later ones are declared as DeepSeek's
// recipe does it. No model needed.

#include "chat.h"
#include "../examples/server/server-late-tools.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static int n_fail = 0, n_checks = 0;

static bool check(bool ok, const std::string & what) {
    ++n_checks;
    if (!ok && ++n_fail <= 20) {
        printf("FAILED: %s\n", what.c_str());
    }
    return ok;
}

static std::string read_file(const std::string & path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

static size_t count(const std::string & text, const std::string & part) {
    size_t n = 0;
    for (size_t pos = text.find(part); pos != std::string::npos; pos = text.find(part, pos + part.size())) ++n;
    return n;
}

static common_chat_tool tool(const std::string & name, const std::string & description = "") {
    common_chat_tool t;
    t.name        = name;
    t.description = description.empty() ? "What " + name + " does" : description;
    t.parameters  = R"({"type":"object","properties":{"path":{"type":"string"}},"required":["path"]})";
    return t;
}

static common_chat_msg message(const std::string & role, const std::string & content) {
    common_chat_msg m;
    m.role    = role;
    m.content = content;
    return m;
}

static std::string declared(const common_chat_tool & t) { return "\"name\": \"" + t.name + "\""; }

using messages_t = std::vector<common_chat_msg>;
using tools_t    = std::vector<common_chat_tool>;

static common_chat_params render(const common_chat_templates * tmpls, const messages_t & messages, const tools_t & tools,
        const std::optional<common_chat_tools_layout> & layout) {
    common_chat_templates_inputs inputs;
    inputs.messages            = messages;
    inputs.tools               = tools;
    inputs.tools_layout        = layout;
    inputs.reasoning_format    = COMMON_REASONING_FORMAT_DEEPSEEK;
    inputs.parallel_tool_calls = true;
    return common_chat_templates_apply(tmpls, inputs);
}

static std::string describe(const server_late_tools::placed & p) {
    if (!p.layout) return "all at the beginning";
    std::string s = std::to_string(p.layout->first.size()) + " first";
    for (const auto & l : p.layout->later) s += ", " + std::to_string(l.tools.size()) + " at " + std::to_string(l.at);
    return s;
}

// A conversation as the server has it: the prompt of the last request and the answer to it, as text
struct talk {
    const common_chat_templates * tmpls;
    server_late_tools * memory;
    std::mt19937 & rng;
    messages_t messages;
    std::string held; // what was read and written
    int n_turns = 0;

    std::string text(size_t size) {
        std::string s = "t" + std::to_string(rng()) + " ";
        while (s.size() < size) s += std::to_string(rng()%100000) + (rng()%9 ? " " : "\n");
        s += ".";
        return s;
    }
    void user(size_t size) { messages.push_back(message("user", text(size))); }

    // The request is sent; true if its prompt goes on from what the server holds
    bool send(const tools_t & tools, server_late_tools::placed & placed, std::string & prompt) {
        placed = memory->place(messages, tools);
        prompt = render(tmpls, messages, tools, placed.layout).prompt;
        for (const auto & t : tools) check(count(prompt, declared(t)) == 1, t.name + " is declared " + std::to_string(count(prompt, declared(t))) + " times, " + describe(placed));
        const bool on = prompt.size() >= held.size() && prompt.compare(0, held.size(), held) == 0;
        held = prompt;
        return on;
    }
    // The answer of the model, which the client sends back: with calls of some of the tools, or only text
    void answer(const tools_t & tools, int n_calls, size_t size, bool with_reasoning = true) {
        auto m = message("assistant", text(size));
        m.reasoning_content = text(50);
        std::string out = m.reasoning_content + "</think>" + m.content;
        if (n_calls > 0) {
            out += "\n\n<｜DSML｜ calls>\n";
            for (int i = 0; i < n_calls; ++i) {
                common_chat_tool_call call;
                call.name      = tools[rng()%tools.size()].name;
                const std::string path = "p" + std::to_string(rng());
                call.arguments = "{\"path\":\"" + path + "\"}";
                call.id        = "call_" + std::to_string(rng());
                m.tool_calls.push_back(call);
                out += (i ? "\n" : "") + std::string("<｜DSML｜ invoke name=\"") + call.name + "\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">" + path +
                    "</｜DSML｜ parameter>\n</｜DSML｜ invoke>";
            }
            out += "\n</｜DSML｜ calls>";
        }
        held += out + "<｜end▁of▁sentence｜>";
        if (!with_reasoning) m.reasoning_content.clear();
        messages.push_back(m);
        for (const auto & call : m.tool_calls) {
            auto r = message("tool", text(size));
            r.tool_call_id = call.id;
            messages.push_back(r);
        }
        ++n_turns;
    }
};

static size_t place_of(const std::string & prompt, const common_chat_tool & t) { return prompt.find(declared(t)); }

static void test_story(const common_chat_templates * tmpls, const std::string & name) {
    std::mt19937 rng(1);
    server_late_tools memory;
    server_late_tools::placed placed;
    std::string prompt;
    talk t{ tmpls, &memory, rng, {}, {} };
    const tools_t start = { tool("read"), tool("edit") };
    t.messages = { message("system", "You help.") };
    t.user(40000);
    check(t.send(start, placed, prompt) && !placed.layout && placed.added.empty(), name + ": the first request is as usual");
    check(prompt == render(tmpls, t.messages, start, std::nullopt).prompt, name + ": the first prompt");
    t.answer(start, 2, 300);
    check(t.send(start, placed, prompt) && !placed.layout, name + ": after results of tools");

    // a tool that comes with new results: declared after them
    t.answer(start, 2, 300);
    tools_t more = { tool("convert"), tool("read"), tool("edit") }; // first in the list, as the client sorts them
    check(t.send(more, placed, prompt), name + ": a tool comes after results: what was read stays");
    check(placed.added == std::vector<std::string>{ "convert" } && placed.at == t.messages.size(), name + ": it is the one that is added, at the end");
    check(place_of(prompt, tool("convert")) > prompt.find(t.messages.back().content), name + ": it is declared after the results");
    const auto params = render(tmpls, t.messages, more, placed.layout);
    for (const auto & a : more) check(params.grammar.find(a.name) != std::string::npos, name + ": the grammar lets " + a.name + " through");
    check(params.prompt.size() > 20 && params.prompt.compare(params.prompt.size() - 7, 7, "<think>") == 0, name + ": the prompt ends with the turn of the model");

    // as DeepSeek's recipe writes it, in the same words as a list at the beginning
    {
        const std::string all = render(tmpls, { message("user", "-") }, { tool("convert") }, std::nullopt).prompt;
        const size_t from = all.find("{\"name\": \"convert\""), to = all.find("\n\nYou MUST strictly follow");
        check(from != std::string::npos && to != std::string::npos && prompt.find("</tool_result><｜System｜>\n\n### Updated Tool Schemas\n\n" +
            all.substr(from, to - from) + "<｜Assistant｜><think>") != std::string::npos, name + ": the words of the later list");
        check(count(prompt, "## Tools") == 1, name + ": the instructions once");
    }

    // the conversation cut one message before that place: it is not declared there, where it would come after the end
    {
        const messages_t cut(t.messages.begin(), t.messages.end() - 1);
        const auto seen = memory.place(cut, more, /* remember = */ false);
        check(seen.added == std::vector<std::string>{ "convert" } && seen.layout && seen.layout->later.size() == 1 && seen.layout->later[0].at == cut.size(),
            name + ": the conversation cut before the place, " + describe(seen));
    }

    // and again without news, then one that comes with a message of the user: declared before it
    t.answer(more, 0, 300);
    t.user(200);
    check(t.send(more, placed, prompt) && placed.added.empty() && placed.layout && placed.layout->later.size() == 1, name + ": the next request has it where it was");
    t.answer(more, 0, 300);
    t.user(200);
    tools_t even_more = { tool("read"), tool("search"), tool("convert"), tool("edit"), tool("draw") }; // in another order too
    check(t.send(even_more, placed, prompt), name + ": two tools come with a message: what was read stays");
    check(placed.added.size() == 2 && placed.at == t.messages.size() - 1, name + ": they are added before the message");
    check(place_of(prompt, tool("draw")) < prompt.find(t.messages.back().content) &&
          place_of(prompt, tool("draw")) > prompt.find(t.messages[t.messages.size() - 2].content), name + ": declared between the answer and the message");

    // two messages of the user at once: before both, which the template writes as one
    {
        auto asked = t.messages;
        asked.push_back(message("assistant", "done"));
        asked.push_back(message("user", "more"));
        asked.push_back(message("user", "and more"));
        auto with = even_more;
        with.push_back(tool("other"));
        const auto seen = memory.place(asked, with, /* remember = */ false);
        check(seen.added.size() == 1 && seen.at == asked.size() - 2, name + ": before both new messages, " + describe(seen));
    }

    // only looked at: nothing is remembered
    {
        auto asked = t.messages;
        asked.push_back(message("assistant", "done"));
        asked.push_back(message("user", "more"));
        auto with = even_more;
        with.push_back(tool("other"));
        const auto seen = memory.place(asked, with, /* remember = */ false);
        check(seen.added == std::vector<std::string>{ "other" } && memory.place(asked, with, false).added.size() == 1, name + ": a look changes nothing");
    }

    // the last message is changed: the tools added before it stay
    t.messages.back().content = "Something else";
    placed = memory.place(t.messages, even_more);
    check(placed.layout && placed.layout->later.size() == 2 && placed.layout->later[1].at == t.messages.size() - 1, name + ": the last message edited, " + describe(placed));
    t.held = render(tmpls, t.messages, even_more, placed.layout).prompt;

    // one that was added goes: as before up to where it was added
    t.answer(more, 0, 300);
    t.user(200);
    tools_t fewer = { tool("convert"), tool("read"), tool("edit"), tool("draw") }; // no search
    const std::string before = t.held;
    check(!t.send(fewer, placed, prompt), name + ": a tool declared later is gone");
    check(placed.gone == std::vector<std::string>{ "search" } && placed.layout && placed.layout->later[0].tools[0].name == "convert", name + ": gone, " + describe(placed));
    size_t same = 0;
    while (same < std::min(before.size(), prompt.size()) && before[same] == prompt[same]) ++same;
    check(same > place_of(prompt, tool("convert")) && same > before.size()/2, name + ": the same up to the place where it was declared");

    // one of the beginning changes: everything at the beginning again
    t.answer(more, 0, 300);
    t.user(200);
    tools_t changed = { tool("convert"), tool("read", "Another text"), tool("edit"), tool("draw") };
    check(!t.send(changed, placed, prompt) && !placed.layout && placed.gone == std::vector<std::string>{ "read" }, name + ": a tool of the beginning changed, " + describe(placed));
    check(prompt == render(tmpls, t.messages, changed, std::nullopt).prompt, name + ": the prompt is then the usual one");
    t.answer(changed, 1, 300);
    check(t.send(changed, placed, prompt) && !placed.layout && placed.gone.empty(), name + ": and it goes on from there");

    // the tools come in another order: nothing to read again
    t.answer(changed, 1, 300);
    tools_t turned(changed.rbegin(), changed.rend());
    check(t.send(turned, placed, prompt) && placed.added.empty(), name + ": another order of the same tools");

    // a new conversation with the same system prompt gets all of its tools at the beginning, in its order
    talk u{ tmpls, &memory, rng, { message("system", "You help.") }, {} };
    u.user(40000);
    u.send(even_more, placed, prompt);
    check(!placed.layout && placed.gone.empty() && prompt == render(tmpls, u.messages, even_more, std::nullopt).prompt, name + ": a new conversation is as usual, " + describe(placed));
    // also with the same tools in another order
    {
        messages_t other = { message("system", "You help."), message("user", u.text(30000)) };
        tools_t order(even_more.rbegin(), even_more.rend());
        check(!memory.place(other, order, false).layout, name + ": a new conversation has its tools in its order");
    }
    // a short one is not worth it
    talk s{ tmpls, &memory, rng, { message("system", "You help.") }, {} };
    s.user(100);
    s.send(start, placed, prompt);
    s.answer(start, 0, 100);
    s.user(100);
    check(!s.send(more, placed, prompt) && !placed.layout && placed.gone.empty(), name + ": a short conversation has them at the beginning, " + describe(placed));
    // one that began without tools: they come with their instructions, at the beginning
    talk w{ tmpls, &memory, rng, { message("system", "You help.") }, {} };
    w.user(40000);
    w.send({}, placed, prompt);
    w.answer({}, 0, 100);
    w.user(100);
    w.send(start, placed, prompt);
    check(!placed.layout && count(prompt, "## Tools") == 1, name + ": a conversation that began without tools, " + describe(placed));
    // an answer that is to be gone on with: as usual
    t.messages.push_back(message("assistant", "And so"));
    auto last = changed;
    last.push_back(tool("late"));
    check(memory.place(t.messages, last, false).added.empty(), name + ": nothing is declared after an answer that goes on");
}

// Conversations that go on in turns, with tools that come at any time, servers that stop, clients that leave out the
// reasoning, text in blocks: whatever happens, as long as tools are only added, nothing is read again.
static void test_random(const common_chat_templates * tmpls, const std::string & name, uint32_t seed, const std::string & dir, int & n_added, int & n_restarts) {
    std::mt19937 rng(seed);
    const auto rnd = [&] (int a, int b) { return a + (int) (rng()%(uint32_t) (b - a + 1)); };
    auto memory = std::make_unique<server_late_tools>(dir);
    std::vector<talk> talks;
    std::vector<tools_t> tools;
    const int n_talks = rnd(1, 4);
    for (int i = 0; i < n_talks; ++i) {
        talks.push_back({ tmpls, memory.get(), rng, {}, {} });
        if (rnd(0, 4)) talks.back().messages.push_back(message("system", rnd(0, 1) ? "You help." : "You work."));
        talks.back().user(20000);
        tools.emplace_back();
        for (int k = rnd(1, 4); k > 0; --k) tools.back().push_back(tool("t" + std::to_string(i) + "_" + std::to_string(k)));
    }
    int n_tool = 100;
    for (int step = 0; step < 14; ++step) {
        const int i = rnd(0, n_talks - 1);
        talk & t = talks[i];
        const bool first = t.held.empty();
        int n_new = 0;
        if (!first) {
            t.answer(tools[i], rnd(0, 3), 200);
            if (t.messages.back().role == "assistant" || rnd(0, 3) == 0) {
                for (int k = rnd(1, 2); k > 0; --k) t.user(100);
            }
            if (rnd(0, 1)) {
                for (n_new = rnd(1, 3); n_tool > 0 && n_new > 0; --n_new) {
                    tools[i].insert(tools[i].begin() + rnd(0, (int) tools[i].size()), tool("n" + std::to_string(n_tool++)));
                    ++n_added;
                }
            }
            if (rnd(0, 2) == 0) std::shuffle(tools[i].begin(), tools[i].end(), rng);
            if (rnd(0, 4) == 0) { // the same text, in blocks
                for (auto & m : t.messages) {
                    if (m.role == "user" && !m.content.empty()) {
                        m.content_parts = { { "text", m.content } };
                        m.content.clear();
                    }
                }
            }
        }
        if (!dir.empty() && rnd(0, 3) == 0) {
            memory = std::make_unique<server_late_tools>(dir);
            for (auto & other : talks) other.memory = memory.get();
            ++n_restarts;
        }
        server_late_tools::placed placed;
        std::string prompt;
        if (rnd(0, 3) == 0) memory->place(t.messages, tools[i], /* remember = */ false); // its length is asked first
        const bool on = t.send(tools[i], placed, prompt);
        check(on, name + ": seed " + std::to_string(seed) + ", step " + std::to_string(step) + " reads again, " + describe(placed));
        check(placed.gone.empty(), name + ": nothing is gone");
        if (placed.layout) {
            size_t n = placed.layout->first.size(), last = 1;
            for (const auto & l : placed.layout->later) {
                n += l.tools.size();
                check(l.at >= last && l.at <= t.messages.size(), name + ": the places are in order");
                check(l.at == t.messages.size() || t.messages[l.at].role != "tool", name + ": no list between a call and its results");
                last = l.at;
            }
            check(n == tools[i].size(), name + ": all the tools, once");
        }
    }
}

// what is kept is limited, and so are the files
static void test_limit(const std::string & dir) {
    const auto n_files = [&] {
        size_t n = 0;
        for (const auto & e : std::filesystem::directory_iterator(dir)) n += e.path().filename().string().rfind("late-tools-", 0) == 0;
        return n;
    };
    for (const auto & e : std::filesystem::directory_iterator(dir)) std::filesystem::remove(e.path());
    {
        server_late_tools memory(dir, 100, 5);
        for (int i = 0; i < 12; ++i) {
            memory.place({ message("user", std::string(200, 'a') + std::to_string(i)) }, { tool("x") });
            memory.place({ message("user", std::string(200, 'z')) }, { tool("x") }); // one that is used all the time
        }
        check(memory.size() == 5 && n_files() == 5, "5 conversations and files, not " + std::to_string(memory.size()) + " and " + std::to_string(n_files()));
        check(memory.place({ message("user", std::string(200, 'z')), message("assistant", "b"), message("user", "c") }, { tool("x"), tool("y") }, false).added.size() == 1,
            "the one in use is still there");
        check(memory.take_error().empty(), "no error");
    }
    // files that cannot be read are taken away, and only those of this kind
    std::ofstream(dir + "/late-tools-0123456789abcdef.json") << "{ not json";
    std::ofstream(dir + "/late-tools-0123456789abcdee.json") << R"({"version":1,"used":5,"messages":"cbf29ce484222325","first":[],"later":[{"at":7,"tools":[]}]})";
    std::ofstream(dir + "/late-tools-0123456789abcded.json.tmp") << "{";
    std::ofstream(dir + "/p-0123.ikpc") << "a conversation";
    {
        server_late_tools memory(dir, 100, 3);
        check(memory.size() == 3 && n_files() == 3, "the 3 last ones are read back, not " + std::to_string(memory.size()) + ", files " + std::to_string(n_files()));
        check(std::filesystem::exists(dir + "/p-0123.ikpc"), "the files of others stay");
        for (const auto & e : std::filesystem::directory_iterator(dir)) {
            if (e.path().filename().string().rfind("late-tools-", 0) != 0) continue;
            check((std::filesystem::status(e.path()).permissions() & std::filesystem::perms(077)) == std::filesystem::perms::none, "only for the account of the server");
        }
    }
    server_late_tools nowhere(dir + "/not/there", 100);
    nowhere.place({ message("user", std::string(200, 'a')) }, { tool("x") });
    check(nowhere.size() == 1 && !nowhere.take_error().empty() && nowhere.take_error().empty(), "a folder that is not there is said once");
}

int main(int argc, char ** argv) {
    const int n_seeds = argc > 1 ? atoi(argv[1]) : 12;
    const std::string dir = (std::filesystem::temp_directory_path()/("test-late-tools-" + std::to_string(std::random_device{}()))).string();
    std::filesystem::create_directory(dir);
    int n_added = 0, n_restarts = 0, n_templates = 0;
    try {
        for (const char * path : { "models/templates/unsloth-DeepSeek-V4.1-Flash-1017.jinja", "models/templates/deepseek-ai-DeepSeek-V4.1-Flash-1214.jinja",
                                   "models/templates/unsloth-DeepSeek-V4.1-Flash-1214.jinja", "models/templates/deepseek-ai-DeepSeek-V4.1.jinja" }) {
            const std::string name = std::filesystem::path(path).stem().string();
            common_chat_templates_ptr tmpls(common_chat_templates_init(nullptr, read_file(path), "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"));
            if (!check(common_chat_templates_support_late_tools(tmpls.get()), name + ": writes tools in the middle of a conversation")) continue;
            ++n_templates;
            test_story(tmpls.get(), name);
            for (int seed = 0; seed < n_seeds; ++seed) {
                for (const auto & e : std::filesystem::directory_iterator(dir)) std::filesystem::remove(e.path());
                test_random(tmpls.get(), name, seed, seed%3 ? dir : "", n_added, n_restarts);
            }
        }
        // templates that cannot, or that are not DeepSeek's: the option is then refused
        for (const char * path : { "models/templates/deepseek-ai-DeepSeek-V4.jinja", "models/templates/deepseek-ai-DeepSeek-V3.1.jinja", "models/templates/llama-cpp-deepseek-r1.jinja" }) {
            common_chat_templates_ptr tmpls(common_chat_templates_init(nullptr, read_file(path)));
            check(!common_chat_templates_support_late_tools(tmpls.get()), std::string(path) + " cannot");
        }
        test_limit(dir);
    } catch (const std::exception & e) {
        check(false, std::string("exception: ") + e.what());
    }
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    printf("%d templates, %d checks, %d tools added during conversations, %d restarts, %d failed\n", n_templates, n_checks, n_added, n_restarts, n_fail);
    return n_fail ? 1 : 0;
}
