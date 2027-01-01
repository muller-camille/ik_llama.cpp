// Tools that a client adds during a conversation (--late-tools).
//
// A request carries all of its tools, and a template writes them at the beginning of the prompt. So one tool more
// changes the first lines, and a conversation of hundreds of thousands of tokens is read again from there. Here the
// server remembers which tools each conversation began with: those stay at the beginning, and the others are declared
// in a system message of their own where they were added, before the new message of the user or after the new results
// of tools. What was read before stays as it is.
//
// The prompt of a conversation has to come out the same at every request. What is remembered of it is therefore the
// place of each later list, and a hash of the messages up to there: a list is only written where the same messages
// come before it. A tool that is gone or that changed cannot be taken out of what was read: if it is one of the
// beginning, all the tools are written at the beginning, as without this, and if it was declared later, the prompt
// is as before up to that place. A conversation that began without tools gets them at the beginning, where the model is
// told how to call one.
//
// With a directory (that of the saved conversations) each conversation has a small file there, and the prompts are
// still the same after a restart of the server. Nothing here knows the model or its template.

#pragma once

#include "chat.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

class server_late_tools {
public:
    // Bytes of text in the messages that were read: below, a conversation is quickly read again, and the tools are
    // better off at its beginning. 16 kB are some 4,000 tokens.
    static constexpr size_t default_min_text = 16*1024;
    static constexpr size_t default_max_kept = 256;

    struct placed {
        std::optional<common_chat_tools_layout> layout; // none: all the tools at the beginning
        size_t                   at = 0;                // where `added` are declared now, as later_list::at
        std::vector<std::string> added;                 // the tools declared later with this request for the first time
        std::vector<std::string> gone;                  // no longer there, or changed: why what was read cannot stay
    };

    explicit server_late_tools(const std::string & directory = "", size_t min_text = default_min_text, size_t max_kept = default_max_kept)
        : dir(directory), min_text(min_text), max_kept(std::max<size_t>(1, max_kept)) {
        load();
    }

    size_t size() const {
        std::lock_guard<std::mutex> lock(mutex);
        return kept.size();
    }

    // The first time that a file could not be written, why; then, and otherwise, nothing. The conversations are still
    // remembered, until the server stops.
    std::string take_error() {
        std::lock_guard<std::mutex> lock(mutex);
        if (error_text.empty() || error_told) {
            return std::string();
        }
        error_told = true;
        return error_text;
    }

    // Where the tools of a request go. remember: the prompt is going to be read, not only looked at.
    placed place(const std::vector<common_chat_msg> & messages, const std::vector<common_chat_tool> & tools, bool remember = true) {
        std::lock_guard<std::mutex> lock(mutex);

        const size_t n = messages.size();
        std::vector<uint64_t> hashes(1, hash_seed); // [k]: of the k first messages
        std::vector<size_t>   text(1, 0);           // [k]: bytes in them
        hashes.reserve(n + 1);
        text.reserve(n + 1);
        for (const auto & msg : messages) {
            size_t size = 0;
            hashes.push_back(hash_message(hashes.back(), msg, size));
            text.push_back(text.back() + size);
        }
        const list all = make_list(tools);
        const std::unordered_set<uint64_t> have(all.keys.begin(), all.keys.end());
        const auto complete = [&] (const list & l) {
            return std::all_of(l.keys.begin(), l.keys.end(), [&] (uint64_t key) { return have.count(key) > 0; });
        };

        // The conversation that this request goes on with: the one that leaves most of it as it was read
        conversation * best = nullptr;
        size_t best_reach = 0, best_later = 0;
        // ... and what would have been left without the tools that are gone
        const list * gone_from = nullptr;
        size_t gone_reach = 0;
        for (auto & c : kept) {
            const size_t shared = n_shared(c.hashes, hashes);
            if (!complete(c.first)) {
                if (shared > gone_reach) {
                    gone_reach = shared;
                    gone_from  = &c.first;
                }
                continue;
            }
            size_t reach = shared, n_later = 0;
            for (const auto & l : c.later) {
                if (l.at > shared) {
                    break; // after the place where the messages part
                }
                if (!complete(l.tools)) {
                    if (shared > gone_reach) {
                        gone_reach = shared;
                        gone_from  = &l.tools;
                    }
                    reach = l.at;
                    break;
                }
                ++n_later;
            }
            if (!best || reach > best_reach || (reach == best_reach && (n_later > best_later ||
                        (n_later == best_later && c.used > best->used)))) {
                best       = &c;
                best_reach = reach;
                best_later = n_later;
            }
        }

        placed res;
        list              first = all;
        std::vector<later_list> laters;
        bool as_before = false;
        if (best) {
            laters.assign(best->later.begin(), best->later.begin() + best_later);
            std::unordered_set<uint64_t> declared(best->first.keys.begin(), best->first.keys.end());
            for (const auto & l : laters) {
                declared.insert(l.tools.keys.begin(), l.tools.keys.end());
            }
            list missing;
            for (size_t i = 0; i < all.tools.size(); ++i) {
                if (declared.insert(all.keys[i]).second) {
                    missing.tools.push_back(all.tools[i]);
                    missing.keys.push_back(all.keys[i]);
                }
            }
            if (text[best_reach] < min_text && laters.empty()) {
                // another conversation, or too little of this one: as usual
            } else if (missing.tools.empty()) {
                as_before = true;
            } else if (!best->first.tools.empty()) {
                const size_t at = place_of_new(messages, best_reach, laters.empty() ? 0 : laters.back().at);
                if (at > 0) {
                    as_before = true;
                    res.at    = at;
                    for (const auto & tool : missing.tools) {
                        res.added.push_back(tool.name);
                    }
                    laters.push_back({ at, std::move(missing) });
                }
            }
            if (as_before) {
                first = best->first;
            } else {
                laters.clear();
            }
        }
        if (gone_from && text[gone_reach] >= min_text && (!as_before || gone_reach > best_reach)) {
            for (size_t i = 0; i < gone_from->tools.size(); ++i) {
                if (!have.count(gone_from->keys[i])) {
                    res.gone.push_back(gone_from->tools[i].name);
                }
            }
        }
        if (!laters.empty() || first.keys != all.keys) {
            res.layout.emplace();
            res.layout->first = first.tools;
            for (const auto & l : laters) {
                res.layout->later.push_back({ l.at, l.tools.tools });
            }
        }

        if (remember && (text[n] >= min_text || !laters.empty())) {
            // The same conversation, longer: in the place of what was known of it. One that leaves it before its end is
            // kept beside it, as the longer one may go on.
            const bool longer = as_before && best_later == best->later.size() && n_shared(best->hashes, hashes) + 1 == best->hashes.size();
            if (!longer) {
                kept.emplace_back();
                best     = &kept.back();
                best->id = new_id(hashes.back());
            }
            best->hashes = std::move(hashes);
            best->first  = std::move(first);
            best->later  = std::move(laters);
            best->used   = clock();
            save(*best);
            while (kept.size() > max_kept) {
                const auto oldest = std::min_element(kept.begin(), kept.end(), [] (const conversation & a, const conversation & b) { return a.used < b.used; });
                forget_file(oldest->id);
                kept.erase(oldest);
            }
        }
        return res;
    }

private:
    using json = nlohmann::ordered_json;

    struct list {
        std::vector<common_chat_tool> tools;
        std::vector<uint64_t>         keys; // what the model is shown of each, as a hash
    };
    struct later_list {
        size_t at = 0;
        list   tools;
    };
    struct conversation {
        uint64_t              id   = 0;
        int64_t               used = 0;
        std::vector<uint64_t> hashes;
        list                  first;
        std::vector<later_list> later;
    };

    static constexpr uint64_t     hash_seed = 0xcbf29ce484222325ULL;
    static constexpr const char * prefix    = "late-tools-";
    static constexpr const char * suffix    = ".json";

    const std::string         dir;
    const size_t              min_text;
    const size_t              max_kept;
    mutable std::mutex        mutex;
    std::vector<conversation> kept;
    std::string               error_text;
    bool                      error_told = false;
    int64_t                   last_used = 0;

    static uint64_t hash_bytes(uint64_t h, const void * data, size_t size) {
        const auto * p = (const uint8_t *) data;
        for (size_t i = 0; i < size; ++i) {
            h = (h ^ p[i])*0x100000001b3ULL;
        }
        return h;
    }

    // the length too: two texts next to each other are not the same as one
    static uint64_t hash_text(uint64_t h, const std::string & s) {
        const uint64_t size = s.size();
        return hash_bytes(hash_bytes(h, &size, sizeof(size)), s.data(), s.size());
    }

    // What the prompt says of a message. Not its reasoning, which some clients leave out of the older messages, nor the
    // ids of tool calls. Its text in blocks is the same as in one piece.
    static uint64_t hash_message(uint64_t h, const common_chat_msg & msg, size_t & size) {
        std::string content = msg.content;
        for (size_t i = 0; i < msg.content_parts.size(); ++i) {
            const auto & part = msg.content_parts[i];
            content += i > 0 ? "\n\n" : "";
            content += part.type == "text" ? part.text : part.type + "\n" + part.text;
        }
        h = hash_text(hash_text(h, msg.role), content);
        size += content.size() + msg.reasoning_content.size();
        for (const auto & call : msg.tool_calls) {
            h = hash_text(hash_text(h, call.name), call.arguments);
            size += call.name.size() + call.arguments.size();
        }
        const uint64_t n_calls = msg.tool_calls.size();
        return hash_bytes(h, &n_calls, sizeof(n_calls));
    }

    static list make_list(const std::vector<common_chat_tool> & tools) {
        list res;
        res.tools = tools;
        for (const auto & tool : tools) {
            res.keys.push_back(hash_text(hash_text(hash_text(hash_seed, tool.name), tool.description), tool.parameters));
        }
        return res;
    }

    // messages at the beginning that are the same in both
    static size_t n_shared(const std::vector<uint64_t> & a, const std::vector<uint64_t> & b) {
        size_t lo = 0, hi = std::min(a.size(), b.size()) - 1;
        while (lo < hi) {
            const size_t mid = (lo + hi + 1)/2;
            if (a[mid] == b[mid]) lo = mid; else hi = mid - 1;
        }
        return lo;
    }

    // Before the message of the user that ends the request, or the messages if several are new; after the results of
    // tools, which stay next to their calls. 0: nowhere. read: the messages that were read before, last: the place of the
    // last list that is declared already.
    static size_t place_of_new(const std::vector<common_chat_msg> & messages, size_t read, size_t last) {
        const auto of_user = [&] (size_t i) { return messages[i].role != "assistant" && messages[i].role != "tool"; };
        size_t at = messages.size();
        if (at == 0 || messages[at - 1].role == "assistant") {
            return 0; // the answer is to go on from there
        }
        if (of_user(at - 1)) {
            do { --at; } while (at > read && of_user(at - 1));
        }
        return std::max(at, last);
    }

    int64_t clock() {
        const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        last_used = std::max(last_used + 1, now);
        return last_used;
    }

    uint64_t new_id(uint64_t h) {
        for (;; ++h) {
            const int64_t t = clock();
            const uint64_t id = hash_bytes(h, &t, sizeof(t));
            if (std::none_of(kept.begin(), kept.end(), [&] (const conversation & c) { return c.id == id; })) {
                return id;
            }
        }
    }

    static std::string hex(uint64_t v) {
        char buf[17];
        snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) v);
        return buf;
    }

    std::filesystem::path file_of(uint64_t id) const {
        return std::filesystem::path(dir)/(prefix + hex(id) + suffix);
    }

    void forget_file(uint64_t id) const {
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove(file_of(id), ec);
        }
    }

    static json to_json(const list & l) {
        json res = json::array();
        for (const auto & tool : l.tools) {
            res.push_back({ { "name", tool.name }, { "description", tool.description }, { "parameters", tool.parameters }, { "strict", tool.strict } });
        }
        return res;
    }

    static list from_json(const json & j) {
        std::vector<common_chat_tool> tools;
        for (const auto & t : j) {
            common_chat_tool tool;
            tool.name        = t.at("name").get<std::string>();
            tool.description = t.at("description").get<std::string>();
            tool.parameters  = t.at("parameters").get<std::string>();
            tool.strict      = t.at("strict").get<bool>();
            if (!json::accept(tool.parameters)) { // the template is going to read it
                throw std::runtime_error("parameters");
            }
            tools.push_back(std::move(tool));
        }
        return make_list(tools);
    }

    // Under another name until it is complete. Only for the account of the server: it holds what clients sent.
    void save(const conversation & c) {
        if (dir.empty()) {
            return;
        }
        json later_lists = json::array();
        for (const auto & l : c.later) {
            later_lists.push_back({ { "at", l.at }, { "tools", to_json(l.tools) } });
        }
        std::string hashes;
        hashes.reserve(16*c.hashes.size());
        for (const uint64_t h : c.hashes) {
            hashes += hex(h);
        }
        const json j = { { "version", 1 }, { "used", c.used }, { "messages", hashes }, { "first", to_json(c.first) }, { "later", later_lists } };
        const auto path = file_of(c.id);
        auto tmp = path;
        tmp += ".tmp";
        std::error_code ec;
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            std::filesystem::permissions(tmp, std::filesystem::perms::owner_read | std::filesystem::perms::owner_write, ec);
            out << j.dump(-1, ' ', false, json::error_handler_t::replace);
            out.close();
            if (!out) {
                error_text = "cannot write " + tmp.string();
                std::filesystem::remove(tmp, ec);
                return;
            }
        }
        std::filesystem::rename(tmp, path, ec);
        if (ec) {
            error_text = "cannot write " + path.string() + ": " + ec.message();
            std::filesystem::remove(tmp, ec);
        }
    }

    void load() {
        if (dir.empty()) {
            return;
        }
        std::error_code ec;
        std::vector<std::filesystem::path> left;
        for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
            const std::string name = it->path().filename().string();
            if (name.rfind(prefix, 0) != 0) {
                continue;
            }
            const size_t n_prefix = std::string(prefix).size(), n_suffix = std::string(suffix).size();
            if (name.size() != n_prefix + 16 + n_suffix || name.compare(n_prefix + 16, n_suffix, suffix) != 0) {
                left.push_back(it->path()); // one that was not finished
                continue;
            }
            try {
                std::ifstream in(it->path(), std::ios::binary);
                const json j = json::parse(in);
                conversation c;
                c.id   = std::stoull(name.substr(n_prefix, 16), nullptr, 16);
                c.used = j.at("used").get<int64_t>();
                const std::string hashes = j.at("messages").get<std::string>();
                for (size_t i = 0; i + 16 <= hashes.size(); i += 16) {
                    c.hashes.push_back(std::stoull(hashes.substr(i, 16), nullptr, 16));
                }
                c.first = from_json(j.at("first"));
                for (const auto & l : j.at("later")) {
                    c.later.push_back({ l.at("at").get<size_t>(), from_json(l.at("tools")) });
                }
                size_t last = 1;
                for (const auto & l : c.later) {
                    if (l.at < last || l.at >= c.hashes.size() || l.tools.tools.empty()) {
                        throw std::runtime_error("places");
                    }
                    last = l.at;
                }
                if (j.at("version").get<int>() != 1 || c.hashes.empty() || c.hashes[0] != hash_seed) {
                    throw std::runtime_error("version");
                }
                last_used = std::max(last_used, c.used);
                kept.push_back(std::move(c));
            } catch (const std::exception &) {
                left.push_back(it->path());
            }
        }
        for (const auto & path : left) {
            std::filesystem::remove(path, ec);
        }
        std::sort(kept.begin(), kept.end(), [] (const conversation & a, const conversation & b) { return a.used > b.used; });
        for (; kept.size() > max_kept; kept.pop_back()) {
            forget_file(kept.back().id);
        }
    }
};
