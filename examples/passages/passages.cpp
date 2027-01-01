// How often the model writes a passage of the conversation again, and with which setting the server would propose it best: the
// conversations that the server keeps in its directory (-cram-dir, CACHE_DIR of deepseek.sh) are written again token by token
// (passages-replay.h). No model is run, nothing is written, and no text of a conversation is printed, only counts.
//
//   llama-passages -m MODEL DIRECTORY | FILE ...

#include "ggml.h"
#include "llama.h"
#include "passages-replay.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

static const char * const k_assistant = "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>";
static const char * const k_end       = "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>";

static int usage(const char * name) {
    printf("usage: %s (-m MODEL | --assistant ID --end ID) [--step TOKENS] [--ms-token MS] DIRECTORY | FILE ...\n\n"
           "  -m MODEL          the GGUF file (the first one of several): only the names of its tokens are read\n"
           "  --assistant ID    the token before an answer, %s with -m\n"
           "  --end ID          the one after it, %s with -m\n"
           "  --step TOKENS     what a step with the drafter gives where nothing repeats, 2.33 by default\n"
           "  --ms-token MS     how long a token takes there, 31.7 by default\n"
           "  DIRECTORY, FILE   where the server keeps its conversations (-cram-dir), *.ikpc\n", name, k_assistant, k_end);
    return 1;
}

static bool ids_of_model(const char * path, llama_token & assistant, llama_token & end) {
    gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * ctx = gguf_init_from_file(path, params);
    if (!ctx) return false;
    const int key = gguf_find_key(ctx, "tokenizer.ggml.tokens");
    if (key >= 0) {
        for (int i = 0, n = gguf_get_arr_n(ctx, key); i < n; ++i) {
            const char * s = gguf_get_arr_str(ctx, key, i);
            if (!strcmp(s, k_assistant)) assistant = i;
            if (!strcmp(s, k_end))       end       = i;
        }
    }
    gguf_free(ctx);
    return assistant >= 0 && end >= 0;
}

int main(int argc, char ** argv) {
    llama_token assistant = -1, end = -1;
    double per_step = 2.33, slow = 31.7;
    std::vector<std::string> files;
    std::string model;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool more = i + 1 < argc;
        if      (a == "-m"          && more) model     = argv[++i];
        else if (a == "--assistant" && more) assistant = atoi(argv[++i]);
        else if (a == "--end"       && more) end       = atoi(argv[++i]);
        else if (a == "--step"      && more) per_step  = atof(argv[++i]);
        else if (a == "--ms-token"  && more) slow      = atof(argv[++i]);
        else if (a[0] == '-') return usage(argv[0]);
        else {
            std::error_code ec;
            if (std::filesystem::is_directory(a, ec)) {
                for (const auto & e : std::filesystem::directory_iterator(a, ec)) {
                    if (e.path().extension() == ".ikpc") files.push_back(e.path().string());
                }
                if (ec) fprintf(stderr, "cannot list %s: %s\n", a.c_str(), ec.message().c_str());
            } else {
                files.push_back(a);
            }
        }
    }
    if (files.empty() && argc > 1) { fprintf(stderr, "no conversation (*.ikpc) there\n"); return 1; }
    if (files.empty() || per_step < 1 || slow <= 0) return usage(argv[0]);
    if (!model.empty() && !ids_of_model(model.c_str(), assistant, end)) {
        fprintf(stderr, "%s cannot be read, or has no tokens %s and %s: give --assistant and --end\n", model.c_str(), k_assistant, k_end);
        return 1;
    }
    if (assistant < 0 || end < 0) return usage(argv[0]);

    std::sort(files.begin(), files.end());
    const std::vector<passages_way> ways = { { 12, 0 }, { 10, 0 }, { 8, 0 }, { 6, 0 }, { 4, 0 }, { 12, 8 }, { 12, 6 }, { 12, 4 }, { 12, 2 } };
    std::vector<passages_count> counts(ways.size());
    std::set<uint64_t> seen;
    int64_t n_files = 0, n_unread = 0, n_answers = 0, written = 0, n_tokens = 0;
    for (const auto & path : files) {
        std::vector<llama_token> tokens;
        if (!passages_tokens_of_file(path, tokens)) { ++n_unread; continue; }
        ++n_files;
        n_tokens += tokens.size();
        const auto answers = passages_find_answers(tokens, assistant, end, seen);
        n_answers += answers.list.size();
        written   += answers.written;
        for (size_t w = 0; w < ways.size(); ++w) passages_replay(tokens, answers, end, 15, per_step, ways[w], counts[w]);
        fprintf(stderr, "\r%lld of %zu conversations", (long long) (n_files + n_unread), files.size());
    }
    fprintf(stderr, "\r                                        \r");
    printf("%lld conversations of %lld tokens, %lld of them not read: %lld answers, %lld tokens written by the model\n", (long long) (n_files + n_unread),
        (long long) n_tokens, (long long) n_unread, (long long) n_answers, (long long) written);
    if (written == 0) { printf("no answer found between the tokens %d and %d\n", assistant, end); return 1; }

    const double whole = written*slow;
    const auto line = [&] (size_t w) {
        const passages_count & c = counts[w];
        char name[64];
        if (ways[w].with_drafter) snprintf(name, sizeof(name), "%d, or %d and the drafter", ways[w].match_min, ways[w].with_drafter);
        else                      snprintf(name, sizeof(name), "%d%s", ways[w].match_min, w == 0 ? " (as now)" : "");
        // the time that everything takes, against what it takes as now
        const auto gain = [&] (double at) { return 100*((whole - passages_time::saved(counts[0], at))/(whole - passages_time::saved(c, at)) - 1); };
        const double g0 = gain(passages_time::ms_fast), g1 = gain(slow);
        printf("%-24s %9lld %8.1f%% %9.1f %6.1f %5.0f%%", name, (long long) (c.steps + c.with_steps),
            100.0*(c.kept + c.steps + c.with_kept + 5*c.with_steps)/written,
            (double) (c.proposed + c.with_extra + 4*c.with_steps)/std::max<int64_t>(1, c.steps + c.with_steps),
            (double) (c.kept + c.with_kept + 4*c.with_steps)/std::max<int64_t>(1, c.steps + c.with_steps),
            100.0*(c.kept + c.with_kept + 4*c.with_steps)/std::max<int64_t>(1, c.proposed + c.with_extra + 4*c.with_steps));
        if (w > 0) printf("   %+5.1f%% to %+5.1f%%", std::min(g0, g1), std::max(g0, g1));
        printf("\n");
    };
    printf("\n%-24s %9s %9s %9s %6s %6s   %s\n", "tokens to be found", "steps", "of text", "proposed", "kept", "", "tokens/s against now");
    for (size_t w = 0; w < ways.size(); ++w) line(w);
    printf("\nsteps: those with a passage; of text: the part of the tokens that they wrote; proposed, kept: tokens a step.\n"
           "Tokens/s: an estimate from measured times of a step. The first figure is for a drafter that guesses as well in these passages as in\n"
           "files that are written again (%.0f tokens/s), the last one for a drafter that guesses there no better than elsewhere (%.0f).\n"
           "\"and the drafter\": where fewer tokens are found, the passage is proposed if the drafter says the same first. This is not in the\n"
           "server yet, and the figures are what it gives at best.\n", 1000/passages_time::ms_fast, 1000/slow);
    return 0;
}
