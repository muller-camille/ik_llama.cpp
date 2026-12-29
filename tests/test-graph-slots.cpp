// A context keeps the graphs of small batches side by side (llama_context::graph_slots), so that a draft, whose number
// of tokens changes at almost every step, does not have its graph built again each time. This goes through random
// sequences of batches with the functions that llama_decode calls for it, and with a small graph of random matrices in
// place of a model: it reads rows by the ids of the tokens, writes them into a cache that all the graphs share, and
// multiplies them with that cache. Every result, and the cache after it, has to be bit for bit what a graph built for
// that batch alone gives. What building a graph leaves in the context has to come back with it, and a graph must not
// come back after what it was built for has changed: the rows of the cache, a setting, a graph that was dropped.

#include "../src/llama-context.h"
#include "../src/llama-model.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <vector>

static int n_fail = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        if (n_fail++ < 10) { fprintf(stderr, "%s:%d: FAILED: %s: ", __FILE__, __LINE__, #cond); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } \
    } \
} while (0)

static const int n_embd = 64, n_vocab = 100, n_rows = 2048;

struct weights {
    ggml_context * ctx;
    ggml_tensor  * embd, * w1, * w2, * cache;
};

static weights make_weights(int seed) {
    ggml_init_params ip = { (size_t) 16 << 20, nullptr, false };
    weights w;
    w.ctx = ggml_init(ip);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto fill = [&](int a, int b) {
        ggml_tensor * t = ggml_new_tensor_2d(w.ctx, GGML_TYPE_F32, a, b);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) ((float *) t->data)[i] = nd(rng);
        return t;
    };
    w.embd  = fill(n_embd, n_vocab);
    w.w1    = fill(n_embd, n_embd);
    w.w2    = fill(n_embd, n_embd);
    w.cache = fill(n_embd, n_rows);
    return w;
}

// The graph of a batch of n tokens that sees the first n_kv rows; variant: one node more
struct graph_inputs { ggml_tensor * tokens, * rows; };

static ggml_cgraph * build(ggml_context * ctx, const weights & w, int n, int n_kv, int variant, graph_inputs & in, std::vector<ggml_tensor *> * marks) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    in.tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    in.rows   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    ggml_set_input(in.tokens);
    ggml_set_input(in.rows);
    ggml_tensor * cur = ggml_mul_mat(ctx, w.w1, ggml_get_rows(ctx, w.embd, in.tokens));
    if (variant) cur = ggml_silu(ctx, cur);
    ggml_tensor * write = ggml_set_rows(ctx, w.cache, cur, in.rows);
    ggml_build_forward_expand(gf, write);
    ggml_tensor * att = ggml_soft_max(ctx, ggml_mul_mat(ctx, ggml_view_2d(ctx, w.cache, n_embd, n_kv, w.cache->nb[1], 0), cur));
    ggml_tensor * out = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, ggml_view_2d(ctx, w.cache, n_embd, n_kv, w.cache->nb[1], 0))), att);
    out = ggml_add(ctx, ggml_mul_mat(ctx, w.w2, out), cur);
    ggml_set_name(out, "result");
    ggml_build_forward_expand(gf, out);
    if (marks) { marks->push_back(cur); marks->push_back(att); }
    return gf;
}

// the context the way llama_decode has it, with a CPU backend and no model
struct fake_context {
    llama_model   model;
    llama_context lctx;

    static llama_model & prepare(llama_model & m) {
        m.arch = LLM_ARCH_DEEPSEEK41;
        m.hparams.n_layer = 1;
        return m;
    }

    fake_context() : lctx(prepare(model)) {
        lctx.cparams = {};
        lctx.cparams.graph_reuse = true;
        lctx.cparams.mtp_op_type = MTP_OP_NONE;
        lctx.backend_cpu = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(lctx.backend_cpu, 2);
        lctx.backends.push_back(lctx.backend_cpu);
        lctx.sched_max_nodes = 4096;
        lctx.buf_compute_meta.resize(ggml_tensor_overhead()*4096 + ggml_graph_overhead_custom(4096, false));
        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
        lctx.sched = ggml_backend_sched_new(lctx.backends.data(), &buft, 1, lctx.sched_max_nodes, false);
        lctx.kv_self.head = 1;
        lctx.kv_self.n    = 256;
    }
};

// what a builder leaves in the context for one graph
struct left_behind {
    const void * sched, * meta;
    ggml_tensor * tokens, * rows, * capture;
    int64_t w_view;
};

static void test(int seed, int n_steps, bool few_shapes) {
    std::mt19937 rng(seed);
    const weights w = make_weights(seed), ref = make_weights(seed); // the reference has a cache of its own
    fake_context f;
    llama_context & lctx = f.lctx;
    const ggml_tensor * ring = w.cache; // any address: the key of the rows to capture

    std::map<const ggml_cgraph *, left_behind> left;
    std::set<const ggml_cgraph *> dead;     // graphs that must not come back
    int n_built = 0, n_kept = 0, pos = 0;
    for (int step = 0; step < n_steps; ++step) {
        // what else goes on between two batches
        if (!few_shapes) {
            const int what = (int) (rng() % 60);
            const bool drops = what < 4;
            if (what == 0) lctx.reset_scheduler();
            if (what == 1) llama_set_warmup(&lctx, !lctx.cparams.warmup);
            if (what == 2) llama_set_embeddings(&lctx, !lctx.cparams.embeddings);
            if (what == 3) llama_set_n_threads(&lctx, lctx.cparams.n_threads + 1, 2);
            if (what == 4) llama_set_warmup(&lctx, lctx.cparams.warmup); // no change
            if (drops) for (const auto & it : left) dead.insert(it.first);
            if (what == 0) CHECK(lctx.graph_slot_at_hand == 0, "slot %zu after a reset", lctx.graph_slot_at_hand);
            if (what == 5 && lctx.kv_self.n < n_rows) lctx.kv_self.n += 256; // the cache has grown
        }
        const bool large = !few_shapes && rng() % 25 == 0;
        const int n       = large ? 17 + (int) (rng() % 40) : 1 + (int) (rng() % 5);
        const int variant = (int) (rng() % 2);
        const int n_kv    = (int) lctx.kv_self.n;
        std::vector<llama_token> tokens(n);
        std::vector<int32_t> rows(n);
        for (int i = 0; i < n; ++i) {
            tokens[i] = (llama_token) (rng() % n_vocab);
            rows[i]   = (pos + i) % n_kv;
        }
        pos += 1 + (int) (rng() % n); // the tokens that were accepted
        llama_batch batch = {};
        batch.n_tokens = n;
        batch.token    = tokens.data();
        lctx.n_outputs = n;
        const uint64_t hash = 1000 + variant + 10*(uint64_t) (n_kv/256);

        // as in llama_decode
        lctx.choose_graph_slot(batch, 7, hash);
        graph_inputs in;
        ggml_cgraph * gf;
        if (!lctx.can_reuse_graph(batch, 7, hash)) {
            ggml_backend_sched_reset(lctx.sched);
            if (const ggml_cgraph * gone = lctx.kept_graph()) { left.erase(gone); }
            ggml_init_params ip = { lctx.buf_compute_meta.size(), lctx.buf_compute_meta.data(), true };
            ggml_context * ctx = ggml_init(ip);
            std::vector<ggml_tensor *> marks;
            gf = build(ctx, w, n, n_kv, variant, in, &marks);
            ggml_free(ctx);
            lctx.inp_tokens = in.tokens;
            lctx.dsv4.inputs.raw_k_write_idxs = in.rows;
            lctx.dsv4.capture_rows.clear();
            lctx.dsv4.capture_rows[ring] = marks[0];
            lctx.dsv4.persisted_rings = { ring };
            lctx.dsv4.top_k_a = marks[1];
            lctx.swa_window_view.w_view = 0;
            lctx.dsv41_replay.keep = n;
            CHECK(ggml_backend_sched_alloc_graph(lctx.sched, gf), "step %d", step);
            lctx.keep_graph(gf, batch, 7, hash);
            // a graph of before may have been in this memory
            dead.erase(gf);
            left[gf] = { lctx.sched, lctx.buf_compute_meta.data(), in.tokens, in.rows, marks[0], n };
            ++n_built;
        } else {
            gf = lctx.kept_graph();
            CHECK(dead.count(gf) == 0, "step %d: a graph that was dropped is computed again", step);
            const auto it = left.find(gf);
            CHECK(it != left.end(), "step %d: a graph that is not known", step);
            if (it != left.end()) {
                const left_behind & l = it->second;
                CHECK(l.sched == lctx.sched && l.meta == lctx.buf_compute_meta.data(), "step %d", step);
                CHECK(l.tokens == lctx.inp_tokens && l.rows == lctx.dsv4.inputs.raw_k_write_idxs, "step %d", step);
                CHECK(lctx.dsv4.capture_rows.size() == 1 && lctx.dsv4.capture_rows[ring] == l.capture, "step %d", step);
                CHECK(lctx.dsv4.persisted_rings.count(ring) == 1, "step %d", step);
                CHECK(lctx.dsv41_replay.keep == l.w_view, "step %d", step);
            }
            ++n_kept;
        }
        CHECK((lctx.graph_slot_at_hand > 0) == !large, "step %d: %d tokens in slot %zu", step, n, lctx.graph_slot_at_hand);
        CHECK(lctx.inp_tokens->ne[0] == n, "step %d: inputs of %d tokens for %d", step, (int) lctx.inp_tokens->ne[0], n);
        if (lctx.inp_tokens->ne[0] != n) break;
        ggml_backend_tensor_set(lctx.inp_tokens, tokens.data(), 0, n*sizeof(int32_t));
        ggml_backend_tensor_set(lctx.dsv4.inputs.raw_k_write_idxs, rows.data(), 0, n*sizeof(int32_t));
        ggml_backend_sched_graph_compute(lctx.sched, gf);

        // a graph for this batch alone
        ggml_init_params ip = { (size_t) 64 << 20, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        graph_inputs rin;
        ggml_cgraph * rgf = build(ctx, ref, n, n_kv, variant, rin, nullptr);
        std::memcpy(rin.tokens->data, tokens.data(), n*sizeof(int32_t));
        std::memcpy(rin.rows->data,   rows.data(),   n*sizeof(int32_t));
        ggml_graph_compute_with_ctx(ctx, rgf, 2);
        const ggml_tensor * a = gf->nodes[gf->n_nodes - 1], * b = rgf->nodes[rgf->n_nodes - 1];
        CHECK(ggml_nbytes(a) == ggml_nbytes(b) && std::memcmp(a->data, b->data, ggml_nbytes(b)) == 0, "step %d: %d tokens, other values", step, n);
        CHECK(std::memcmp(w.cache->data, ref.cache->data, ggml_nbytes(ref.cache)) == 0, "step %d: another cache", step);
        ggml_free(ctx);
        if (n_fail > 0) break;
    }
    if (few_shapes) {
        // 5 numbers of tokens, two variants, nothing else changes: each graph is built once
        CHECK(n_built == 10, "%d graphs built for 10 shapes", n_built);
        CHECK(lctx.graph_slots.size() == 11, "%zu slots", lctx.graph_slots.size());
    }
    CHECK(lctx.graph_slots.size() <= 16, "%zu slots", lctx.graph_slots.size());
    printf("%s: %d batches, %d graphs built, %d computed again, %zu slots\n", few_shapes ? "a draft" : "all at random", n_steps, n_built, n_kept, lctx.graph_slots.size());
    ggml_free(w.ctx);
    ggml_free(ref.ctx);
}

int main() {
#ifndef _WIN32
    unsetenv("LLAMA_GRAPH_SLOTS"); // =0 turns off what this is about
#endif
    for (int seed = 1; seed <= 4; ++seed) {
        test(seed, 300, true);
        test(100 + seed, 1500, false);
    }
    printf(n_fail ? "%d FAILED\n" : "OK\n", n_fail);
    return n_fail ? 1 : 0;
}
