// INDEXER_TOPK with fewer tokens than threads: the threads finish the tokens together (GGML_INDEXER_PAR=2)
// instead of one thread per token (GGML_INDEXER_PAR=0). Both are run in a process of their own on the same
// inputs, and they must give the same rows and groups in the same order, for every kind of mask, with groups of
// rows and without, with rows of equal scores, with everything chosen, and with one row only. Each computes the node several times with
// scores that are larger or smaller: with AMX the choice starts near where the cut was the time before, rightly or in vain.
//
//   test-indexer-par [k n]     part k of n, 0 <= k < n; without numbers all the cases

#include "ggml.h"
#include "../ggml/src/iqk/iqk_amx.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

static int n_fail = 0;
static int n_case = 0;
static long n_guess = 0, n_vain = 0;   // choices that started from a guess, and from a wrong one

static const float k_sizes[] = { 1.0f, 1.2f, 50.0f, 40.0f };

static std::mt19937 rng(43);

enum mask_kind { MASK_VISIBLE, MASK_F32, MASK_F16 };

struct par_case {
    int       d, n_head, n_kv, n_tok, n_top;
    mask_kind mask;
    int       group_size, n_top_out, n_threads;
    bool      equal_keys;   // every key row the same: all the rows in view score the same
};

struct par_data {
    ggml_context * ctx = nullptr;
    ggml_tensor  * ids = nullptr, * top_out = nullptr;
};

static par_data build(const par_case & c) {
    par_data s;
    ggml_init_params ip = { (size_t) 64 << 20, nullptr, false };
    ip.mem_size += (size_t) c.d*c.n_kv*2 + (size_t) c.d*c.n_head*c.n_tok*4 + (size_t) c.n_kv*c.n_tok*4;
    s.ctx = ggml_init(ip);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    ggml_tensor * k = ggml_new_tensor_2d(s.ctx, GGML_TYPE_F16, c.d, c.n_kv);
    for (int64_t i = 0; i < ggml_nelements(k); ++i) {
        ((ggml_fp16_t *) k->data)[i] = c.equal_keys && i >= c.d ? ((ggml_fp16_t *) k->data)[i - c.d] : ggml_fp32_to_fp16(nd(rng));
    }
    ggml_tensor * q = ggml_new_tensor_3d(s.ctx, GGML_TYPE_F32, c.d, c.n_head, c.n_tok);
    for (int64_t i = 0; i < ggml_nelements(q); ++i) ((float *) q->data)[i] = nd(rng);
    ggml_tensor * w = ggml_new_tensor_2d(s.ctx, GGML_TYPE_F32, c.n_head, c.n_tok);
    for (int64_t i = 0; i < ggml_nelements(w); ++i) ((float *) w->data)[i] = nd(rng)/std::sqrt((float) c.d*c.n_head);
    std::uniform_int_distribution<int> one_in(0, 6);
    ggml_tensor * m;
    const int first = std::max(1, c.n_kv - c.n_kv/4 - c.n_tok);
    if (c.mask == MASK_VISIBLE) {
        m = ggml_new_tensor_2d(s.ctx, GGML_TYPE_I32, 1, c.n_tok);
        for (int it = 0; it < c.n_tok; ++it) ((int32_t *) m->data)[it] = std::min(c.n_kv, first + it);
    } else {
        m = ggml_new_tensor_2d(s.ctx, c.mask == MASK_F32 ? GGML_TYPE_F32 : GGML_TYPE_F16, c.n_kv, c.n_tok);
        for (int it = 0; it < c.n_tok; ++it) {
            for (int j = 0; j < c.n_kv; ++j) {
                const bool hide = j >= first + it || one_in(rng) == 0;
                if (c.mask == MASK_F32) {
                    ((float *) m->data)[(size_t) it*c.n_kv + j] = hide ? -INFINITY : 0.0f;
                } else {
                    ((ggml_fp16_t *) m->data)[(size_t) it*c.n_kv + j] = hide ? ggml_fp32_to_fp16(-INFINITY) : 0;
                }
            }
        }
    }
    if (c.group_size > 0 && c.n_top_out > 0) {
        s.top_out = ggml_new_tensor_2d(s.ctx, GGML_TYPE_I32, c.n_top_out, c.n_tok);
    }
    s.ids = ggml_indexer_topk(s.ctx, k, q, w, m, nullptr, GGML_UNARY_OP_RELU, c.n_top, c.group_size, c.group_size > 0, s.top_out);
    return s;
}

// what the operation gives with GGML_INDEXER_PAR=mode for each of k_sizes, computed in a child process
static std::vector<int32_t> run(const par_data & s, const par_case & c, const char * mode) {
    const size_t n_ids = (size_t) ggml_nelements(s.ids), n_out = s.top_out ? (size_t) ggml_nelements(s.top_out) : 0;
    const size_t n_sizes = sizeof(k_sizes)/sizeof(k_sizes[0]);
    std::vector<int32_t> res(n_sizes*(n_ids + n_out) + 2, -7);
    int fd[2];
    if (pipe(fd) != 0) { perror("pipe"); exit(1); }
    const pid_t pid = fork();
    if (pid == 0) {
        close(fd[0]);
        setenv("GGML_INDEXER_PAR", mode, 1);
        ggml_cgraph * gf = ggml_new_graph(s.ctx);
        ggml_build_forward_expand(gf, s.ids);
        ggml_tensor * w = s.ids->src[2];
        const std::vector<float> w0((const float *) w->data, (const float *) w->data + ggml_nelements(w));
        std::vector<int32_t> out(res.size());
        for (size_t z = 0; z < n_sizes; ++z) {
            for (size_t i = 0; i < w0.size(); ++i) ((float *) w->data)[i] = w0[i]*k_sizes[z];
            ggml_graph_compute_with_ctx(s.ctx, gf, c.n_threads);
            int32_t * to = out.data() + z*(n_ids + n_out);
            std::memcpy(to, s.ids->data, n_ids*sizeof(int32_t));
            if (n_out) std::memcpy(to + n_ids, s.top_out->data, n_out*sizeof(int32_t));
        }
        out[out.size() - 2] = (int32_t) iqk_indexer512_cuts(1);
        out[out.size() - 1] = (int32_t) iqk_indexer512_cuts(2);
        const char * p = (const char *) out.data();
        size_t left = out.size()*sizeof(int32_t);
        while (left > 0) {
            const ssize_t w = write(fd[1], p, left);
            if (w <= 0) _exit(2);
            p += w; left -= (size_t) w;
        }
        _exit(0);
    }
    close(fd[1]);
    char * p = (char *) res.data();
    size_t left = res.size()*sizeof(int32_t);
    while (left > 0) {
        const ssize_t r = read(fd[0], p, left);
        if (r <= 0) break;
        p += r; left -= (size_t) r;
    }
    close(fd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (left != 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        res.assign(res.size(), -9);   // the child failed: no match
    } else {
        n_guess += res[res.size() - 2];
        n_vain  += res[res.size() - 1];
    }
    res.resize(res.size() - 2);
    return res;
}

static int part = 0, n_parts = 1, n_seen = 0;

static void test_case(const par_case & c) {
    if (n_seen++ % n_parts != part) return;
    par_data s = build(c);
    const auto one  = run(s, c, "0");
    const auto all  = run(s, c, "2");
    ++n_case;
    if (one != all) {
        ++n_fail;
        size_t i = 0;
        while (i < one.size() && one[i] == all[i]) ++i;
        fprintf(stderr, "FAILED: %d rows, %d tokens, top %d, mask %d, groups of %d (top %d), %d threads, equal keys %d:"
                " entry %zu is %d with one thread per token, %d with all of them\n",
                c.n_kv, c.n_tok, c.n_top, (int) c.mask, c.group_size, c.n_top_out, c.n_threads, (int) c.equal_keys,
                i, i < one.size() ? one[i] : -1, i < all.size() ? all[i] : -1);
    }
    ggml_free(s.ctx);
}

int main(int argc, char ** argv) {
    if (argc > 2) {
        part    = atoi(argv[1]);
        n_parts = std::max(1, atoi(argv[2]));
        rng.seed(43 + part);
    }
    for (const int n_threads : { 2, 3, 4, 8, 13, 32 }) {
        for (const int n_tok : { 1, 2, 3, 5 }) {
            if (n_tok >= n_threads) continue;
            for (const int n_kv : { 64, 288, 1024, 4128 }) {
                for (const mask_kind mask : { MASK_VISIBLE, MASK_F32, MASK_F16 }) {
                    for (const bool eq : { false, true }) {
                        test_case({ 128, 32, n_kv, n_tok, std::max(1, n_kv/5), mask, 0, 0, n_threads, eq });
                        test_case({ 128, 32, n_kv, n_tok, 1, mask, 0, 0, n_threads, eq });
                        test_case({ 64, 16, n_kv, n_tok, n_kv - 1, mask, 0, 0, n_threads, eq });
                        for (const int gs : { 4, 8, 16 }) {
                            const int n_b = n_kv/gs;
                            test_case({ 128, 32, n_kv, n_tok, std::max(1, n_b/4), mask, gs, std::max(1, n_kv/6), n_threads, eq });
                            test_case({ 128, 32, n_kv, n_tok, std::max(1, n_b/4), mask, gs, 0, n_threads, eq });
                            test_case({ 128, 32, n_kv, n_tok, n_b, mask, gs, n_kv/3, n_threads, eq });
                            test_case({ 128, 32, n_kv, n_tok, 1, mask, gs, 1, n_threads, eq });
                            test_case({ 128, 32, n_kv, n_tok, std::max(1, n_b/3), mask, gs, n_kv, n_threads, eq });
                        }
                    }
                }
            }
        }
    }
    printf("%d cases: the same rows in the same order whether one thread or all of them finish a token\n", n_case - n_fail);
    if (n_guess > 0) printf("%ld choices started from where the cut was before, %ld of them in vain\n", n_guess, n_vain);
    // through the tiles only
    if (iqk_amx_bf16() && (n_vain < 1 || n_guess <= n_vain) && ++n_fail) printf("the guesses were never right, or never wrong\n");
    if (n_fail) printf("%d case(s) FAILED\n", n_fail);
    return n_fail ? 1 : 0;
}
