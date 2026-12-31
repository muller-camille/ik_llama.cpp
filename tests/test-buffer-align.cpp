// The memory that the CPU backend allocates, as the server does for its caches and the results of its graphs: every tensor starts on a
// cache line, whatever is before it. Then a matrix product of a batch in such memory: GGML_AMX_STREAM=1 writes its result past the
// caches, all of it, and the values are the same. Up to rhel8-b5497 a result was on a line or not depending on what came before it.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../ggml/src/iqk/iqk_amx.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int n_fail = 0;
static void check(bool ok, const char * what, long a, long b) {
    if (!ok) { ++n_fail; printf("FAILED: %s (%ld, %ld)\n", what, a, b); }
}

static ggml_context * new_ctx() {
    ggml_init_params ip = { (size_t) 1 << 20, nullptr, true };
    return ggml_init(ip);
}

static void test_tensors() {
    for (size_t n : { (size_t) 100, (size_t) 40000, (size_t) 30000000 }) {
        ggml_context * ctx = new_ctx();
        std::vector<ggml_tensor *> all;
        for (int i = 0; i < 4; ++i) {
            all.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n + i));
            all.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1 + 7*i));   // what comes after it is not at a multiple of 64 by itself
            all.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 33));
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
        for (auto * t : all) {
            check((uintptr_t) t->data % 64 == 0, "a tensor that is not on a cache line", ggml_nelements(t), (uintptr_t) t->data % 64);
            memset(t->data, 1, ggml_nbytes(t));
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
}

static void test_product() {
    if (!iqk_amx_bf16()) { printf("no AMX: the product is not tested\n"); return; }
    const int n_rows = 16384, n_in = 256, n_tok = 1024;   // a result of 64 MB
    ggml_context * ctx = new_ctx(), * ctx_g = new_ctx();
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0_R8, n_in, n_rows), * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_in, n_tok);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    std::mt19937 rng(3);
    std::normal_distribution<float> nd;
    std::vector<float> f((size_t) n_rows*n_in);
    for (auto & v : f) v = nd(rng);
    ggml_quantize_chunk(w->type, f.data(), w->data, 0, n_rows, n_in, nullptr, nullptr);
    for (int64_t i = 0; i < ggml_nelements(x); ++i) ((float *) x->data)[i] = nd(rng);

    ggml_tensor * small = ggml_scale(ctx_g, ggml_view_1d(ctx_g, x, 5, 0), 2.0f);   // before the product in the memory of the graph
    ggml_tensor * y = ggml_mul_mat(ctx_g, w, x);
    ggml_set_output(small);
    ggml_set_output(y);
    ggml_cgraph * gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, small);
    ggml_build_forward_expand(gf, y);
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 4);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    check(ggml_gallocr_alloc_graph(ga, gf), "no memory for the graph", 0, 0);
    check((uintptr_t) y->data % 64 == 0, "a result that is not on a cache line", 0, (uintptr_t) y->data % 64);
    std::vector<float> ref;
    for (int mode : { 0, 1 }) {
        iqk_amx_stream(mode);
        memset(y->data, 0xff, ggml_nbytes(y));
        const long long before = iqk_amx_streamed();
        ggml_backend_graph_compute(backend, gf);
        const long long streamed = iqk_amx_streamed() - before;
        const float * p = (const float *) y->data;
        if (mode == 0) {
            check(streamed == 0, "written past the caches without being asked", (long) streamed, 0);
            ref.assign(p, p + ggml_nelements(y));
        } else {
            printf("%lld of %zu bytes written past the caches\n", streamed, ggml_nbytes(y));
            check(streamed == (long long) ggml_nbytes(y), "not all of the result was written past the caches", (long) streamed, (long) ggml_nbytes(y));
            check(memcmp(p, ref.data(), ggml_nbytes(y)) == 0, "other values past the caches", 0, 0);
        }
    }
    iqk_amx_stream(-1);
    ggml_gallocr_free(ga);
    ggml_backend_free(backend);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_g);
    ggml_free(ctx);
}

int main() {
    test_tensors();
    test_product();
    printf(n_fail ? "%d check(s) FAILED\n" : "OK\n", n_fail);
    return n_fail ? 1 : 0;
}
