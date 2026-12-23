// llama-numa-split (llama_numa_split_file): on a small GGUF file with random expert weights, the copies of the file
// keep every byte but those of the expert weights, the part files hold each node's rows where the layout puts them
// (worked out again here, not taken from the library), and the expert operations computed from the part files give
// what they give from the whole weights.

#include "ggml.h"
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

static int n_fail = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "%s:%d: FAILED: %s\n", __FILE__, __LINE__, #cond); \
        n_fail++; \
    } \
} while (0)

static std::mt19937 rng(23);

struct src_tensor {
    const char * name;
    ggml_type    type;
    int64_t      ne[3];
    int          n_halves; // 0: not split
};

// the expected split: names and shapes the layout takes, the others it leaves
static const src_tensor k_tensors[] = {
    { "token_embd.weight",             GGML_TYPE_F32,     { 256, 64,   1 }, 0 },
    { "blk.0.ffn_up_exps.weight",      GGML_TYPE_Q8_0,    { 256, 528,  8 }, 1 }, // 256 + 272 rows
    { "blk.0.ffn_gate_exps.weight",    GGML_TYPE_Q8_0,    { 256, 528,  8 }, 1 },
    { "blk.0.ffn_down_exps.weight",    GGML_TYPE_Q4_K,    { 512, 256,  8 }, 1 }, // 128 + 128
    { "blk.1.ffn_norm_exps.weight",    GGML_TYPE_F32,     { 256, 8,    1 }, 0 },
    { "blk.1.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0_R8, { 256, 1024, 8 }, 2 }, // 2 x (256 + 256)
    { "blk.2.ffn_up_exps.weight",      GGML_TYPE_Q8_0,    { 256, 48,   8 }, 0 }, // too few rows
    { "output.weight",                 GGML_TYPE_Q8_0,    { 256, 64,   1 }, 0 },
};
static constexpr size_t k_align = 2u << 20;

struct part_header { // as written by the library (src/llama-numa-shard.h)
    char     magic[8];
    uint32_t version;
    uint32_t node;
    uint64_t source_size;
    int64_t  source_mtime_ns;
    uint64_t header_hash;
    uint64_t layout_hash;
    uint64_t part_size;
    uint64_t n_tensors;
};

static std::vector<char> read_file(const std::string & path) {
    std::vector<char> v;
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return v;
    fseek(f, 0, SEEK_END);
    v.resize((size_t) ftell(f));
    fseek(f, 0, SEEK_SET);
    if (fread(v.data(), 1, v.size(), f) != v.size()) v.clear();
    fclose(f);
    return v;
}

int main() {
    char tmpl[] = "/tmp/test-numa-split-XXXXXX";
    const char * tmp = mkdtemp(tmpl);
    if (!tmp) {
        fprintf(stderr, "cannot create a temporary directory\n");
        return 1;
    }
    const std::string root = tmp, d0 = root + "/node0", d1 = root + "/node1", src = root + "/model.gguf";
    mkdir(d0.c_str(), 0700);
    mkdir(d1.c_str(), 0700);

    // the source file, with random weights
    ggml_init_params ip = { (size_t) 64 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    gguf_context * out = gguf_init_empty();
    gguf_set_val_str(out, "general.architecture", "test");
    std::normal_distribution<float> nd(0.0f, 0.05f);
    for (const auto & st : k_tensors) {
        ggml_tensor * t = st.ne[2] > 1 ? ggml_new_tensor_3d(ctx, st.type, st.ne[0], st.ne[1], st.ne[2])
                                       : ggml_new_tensor_2d(ctx, st.type, st.ne[0], st.ne[1]);
        ggml_set_name(t, st.name);
        std::vector<float> f((size_t) ggml_nelements(t));
        for (auto & v : f) v = nd(rng);
        if (st.type == GGML_TYPE_F32) {
            memcpy(t->data, f.data(), f.size()*sizeof(float));
        } else {
            ggml_quantize_chunk(st.type, f.data(), t->data, 0, ggml_nrows(t), t->ne[0], nullptr, nullptr);
        }
        gguf_add_tensor(out, t);
    }
    gguf_write_to_file(out, src.c_str(), false);
    gguf_free(out);

    const std::vector<char> s = read_file(src);
    CHECK(!s.empty());

    // where each tensor is in the source
    ggml_context * meta = nullptr;
    gguf_init_params gp = { true, &meta };
    gguf_context * g = gguf_init_from_file(src.c_str(), gp);
    CHECK(g != nullptr);
    const size_t data_offset = gguf_get_data_offset(g);

    uint64_t bytes = 0;
    CHECK(llama_numa_split_file(src.c_str(), d0.c_str(), d1.c_str(), true, &bytes) == 1);
    CHECK(bytes > 0);
    CHECK(llama_numa_split_file(src.c_str(), d0.c_str(), d1.c_str(), false, &bytes) == 0);
    CHECK(llama_numa_split_file(src.c_str(), d0.c_str(), d1.c_str(), true, &bytes) == 0); // up to date
    CHECK(bytes == 0);

    // the copies: the same bytes, but zeros where the split weights are
    std::vector<char> expect = s;
    for (const auto & st : k_tensors) {
        if (st.n_halves) {
            const int i = gguf_find_tensor(g, st.name);
            const size_t offs = data_offset + gguf_get_tensor_offset(g, i);
            memset(expect.data() + offs, 0, ggml_nbytes(ggml_get_tensor(meta, st.name)));
        }
    }
    for (const std::string & d : { d0, d1 }) {
        const std::vector<char> c = read_file(d + "/model.gguf");
        CHECK(c.size() == s.size());
        CHECK(c == expect);
        CHECK(access((d + "/model.gguf.tmp").c_str(), F_OK) != 0);
    }

    // the parts: node k's rows of each split tensor, in the order of the file, each tensor on a 2 MiB boundary
    std::vector<char> part[2];
    for (int k = 0; k < 2; ++k) {
        part[k] = read_file((k ? d1 : d0) + "/model.gguf.ikshard");
        part_header h;
        CHECK(part[k].size() >= sizeof(h));
        memcpy(&h, part[k].data(), sizeof(h));
        CHECK(memcmp(h.magic, "IKSHARD1", 8) == 0);
        CHECK(h.node == (uint32_t) k);
        CHECK(h.n_tensors == 4);
        CHECK(h.source_size == s.size());
        CHECK(h.part_size == part[k].size());
    }
    struct split_info { const src_tensor * st; ggml_tensor * t; size_t offs; int64_t unit, row0[2], nrows[2]; size_t part_offs[2], part_nb02[2]; };
    std::vector<split_info> splits;
    size_t end[2] = { k_align, k_align };
    for (int i = 0; i < gguf_get_n_tensors(g); ++i) {
        const char * name = gguf_get_tensor_name(g, i);
        const src_tensor * st = nullptr;
        for (const auto & c : k_tensors) if (strcmp(c.name, name) == 0) st = &c;
        if (!st || !st->n_halves) continue;
        split_info si;
        si.st   = st;
        si.t    = ggml_get_tensor(meta, name);
        si.offs = data_offset + gguf_get_tensor_offset(g, i);
        si.unit = st->ne[1] / st->n_halves;
        const int64_t b = (si.unit/2) & ~(int64_t) 15;
        si.row0[0] = 0; si.nrows[0] = b; si.row0[1] = b; si.nrows[1] = si.unit - b;
        for (int k = 0; k < 2; ++k) {
            si.part_offs[k] = end[k];
            si.part_nb02[k] = st->n_halves * si.nrows[k] * si.t->nb[1];
            end[k] = (end[k] + si.part_nb02[k]*st->ne[2] + k_align - 1) / k_align * k_align;
        }
        splits.push_back(si);
    }
    CHECK(splits.size() == 4);
    for (int k = 0; k < 2; ++k) {
        CHECK(part[k].size() == end[k]);
    }
    size_t n_rows_ok = 0, n_rows = 0;
    for (const auto & si : splits) {
        const size_t nb01 = si.t->nb[1], nb02 = si.t->nb[2];
        for (int k = 0; k < 2; ++k) {
            for (int64_t e = 0; e < si.st->ne[2]; ++e) {
                for (int h = 0; h < si.st->n_halves; ++h) {
                    const size_t rows_bytes = si.nrows[k]*nb01;
                    const char * want = s.data() + si.offs + e*nb02 + (h*si.unit + si.row0[k])*nb01;
                    const size_t at = si.part_offs[k] + e*si.part_nb02[k] + h*rows_bytes;
                    ++n_rows;
                    n_rows_ok += at + rows_bytes <= part[k].size() && memcmp(part[k].data() + at, want, rows_bytes) == 0;
                }
            }
        }
    }
    printf("rows of the split weights in the part files: %zu of %zu blocks where expected\n", n_rows_ok, n_rows);
    CHECK(n_rows_ok == n_rows);

    // the expert operations from the parts: the weights' own data is NaN, so a read of it would show
    {
        ggml_init_params cp = { (size_t) 128 << 20, nullptr, false };
        ggml_context * c = ggml_init(cp);
        auto load = [&](const split_info & si) {
            ggml_tensor * t = ggml_new_tensor_3d(c, si.st->type, si.st->ne[0], si.st->ne[1], si.st->ne[2]);
            memcpy(t->data, s.data() + si.offs, ggml_nbytes(t));
            return t;
        };
        auto shard = [&](const split_info & si, ggml_tensor * t) {
            ggml_numa_shard_desc d = {};
            d.data = t->data; d.nbytes = ggml_nbytes(t); d.unit = si.unit; d.n_halves = si.st->n_halves;
            for (int k = 0; k < 2; ++k) {
                d.row0[k] = si.row0[k]; d.nrows[k] = si.nrows[k];
                d.base[k] = part[k].data() + si.part_offs[k]; d.nb02[k] = si.part_nb02[k];
            }
            CHECK(ggml_numa_shard_add(&d));
        };
        const int n_tokens = 7, n_used = 3;
        ggml_tensor * x256 = ggml_new_tensor_3d(c, GGML_TYPE_F32, 256, 1, n_tokens);
        ggml_tensor * x512 = ggml_new_tensor_3d(c, GGML_TYPE_F32, 512, 1, n_tokens);
        std::normal_distribution<float> nx(0.0f, 1.0f);
        for (auto * x : { x256, x512 }) for (int64_t i = 0; i < ggml_nelements(x); ++i) ((float *) x->data)[i] = nx(rng);
        ggml_tensor * ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, n_used, n_tokens);
        for (int t = 0; t < n_tokens; ++t) for (int i = 0; i < n_used; ++i) ((int32_t *) ids->data)[t*n_used + i] = (2*t + 3*i) % 8;

        ggml_tensor * up   = load(splits[0]);
        ggml_tensor * gate = load(splits[1]);
        ggml_tensor * down = load(splits[2]);
        ggml_tensor * gu   = load(splits[3]);
        auto run = [&](ggml_tensor * y) {
            ggml_cgraph * gf = ggml_new_graph(c);
            ggml_build_forward_expand(gf, y);
            ggml_graph_compute_with_ctx(c, gf, 4);
            return std::vector<float>((float *) y->data, (float *) y->data + ggml_nelements(y));
        };
        auto ops = [&]() {
            return std::vector<std::vector<float>> {
                run(ggml_mul_mat_id(c, up, x256, ids)),
                run(ggml_moe_up_gate(c, up, gate, x256, ids, GGML_UNARY_OP_SILU)),
                run(ggml_mul_mat_id(c, down, x512, ids)),
                run(ggml_moe_up_gate_ext(c, gu, nullptr, x256, ids, nullptr, nullptr, GGML_UNARY_OP_SILU)),
            };
        };
        const auto ref = ops();
        shard(splits[0], up); shard(splits[1], gate); shard(splits[2], down); shard(splits[3], gu);
        for (auto * t : { up, gate, down, gu }) memset(t->data, 0xff, ggml_nbytes(t));
        const auto got = ops();
        const char * names[] = { "mul_mat_id up", "moe_up_gate", "mul_mat_id down", "moe_up_gate merged" };
        for (size_t i = 0; i < ref.size(); ++i) {
            size_t n_bad = 0;
            for (size_t j = 0; j < ref[i].size(); ++j) {
                n_bad += !(std::fabs(got[i][j] - ref[i][j]) <= 1e-5f*std::fabs(ref[i][j]) + 1e-6f);
            }
            printf("%-19s from the part files: %zu of %zu values differ\n", names[i], n_bad, ref[i].size());
            CHECK(n_bad == 0);
        }
        for (auto * t : { up, gate, down, gu }) ggml_numa_shard_remove(t->data);
        ggml_free(c);
    }

    // a newer source is split again
    struct timeval tv[2];
    gettimeofday(&tv[0], nullptr);
    tv[1] = tv[0];
    tv[1].tv_sec += 10;
    utimes(src.c_str(), tv);
    CHECK(llama_numa_split_file(src.c_str(), d0.c_str(), d1.c_str(), true, &bytes) == 1);

    gguf_free(g);
    ggml_free(meta);
    ggml_free(ctx);
    for (const std::string & f : { d0 + "/model.gguf", d0 + "/model.gguf.ikshard", d1 + "/model.gguf", d1 + "/model.gguf.ikshard", src }) {
        unlink(f.c_str());
    }
    rmdir(d0.c_str());
    rmdir(d1.c_str());
    rmdir(root.c_str());

    printf(n_fail ? "%d check(s) FAILED\n" : "OK\n", n_fail);
    return n_fail ? 1 : 0;
}
