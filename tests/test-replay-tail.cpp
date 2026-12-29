// In a batch of a prompt, layer 20 of DeepSeek-V4.1 writes the cache rows of every token and computes the rest for the
// last 256 only (build_deepseek41, n_tail in ds4_attention_v41). That rest, from the norm of the layer's input to the
// hyper-connections after the attention, is computed here on random numbers with the same operations in the same
// order, two ways: on every token of the batch, of which the last ones are then taken, as the layer did before, and
// on views of the last ones from the start. Both have to select the same index rows and the same candidate blocks,
// and to give the same values. GGML_AMX_ATTN=1 in the environment sends the attention through AMX, where there is one.

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int n_fail = 0;

static std::mt19937 rng(20);

static const int n_embd = 512, n_hc = 4, d = 128, n_head = 8, n_ihead = 32;
static const int n_swa = 128, n_top = 256, block = 16, n_rot = 64;

// The first bytes of a q8_0_r8 tensor are 8 f16 scales, then 256 signed bytes, for 8 rows of 32 columns.
static ggml_tensor * new_q8_r8(ggml_context * ctx, int nc, int nr) {
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0_R8, nc, nr);
    std::uniform_int_distribution<int> quant(-127, 127);
    std::uniform_real_distribution<float> scale(0.0001f, 0.001f);
    const size_t bs = 8*sizeof(ggml_fp16_t) + 256;
    for (size_t b = 0; b < ggml_nbytes(t)/bs; ++b) {
        char * p = (char *) t->data + b*bs;
        for (int k = 0; k < 8; ++k) ((ggml_fp16_t *) p)[k] = ggml_fp32_to_fp16(scale(rng));
        for (int i = 0; i < 256; ++i) ((int8_t *) (p + 8*sizeof(ggml_fp16_t)))[i] = (int8_t) quant(rng);
    }
    return t;
}

static ggml_tensor * fill(ggml_tensor * t, float s) {
    std::normal_distribution<float> nd(0.0f, s);
    for (int64_t i = 0; i < ggml_nelements(t); ++i) {
        if (t->type == GGML_TYPE_F16) ((ggml_fp16_t *) t->data)[i] = ggml_fp32_to_fp16(nd(rng));
        else                          ((float *) t->data)[i] = nd(rng);
    }
    return t;
}

struct layer_data {
    ggml_tensor * x, * cur, * mixes, * hc_scale, * hc_bias, * pos, * n_visible, * raw_mask;
    ggml_tensor * wq, * wiq, * wiw, * wo, * ik, * raw_k, * comp_k;
};

struct layer_out {
    std::vector<float>   y;     // [n_embd, n_hc] per token
    std::vector<float>   pre;   // [n_hc] per token
    std::vector<int32_t> top;   // the index rows, sorted, per token
    std::vector<int32_t> blk;   // the candidate blocks, sorted, per token
};

static layer_out run(ggml_context * ctx, const layer_data & s, int n_tok, int n_tail, bool tail_first, int n_threads) {
    const int off = n_tok - n_tail;
    const int n_kv = (int) s.ik->ne[1];

    ggml_tensor * cur = ggml_rms_norm(ctx, s.cur, 1e-6f);
    ggml_tensor * hc  = ggml_hc_pre(ctx, s.mixes, s.hc_scale, s.hc_bias, n_hc, 20, 1e-6f, 0.0f);
    const size_t f = sizeof(float);
    ggml_tensor * pre  = ggml_view_2d(ctx, hc, n_hc, n_tok, n_hc*f, 0);
    ggml_tensor * post = ggml_view_2d(ctx, hc, n_hc, n_tok, n_hc*f, n_hc*n_tok*f);
    ggml_tensor * comb = ggml_view_3d(ctx, hc, n_hc, n_hc, n_tok, n_hc*f, n_hc*n_hc*f, 2*n_hc*n_tok*f);
    ggml_tensor * res = s.x, * pos = s.pos, * n_visible = s.n_visible, * raw_mask = s.raw_mask;

    int nt = n_tok;
    if (tail_first) {
        nt        = n_tail;
        cur       = ggml_view_2d(ctx, cur, n_embd, nt, cur->nb[1], off*cur->nb[1]);
        pos       = ggml_view_1d(ctx, pos, nt, off*pos->nb[0]);
        res       = ggml_view_3d(ctx, res, n_embd, n_hc, nt, res->nb[1], res->nb[2], off*res->nb[2]);
        pre       = ggml_view_2d(ctx, pre, n_hc, nt, pre->nb[1], off*pre->nb[1]);
        post      = ggml_view_2d(ctx, post, n_hc, nt, post->nb[1], off*post->nb[1]);
        comb      = ggml_view_3d(ctx, comb, n_hc, n_hc, nt, comb->nb[1], comb->nb[2], off*comb->nb[2]);
        n_visible = ggml_view_2d(ctx, n_visible, 1, nt, n_visible->nb[1], off*n_visible->nb[1]);
        raw_mask  = ggml_view_2d(ctx, raw_mask, raw_mask->ne[0], nt, raw_mask->nb[1], off*raw_mask->nb[1]);
    }
    if (const int n_pad = GGML_PAD(nt, GGML_KQ_MASK_PAD) - (int) raw_mask->ne[1]; n_pad > 0) {
        ggml_tensor * pad = ggml_fill(ctx, ggml_new_tensor_2d(ctx, raw_mask->type, raw_mask->ne[0], n_pad), -INFINITY);
        raw_mask = ggml_concat(ctx, raw_mask, pad, 1);
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    auto rope = [&](ggml_tensor * t) {
        return ggml_rope_ext_inplace(ctx, t, pos, nullptr, n_rot, 0, 0, 10000.f, 1.f, 0.f, 1.f, 32.f, 1.f);
    };

    ggml_tensor * q  = rope(ggml_reshape_3d(ctx, ggml_mul_mat(ctx, s.wq, cur), d, n_head, nt));
    ggml_tensor * iq = rope(ggml_reshape_3d(ctx, ggml_mul_mat(ctx, s.wiq, cur), d, n_ihead, nt));
    ggml_tensor * iw = ggml_mul_mat(ctx, s.wiw, cur);

    // the blocks with the best row, and the best rows inside them
    ggml_tensor * top = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_top, nt);
    ggml_tensor * blk = ggml_indexer_topk(ctx, s.ik, iq, iw, n_visible, nullptr, GGML_UNARY_OP_RELU, n_kv/block/4, block, true, top);
    ggml_build_forward_expand(gf, blk);

    ggml_tensor * idx = ggml_mask_to_index_topk(ctx, raw_mask, top, n_visible, GGML_PAD(n_swa + n_top, 256));
    ggml_tensor * k = ggml_permute(ctx, ggml_concat(ctx, s.raw_k, s.comp_k, 2), 0, 2, 1, 3);
    ggml_tensor * a = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), k, k, nullptr, 1.0f/std::sqrt((float) d), 0.0f, 0.0f);
    a->src[5] = idx;
    ggml_flash_attn_ext_set_prec(a, GGML_PREC_F32);
    ggml_flash_attn_ext_lazy_kv(a);
    a = ggml_mul_mat(ctx, s.wo, ggml_reshape_2d(ctx, a, d*n_head, nt));
    ggml_tensor * y = ggml_hc_post(ctx, a, post, res, comb);
    ggml_build_forward_expand(gf, y);
    ggml_graph_compute_with_ctx(ctx, gf, n_threads);

    // the last tokens
    const size_t first = nt - n_tail;
    layer_out r;
    auto yf = (const float *) y->data;
    r.y.assign(yf + first*n_embd*n_hc, yf + (size_t) nt*n_embd*n_hc);
    auto pf = (const float *) pre->data;
    r.pre.assign(pf + first*n_hc, pf + (size_t) nt*n_hc);
    auto rows = [&](const ggml_tensor * t) {
        const size_t n = t->ne[0];
        auto p = (const int32_t *) t->data;
        std::vector<int32_t> v(p + first*n, p + (size_t) nt*n);
        for (int j = 0; j < n_tail; ++j) std::sort(v.begin() + j*n, v.begin() + (j + 1)*n);
        return v;
    };
    r.top = rows(top);
    r.blk = rows(blk);
    return r;
}

static void test(int n_tok, int n_tail, int n_kv, int n_threads) {
    ggml_init_params ip = { (size_t) 768 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    layer_data s;
    s.x        = fill(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_hc, n_tok), 1.0f);
    s.cur      = fill(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tok), 3.0f);
    s.mixes    = fill(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_hc*n_hc + 2*n_hc, n_tok), 1.0f);
    s.hc_scale = fill(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3), 1.0f);
    s.hc_bias  = fill(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_hc*n_hc + 2*n_hc), 1.0f);
    s.wq       = new_q8_r8(ctx, n_embd, d*n_head);
    s.wiq      = new_q8_r8(ctx, n_embd, d*n_ihead);
    s.wiw      = fill(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_ihead), 0.05f);
    s.wo       = new_q8_r8(ctx, d*n_head, n_embd);
    s.ik       = fill(ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d, n_kv), 1.0f);

    // the window: the n_swa rows before the batch, then those of its tokens; each token sees the last n_swa up to itself
    const int n_raw = GGML_PAD(n_swa + n_tok, 256);
    s.raw_k    = fill(ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, 1, n_raw), 1.0f);
    s.comp_k   = fill(ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, 1, n_kv), 1.0f);
    s.raw_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_raw, n_tok);
    s.pos      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok);
    s.n_visible = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n_tok);
    const int pos0 = n_kv - n_tok - 7; // the last rows of the padded count are not written yet
    for (int t = 0; t < n_tok; ++t) {
        ((int32_t *) s.pos->data)[t]       = pos0 + t;
        ((int32_t *) s.n_visible->data)[t] = pos0 + t + 1; // a row per token
        for (int c = 0; c < n_raw; ++c) {
            const bool sees = c <= n_swa + t && c > t;
            ((ggml_fp16_t *) s.raw_mask->data)[(size_t) t*n_raw + c] = ggml_fp32_to_fp16(sees ? 0.0f : -INFINITY);
        }
    }

    const layer_out ref = run(ctx, s, n_tok, n_tail, false, n_threads);
    const layer_out out = run(ctx, s, n_tok, n_tail, true,  n_threads);

    double worst = 0; // the largest error of a token, relative to its values
    const size_t nr = n_embd*n_hc;
    for (int t = 0; t < n_tail; ++t) {
        double num = 0, den = 0;
        for (size_t i = t*nr; i < (t + 1)*nr; ++i) {
            num += ((double) out.y[i] - ref.y[i])*((double) out.y[i] - ref.y[i]);
            den += (double) ref.y[i]*ref.y[i];
        }
        const double e = std::sqrt(num/den);
        if (!(e <= worst)) worst = e; // a nan stays
    }
    const bool same = out.top == ref.top && out.blk == ref.blk && out.pre == ref.pre;
    const bool ok   = same && worst < 1e-5;
    printf("%4d tokens, the last %3d, %5d index rows, %2d thread(s): %s, values within %.1e%s  %s\n", n_tok, n_tail, n_kv,
            n_threads, same ? "same rows and blocks" : "OTHER rows or blocks", worst, out.y == ref.y ? " (equal)" : "", ok ? "ok" : "FAILED");
    if (!ok) n_fail++;
    ggml_free(ctx);
}

int main() {
    for (int n_threads : { 1, 4, 7 }) {
        test( 257, 256, 2048, n_threads);
        test( 600, 256, 2048, n_threads);
        test(1024, 256, 4096, n_threads);
        test( 520, 150, 2048, n_threads); // --dsv41-replay-keep, not a multiple of the padding of the masks
    }
    printf(n_fail ? "%d case(s) FAILED\n" : "OK\n", n_fail);
    return n_fail ? 1 : 0;
}
