// llama_kv_cache::cells_seq_rm(), which goes only through the blocks of cells that can hold the positions to remove,
// against the plain way through all the cells: the same cells, the same count of used ones, the same first free cell.
// After each removal, cells_seq_pos_max() and cells_seq_ranges(), which skip the blocks without cells in use, as well.
// And the refused tokens of a draft in a large context: how many cells it looks at.

#include "../src/llama-arch.h"
#include "../src/llama-context.h"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

static std::mt19937 rng(2912);
static int rnd(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }

static uint32_t plain_seq_rm(llama_kv_cache & cache, llama_seq_id seq_id, llama_pos p0, llama_pos p1, bool reset_src) {
    uint32_t new_head = cache.size;
    for (uint32_t i = 0; i < cache.size; ++i) {
        if (cache.cells[i].pos >= p0 && cache.cells[i].pos < p1) {
            if (seq_id < 0) {
                cache.cells[i].seq_id.clear();
            } else if (cache.cells[i].has_seq_id(seq_id)) {
                cache.cells[i].seq_id.erase(seq_id);
            } else {
                continue;
            }
            if (cache.cells[i].is_empty()) {
                if (cache.cells[i].pos >= 0) cache.used--;
                cache.cells[i].pos = -1;
                if (reset_src) cache.cells[i].src = i;
                if (new_head == cache.size) new_head = i;
            }
        }
    }
    return new_head;
}

static void resize(llama_kv_cache & cache, uint32_t size) {
    cache.size = size;
    cache.cells.assign(size, llama_kv_cell());
}

// n tokens from position pos on in the first free run of cells from `from` on. False if there is none
static bool append(llama_kv_cache & cache, uint32_t from, uint32_t n, llama_pos pos, const std::vector<llama_seq_id> & seqs) {
    for (uint32_t h = from; h + n <= cache.size; ++h) {
        uint32_t k = 0;
        while (k < n && cache.cells[h + k].pos < 0) ++k;
        if (k < n) { h += k; continue; }
        for (uint32_t i = 0; i < n; ++i) {
            cache.cells[h + i].pos = pos + i;
            cache.cells[h + i].seq_id.insert(seqs.begin(), seqs.end());
            cache.pos_written(h + i, pos + i);
        }
        cache.used += n;
        return true;
    }
    return false;
}

static bool same(const llama_kv_cache & a, const llama_kv_cache & b) {
    if (a.used != b.used) return false;
    for (uint32_t i = 0; i < a.size; ++i) {
        const auto & x = a.cells[i], & y = b.cells[i];
        if (x.pos != y.pos || x.src != y.src || x.seq_id != y.seq_id) return false;
    }
    return true;
}

static llama_pos plain_pos_max(const llama_kv_cache & cache, llama_seq_id seq_id) {
    llama_pos result = 0;
    for (uint32_t i = 0; i < cache.size; ++i) {
        if (cache.cells[i].has_seq_id(seq_id)) result = std::max(result, cache.cells[i].pos);
    }
    return result;
}

static std::vector<std::pair<uint32_t, uint32_t>> plain_ranges(const llama_kv_cache & cache, llama_seq_id seq_id) {
    std::vector<std::pair<uint32_t, uint32_t>> r;
    for (uint32_t i = 0; i < cache.size; ++i) {
        if (!(seq_id == -1 ? !cache.cells[i].is_empty() : cache.cells[i].has_seq_id(seq_id))) continue;
        if (!r.empty() && r.back().second == i) r.back().second++; else r.push_back({ i, i + 1 });
    }
    return r;
}

int main() {
    int n_rm = 0, n_fail = 0, n_looks = 0;
    for (int round = 0; round < 60; ++round) {
        const uint32_t size = round%3 == 0 ? rnd(1, 900) : rnd(1000, 9000);
        llama_kv_cache a, b;
        resize(a, size);
        a.recurrent = round%20 == 19;
        a.hybrid    = round%20 == 18;
        resize(b, size);
        llama_pos next[3] = { 0, 0, 0 };
        for (int step = 0; step < 150; ++step) {
            const llama_seq_id s = rnd(0, 2);
            const uint32_t n = rnd(0, 9) ? rnd(1, 6) : rnd(1, 1 + size/4), from = rnd(0, 3) ? 0 : rnd(0, size - 1);
            std::vector<llama_seq_id> seqs = { s };
            if (rnd(0, 4) == 0) seqs.push_back((s + 1)%3);
            const bool ok = append(a, from, n, next[s], seqs);
            if (ok != append(b, from, n, next[s], seqs)) { printf("FAILED: the copies differ\n"); return 1; }
            if (ok) next[s] += n;
            if (rnd(0, 30) == 0) a.pos_forget();
            if (rnd(0, 25) == 0) {   // positions moved, as a context shift does
                a.pos_forget();
                for (uint32_t i = 0; i < size; ++i) if (a.cells[i].pos >= 5) { a.cells[i].pos += 3; b.cells[i].pos += 3; }
                for (auto & p : next) p += 3;
            }
            llama_pos p0, p1 = std::numeric_limits<llama_pos>::max();
            switch (rnd(0, 6)) {
                case 0:  p0 = 0; break;                                                 // the whole sequence
                case 1:  p0 = rnd(0, next[s]); p1 = p0 + rnd(0, 50); break;            // some in the middle
                case 2:  p0 = rnd(0, next[s] + 10); break;
                default: p0 = std::max(0, next[s] - rnd(0, 4)); break;                 // the end of a draft
            }
            const llama_seq_id who = rnd(0, 20) == 0 ? -1 : rnd(0, 9) ? s : 7;
            const bool src = rnd(0, 1);
            const uint32_t fa = a.cells_seq_rm(who, p0, p1, src), fb = plain_seq_rm(b, who, p0, p1, src);
            if (p1 == std::numeric_limits<llama_pos>::max() && (who == s || who < 0)) next[s] = std::min(next[s], p0);
            ++n_rm;
            if (rnd(0, 20) == 0) a.pos_forget();
            for (llama_seq_id q = -1; q < 4; ++q) {
                ++n_looks;
                if ((q >= 0 && a.cells_seq_pos_max(q) != plain_pos_max(b, q)) || a.cells_seq_ranges(q) != plain_ranges(b, q)) {
                    if (n_fail++ < 10) printf("FAILED: %u cells, step %d: the cells of sequence %d\n", size, step, q);
                }
            }
            bool bounds = true;
            for (size_t k = 0; k < a.pos_bound.size(); ++k) {
                for (uint32_t i = k*a.pos_block; i < std::min<uint32_t>(size, (k + 1)*a.pos_block); ++i) bounds = bounds && a.cells[i].pos <= a.pos_bound[k];
            }
            if (fa != fb || !same(a, b) || !bounds) {
                if (n_fail++ < 10) printf("FAILED: %u cells, step %d, sequence %d, positions %d to %d: first free cell %u, not %u%s\n", size, step, who, p0, p1, fa, fb, bounds ? "" : ", wrong bounds");
            }
        }
    }

    // A conversation of 300,000 tokens in 1,048,576 cells, then drafts whose last tokens are refused, in a cache of the
    // kind that DeepSeek-V4.1 has
    llama_kv_cache c;
    c.recurrent = llm_arch_is_recurrent(LLM_ARCH_DEEPSEEK41);
    c.hybrid    = llm_arch_is_hybrid(LLM_ARCH_DEEPSEEK41);
    resize(c, 1 << 20);
    append(c, 0, 300000, 0, { 0 });
    uint32_t seen = 0, most = 0;
    c.cells_seq_rm(0, 299999, std::numeric_limits<llama_pos>::max(), false, &seen);
    const bool first_all = seen == c.size;
    uint32_t at = 299999;
    for (int step = 0; step < 2000; ++step) {
        const int n = rnd(1, 6), kept = rnd(1, n);
        append(c, at, n, at, { 0 });
        c.cells_seq_rm(0, at + kept, std::numeric_limits<llama_pos>::max(), false, &seen);
        most = std::max(most, seen);
        at += kept;
    }
    // what a checkpoint looks at: the last tokens for the position, the cells in use for the rest
    uint32_t seen_max = 0, seen_ranges = 0;
    const bool looks = c.cells_seq_pos_max(0, &seen_max) == (llama_pos) at - 1 && seen_max <= 2*c.pos_block &&
        c.cells_seq_ranges(0, &seen_ranges) == std::vector<std::pair<uint32_t, uint32_t>>{ { 0, at } } && seen_ranges < at + c.pos_block;
    if (!looks) { ++n_fail; printf("FAILED: %u cells looked at for the last position, %u for the ranges\n", seen_max, seen_ranges); }
    const bool few = first_all && most <= 2*c.pos_block && c.used == at;
    if (!few) { ++n_fail; printf("FAILED: up to %u cells looked at for a draft, %u used, %u expected\n", most, c.used, at); }
    printf("%d removals as through all the cells, %d not; for the refused tokens of a draft at most %u of %u cells are looked at\n", n_rm - n_fail, n_fail, most, c.size);
    printf("%d looks at the cells of a sequence as through all of them; for a checkpoint %u cells for the last position, %u for the ranges\n", n_looks, seen_max, seen_ranges);
    return n_fail ? 1 : 0;
}
