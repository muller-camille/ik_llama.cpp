// The mask of a sliding window written as one stretch per token (src/llama-window-mask.h) against its definition, column by
// column: random windows, rows that are not there yet or no more, tokens before, in and after them.

#include "../src/llama-window-mask.h"

#include <cstdio>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(23);
    const auto rnd = [&] (int64_t a, int64_t b) { return std::uniform_int_distribution<int64_t>(a, b)(rng); };
    int n_fail = 0;
    long n_seen = 0, n_lines = 0;
    for (int t = 0; t < 100000; ++t) {
        llama_window_mask m;
        m.width    = rnd(1, 400);
        m.row_base = rnd(0, 3) ? 0 : rnd(0, 20);
        m.win_off  = rnd(0, 500);
        m.row_end  = m.row_base + rnd(0, 900);
        m.pos_base = rnd(0, 1) ? 0 : rnd(0, 1000000);
        m.window   = rnd(1, 300);
        const int64_t pos = m.pos_base + rnd(-50, 1000);
        std::vector<uint16_t> line(m.width + 2, 7);
        m.fill_line(line.data() + 1, pos, uint16_t(0xfc00), uint16_t(0));
        bool ok = line.front() == 7 && line.back() == 7;
        for (int64_t c = 0; c < m.width; ++c) {
            const int64_t i = m.win_off + c, cell = m.pos_base + (i - m.row_base);
            const bool seen = cell >= m.pos_base && i < m.row_end && cell <= pos && pos - cell < m.window;
            ok = ok && line[c + 1] == (seen ? 0 : 0xfc00);
            n_seen += seen;
        }
        if (!ok && n_fail++ < 10) {
            printf("FAILED: %ld columns from row %ld, rows %ld to %ld, first position %ld, window %ld, position %ld\n", (long) m.width, (long) m.win_off,
                (long) m.row_base, (long) m.row_end, (long) m.pos_base, (long) m.window, (long) pos);
        }
        ++n_lines;
    }
    printf("%ld lines, %ld rows seen, %d failed\n", n_lines, n_seen, n_fail);
    return n_fail || n_seen == 0 ? 1 : 0;
}
