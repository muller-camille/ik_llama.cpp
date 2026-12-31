#pragma once

#include <algorithm>
#include <cstdint>

// The mask of a sliding window over rows that lie in the order of their positions (--swa-compress): row i is that of position
// pos_base + i - row_base, from row_base up to row_end. A token at position p sees the rows of the positions from
// p - window + 1 to p, which are one stretch: column c of its line is row win_off + c. Value by value, looking at each position,
// the mask of a batch of 2048 tokens took one thread 12 ms (rhel8-b5497).
struct llama_window_mask {
    int64_t width;      // columns of the mask
    int64_t win_off;    // the row of the first one
    int64_t row_base;
    int64_t row_end;
    int64_t pos_base;
    int64_t window;

    template <typename T>
    void fill_line(T * line, int64_t pos, T hidden, T seen) const {
        const int64_t row   = row_base + pos - pos_base;                 // that of the token itself
        const int64_t from  = std::max(row_base, row - window + 1), to = std::min(row_end, row + 1);
        const int64_t first = std::min(std::max<int64_t>(from - win_off, 0), width);
        const int64_t last  = std::min(std::max(to - win_off, first), width);
        std::fill(line,         line + first, hidden);
        std::fill(line + first, line + last,  seen);
        std::fill(line + last,  line + width, hidden);
    }
};
