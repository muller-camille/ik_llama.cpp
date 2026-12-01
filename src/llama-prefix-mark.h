#pragma once

// The mark of what a sequence holds: how many positions, the last one, and two sums over its (position, token)
// pairs. Two sequences have the same mark when they hold the same tokens at the same positions, in whatever
// order their cells are stored.
//
// A partial state made with LLAMA_STATE_SEQ_FLAGS_PREFIX_IN_PLACE leaves out the rows that only depend on the
// tokens before it (the compressed rows of DeepSeek-V4.1). It carries the mark of the sequence it was made on,
// and is restored only into a sequence whose positions up to the same last one give the same mark: the rows it
// counts on are then the ones that are there.

#include <cstdint>

struct llama_prefix_mark {
    int32_t  pos_max = -1; // the last position
    uint32_t n       = 0;  // how many positions
    uint64_t h1      = 0;
    uint64_t h2      = 0;

    static uint64_t mix(uint64_t x) {
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    }

    // a position and its token; the order of the calls does not matter
    void add(int32_t pos, int32_t tok) {
        const uint64_t x = ((uint64_t) (uint32_t) pos << 32) | (uint32_t) tok;
        h1 += mix(x);
        h2 += mix(x ^ 0xd6e8feb86659fd93ull) | 1ull;
        if (pos > pos_max) {
            pos_max = pos;
        }
        ++n;
    }

    bool operator==(const llama_prefix_mark & o) const {
        return pos_max == o.pos_max && n == o.n && h1 == o.h1 && h2 == o.h2;
    }
    bool operator!=(const llama_prefix_mark & o) const {
        return !(*this == o);
    }
};
