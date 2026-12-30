#pragma once

// Copies between places in memory, made by several threads: the rows of the caches that go into a checkpoint, some 90 MB.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <system_error>
#include <thread>
#include <vector>

struct llama_copy {
    void       * dst;
    const void * src;
    size_t       size;
};

// Makes all the copies, none of which reads or writes what another one writes, with up to n_threads threads, this one
// included: fewer for a few MB, or where the system gives no more.
inline void llama_copy_all(const std::vector<llama_copy> & copies, int n_threads) {
    constexpr size_t k_piece = 1 << 20;
    std::vector<llama_copy> pieces;
    for (const auto & c : copies) {
        for (size_t at = 0; at < c.size; at += k_piece) {
            pieces.push_back({ (uint8_t *) c.dst + at, (const uint8_t *) c.src + at, std::min(k_piece, c.size - at) });
        }
    }
    std::atomic<size_t> next{0};
    const auto work = [&] {
        for (size_t i = next++; i < pieces.size(); i = next++) {
            memcpy(pieces[i].dst, pieces[i].src, pieces[i].size);
        }
    };
    std::vector<std::thread> threads;
    const size_t n_more = std::min((size_t) std::max(1, n_threads), pieces.size()/2 + 1) - 1;
    try {
        for (size_t i = 0; i < n_more; ++i) threads.emplace_back(work);
    } catch (const std::system_error &) {
        // those that started, and this one, do it all
    }
    work();
    for (auto & t : threads) t.join();
}
