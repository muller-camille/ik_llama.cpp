#pragma once

// Copies between places in memory, made by several threads: the rows of the caches that go into a checkpoint, some 90 MB, and
// a whole conversation that is set aside or taken back, some GB.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <system_error>
#include <thread>
#include <vector>

struct llama_copy {
    void       * dst;
    const void * src;
    size_t       size;
};

// How many threads copy `size` bytes, n_max at most. A prompt that is read gets a checkpoint after every batch: 50 to 60 ms each on
// the 2-socket server when one thread made them. A conversation of 602,392 tokens, 5.8 GB, was set aside in 1.5 s (rhel8-b5504),
// most of it by one thread. LLAMA_CKPT_THREADS in the environment: so many for everything, 1 as before.
inline int llama_copy_threads(size_t size, int n_max) {
    static const int n_asked = [] {
        const char * env = getenv("LLAMA_CKPT_THREADS");
        return env && env[0] ? std::max(1, std::min(atoi(env), 64)) : 0;
    }();
    const int n = n_asked > 0 ? n_asked : size >= ((size_t) 512 << 20) ? 16 : 8;
    return std::max(1, std::min(n, n_max));
}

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
