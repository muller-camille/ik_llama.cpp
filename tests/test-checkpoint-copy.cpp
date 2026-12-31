// The copies of the rows that go into a context checkpoint, made by several threads (src/llama-copy.h), against memcpy, and the
// bytes of a checkpoint in the memory of an older one (examples/server/server-bytes.h).

#include "../src/llama-copy.h"
#include "../examples/server/server-bytes.h"

#include <cstdio>
#include <random>

static std::mt19937_64 rng(7);
static size_t rnd(size_t a, size_t b) { return std::uniform_int_distribution<size_t>(a, b)(rng); }

int main() {
    int n_cases = 0, n_fail = 0;
    std::vector<uint8_t> src((size_t) 24 << 20);
    for (size_t i = 0; i + 8 <= src.size(); i += 8) { const uint64_t v = rng(); memcpy(src.data() + i, &v, 8); }
    server_bytes older;
    for (int round = 0; round < 60; ++round) {
        // pieces of a few bytes to several MB, now and then an empty one, side by side as in a checkpoint
        std::vector<llama_copy> copies;
        size_t size = 0;
        const int n = (int) rnd(0, 40);
        for (int i = 0; i < n; ++i) {
            const size_t len = rnd(0, 5) == 0 ? 0 : rnd(0, 3) == 0 ? rnd(1, (size_t) 5 << 20) : rnd(1, 300000);
            const size_t from = rnd(0, src.size() - len);
            copies.push_back({ nullptr, src.data() + from, len });
            size += len;
        }
        for (int threads : { 0, 1, 2, 3, 8, 33 }) {
            const size_t   had = older.capacity();
            const uint8_t * at = older.data();
            server_bytes dst = server_bytes_from(std::move(older), size + 1);
            bool ok = dst.size() == size + 1;
            // the memory of the older one is taken where it is large enough and not much larger
            if (had >= size + 1 && had <= size + 1 + (size + 1)/2) ok = ok && dst.data() == at;
            memset(dst.data(), 0xee, dst.size());
            size_t p = 0;
            for (auto & c : copies) { c.dst = dst.data() + p; p += c.size; }
            llama_copy_all(copies, threads);
            for (const auto & c : copies) ok = ok && memcmp(c.dst, c.src, c.size) == 0;
            ok = ok && dst[size] == 0xee;   // nothing past the end
            ++n_cases;
            if (!ok && n_fail++ < 10) printf("FAILED: %d copies, %zu bytes, %d threads\n", n, size, threads);
            older = std::move(dst);
        }
    }
    printf("%d cases, %d failed\n", n_cases, n_fail);
    return n_fail ? 1 : 0;
}
