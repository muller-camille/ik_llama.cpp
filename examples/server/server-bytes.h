#pragma once

// The bytes of a context checkpoint: some 90 MB, written right after the memory is taken. A std::vector<uint8_t> fills them
// with zeros first, which takes as long as writing them. These are left as they are until they are written.

#include <cstdint>
#include <memory>
#include <new>
#include <utility>
#include <vector>

template <typename T>
struct server_no_fill_allocator : std::allocator<T> {
    template <typename U> struct rebind { using other = server_no_fill_allocator<U>; };
    server_no_fill_allocator() = default;
    template <typename U> server_no_fill_allocator(const server_no_fill_allocator<U> &) noexcept {}

    template <typename U> void construct(U * p) noexcept { ::new ((void *) p) U; }
    template <typename U, typename... Args> void construct(U * p, Args &&... args) { ::new ((void *) p) U(std::forward<Args>(args)...); }
};

using server_bytes = std::vector<uint8_t, server_no_fill_allocator<uint8_t>>;

// size bytes in the memory of `spare`, the bytes of a checkpoint that is no longer wanted, where it is large enough and not
// much larger: new memory comes from the system page by page, each one filled with zeros
inline server_bytes server_bytes_from(server_bytes && spare, size_t size) {
    server_bytes data;
    if (spare.capacity() >= size && spare.capacity() <= size + size/2) {
        data = std::move(spare);
    }
    data.resize(size);
    return data;
}
