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

// The bytes of a checkpoint that is kept: in memory of its own, or where they lie in the file of a conversation that was
// taken back (server-prompt-store.h). Of the 32 checkpoints of a conversation, some GB, one at most is ever restored: the
// others stay where they are until the conversation is set aside again. They are only read.
class server_ckpt_bytes {
public:
    server_ckpt_bytes() = default;
    server_ckpt_bytes(server_bytes && bytes) : own(std::move(bytes)) {}
    // at, n bytes of what `file` keeps in reach (a mapping: it goes with the last checkpoint that lies in it)
    server_ckpt_bytes(std::shared_ptr<const void> file, const uint8_t * at, size_t n) : file(std::move(file)), at(at), n(n) {}

    server_ckpt_bytes(const server_ckpt_bytes &) = default;
    server_ckpt_bytes & operator=(const server_ckpt_bytes &) = default;
    // what is moved from is empty
    server_ckpt_bytes(server_ckpt_bytes && o) noexcept : own(std::move(o.own)), file(std::move(o.file)), at(std::exchange(o.at, nullptr)), n(std::exchange(o.n, 0)) {
        o.own.clear();
    }
    server_ckpt_bytes & operator=(server_ckpt_bytes && o) noexcept {
        if (this != &o) {
            own  = std::move(o.own);
            file = std::move(o.file);
            at   = std::exchange(o.at, nullptr);
            n    = std::exchange(o.n, 0);
            o.own.clear();
            o.file.reset();
        }
        return *this;
    }

    bool            in_file() const { return file != nullptr; }
    const uint8_t * data()    const { return file ? at : own.data(); }
    size_t          size()    const { return file ? n  : own.size(); }
    bool            empty()   const { return size() == 0; }

    // The memory, for another checkpoint (server_bytes_from); nothing if the bytes lie in a file
    server_bytes take() {
        server_bytes res = std::move(own);
        *this = server_ckpt_bytes();
        return res;
    }

private:
    server_bytes                own;
    std::shared_ptr<const void> file;
    const uint8_t *             at = nullptr;
    size_t                      n  = 0;
};
