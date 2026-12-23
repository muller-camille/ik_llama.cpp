#include "llama-numa-shard.h"
#include "llama-impl.h"
#include "llama.h"

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cstring>
#include <memory>

#ifdef __linux__
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

uint64_t llama_numa_hash(const void * data, size_t size, uint64_t h) {
    const unsigned char * p = (const unsigned char *) data;
    for (size_t i = 0; i < size; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

template <typename T> static uint64_t hash_value(uint64_t h, const T & v) { return llama_numa_hash(&v, sizeof(v), h); }

static size_t align_up(size_t n, size_t a) { return (n + a - 1) / a * a; }

// blk.<n>.ffn_{up,gate,down}_exps.weight: one matrix per expert; blk.<n>.ffn_gate_up_exps.weight: gate rows, then up rows
static int shard_halves(const char * name) {
    if (strncmp(name, "blk.", 4) != 0) {
        return 0;
    }
    const char * p = name + 4;
    if (*p < '0' || *p > '9') {
        return 0;
    }
    while (*p >= '0' && *p <= '9') {
        ++p;
    }
    if (strcmp(p, ".ffn_up_exps.weight") == 0 || strcmp(p, ".ffn_gate_exps.weight") == 0 ||
        strcmp(p, ".ffn_down_exps.weight") == 0) {
        return 1;
    }
    if (strcmp(p, ".ffn_gate_up_exps.weight") == 0) {
        return 2;
    }
    return 0;
}

void llama_numa_shard_layout_make(const struct gguf_context * gguf, struct ggml_context * meta, llama_numa_shard_layout & layout) {
    layout = {};
    layout.data_offset = gguf_get_data_offset(gguf);
    size_t part_end[2] = { LLAMA_NUMA_PART_ALIGN, LLAMA_NUMA_PART_ALIGN }; // the header takes the first huge page

    uint64_t h = hash_value(0xcbf29ce484222325ull, LLAMA_NUMA_PART_VERSION);
    const int n_tensors = gguf_get_n_tensors(gguf);
    for (int i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gguf, i);
        const int n_halves = shard_halves(name);
        const ggml_tensor * t = n_halves ? ggml_get_tensor(meta, name) : nullptr;
        if (!t || ggml_n_dims(t) != 3 || t->ne[2] < 2 || t->ne[1] % n_halves != 0) {
            continue;
        }
        switch (t->type) {
            case GGML_TYPE_I8: case GGML_TYPE_I16: case GGML_TYPE_I32: case GGML_TYPE_I64: continue;
            default: break;
        }
        const int64_t unit = t->ne[1] / n_halves;
        // both nodes get a multiple of 16 rows: whole groups of the repacked types (4, 8 or 16 rows)
        if (unit < 64 || unit % 16 != 0 || t->nb[2] != t->nb[1]*t->ne[1] || ggml_nbytes(t) != t->nb[2]*t->ne[2]) {
            continue;
        }

        llama_numa_shard_tensor s;
        s.name     = name;
        s.type     = t->type;
        s.ne[0]    = t->ne[0]; s.ne[1] = t->ne[1]; s.ne[2] = t->ne[2];
        s.offs     = layout.data_offset + gguf_get_tensor_offset(gguf, i);
        s.nbytes   = ggml_nbytes(t);
        s.nb01     = t->nb[1];
        s.nb02     = t->nb[2];
        s.n_halves = n_halves;
        s.unit     = unit;
        const int64_t b = (unit / 2) & ~(int64_t) 15;
        s.row0[0] = 0; s.nrows[0] = b;
        s.row0[1] = b; s.nrows[1] = unit - b;
        for (int k = 0; k < 2; ++k) {
            s.part_nb02[k] = (size_t) n_halves * s.nrows[k] * s.nb01;
            s.part_offs[k] = part_end[k];
            part_end[k]    = align_up(part_end[k] + s.part_nb02[k] * s.ne[2], LLAMA_NUMA_PART_ALIGN);
        }

        h = llama_numa_hash(s.name.data(), s.name.size(), h);
        h = hash_value(h, (int32_t) s.type);
        for (int d = 0; d < 3; ++d) h = hash_value(h, s.ne[d]);
        h = hash_value(h, (uint64_t) s.offs);
        h = hash_value(h, (uint64_t) s.nb01);
        h = hash_value(h, s.n_halves);
        for (int k = 0; k < 2; ++k) {
            h = hash_value(h, s.row0[k]);
            h = hash_value(h, s.nrows[k]);
            h = hash_value(h, (uint64_t) s.part_offs[k]);
        }
        layout.tensors.push_back(std::move(s));
    }
    layout.part_size[0] = layout.tensors.empty() ? LLAMA_NUMA_PART_ALIGN : part_end[0];
    layout.part_size[1] = layout.tensors.empty() ? LLAMA_NUMA_PART_ALIGN : part_end[1];
    layout.hash = h;
}

#ifdef __linux__

static const char k_magic[8] = { 'I', 'K', 'S', 'H', 'A', 'R', 'D', '1' };

bool llama_numa_part_read_header(const std::string & path, llama_numa_part_header & header) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    const ssize_t n = pread(fd, &header, sizeof(header), 0);
    close(fd);
    return n == (ssize_t) sizeof(header) && memcmp(header.magic, k_magic, sizeof(k_magic)) == 0;
}

namespace {

struct fd_closer {
    int fd = -1;
    ~fd_closer() { if (fd >= 0) close(fd); }
};

bool read_all(int fd, void * buf, size_t size, size_t offs) {
    char * p = (char *) buf;
    while (size > 0) {
        const ssize_t n = pread(fd, p, std::min<size_t>(size, 1u << 30), (off_t) offs);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        p += n; size -= (size_t) n; offs += (size_t) n;
    }
    return true;
}

bool write_all(int fd, const void * buf, size_t size, size_t offs) {
    const char * p = (const char *) buf;
    while (size > 0) {
        const ssize_t n = pwrite(fd, p, std::min<size_t>(size, 1u << 30), (off_t) offs);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        p += n; size -= (size_t) n; offs += (size_t) n;
    }
    return true;
}

std::string base_name(const std::string & path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

} // namespace

int llama_numa_split_file(const char * src, const char * dir0, const char * dir1, bool check_only, uint64_t * bytes_to_write) {
    if (bytes_to_write) {
        *bytes_to_write = 0;
    }
    const std::string src_path = src;
    const std::string dst[2]  = { std::string(dir0) + "/" + base_name(src_path), std::string(dir1) + "/" + base_name(src_path) };
    const std::string part[2] = { llama_numa_part_path(dst[0]), llama_numa_part_path(dst[1]) };

    fd_closer in;
    in.fd = open(src, O_RDONLY | O_CLOEXEC);
    struct stat st;
    if (in.fd < 0 || fstat(in.fd, &st) != 0) {
        LLAMA_LOG_ERROR("%s: cannot open %s: %s\n", __func__, src, strerror(errno));
        return -1;
    }
    for (int k = 0; k < 2; ++k) {
        struct stat sd;
        if (stat(dst[k].c_str(), &sd) == 0 && sd.st_dev == st.st_dev && sd.st_ino == st.st_ino) {
            LLAMA_LOG_ERROR("%s: %s is the file to split itself\n", __func__, dst[k].c_str());
            return -1;
        }
    }
    const size_t  src_size  = (size_t) st.st_size;
    const int64_t src_mtime = (int64_t) st.st_mtim.tv_sec * 1000000000 + st.st_mtim.tv_nsec;

    ggml_context * meta = nullptr;
    gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ &meta };
    gguf_context * gguf = gguf_init_from_file(src, gp);
    if (!gguf) {
        LLAMA_LOG_ERROR("%s: %s is not a GGUF file\n", __func__, src);
        return -1;
    }
    llama_numa_shard_layout layout;
    llama_numa_shard_layout_make(gguf, meta, layout);
    gguf_free(gguf);
    ggml_free(meta);

    std::vector<char> head(layout.data_offset);
    if (!read_all(in.fd, head.data(), head.size(), 0)) {
        LLAMA_LOG_ERROR("%s: cannot read %s\n", __func__, src);
        return -1;
    }
    const uint64_t header_hash = llama_numa_hash(head.data(), head.size());

    // the bytes of the file that are not split: written to both copies
    std::vector<std::pair<size_t, size_t>> split_ranges;
    size_t split_bytes = 0;
    for (const auto & t : layout.tensors) {
        split_ranges.emplace_back(t.offs, t.offs + t.nbytes);
        split_bytes += t.nbytes;
    }
    std::sort(split_ranges.begin(), split_ranges.end());
    const uint64_t to_write = 2*(uint64_t) (src_size - split_bytes) + layout.part_size[0] + layout.part_size[1];

    bool up_to_date = true;
    for (int k = 0; k < 2 && up_to_date; ++k) {
        llama_numa_part_header ph;
        struct stat sd, sp;
        up_to_date = llama_numa_part_read_header(part[k], ph) && ph.version == LLAMA_NUMA_PART_VERSION && ph.node == (uint32_t) k &&
            ph.source_size == src_size && ph.source_mtime_ns == src_mtime && ph.header_hash == header_hash &&
            ph.layout_hash == layout.hash && ph.part_size == layout.part_size[k] && ph.n_tensors == layout.tensors.size() &&
            stat(dst[k].c_str(), &sd) == 0 && (size_t) sd.st_size == src_size &&
            stat(part[k].c_str(), &sp) == 0 && (size_t) sp.st_size == layout.part_size[k];
    }
    if (up_to_date) {
        return 0;
    }
    if (bytes_to_write) {
        *bytes_to_write = to_write;
    }
    if (check_only) {
        return 1;
    }

    LLAMA_LOG_INFO("%s: %s: %zu expert weights (%.2f GiB) split between %s (%.2f GiB) and %s (%.2f GiB), %.2f GiB in both\n",
            __func__, base_name(src_path).c_str(), layout.tensors.size(), split_bytes / 1073741824.0,
            dir0, layout.part_size[0] / 1073741824.0, dir1, layout.part_size[1] / 1073741824.0,
            (src_size - split_bytes) / 1073741824.0);

    // the old files go first: their memory is freed before the new ones take theirs (a RAM disk holds one set)
    for (int k = 0; k < 2; ++k) {
        unlink(part[k].c_str());
        unlink(dst[k].c_str());
    }
    std::string tmp_dst[2], tmp_part[2];
    fd_closer out_dst[2], out_part[2];
    auto fail = [&](const char * what, const std::string & path) {
        LLAMA_LOG_ERROR("%s: %s %s: %s\n", __func__, what, path.c_str(), strerror(errno));
        for (int k = 0; k < 2; ++k) {
            if (!tmp_dst[k].empty())  unlink(tmp_dst[k].c_str());
            if (!tmp_part[k].empty()) unlink(tmp_part[k].c_str());
        }
        return -1;
    };
    for (int k = 0; k < 2; ++k) {
        tmp_dst[k]  = dst[k] + ".tmp";
        tmp_part[k] = part[k] + ".tmp";
        out_dst[k].fd  = open(tmp_dst[k].c_str(),  O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (out_dst[k].fd < 0) return fail("cannot create", tmp_dst[k]);
        out_part[k].fd = open(tmp_part[k].c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (out_part[k].fd < 0) return fail("cannot create", tmp_part[k]);
        // the size first: what is not written stays a hole, which takes no memory
        if (ftruncate(out_dst[k].fd, (off_t) src_size) != 0)               return fail("cannot size", tmp_dst[k]);
        if (ftruncate(out_part[k].fd, (off_t) layout.part_size[k]) != 0)   return fail("cannot size", tmp_part[k]);
    }

    const size_t k_buf = 64u << 20;
    std::vector<char> buf(k_buf);
    size_t done = 0, next_report = 0;
    const char * fn = __func__;
    auto report = [&](size_t n) {
        done += n;
        if (done >= next_report) {
            LLAMA_LOG_INFO("%s: %s: %3.0f%%\n", fn, base_name(src_path).c_str(), 100.0 * done / std::max<size_t>(1, src_size));
            next_report = done + (8ull << 30);
        }
    };

    // what is not split, to both copies
    size_t pos = 0;
    for (size_t r = 0; r <= split_ranges.size(); ++r) {
        const size_t end = r < split_ranges.size() ? split_ranges[r].first : src_size;
        while (pos < end) {
            const size_t n = std::min(k_buf, end - pos);
            if (!read_all(in.fd, buf.data(), n, pos)) return fail("cannot read", src_path);
            for (int k = 0; k < 2; ++k) {
                if (!write_all(out_dst[k].fd, buf.data(), n, pos)) return fail("cannot write", tmp_dst[k]);
            }
            pos += n;
            report(n);
        }
        if (r < split_ranges.size()) {
            pos = std::max(pos, split_ranges[r].second);
        }
    }

    // the expert weights: each node's rows of each expert, one expert after the other
    for (const auto & t : layout.tensors) {
        if (buf.size() < t.nb02) {
            buf.resize(t.nb02);
        }
        for (int64_t e = 0; e < t.ne[2]; ++e) {
            if (!read_all(in.fd, buf.data(), t.nb02, t.offs + e*t.nb02)) return fail("cannot read", src_path);
            for (int k = 0; k < 2; ++k) {
                const size_t rows_bytes = (size_t) t.nrows[k] * t.nb01;
                for (int h = 0; h < t.n_halves; ++h) {
                    const char * from = buf.data() + (h*t.unit + t.row0[k]) * t.nb01;
                    if (!write_all(out_part[k].fd, from, rows_bytes, t.part_offs[k] + e*t.part_nb02[k] + h*rows_bytes)) {
                        return fail("cannot write", tmp_part[k]);
                    }
                }
            }
            report(t.nb02);
        }
    }

    // the header last: a part file without it is not one
    for (int k = 0; k < 2; ++k) {
        llama_numa_part_header ph = {};
        memcpy(ph.magic, k_magic, sizeof(k_magic));
        ph.version         = LLAMA_NUMA_PART_VERSION;
        ph.node            = (uint32_t) k;
        ph.source_size     = src_size;
        ph.source_mtime_ns = src_mtime;
        ph.header_hash     = header_hash;
        ph.layout_hash     = layout.hash;
        ph.part_size       = layout.part_size[k];
        ph.n_tensors       = layout.tensors.size();
        if (!write_all(out_part[k].fd, &ph, sizeof(ph), 0)) return fail("cannot write", tmp_part[k]);
    }
    for (int k = 0; k < 2; ++k) {
        if (close(out_part[k].fd) != 0) { out_part[k].fd = -1; return fail("cannot write", tmp_part[k]); }
        out_part[k].fd = -1;
        if (close(out_dst[k].fd) != 0)  { out_dst[k].fd = -1;  return fail("cannot write", tmp_dst[k]); }
        out_dst[k].fd = -1;
    }
    for (int k = 0; k < 2; ++k) {
        if (rename(tmp_part[k].c_str(), part[k].c_str()) != 0) return fail("cannot rename", tmp_part[k]);
        tmp_part[k].clear();
        if (rename(tmp_dst[k].c_str(), dst[k].c_str()) != 0)   return fail("cannot rename", tmp_dst[k]);
        tmp_dst[k].clear();
    }
    return 0;
}

#else

bool llama_numa_part_read_header(const std::string &, llama_numa_part_header &) {
    return false;
}

int llama_numa_split_file(const char *, const char *, const char *, bool, uint64_t * bytes_to_write) {
    if (bytes_to_write) *bytes_to_write = 0;
    LLAMA_LOG_ERROR("%s: --numa-shard is only supported on Linux\n", __func__);
    return -1;
}

#endif
