#pragma once

// --numa-shard: a model file split between two NUMA nodes.
//
// llama_numa_split_file() writes, in the directory of each node, a copy of the GGUF file in which the data of the
// expert weights is left out (a sparse file: the same size, the same bytes elsewhere), and <name>.ikshard with that
// node's rows of the expert weights, packed one expert after the other. The loader maps the two copies as for
// --numa-mirror and registers each expert weight with ggml_numa_shard_add(): node k computes its rows from its part.
// Only this layout decides which tensors are split and where their rows go, for the tool and for the loader alike.

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

constexpr uint32_t    LLAMA_NUMA_PART_VERSION = 1;
constexpr size_t      LLAMA_NUMA_PART_ALIGN   = 2u << 20; // a huge page: each tensor's rows start on one
constexpr const char * LLAMA_NUMA_PART_SUFFIX = ".ikshard";

struct llama_numa_shard_tensor {
    std::string name;
    ggml_type   type;
    int64_t     ne[3];
    size_t      offs;          // data offset in the GGUF file
    size_t      nbytes;
    size_t      nb01, nb02;
    int         n_halves;      // 2 for a merged gate/up weight
    int64_t     unit;          // rows of one matrix of an expert
    int64_t     row0[2], nrows[2];
    size_t      part_offs[2];  // where node k's rows of the tensor start in its part file
    size_t      part_nb02[2];  // bytes of one expert there
};

struct llama_numa_shard_layout {
    std::vector<llama_numa_shard_tensor> tensors;
    size_t   data_offset  = 0;           // end of the GGUF header: start of the tensor data
    size_t   part_size[2] = { 0, 0 };
    uint64_t hash         = 0;
};

// the header at the start of a part file (the rows start at LLAMA_NUMA_PART_ALIGN)
struct llama_numa_part_header {
    char     magic[8];        // "IKSHARD1"
    uint32_t version;
    uint32_t node;
    uint64_t source_size;     // the GGUF file split
    int64_t  source_mtime_ns;
    uint64_t header_hash;     // of the GGUF file's bytes [0, data_offset)
    uint64_t layout_hash;
    uint64_t part_size;
    uint64_t n_tensors;
};

uint64_t llama_numa_hash(const void * data, size_t size, uint64_t h = 0xcbf29ce484222325ull);

// the layout of a GGUF file read without its data (gguf_init_from_file with no_alloc and a ggml context)
void llama_numa_shard_layout_make(const struct gguf_context * gguf, struct ggml_context * meta, llama_numa_shard_layout & layout);

// reads the header of a part file; false if it cannot be read or is not one
bool llama_numa_part_read_header(const std::string & path, llama_numa_part_header & header);

// the part file of a model file: <path>.ikshard
inline std::string llama_numa_part_path(const std::string & path) { return path + LLAMA_NUMA_PART_SUFFIX; }
