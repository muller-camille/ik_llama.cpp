// llama-numa-split: split model files between two NUMA nodes for --numa-shard.
//
//   llama-numa-split [--check] DIR0 DIR1 FILE.gguf...
//
// For each file, DIR0 and DIR1 (the RAM disks of node 0 and node 1, e.g. tmpfs mounted with mpol=bind:0 and
// mpol=bind:1) each get a copy of the file without the data of its expert weights (a sparse file of the same size)
// and FILE.gguf.ikshard, with that node's rows of the expert weights. The server then runs with
// -m DIR0/FILE.gguf --numa-mirror DIR1 --numa-shard. Files already split from the same source are left as they are.
//
// --check writes nothing: exit status 0 when every file is split and up to date, 2 when some are not, and the last
// line gives the bytes a split would write ("bytes to write: N").

#include "llama.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static void usage(const char * argv0) {
    fprintf(stderr, "usage: %s [--check] DIR0 DIR1 FILE.gguf...\n", argv0);
}

int main(int argc, char ** argv) {
    bool check = false;
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--check") == 0) {
            check = true;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            args.emplace_back(argv[i]);
        }
    }
    if (args.size() < 3) {
        usage(argv[0]);
        return 1;
    }
    llama_backend_init();

    const std::string dir0 = args[0], dir1 = args[1];
    uint64_t total = 0;
    int n_todo = 0;
    for (size_t i = 2; i < args.size(); ++i) {
        uint64_t bytes = 0;
        const int rc = llama_numa_split_file(args[i].c_str(), dir0.c_str(), dir1.c_str(), check, &bytes);
        if (rc < 0) {
            fprintf(stderr, "%s: %s: failed\n", argv[0], args[i].c_str());
            return 1;
        }
        if (bytes > 0) {
            ++n_todo;
            total += bytes;
            printf("%s: %s (%.2f GiB)\n", args[i].c_str(), check ? "to split" : "split", bytes / 1073741824.0);
        } else {
            printf("%s: up to date\n", args[i].c_str());
        }
        fflush(stdout);
    }
    printf("bytes to write: %llu\n", (unsigned long long) (check ? total : 0));
    llama_backend_free();
    return check && n_todo > 0 ? 2 : 0;
}
