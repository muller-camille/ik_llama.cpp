since: rhel8-b5445

**The threads of the two sockets wait for each other in two levels. Not yet measured.**

- **The barrier.** Between the nodes of a graph, every thread waits for all the others: hundreds of times per decode step. All 32 threads did it on one counter, whose cache line went from one socket to the other at every arrival, and every waiting thread read it back from there (with OpenMP, the release builds' threads, small batches waited in OpenMP's barrier, also on one counter). Now the threads of a socket meet on a counter of their own; the last one to arrive meets the last one of the other socket, then lets its own socket go. Thread i belongs to socket i % 2, the socket `--numa-mirror` pins it to. On by default when the threads are spread over two NUMA nodes or more (`--numa distribute`, which `--numa-mirror` implies), for every batch size; off with explicit CPU affinity. `GGML_NUMA_BARRIER=0` goes back to the barrier as before.
  - The idea comes from upstream's `--numa shard` (ikawrakow/ik_llama.cpp#3134), written here for this fork's threads and its mirror.
  - Checked in the container, with the groups forced (`GGML_NUMA_BARRIER=2` and `3` on its one node): a graph of 280 nodes, each reading the one before, gives exactly what one thread gives, with 4 to 9 threads, 1 to 64 tokens, groups of different sizes; the same check with the barrier broken on purpose crashes at once. Not run with the model.
  - Not measured. `profil.sh` now compares it with `GGML_NUMA_BARRIER=0` among its passes.
