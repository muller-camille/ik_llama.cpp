since: rhel8-b5486

The same tokens: the results are the same bit for bit. Nothing here is measured yet.

- **`llama-amx-bench`**: compares on the server, without a model, the ways to compute the products of a batch with AMX. Stop the server, then `numactl --interleave=all ./llama-amx-bench`, about half a minute. The fastest ones will be the defaults of a later release.
- **Reading: a group of threads that shares tokens is on one processor.** In `rhel8-b5486` each group was on both, because the threads are placed on the two processors in turn, and half of its tokens came from the other one.
- **Reading: the rows of the cache and the weights of the experts are written and read by all the threads**, no longer by one: about 19 ms of a batch of 3,396 (`rhel8-b5482`).
- **Generation: the matrix that picks the experts is read in 16 bits**, which hold its values exactly; each value is checked when the model is loaded. It takes about 1.2 ms of a step of the draft in 32 bits. `LLAMA_GATE_BF16=0` goes back.
