since: rhel8-b5485

Three changes for the reading of a prompt with DeepSeek-V4.1. The same tokens: the results are the same bit for bit. None is measured yet; the times are those of `rhel8-b5482`, where a batch of 2048 tokens takes 3,396 ms.

- **The experts in larger pieces** (1,039 ms): each of the 32 threads wrote the same tokens for the tiles of AMX again, 17% of that time. Now about a fifth of that is left. `GGML_EXPERT_PIECES=32` goes back with 32 threads.
- **The matrix products shared by rows and tokens** (about 660 ms): each thread read the values of all the tokens to compute a few rows. Now it has more rows and fewer tokens. `GGML_AMX_MUL=0` goes back.
- **The up and gate matrices of the shared expert through AMX** (140 ms), as the other experts. `GGML_AMX_SHARED_EXPERT=0` goes back.
- `GGML_PROFILE=1` gives these products by phase, and how many rows of the indexer a first, rough product would leave to compute.
