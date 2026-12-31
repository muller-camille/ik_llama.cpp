since: rhel8-b5508

One change for the reading of a prompt with `GGML_AMX_EXPERTS_BF16=1`, with the same tokens as before.

- **The experts copy their tokens less often** (`GGML_AMX_EXPERTS_PASSES=0` goes back): where the tokens of an expert do not all stay in the L2 cache, the columns are taken in 2 to 4 passes, so that the weights of 128 to 288 rows stay there instead of 32. The tokens were written for the tiles of AMX again for every one of these blocks of rows, 31% of the time of the experts. 3 to 4.5% more is expected with batches of 4096 tokens, less with 2048; not measured yet.
- `llama-amx-bench` compares the numbers of passes, for the experts of batches of 2048 and of 4096 tokens.
