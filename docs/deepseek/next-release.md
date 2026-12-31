since: rhel8-b5500

Three changes for reading a prompt. The same tokens as before with the same settings. Not measured yet.

- **The inputs of the experts are asked for ahead** (`GGML_AMX_TOKENS_AHEAD=0` goes back). An expert reads the tokens that picked it, which lie anywhere among those of the batch, 8 of them side by side. With `GGML_AMX_EXPERTS_BF16=1` that was 20% of the time of the experts, over four times as long as in 8 bits for twice the bytes. The same for the other matrix products of a batch. The work space of the graphs is in pages of 2 MB.
- **The indexer goes through its keys once for all the tokens of a thread** (`GGML_INDEXER_ONE_PASS=0` goes back) instead of 4 to 5 times, and keeps the rows that can still be chosen instead of every score. The same rows in the same order.
- **The experts are chosen with Intel AMX** (`GGML_MOE_SCORES=0` goes back): the 384 scores of a token to within a bound, then exactly for those that can be among the 6 chosen. The same experts and weights bit for bit.
- `llama-amx-bench` compares the three with what was there before, and has the work space in large pages, as the server.
