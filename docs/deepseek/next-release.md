since: rhel8-b5503

Two changes for the reading of a prompt that give the same tokens as before with the same settings, and one on request. Not measured yet.

- **The indexer of a prompt batch does the same products with fewer steps around them** (`GGML_INDEXER_TOGETHER=0` goes back): the scores of 16 rows add up side by side, and the query of a token is fetched once for 64 rows instead of 32.
- **Less for one thread to do between the batches**: the server makes only the checkpoints that are still there at the end of the prompt, 32 instead of 156 for a text of 318,961 tokens (`LLAMA_CKPT_PLAN=0` goes back), and the mask of a batch is written a stretch at a time.
- **On request, the shared expert in 16 bits** (`GGML_AMX_SHARED_BF16=1`), as `GGML_AMX_EXPERTS_BF16=1` does it for the other experts: nearer to the exact results, but another text. `llama-amx-bench` compares both ways.
