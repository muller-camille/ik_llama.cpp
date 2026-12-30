since: rhel8-b5495

The same tokens. None of this is measured yet.

- **Reading a prompt: what the AMX tiles read is kept in pages of 2 MB**, on the memory of the thread's own processor, so that it stays in the L2 cache (`GGML_AMX_LARGE_PAGES=0` goes back).
- **On request, the tiles ask for their data ahead**: `GGML_AMX_TILES_AHEAD=2`. Off until `llama-amx-bench` says which distance is the fastest on the server.
- **Reading a prompt with `GGML_AMX_ATTN=1`: the results of the attention in 16 bits** for the product that reads them, half of the bytes (`GGML_RESULTS_BF16=0` goes back).
- **Generation with the draft: less work for one thread between two graphs**: the logits of the model are read in place (`LLAMA_LOGITS_IN_PLACE=0` goes back), the certainty of the drafter is computed by several threads (`LLAMA_DRAFT_ROWS=0`).
- `llama-amx-bench` compares the page sizes and the distances for every product, has the attention of a batch with the two matrices after it, and says how many large pages the system gave.
