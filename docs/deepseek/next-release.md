since: rhel8-b5517

Three changes with the same texts as before, not measured yet.

**Less waiting when the server goes from one long conversation to another and back.** For a conversation of 602,392 tokens, under 1 s is expected for both instead of some 3.5.

- **Several threads** write a conversation to its file in `CACHE_DIR` and bring it back (`LLAMA_CKPT_THREADS=1` goes back). The log gives the times: `written to ... in`, `read ... from the file in`.
- **Its checkpoints stay in the file** and are read there if one is needed, instead of all being copied into memory (`LLAMA_CKPT_IN_FILE=0` goes back).
- **`deepseek.sh`** gives `/mnt/dscache` large memory pages (`huge=within_size`), also when it is mounted already: for the conversations that are written from then on.

**Generation with the draft**, some 1% faster by the profile of `rhel8-b5504`: two matrices of each layer are computed together, and the small steps around them are made on the way (`GGML_DRAFT_JOIN=1` goes back).

**Reading**, less than 1% faster: the queries of the attention are asked for in advance (`GGML_AMX_QUERIES_AHEAD=0` goes back) and laid out with fewer instructions, and the two matrices above are computed together in a batch too.
