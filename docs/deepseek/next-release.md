since: rhel8-b5510

Three changes for the reading of a prompt, with the same tokens as before. None of them is measured yet; 4 to 6% more is expected of them together.

- **The next tokens are asked for while the tiles compute** (`GGML_AMX_LOTS_AHEAD=0` goes back): in the matrix products of a batch and in the experts, the 32 tokens that come next, and the sums that wait for them, come to the L2 cache of the core meanwhile.
- **The weights of the experts become 16-bit values with fewer instructions**, with `GGML_AMX_EXPERTS_BF16=1`.
- **The n-gram memory is added to the streams in one pass over the tokens** (`GGML_ENGRAM_JOIN=0` goes back), instead of some ten operations that each write 335 MB for 4096 tokens and read them again.
- `llama-amx-bench` compares the first and the third with the way before them.
