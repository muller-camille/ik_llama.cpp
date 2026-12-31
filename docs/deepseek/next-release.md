since: rhel8-b5511

Two changes for generation with a draft, with the same tokens as before, and a measurement. The changes are not measured yet; 2 to 2.5% more is expected of them together.

- **The indexer of a draft**: the keys that come next are asked for (`GGML_INDEXER_KEYS_AHEAD=0` goes back), only the half of them that is used is written, and the threads meet less often to choose the rows, starting near where the last choice ended (`GGML_INDEXER_GUESS=0`).
- **The shared expert is computed together with the others** for the tokens of a draft (`GGML_EXPERTS_JOIN=0` goes back).
- **`MESSAGES="30 200 1000" ./profil.sh`** measures what one waits for after a short message in a long conversation: the tokens read, the time to the first token of the answer, and what the server does besides reading.
- **A mistake of `rhel8-b5508` to `rhel8-b5511` is corrected**: with `GGML_AMX_SHARED_BF16=1` and 8 threads or fewer, a prompt batch could get wrong values in the shared expert now and then, when a thread took tokens from another one that went on to its next block of rows. With 16, 32 or 64 threads the rows of DeepSeek-V4.1 go in one block and this could not happen.
- `GGML_PROFILE=1` times short messages apart from long batches. `llama-amx-bench` compares the ways of the indexer of a draft.
