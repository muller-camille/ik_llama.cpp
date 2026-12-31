since: rhel8-b5511

Two changes for generation with a draft, with the same tokens as before, and a measurement. The changes are not measured yet; 2 to 2.5% more is expected of them together.

- **The indexer of a draft**: the keys that come next are asked for (`GGML_INDEXER_KEYS_AHEAD=0` goes back), only the half of them that is used is written, and the threads meet less often to choose the rows, starting near where the last choice ended (`GGML_INDEXER_GUESS=0`).
- **The shared expert is computed together with the others** for the tokens of a draft (`GGML_EXPERTS_JOIN=0` goes back).
- **`MESSAGES="30 200 1000" ./profil.sh`** measures what one waits for after a short message in a long conversation: the tokens read, the time to the first token of the answer, and what the server does besides reading.
- `GGML_PROFILE=1` times short messages apart from long batches. `llama-amx-bench` compares the ways of the indexer of a draft.
