since: rhel8-b5497

The same tokens as before with the same settings, unless `GGML_AMX_WINDOW=1` is set. Not measured yet.

- **Drafts, the attention by equal shares** (`GGML_FA_PLAN=0` goes back). After a long text a thread waited 41 of the 191 µs of an attention for the others, and putting the parts together took 25 more, half of them from the other socket. Now each socket has its own heads, the work is cut so that the threads should end together, and a result is put together as soon as its own parts are there. The results are the same to the last bit.
- **Drafts, the indexer by equal shares** (`GGML_INDEXER_SHARES=0` goes back). In the layers where a token keeps only some blocks of rows, a thread with many of them had several times the work of the others, which waited. The rows are now cut by what there is to compute. The last rounds of the choice go through the rows that can still be chosen instead of all of them.
- **The memory of the server starts on a cache line** (`GGML_ALIGNED_BUFFERS=0` goes back). It started 32 bytes off one, and its tensors were on a line or not by chance: off it, every load and store of 64 bytes touches two lines.
- **`GGML_AMX_STREAM=1` acts on every large result of a batch.** Up to `rhel8-b5497` it left out those that were not on a cache line, without saying so. The profile now gives how much was written that way.
- `GGML_PROFILE=1` gives the indexer of a draft in six phases instead of three: the waits are apart from the work.

- **`GGML_AMX_WINDOW=1` works.** It was announced for `rhel8-b5497`, where it does nothing: it was left out of the build. With `GGML_AMX_ATTN=1`, layers 0 and 1 of a prompt batch then go through Intel AMX as the others do. **The text generated after the same prompt is another one**, and whether the answers are as good has not been compared. Not yet measured.
- **`llama-amx-bench` places its threads on the two sockets**, which it was meant to do and did not: in `rhel8-b5497` they were free to move, and its reading of the memory went to both sockets. Each way also runs once before it is timed, and each round starts with another one.
