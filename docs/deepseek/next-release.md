since: rhel8-b5497

The same tokens, unless `GGML_AMX_WINDOW=1` is set.

- **`GGML_AMX_WINDOW=1` works.** It was announced for `rhel8-b5497`, where it does nothing: it was left out of the build. With `GGML_AMX_ATTN=1`, layers 0 and 1 of a prompt batch then go through Intel AMX as the others do. **The text generated after the same prompt is another one**, and whether the answers are as good has not been compared. Not yet measured.
- **`llama-amx-bench` places its threads on the two sockets**, which it was meant to do and did not: in `rhel8-b5497` they were free to move, and its reading of the memory went to both sockets. Each way also runs once before it is timed, and each round starts with another one.
