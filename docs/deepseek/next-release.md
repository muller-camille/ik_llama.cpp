since: rhel8-b5504

One change for the reading of a prompt, with the same tokens as before.

- **The large results of the experts and of `attn_q_b` are written straight to the memory**, without `GGML_AMX_STREAM=1` having to be set. For all the large results this read a text of 318,961 tokens at 1131 tokens/s instead of 1077 (`rhel8-b5504`), but the attention and the matrix after it took a little longer, so they are left out. About 1% more is expected of that; not measured yet. `GGML_AMX_STREAM=1` in `~/.deepseek.conf` does the same as nothing and can stay; `0` goes back, `2` is for all the large results as in `rhel8-b5504`.
- `llama-amx-bench` lets the kernels run for longer after a comparison without AMX: the line after it was up to 20% too slow.
