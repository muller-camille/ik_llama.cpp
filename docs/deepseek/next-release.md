since: rhel8-b5489

The same tokens: the results are the same bit for bit.

- **Reading a prompt**: the ways to compute the products of a batch with AMX that were the fastest on the server, by `llama-amx-bench` with `rhel8-b5489`, are the ones in use: 1.5 MB of weights at hand instead of 1.25, no blocks of columns for `attn_q_b`, and the experts in blocks of 16. Not yet measured in a prompt. `GGML_AMX_EXPERT_KERNEL=0` goes back for the experts.
- `llama-amx-bench` compares other blocks around these.
