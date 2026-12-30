since: rhel8-b5493

The same tokens: the results are the same bit for bit. Not yet measured in a prompt or a draft.

- **Reading a prompt: the rotations around the attention are made inside it**, when it goes through AMX (`GGML_AMX_ATTN=1`), and their tables are 8 times shorter. The two operations took 2% of a batch. `GGML_ROPE_JOIN=0` goes back.
- **`llama-amx-bench` starts with how fast the threads read the memory**, from one place or several at a time. While tokens are written, the memory sets the speed.
- `GGML_PROFILE` gives the attention of a few tokens by phase, and what the inputs of a batch are made of.
