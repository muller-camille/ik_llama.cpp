since: rhel8-b5489

The same tokens: the results are the same bit for bit. Not yet measured in a prompt or a draft.

- **Reading a prompt: the indexer computes one of its three products first**, which rules out most rows of the context, and the rest only for the rows it leaves undecided. It took 13% of a batch. It helps the tokens written after a long text too. `GGML_INDEXER_ROUGH=0` goes back.
- **Reading a prompt: the blocks of the AMX products** that were the fastest on the server, by `llama-amx-bench` with `rhel8-b5489`, are the ones in use: 1.5 MB of weights at hand instead of 1.25, no blocks of columns for `attn_q_b`, and the experts in blocks of 16. `GGML_AMX_EXPERT_KERNEL=0` goes back for the experts.
- **Generation: the threads share the rows of `attn_output_a`** as they do for the other matrices, instead of waiting for the slowest.
- `llama-amx-bench` compares other blocks around these, and the indexer both ways.
