since: rhel8-b5477

Changes for speed, all with the same results, so the same text. None is measured yet.

- **A step of the draft no longer goes through the whole context.** Taking the refused tokens out of the cache read all its cells, used or not: 5.2 ms of a step of 75 to 90 ms with `CTX=1048576`. Now two blocks of 1,024 cells at most.
- **The hyper-connections of a prompt batch in one node.** Each thread computes tokens of its own in its cache, instead of writing the normalized streams of the batch to memory and reading them back. These nodes were 267 ms of a batch of 4025. `GGML_HC_BATCH=0` goes back.
- **The attention of a prompt batch** (with `GGML_AMX_ATTN=1`) converts the rows that two tokens in a row read only once, asks for the next ones while it computes, and no longer copies the whole compressed cache first. `GGML_AMX_ATTN_REUSE=0` and `GGML_LAZY_CONCAT=0` go back. `GGML_PROFILE=1` says how many rows were taken over.
- **The gate that picks the experts** is shared by tokens in a batch, and the tokens of an expert are prepared once for all the rows of a thread, not three times.
- **The sums of a draft** (its experts, the shared expert, the scores of the drafter) are computed by all the threads instead of one. `GGML_SHARE_SLICES=0` goes back.
- Measured with `rhel8-b5477`: a text of 318,961 tokens read at 547.8 tokens/s instead of 502.6 without the experts through AMX, the same text ([measurements](https://github.com/muller-camille/ik_llama.cpp/blob/main/docs/deepseek/measurements.md#rhel8-b5477-the-experts-through-amx)).
