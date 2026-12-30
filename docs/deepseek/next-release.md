since: rhel8-b5477

Four changes for speed, all with the same results bit for bit, so the same text. None is measured yet; each has a switch to compare, except the second one.

- **The hyper-connections of a prompt batch in one node.** Each thread computes tokens of its own in its cache, instead of writing the normalized streams of the batch to memory and reading them back. These nodes were 267 ms of a batch of 4025. `GGML_HC_BATCH=0` goes back.
- **The gate that picks the experts** is shared by tokens in a batch: the threads no longer read most of the batch each.
- **The attention of a prompt batch** (with `GGML_AMX_ATTN=1`) converts the rows that two tokens in a row read only once, asks for the next ones while it computes, and no longer copies the whole compressed cache first. `GGML_AMX_ATTN_REUSE=0` and `GGML_LAZY_CONCAT=0` go back. `GGML_PROFILE=1` says how many rows were taken over.
- **The sums of a draft** (its experts, the shared expert, the scores of the drafter) are computed by all the threads instead of one. `GGML_SHARE_SLICES=0` goes back.
