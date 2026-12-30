since: rhel8-b5481

- **A step of the draft no longer goes through the whole context.** `rhel8-b5481` announced this, but the change left out the kind of cache DeepSeek-V4.1 has. Taking the refused tokens out of the cache reads all its cells, used or not, 67 MB with `CTX=1048576`; now two blocks of 1,024 cells at most. The profile gives 5.2 ms of a step of 75 to 90 ms for what this is a part of. Not yet measured. The same tokens.
- **`GGML_PROFILE=1` says more:** for the attention and the experts of a batch through AMX, where the time of a thread goes, phase by phase; for a step of the draft, what the time after the verification is made of.
- Measured with `rhel8-b5481`: a text of 318,961 tokens read at 588.6 tokens/s instead of 547.8, the same text ([measurements](https://github.com/muller-camille/ik_llama.cpp/blob/main/docs/deepseek/measurements.md#rhel8-b5481-hyper-connections-attention-rows-sums-of-a-draft)).
