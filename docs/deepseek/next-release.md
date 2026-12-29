since: rhel8-b5472

- Measured with `rhel8-b5472`, on a text of 318,961 tokens: read at 459.6 tokens/s instead of 390.0 with `LLAMA_REPLAY_LAST=0`, and 348.7 with `rhel8-b5459`, with the same text; the same seven texts in `reprises.sh`, after 5 returns to a checkpoint ([measurements](https://github.com/muller-camille/ik_llama.cpp/blob/main/docs/deepseek/measurements.md#rhel8-b5472-layers-21-to-39-in-the-last-large-batch-only)).
- **The indexer goes through Intel AMX**, for the batches of a prompt, for the tokens being written and for the drafts in a long conversation. It chooses the same rows, so the text is the same (`GGML_INDEXER_AMX=0` for the way of `rhel8-b5472`). It was 17% of a 2048-token batch on a text of 318,961 tokens; what this gains is not yet measured.
