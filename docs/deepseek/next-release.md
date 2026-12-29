since: rhel8-b5475

- **A token written alone has its indexer in AVX-512 again.** With the tiles of AMX it took 3.56 ms instead of 3.32 after 318,961 tokens. The batches of a prompt and the drafts keep the tiles. The same rows, so the same text.
- Measured with `rhel8-b5474`, on a text of 318,961 tokens: read at 505.6 tokens/s instead of 457.0 with `GGML_INDEXER_AMX=0`, the same text ([measurements](https://github.com/muller-camille/ik_llama.cpp/blob/main/docs/deepseek/measurements.md#rhel8-b5474-the-indexer-through-amx)).
