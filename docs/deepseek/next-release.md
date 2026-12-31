since: rhel8-b5496

The same tokens, unless `GGML_AMX_WINDOW=1` is set. None of this is measured yet.

- **Reading a prompt: layers 0 and 1 leave out more of the rows that no token sees**, in parts of 32 rows instead of 128, and their sums stay in the first cache (`GGML_FA_SKIP_MASKED=128` goes back).
- **On request, layers 0 and 1 through Intel AMX**, as the others with `GGML_AMX_ATTN=1`: `GGML_AMX_WINDOW=1`. **The text generated after the same prompt is then another one**, and whether the answers are as good has not been compared.
- **On request, large results written past the caches**: `GGML_AMX_STREAM=1`. Off until `llama-amx-bench` says whether it helps on the server.
- **Generation: the experts of the tokens of a draft are chosen in one step** instead of six (`GGML_MOE_CHOICE=0` goes back).
- `llama-amx-bench` compares the direct writes for every product, and has the attention of layers 0 and 1 in the three ways.
