since: rhel8-b5501

Two changes that give the same tokens as before with the same settings, and one on request. Not measured yet.

- **On request, passages that the model writes a second time are proposed 7 to 15 tokens at a time** (`PASSAGES=15` in `~/.deepseek.conf` or in front of `deepseek.sh`): a file sent back with a few lines changed, a name, a path, the result of a tool. Everywhere else the drafter proposes, as before. The model still verifies every token; the text can differ in some words, as between an answer with and without a drafter. `VARS=PASSAGES=15 ./profil.sh` measures it on a file that the model writes again with a name changed, and after a short question, where nothing repeats.
- **The threads meet less often in a draft** (`GGML_DRAFT_JOIN=0` goes back): the sum of the experts, the shared expert and the hyper-connections in one operation, the norms by slices, the rotation inside the attention, one copy less.
- **In a prompt batch, threads that are done early take tokens from the others** (`GGML_AMX_MUL_SHARE=0` goes back) in `attn_q_b` and `ffn_down_shexp`, where they waited up to 22% of the time.
