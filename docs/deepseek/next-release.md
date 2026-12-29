since: rhel8-b5464

**A prompt of several batches is read faster, with the same text. Not yet measured.**

- **Layers 21 to 39 in the last large batch of a prompt only.** While a prompt is read, these 19 layers run on the last 256 tokens of each batch, and mask what comes before them: a batch of more than 256 tokens reads nothing of what they computed for the batch before it. They are now left out of every batch that another large one follows, with what was left of layer 20 there but its cache rows. The last large batch is computed as before, so the text has to be the same. Computed from the figures of `rhel8-b5464`, a text of 318,961 tokens should be read at about 461 tokens/s instead of 393. A prompt of one batch (up to 2,048 new tokens) gains nothing.
  - **Checkpoints.** One made between two batches lacks the rows of these layers. It is marked, and the server goes on from it only when more than 256 tokens are left to read after it; otherwise it takes an earlier one, a batch further back. Those at the end of a prompt and where prompts part, the ones a conversation goes back to, are always complete. A conversation interrupted while its prompt was read is marked in the same way.
  - **Going back to an older release.** `rhel8-b5464` and before refuse a marked checkpoint, or a marked conversation of the cache, and read the prompt again from its start: slower once, never wrong.
  - `LLAMA_REPLAY_LAST=0` in `~/.deepseek.conf` has these layers run in every batch, as before.
  - Checked on 18,000 random requests, resumed, interrupted, with images and with the window of a drafter (`test-replay-cuts`): no batch reads a row that was not computed. Not run with the model.
- `reprises.sh` makes the seven requests once more with `LLAMA_REPLAY_LAST=0` and compares the texts; `ESSAI=lots` does only these two passes, about 10 minutes. It now uses the model `deepseek.sh` loads (`M`, else `P`), as `profil.sh` does; it looked for the 1017 model.
- `profil.sh` compares `LLAMA_REPLAY_LAST=0` among its default settings.
- `GGML_PROFILE` tells graphs apart by their operations, no longer by their number of nodes: with `rhel8-b5464` two kinds had the same number, and 149 of the 156 batches of the long text were not timed.
- Measured with `rhel8-b5464`, on a text of 318,961 tokens: read at 392.6 tokens/s instead of 348.7 with `rhel8-b5459`, and 20.38 tokens/s generated after it instead of 19.04 ([measurements](https://github.com/muller-camille/ik_llama.cpp/blob/main/docs/deepseek/measurements.md#rhel8-b5464-on-the-same-text-of-318961-tokens)).
