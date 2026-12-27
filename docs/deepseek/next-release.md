since: rhel8-b5449

**The server keeps the checkpoints where conversations part (`lcp`, now the default). Not yet measured.**

- **Which checkpoints stay.** A slot keeps 32 checkpoints of a conversation. When a 33rd is made, one goes: with `variance`, the default until now, the one whose removal leaves them most evenly spaced. With `lcp` (from ikawrakow/ik_llama.cpp#3215 and ikawrakow/ik_llama.cpp#3294, written for this fork's checkpoints):
  - a **root** checkpoint is made where a new prompt leaves the cached one (64 tokens in at least), and before the last chat message of a prompt read from its start, and kept like the one at the end of the prompt. A later request that leaves the conversation at the same place, an agent's sub-task or a request asked again, goes back to it instead of to an earlier one;
  - when the slot goes on from a checkpoint at most 8 tokens before that place, that checkpoint becomes the root and none is made. In an agent's turn the new prompt leaves the cached one just after the prompt-end checkpoint of the request before: no extra checkpoint, no extra 0.36 s;
  - the one at the end of the previous prompt stays kept too, as well as the new one;
  - among the others, the one that goes is the one that leaves the smallest gap, a gap counting for more the nearer it is to the end of the cache, where requests mostly come back to;
  - of the saved conversations, one with a checkpoint inside the part the new prompt shares comes first, and is taken even when it shares less than half of itself (`-crs`). The positions of the checkpoints of a saved conversation are now written in its file, so this holds after a restart too. Upstream's other part, which takes only the checkpoints of a saved conversation without its state, is left out: here a small checkpoint is restored on top of the state it was made from.
- `CKPT_EVICTION=variance` in `~/.deepseek.conf` goes back to the eviction as before (`-ctx-ckpt-e`, which also takes `fifo`; an unknown name is now refused).
- Checked: the choice of the checkpoint that goes, on 40,000 random lists (`test-ckpt-lcp`: never a kept one while another can go); the root mark is written to and read back from the files of the cache (`test-prompt-store`); the server builds. Not run with the model; what it saves is not measured.
