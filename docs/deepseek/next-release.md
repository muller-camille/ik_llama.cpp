since: rhel8-b5410

**A checkpoint of a conversation no longer copies everything before it.**

- To go back in a conversation the server restores a checkpoint, and with DeepSeek-V4.1 it has no other way. A checkpoint was a second copy of nearly the whole state of the conversation, and there are up to 32.
- Measured on the 2-socket server with `rhel8-b5408`, a conversation of 424,147 tokens: state 1543 MiB, each checkpoint as large, a file of 24972 MiB when it is set aside. The cache had no room for it, the conversation was not kept, and it was read again from token 8192.
- Now a checkpoint leaves in the context the compressed rows of what came before it, which never change while the text before them stays the same. Computed from those sizes, not measured: 30 to 90 MiB per checkpoint, about 4 GB for the file of that conversation, about 2.5 GB of memory for its checkpoints instead of 40.
- The safeguard: a checkpoint carries a mark of the tokens of the conversation it was made on, and is restored only into a conversation that still holds exactly those tokens up to that point. One that is refused is dropped, the one before it is tried, and nothing is changed by the refusal.
- **To run on the server before relying on it:** `./reprises.sh`. It starts a server of its own twice, next to the usual one, makes the same seven requests with small and with whole checkpoints, and says whether the texts are the same. About ten minutes; the result is in `reprises-resultat.txt`.
- `LLAMA_CKPT_FULL=1` in `~/.deepseek.conf` keeps whole checkpoints, as before.
- The files already in the cache are read as before, with their whole checkpoints.
- How it was checked: the engine code read through and reviewed independently (the rows, what a restore leaves behind, every path that changes the rows or the tokens of a conversation); `test-prefix-mark` for the mark. Not run with the model.
