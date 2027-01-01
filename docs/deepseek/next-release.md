since: rhel8-b5517

Less waiting when the server goes from one long conversation to another and back, with the same texts. Not measured yet: for a conversation of 602,392 tokens, under 1 s is expected for both instead of some 3.5.

- **Several threads** write a conversation to its file in `CACHE_DIR` and bring it back (`LLAMA_CKPT_THREADS=1` goes back). The log gives the times: `written to ... in`, `read ... from the file in`.
- **Its checkpoints stay in the file** and are read there if one is needed, instead of all being copied into memory (`LLAMA_CKPT_IN_FILE=0` goes back).
- **`deepseek.sh`** gives `/mnt/dscache` large memory pages (`huge=within_size`), also when it is mounted already: for the conversations that are written from then on.
