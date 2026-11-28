since: rhel8-b5408

**The saved conversations no longer depend on the image encoder being loaded.**

- Until now the image encoder (`MMPROJ`, `--mmproj`) was part of what names the files of the prompt cache. Once it was loaded, the conversations saved without it were left in the folder: unused, not counted in the size of the cache, and never removed. On the 2-socket server that was 51 GB of the 120 GB of the RAM disk.
- Now, for DeepSeek-V4, a conversation without images is taken back with the encoder loaded and without it. It is the same saved state either way.
- A conversation that holds images is taken back only by a server with the encoder that wrote it. A server without it leaves the file and says so at its start.
- The files already in the folder are found: those written without the encoder by any version since `rhel8-b5390`, and those written with it by `rhel8-b5406` and `rhel8-b5408` (these only while that encoder is loaded).
- All of them count in the size of the cache again (100000 MiB with `deepseek.sh`), so the oldest are removed first when the limit or the room of the RAM disk is reached, at the start of the server too.
- Not run with the model: `test-prompt-store` checks that files of several earlier names are found, put in order of age and removed like the others; the way through the server is for the first restart to show.
