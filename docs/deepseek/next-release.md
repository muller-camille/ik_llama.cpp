since: rhel8-b5494

Nothing changes unless the option below is turned on: the same tokens.

- **Reading a prompt, on request: the experts in bf16.** `GGML_AMX_EXPERTS_BF16=1` computes the experts of a batch as the other matrices are, whose products take less time. They are a third of a batch. The results are nearer to the exact ones than those of the usual kernels, but **the text generated after the same prompt is another one**, and whether the answers are as good has not been compared. Not yet measured.
- `llama-amx-bench` compares the experts both ways, with 256, 512 and 1024 columns at a time.
