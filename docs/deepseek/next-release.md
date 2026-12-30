since: rhel8-b5491

The same tokens: the results are the same bit for bit. Not yet measured in a prompt or a draft.

- **Reading a prompt: the streams of the hyper-connections are written and read together**, 32 tokens at a time, and over the ones they are made from. The two operations took 7.5% of a batch, most of it waiting for the memory. `GGML_HC_JOIN=0` goes back.
- **Generation: the threads that wait ask for the experts too**, once the tokens have picked them. `GGML_AHEAD_EXPERTS=0` goes back.
- **Generation: the attention** adds up the rows of the cache without the shuffles that took the place of multiplications.
- `llama-amx-bench` compares how many tokens the hyper-connections take at a time.
