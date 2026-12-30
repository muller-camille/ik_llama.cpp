since: rhel8-b5487

The same tokens: the results are the same bit for bit. All three are for the tokens being written, and none is measured yet.

- **The experts in long runs of rows**: each thread reads one stretch of the experts that the tokens picked, instead of a small piece of every one of them. `GGML_EXPERT_RUNS=0` goes back.
- **The input of a matrix is prepared by all the threads**, no longer by one thread per token.
- **At temperature 0 the most likely token is read from the logits**, without a table of the whole vocabulary, when no grammar, bias, ban or penalty changes them.
