since: rhel8-b5492

The same tokens: the results are the same bit for bit. Not yet measured in a prompt or a draft.

- **Reading a long prompt: the checkpoint after every batch** no longer goes through all the cells of the context, no longer fills its memory with zeros first, and is copied by 8 threads. It took 50 to 60 ms, about 2% of the reading. `LLAMA_CKPT_THREADS=1` goes back to one thread for the copy.
- **Generation: the hyper-connections of a draft** make their last additions for all the rows of the matrix at once, and write and read the streams in one operation. `GGML_HC_PARTS=0` goes back.
- **Generation: the norms of a draft** are computed by one thread per token instead of one for all. `GGML_SHARE_NORMS=0` goes back.
- `GGML_PROFILE` gives the time of the checkpoints made while a prompt is read.
