since: rhel8-b5488

The same tokens: the results are the same bit for bit. All of it is for the tokens being written, and none is measured yet.

- **The threads that wait read ahead**: they ask for the weights and the rows of the cache that they will need next, while the memory has little else to do. `GGML_READ_AHEAD=0` goes back.
- **After a long text, the rows of the cache are fetched faster** for the attention of a draft: more of them asked for in advance, on large memory pages where the system gives them on request, and one list for the layers that share it.
- **The drafter's choice of tokens** by all the threads, without a copy of its logits.
