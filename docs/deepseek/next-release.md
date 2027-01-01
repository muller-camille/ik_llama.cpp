since: rhel8-b5517

Faster in several places, not measured yet, and two scripts to find better settings. At temperature 0 the texts are the same as before.

**Less waiting when the server goes from one long conversation to another and back.** For a conversation of 602,392 tokens, under 1 s is expected for both instead of some 3.5.

- **Several threads** write a conversation to its file in `CACHE_DIR` and bring it back (`LLAMA_CKPT_THREADS=1` goes back). The log gives the times: `written to ... in`, `read ... from the file in`.
- **Its checkpoints stay in the file** and are read there if one is needed, instead of all being copied into memory (`LLAMA_CKPT_IN_FILE=0` goes back).
- **`deepseek.sh`** gives `/mnt/dscache` large memory pages (`huge=within_size`), also when it is mounted already: for the conversations that are written from then on.

**Generation with the draft**, some 1% faster by the profile of `rhel8-b5504`: two matrices of each layer are computed together, and the small steps around them are made on the way (`GGML_DRAFT_JOIN=1` goes back).

**Generation above temperature 0**, as most programs ask for: more tokens of a draft are kept (`LLAMA_DRAFT_PICK=0` goes back). The drafter draws its tokens where that keeps more than proposing the most likely one; the text has the same probabilities as without a drafter. The log tells at the end of an answer what both ways keep (`statistics draft: ...`). And the next token is found without a table of the whole vocabulary, with tools in the request as well (`LLAMA_SAMPLE_TOP=0` goes back).

**Corrected: the same random numbers again.** Above temperature 0, with a drafter, the server drew the tokens after a refused one with the random numbers it had just used, until a whole draft was kept. The text did not follow the probabilities of the model. Now each number is used once. Nothing was wrong at temperature 0.

**Reading**, some 1 to 2% faster: most of the queries of the attention are written in 16 bits instead of 32 (`GGML_AMX_QUERIES_BF16=0` goes back), asked for in advance (`GGML_AMX_QUERIES_AHEAD=0` goes back) and laid out with fewer instructions, and the two matrices above are computed together in a batch too. Batches of 8192 tokens (`UBATCH=8192`) choose their experts in one step like the smaller ones.

**To find better settings**

- **`./passages.sh`** counts, on the conversations that the server keeps in `CACHE_DIR`, how often the model wrote a passage again and what fewer tokens to be found would have given (`PASSAGES_MIN`, 12 as before). The model does not run and no text is printed.
- **`sudo ./prefetch.sh essai`** measures the model without each of the prefetchers of the processor, and puts them back.
