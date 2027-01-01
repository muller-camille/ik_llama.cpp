# DeepSeek-V4.1 on a 2-socket CPU server

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)

This repository runs [DeepSeek-V4.1-Flash](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (`UD-Q4_K_XL`, 748 billion parameters) **on CPUs only**, on one server: 2 x 16 Xeon cores, 1 TB of RAM, RHEL 8.10. It is a fork of [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) with what that took: changes to the engine and to the server, ready-made packages for RHEL 8, and the scripts that put the model in memory, start the server and measure it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/deepseek-before-after-dark.svg">
  <img src="media/deepseek-before-after-light.svg" width="920" alt="Before and after on the 2-socket server. Generating: 9.4 tokens per second before, 23.3 after. Generating with the DSpark draft: 25.6 before, 34.7 after. Reading a prompt: 236 tokens per second before, 1221 after. Writing a file again with a name changed: 54.6 tokens per second before, 87.1 after. Starting the server again with a conversation of 10,547 tokens: 29 seconds to read it again before, 0.5 second after. A request larger than the context: read for 6 to 7 minutes before, refused at once after. Agents and tools: a model could not write a Metabase query before; tool calls, DeepSeek's API and DeepSeek Harness work after.">
</picture>

The same as a table:

| | Before | After |
|---|---|---|
| **Reading a prompt** | 236 tokens/s | **1221 tokens/s**, with the settings below: a text of 318,961 tokens in 4 min 21 s. The same text took 15 min 15 s on 29 Dec (349 tokens/s, `rhel8-b5459`) |
| **Generating with the DSpark draft** | 25.6 tokens/s | **34.7 tokens/s** (31.1 to 39.0 with the subject), and 32.5 after that text of 318,961 tokens |
| Generating, without a draft | 9.4 tokens/s | 23.3 tokens/s |
| Writing a file again with a name changed, with the draft | 54.6 tokens/s | 87.1 tokens/s with `PASSAGES=15` |
| Starting the server again, a conversation of 10,547 tokens | read again from its first token, 29 s (computed from the reading speed) | back from a RAM disk in 0.5 s |
| A request larger than the context | refused, then read all the same for 6 to 7 minutes | refused at once |
| Agents and tools | a model could not write a Metabase query | tool calls, DeepSeek's API and DeepSeek Harness work |

Everything is measured on that one server: before, the first builds with DeepSeek-V4.1-Flash-1017 and prompts of 3,159 to 15,761 tokens; after, [`rhel8-b5504`](docs/deepseek/measurements.md#rhel8-b5504-a-prompt-read-13-faster-19-with-the-results-past-the-caches) with DeepSeek-V4.1-Flash-1214 (without a draft, `rhel8-b5474`, the last one measured that way). Without a draft the two models run at the same speed, and the drafter of 1214 gives fewer tokens per step (2.02 instead of 2.35), so the gains do not come from the change of model. The last three rows are of `rhel8-b5379` to `rhel8-b5390`. The conditions of each figure are in [docs/deepseek/releases.md](docs/deepseek/releases.md) and [docs/deepseek/measurements.md](docs/deepseek/measurements.md); the diagram is drawn by `scripts/before-after.py`.

**To read at that speed**, on a processor with Intel AMX, add these lines to `~/.deepseek.conf` (see [Run it](#run-it)):

```
GGML_AMX_ATTN=1
GGML_AMX_EXPERTS_BF16=1
GGML_AMX_SHARED_BF16=1
GGML_AMX_WINDOW=1
UBATCH=4096
```

They are off by default because each one changes how the results are rounded, so that the model writes another text; whether the answers are as good has not been compared. `rhel8-b5504` needed `GGML_AMX_STREAM=1` as well, which later releases do by themselves where it helps. With `UBATCH=4096` a new request waits up to 3.6 s for the batch at hand instead of 1.9, and the conversations saved with another `UBATCH` are read again. With the defaults alone, the last measurement is older: 361 tokens/s for a prompt of 12,616 tokens (`rhel8-b5379`).

## Run it

What it takes: a machine with two sockets and about 780 GiB of free memory for this model (two copies of the weights of 277 GiB, one per socket, the engram table of 189 GiB, the drafter), Linux x64 with glibc 2.28 or newer, and for the packages a processor with AVX-512 BF16 (Sapphire Rapids, Zen 4 or newer; up to `rhel8-b5482` AVX2 is enough). Intel AMX is used where the processor has it. On a machine with one socket the scripts load the weights once (`rhel8-b5413`): about 475 GiB with the drafter, before the server's own memory, which is why 512 GB is the least it can be tried with. That setup is not measured.

1. Take the package of the [latest release](https://github.com/muller-camille/ik_llama.cpp/releases/latest). Nothing has to be installed:

   ```
   curl -L -O https://github.com/muller-camille/ik_llama.cpp/releases/download/rhel8-b5504/ik_llama-rhel8-b5504-bin-rhel8-x64.tar.gz
   tar xzf ik_llama-rhel8-b5504-bin-rhel8-x64.tar.gz
   cd ik_llama-rhel8-b5504
   ```

2. Repack the model files once, and the drafter. The repacked files are the ones the server maps from the RAM disks:

   ```
   ./llama-quantize --repack --keep-split DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00001-of-00009.gguf \
       /models/DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-R8.gguf COPY
   ./llama-quantize --repack dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf \
       /models/dspark-DeepSeek-V4.1-Flash-1017-Q8_0-R8.gguf Q8_0_R8
   ```

   For DeepSeek-V4.1-Flash-1214 the files are laid out the same way and the steps are the same with `1214` in the names, with Unsloth's 1214 drafter (`dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`, the same 78 tensors as the 1017 one). One difference: file 8 of Unsloth's 1214 `UD-Q4_K_XL`, the engram table, is `Q8_0` (208.9 GB), where that of 1017 is the table as DeepSeek stores it, `MXFP8` (202.8 GB). The `MXFP8` one of 1214 is in Unsloth's `engram` folder; `engram/set_split.py <file> 8 9` makes it file 8 of 9, in place of the `Q8_0` one. Then `P=DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-R8` and `DRAFT=dspark-DeepSeek-V4.1-Flash-1214-Q8_0-R8.gguf` in `~/.deepseek.conf`.

3. Say what is specific to the machine in `~/.deepseek.conf`, one `NAME=value` per line:

   ```
   NFS=/models
   API_KEY=choose-a-key
   HOST=0.0.0.0
   CTX=262144
   CACHE_DIR=/mnt/dscache/cache
   ```

4. Start it, with your usual account (it asks for `sudo` for the mounts only):

   ```
   ./deepseek.sh
   ```

   The script mounts a RAM disk per socket and copies the weights there if they are not there yet, starts the server with one thread per core and the DSpark draft, and reads prompts in batches of 2048 tokens. With `CACHE_DIR` it also mounts a RAM disk for the conversations the server sets aside, where it finds them again after a restart. Stop it with one Ctrl+C: it finishes the answer in progress and, with `CACHE_DIR`, saves the conversation it holds. The messages of the scripts are in French.

| Setting | Default | What it is |
|---|---|---|
| `NFS` | none, required | folder of the repacked model files and of the drafter |
| `API_KEY` | none | key the clients send; required when `HOST` is not this machine only |
| `HOST`, `PORT` | `127.0.0.1`, `8080` | where the server listens; `0.0.0.0` is every network interface |
| `P`, `M` | `DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-R8` | model to load, and model to run if it is another one |
| `COPIES`, `RESERVE` | 2 with two memory nodes or more, else 1; `16` | copies of the weights in RAM (one per socket, or a single one; `shard`: the experts once, half of their rows on each socket, not yet measured), and the GiB to leave free after loading: the script stops before loading anything when the files do not fit (`FORCER=1` loads anyway) |
| `DRAFT`, `SPEC` | the repacked drafter if it is in `NFS`, `dspark:n_max=4` | drafter file (empty: none) and its setting |
| `PASSAGES` | `0` | `15`: a passage of the conversation that the model writes again, such as a file with a few lines changed, is proposed 7 to 15 tokens at a time instead of by the drafter; the drafter goes on proposing everywhere else. The model verifies every token; the text can differ in some words, see [Not measured yet](#not-measured-yet) |
| `PASSAGES_MIN` | `12` | with `PASSAGES`: how many tokens in a row have to be found in the conversation before the rest is proposed. With fewer, a passage is proposed more often and sooner, and is wrong more often. `./passages.sh` tells from your own saved conversations what each value would have given |
| `MMPROJ` | empty | file of the image encoder in `NFS` (`mmproj-F16.gguf` from the repository of the model): with it the server accepts images, without it it refuses them. Not tried on this server yet, see [Not measured yet](#not-measured-yet) |
| `T`, `TB` | one thread per physical core | threads, and threads for batches of tokens if they differ |
| `CTX` | `131072` | context size in tokens |
| `UBATCH` | `2048` | tokens of a prompt read together |
| `GGML_AMX_ATTN` | off | `1` sends the attention of a prompt through Intel AMX too: a prompt of 12,616 tokens read at 452 tokens/s instead of 359. The answer to a request is then another text, see [Not measured yet](#not-measured-yet) |
| `GGML_INDEXER_PAR` | on | `0`: one thread chooses the rows of the indexer for a token being written, as before `rhel8-b5459`, instead of all of them in long conversations (not yet measured) |
| `GGML_INDEXER_AMX` | on | `0`: the indexer of DeepSeek-V4 scores the rows of a conversation with AVX-512, as up to `rhel8-b5472`, instead of Intel AMX: a text of 318,961 tokens read at 457 tokens/s instead of 506, the same text |
| `GGML_INDEXER_ROUGH` | on | `0`: the three products of Intel AMX for every row of the indexer, as up to `rhel8-b5489`, instead of one first and the others for the rows it leaves undecided; the same text (measured with the other changes up to `rhel8-b5497` only) |
| `GGML_INDEXER_ONE_PASS` | on | `0`: in a prompt batch, a thread of the indexer goes through all the keys for every 13 to 16 tokens, as up to `rhel8-b5500`, instead of once for all of its tokens; the same text |
| `GGML_INDEXER_TOGETHER` | `2` | in that pass, how many times 32 rows of keys are multiplied by a query at a time, 1 to 4; `0`: the keys as the rows of the AMX tiles, as up to `rhel8-b5503`; the same text; 5% less time for the indexer |
| `GGML_INDEXER_SHARES` | on | `0`: in a draft, every thread of the indexer has as many rows, as up to `rhel8-b5497`, instead of as much to compute; the same text; its indexer took 6.5 ms per step instead of 4.8 after a long text |
| `GGML_AMX_EXPERTS` | on | `0`: the experts of a prompt batch are computed with AVX-512, as up to `rhel8-b5475`, instead of Intel AMX: a text of 318,961 tokens read at 503 tokens/s instead of 548, the same text |
| `GGML_AMX_EXPERTS_BF16` | off | `1`: the experts of a prompt batch take their inputs in 16 bits instead of 8, which is nearer to the exact result: a text of 318,961 tokens read at 950 tokens/s instead of 882. The answer to a request is then another text, whose quality has not been compared |
| `GGML_AMX_EXPERTS_PASSES` | on | with `GGML_AMX_EXPERTS_BF16=1`: the columns of an expert are taken in several passes where its tokens do not all stay in the L2 cache; `0`: all of them at once, as up to `rhel8-b5508`; a number from 2 on: in that many passes; the same text (not yet measured) |
| `GGML_AMX_SHARED_BF16` | off | `1`: the same for the shared expert of a prompt batch; again another text: 1097 tokens/s instead of 1077 for a text of 318,961 tokens |
| `GGML_AMX_LARGE_PAGES` | on | `0`: what the threads keep at hand for Intel AMX in a prompt batch is in memory pages of 4 kB, as up to `rhel8-b5495`, instead of 2 MB; the same text (measured with the other changes up to `rhel8-b5497` only) |
| `GGML_AMX_TILES_AHEAD` | `0` | `1` to `16`: how many blocks of 32 columns ahead Intel AMX asks for its data in a prompt batch; `llama-amx-bench` compares `1`, `2` and `4`; the same text, and no faster for the largest ones, the experts |
| `GGML_AMX_TOKENS_AHEAD` | `6` | how many lines of 64 bytes ahead the tokens of a prompt batch are asked for when they are put together for Intel AMX; `0`: not at all, as up to `rhel8-b5500`; the same text, and no faster either way |
| `GGML_AMX_MUL_SHARE` | on | `0`: in a prompt batch, every thread computes its part of a matrix product and of the attention and no more, as up to `rhel8-b5501`, instead of taking tokens from the others when it is done; the same text; `attn_q_b` takes 4% longer in `llama-amx-bench`. Since the release after `rhel8-b5504` also for the attention, `attn_output_a`, `attn_output_b` and the shared expert with `GGML_AMX_SHARED_BF16=1` (this part is not yet measured) |
| `GGML_AMX_LOTS_AHEAD` | on | `0`: in a prompt batch, the matrix products and the experts do not ask for the next 32 tokens while they compute with the ones at hand, as up to `rhel8-b5510`; the same text (not yet measured) |
| `GGML_AMX_QUERIES_BF16` | on | with `GGML_AMX_ATTN=1`. `0`: in a prompt batch `attn_q_b` writes all its results in 32 bits, as up to `rhel8-b5517`, instead of 16 for those that the attention only rounds, 448 of 512; the same text (not yet measured) |
| `GGML_AMX_QUERIES_AHEAD` | on | with `GGML_AMX_ATTN=1`. `0`: in a prompt batch, a thread of the attention does not ask for the queries of its next token while it computes, as up to `rhel8-b5517`; the same text (not yet measured) |
| `GGML_ENGRAM_JOIN` | on | `0`: in a prompt batch, the n-gram memory is added to the streams by some ten operations one after the other, as up to `rhel8-b5510`, instead of one; the same text (not yet measured) |
| `GGML_INDEXER_KEYS_AHEAD`, `GGML_INDEXER_GUESS` | on | `0`: for the tokens of a draft, the indexer does not ask for the keys that come next, or starts every choice of rows from nothing instead of near where the last one ended, as up to `rhel8-b5511`; the same text (not yet measured) |
| `GGML_EXPERTS_JOIN` | on | `0`: for the tokens of a draft, the shared expert is computed before the others, as up to `rhel8-b5511`, instead of together with them; the same text (not yet measured) |
| `GGML_RESULTS_BF16` | on | with `GGML_AMX_ATTN=1`. `0`: the results of the attention of a prompt batch are written in 32 bits, as up to `rhel8-b5495`, instead of the 16 that the next matrix reads; the same text (measured with the other changes up to `rhel8-b5497` only) |
| `GGML_AMX_WINDOW` | off | with `GGML_AMX_ATTN=1`. `1`: layers 0 and 1 of a prompt batch go through Intel AMX too. The answer to a request is then another text, whose quality has not been compared: 1095 tokens/s instead of 1077 for a text of 318,961 tokens |
| `GGML_AMX_STREAM` | on | the large results of a prompt batch that gain by it, those of the experts and of `attn_q_b`, are written straight to the memory, without reading it first; the same text. `0`: none, as up to `rhel8-b5504` without this switch: a text of 318,961 tokens read at 1077 tokens/s instead of 1131 with `2`. `2`: all the large ones, as `1` did up to `rhel8-b5504`. The default is not measured yet; about 1% more than `2` is expected |
| `GGML_FA_SKIP_MASKED` | `1` | `128`: in a prompt batch, layers 0 and 1 leave out the rows that no token sees in blocks of 128, as up to `rhel8-b5496`, instead of 32; `0`: they go through all of them; the same text (measured with the other changes up to `rhel8-b5497` only) |
| `GGML_FA_PLAN` | on | `0`: in the attention of a draft, every thread has the same heads for each token and waits for all the others, as up to `rhel8-b5497`, instead of an equal share of the work; the same text; it then takes 194 µs a layer instead of 152 after a long text |
| `GGML_DRAFT_JOIN` | `2` | `0`: the threads meet after each small step of a draft, as up to `rhel8-b5501`, instead of doing the sum of the experts, the norms, the rotation of the attention and a copy on the way; `1`: as up to `rhel8-b5517`, without `attn_q_a` and `attn_kv` computed together (in a prompt batch too), and the steps around them on the way (not yet measured); the same text |
| `GGML_ALIGNED_BUFFERS` | on | `0`: the memory of the caches and of the results starts 32 bytes off a cache line, as up to `rhel8-b5497`; the same text |
| `GGML_MOE_CHOICE` | on | `0`: the experts are chosen in six steps of all the threads, as up to `rhel8-b5496`, instead of one; the same text (measured with the other changes up to `rhel8-b5497` only) |
| `GGML_MOE_SCORES` | on | `0`: in a prompt batch, the scores of all the experts are computed exactly, as up to `rhel8-b5500`, instead of those of the experts that can be chosen; the same text; 51 ms of a batch instead of 24 |
| `GGML_EXPERT_PIECES` | by the work | a number: the rows of every expert of a prompt batch are cut into so many pieces, `32` as up to `rhel8-b5485` with 32 threads, instead of fewer, larger ones; the same text |
| `GGML_AMX_MUL` | `2` | `0`: the threads share the matrix products of a prompt batch by rows only, as up to `rhel8-b5485`, instead of by rows and tokens; `1`: without the blocks of columns; the same text |
| `GGML_AMX_EXPERT_KERNEL`, `GGML_AMX_INDEXER_AHEAD` | `5`, `0` | other ways to compute the experts and the indexer of a prompt batch, as `llama-amx-bench` numbers them from 0; the same text |
| `LLAMA_GATE_BF16` | on | `0`: the matrix that picks the experts is read in 32 bits for a token being written too, as up to `rhel8-b5486`, instead of the 16 bits that hold its values; the same text |
| `GGML_EXPERT_RUNS` | on | `0`: for the tokens being written, every expert is cut into one piece per thread, as up to `rhel8-b5487`, instead of one long stretch of rows per thread; 27.7 tokens/s after a text of 318,961 tokens instead of 29.1, the same text |
| `GGML_READ_AHEAD` | `1024` | kB that a thread which waits for the others may ask for in advance of what it will read next, for the tokens being written; `0`: nothing, as up to `rhel8-b5488`; 27.8 tokens/s after a text of 318,961 tokens instead of 29.1, the same text |
| `GGML_AHEAD_EXPERTS` | on | `0`: the threads that wait do not ask in advance for the experts that the tokens picked, as up to `rhel8-b5491`; the same text (measured with the other changes up to `rhel8-b5497` only) |
| `GGML_FA_ROWS_AHEAD` | `8` | rows of the cache that a thread asks for in advance in the attention of a draft after a long text; `0`: none; no difference between 3 and 8, the same text |
| `GGML_AMX_SHARED_EXPERT` | on | `0`: the up and gate matrices of the shared expert are computed with AVX-512 in a prompt batch, as up to `rhel8-b5485`, instead of Intel AMX; the same text |
| `GGML_HC_BATCH` | on | `0`: the hyper-connections of a prompt batch are three nodes, as up to `rhel8-b5477`, instead of one in which each thread computes tokens of its own: 277 ms of a batch of 2048 tokens instead of 130, the same text |
| `GGML_HC_JOIN` | on | `0`: the streams of the hyper-connections of a prompt batch are all written before they are read, and in other memory, as up to `rhel8-b5491`, instead of both together, 32 tokens at a time (`GGML_HC_BATCH=<n>`: n tokens); after `rhel8-b5492`, those of the tokens being written too; the same text (measured with the other changes up to `rhel8-b5497` only) |
| `GGML_ROPE_JOIN` | on | with `GGML_AMX_ATTN=1`. `0`: the rotations before and after the attention of a prompt batch are operations of their own, as up to `rhel8-b5493`, instead of being made inside it, token by token; the same text (measured with the other changes up to `rhel8-b5497` only) |
| `GGML_HC_PARTS` | on | `0`: the hyper-connections of the tokens being written add up their last values row by row, as up to `rhel8-b5492`, instead of for all the rows at once; the same text (measured with the other changes up to `rhel8-b5497` only) |
| `GGML_SHARE_NORMS` | on | `0`: one thread computes the norms of a draft, as up to `rhel8-b5492`, instead of one per token; the same text (measured with the other changes up to `rhel8-b5497` only) |
| `LLAMA_CKPT_THREADS` | `8`, `16` from 512 MB on | threads that copy a conversation into a checkpoint, after every batch of a prompt, and, after `rhel8-b5517`, those that set a conversation aside and take it back; `1` for all of them, as up to `rhel8-b5492` (the checkpoints measured with the other changes up to `rhel8-b5497` only, the rest not yet) |
| `LLAMA_CKPT_IN_FILE` | on | with `CACHE_DIR`. `0`: when a conversation is taken back its checkpoints are all copied into memory, as up to `rhel8-b5517`, instead of being read in the file if one is needed (not yet measured) |
| `LLAMA_CKPT_PLAN` | on | `0`: while a prompt is read, a checkpoint after every batch, as up to `rhel8-b5503`, instead of only those that are still there at its end; the same text; 17 ms per batch instead of 4 |
| `LLAMA_LOGITS_IN_PLACE`, `LLAMA_DRAFT_ROWS` | on | `0`: at each step of a draft one thread copies the results of the model, and computes how sure the drafter is of its tokens, as up to `rhel8-b5495`; the same text (measured with the other changes up to `rhel8-b5497` only) |
| `LLAMA_DRAFT_PICK` | on | with a drafter and a temperature above 0. `0`: the drafter always proposes its most likely token, which is kept when the model draws the same one, as up to `rhel8-b5517`. On, it draws its token too where more of them are kept that way, and the text has the same probabilities (not yet measured) |
| `LLAMA_SAMPLE_TOP` | on | above temperature 0. `0`: a table of the whole vocabulary for each token that is drawn or checked, as up to `rhel8-b5517`, instead of the `top_k` most likely ones; the same token (not yet measured) |
| `GGML_AMX_ATTN_REUSE` | on | with `GGML_AMX_ATTN=1`. `0`: every token of a batch converts all the rows of the cache it reads, as up to `rhel8-b5477`, also those that the token before it had (48% of them); no difference in a batch of 2048 tokens, the same text |
| `GGML_SHARE_SLICES` | on | `0`: thread 0 alone adds up the experts of a draft, as up to `rhel8-b5477`: 0.3 ms more for a step of the draft, the same text |
| `LLAMA_GRAPH_SLOTS` | on | `0`: only the last graph is kept for the next batch, as up to `rhel8-b5474`, so that a draft has its graph built again at almost every step, 1.1 ms of 90; the same tokens |
| `LLAMA_REPLAY_BOUNDARY` | on | `0`: while a prompt is read, layer 20 of DeepSeek-V4.1 computes its attention and its experts for every token of a batch, as up to `rhel8-b5459`, instead of the last 256, the only ones the layers after it read: a text of 318,961 tokens read at 350 tokens/s instead of 393. The text of an answer is then the one of `rhel8-b5459`, see [Not measured yet](#not-measured-yet) |
| `LLAMA_REPLAY_LAST` | on | `0`: while a prompt is read, layers 21 to 39 of DeepSeek-V4.1 run in every batch (on its last 256 tokens), as up to `rhel8-b5464`, instead of the last large batch only: a text of 318,961 tokens read at 390 tokens/s instead of 460, the same text |
| `GGML_NUMA_BARRIER` | on with two sockets | `0`: the threads wait for each other on one counter, as before `rhel8-b5447`, instead of per socket first (not yet measured) |
| `CKPT_EVICTION` | the server's: `lcp` | which checkpoints of a conversation stay when there are 32: `lcp` keeps those where prompts part and at the end of the prompts, `variance` keeps them evenly spaced, as before `rhel8-b5450` |
| `LLAMA_CKPT_FULL` | off | `1` keeps whole checkpoints of a conversation, as before `rhel8-b5412`, instead of the small ones (see [Not measured yet](#not-measured-yet)) |
| `CACHE_RAM` | `100000` | MiB of saved conversations the server keeps (`-cram`). When they are in memory and it is not set, the script lowers it to half of what is left after loading, less `RESERVE` (`rhel8-b5415`): on a machine with one socket and 512 GB, about 4 GiB |
| `CACHE_DIR`, `CACHE_DISK` | empty, `120G` | folder of the saved conversations on a RAM disk (`/mnt/dscache/cache`) or on a local disk, and the size of that RAM disk. The conversations are found again after a restart of the server, with another `CTX` too if they fit in it and `UBATCH` is the same; not after a reboot of the machine |
| `WEBUI` | `llamacpp` | web page of the server: `llamacpp`, `auto` or `none` |
| `PARALLEL_TOOLS` | `1` | `1`: the model may call several tools in one answer; `0`: one call per answer |
| `LATE_TOOLS` | `0` | `1`: a tool that a client adds during a conversation is declared where it is added, and the conversation is not read again. The model then sees another prompt, see [Not measured yet](#not-measured-yet) |

What a package holds, every script, and the same setup by hand: [docs/deepseek/setup.md](docs/deepseek/setup.md). DeepSeek's own agent on this server: [docs/deepseek/harness.md](docs/deepseek/harness.md).

## Measure it

Nothing is assumed about another machine: the defaults of `deepseek.sh` come from the script below, run on this server, and it is the one to run again elsewhere.

```
./profil.sh                                               # every pass: about 2 hours, with the usual server stopped
env RAPIDE=1 ./profil.sh                                  # the short version, about 25 minutes
env MESSAGES="30 200 1000" ./profil.sh                    # the wait after short messages in a long conversation, a few minutes
env DRAFT= THREADS=32 VARS=GGML_AMX_ATTN=1 ./profil.sh    # one setting against the reference
env SANS_DRAFTER=0 CONTEXTE=0 VARS="SPEC=dspark:n_max=4,p_min=0.5 SPEC=dspark:n_max=4,p_min=0.3" ./profil.sh    # settings of the draft
```

It measures the thread counts, without and with the draft, after a short and after a long prompt, then one setting changed at a time, and writes `profil-resultat.txt` with a table of the passes and the time of every kind of node of the model. For a server started by hand, `GGML_PROFILE=1` in its environment prints the same node times when it stops. More in [docs/deepseek/measurements.md](docs/deepseek/measurements.md).

## What the fork changes

One line per change. The figures are tokens per second with `rhel8-b5379` after a prompt of 12,616 tokens: 21.5 generated and 361 read with everything on. The runs of one build differ by up to 3%.

| Where | Change | With it off | Switch |
|---|---|---|---|
| Memory | One copy of the weights per socket; each thread reads the copy of its own socket | 9.4 instead of 17.1, when it came | `--numa-mirror DIR` |
| Threads | One thread per physical core | 20.1 with one per logical CPU | `T` |
| Weights | They are asked for ahead of their use, 4096 bytes ahead: seven other distances and cache levels were tried, none is faster | 18.9 | `IQK_PREFETCH=0` |
| Weights | The hyper-connections of DeepSeek-V4 in one node (`hc_proj`) | 19.9 | `GGML_HC_PROJ=0` |
| Weights | The small nodes of a graph on one thread; rows shared between threads (since `rhel8-b5397` in the shared expert too: 2.91 ms of a token instead of 3.09) | 21.3, 21.4 | `GGML_SERIAL_NODES=0`, `GGML_SHARE_ROWS=0` |
| Attention | Only the rows a query sees, on a grid of threads; each token of a draft on its own rows | 19.6 | `GGML_FA_SKIP_MASKED=0` |
| Attention | The cache of DeepSeek-V4 read in its two parts, not copied together | 21.1 | `GGML_LAZY_CONCAT=0` |
| Prompt | Batches of 2048 tokens instead of 512 | 267 read | `UBATCH=512` |
| Prompt | The matrix products of a batch through Intel AMX | 326 read | `GGML_AMX=0` |
| Prompt | The indexer of DeepSeek-V4 in AVX-512 | 347 read | `GGML_INDEXER_512=0` |
| Prompt | The attention of a batch through Intel AMX, on request | 359 read, 452 with it (`rhel8-b5390`) | `GGML_AMX_ATTN=1` turns it on |
| Prompt | Layer 20 of DeepSeek-V4.1 on the last 256 tokens of a batch, the only ones the layers after it read (`rhel8-b5464`) | on a text of 318,961 tokens, 350 read, 393 with it | `LLAMA_REPLAY_BOUNDARY=0` |
| Prompt | Layers 21 to 39 of DeepSeek-V4.1 in the last large batch of a prompt only (`rhel8-b5472`) | on a text of 318,961 tokens, 390 read, 460 with it | `LLAMA_REPLAY_LAST=0` |
| Prompt | The indexer of DeepSeek-V4 through Intel AMX (`rhel8-b5474`) | on a text of 318,961 tokens, 457 read, 506 with it | `GGML_INDEXER_AMX=0` |
| Prompt | The experts of DeepSeek-V4.1 through Intel AMX (`rhel8-b5477`) | on a text of 318,961 tokens, 503 read, 548 with it | `GGML_AMX_EXPERTS=0` |
| Prompt | The hyper-connections and the gate of the experts of DeepSeek-V4.1 by tokens, the experts' tokens prepared once (`rhel8-b5481`) | on a text of 318,961 tokens, 548 read, 589 with it | `GGML_HC_BATCH=0` for the first |
| Prompt | The attention of a batch leaves out the blocks of rows that none of its tokens sees: layers 0 and 1 of DeepSeek-V4.1 (`rhel8-b5485`) | with the next line, on a text of 318,961 tokens, 588 read, 751 with both | `GGML_FA_SKIP_MASKED=0`, which also goes back for the tokens being written |
| Prompt | The experts of a batch in larger pieces, its matrix products shared by rows and tokens, the shared expert through Intel AMX (`rhel8-b5486`) | see the line before | `GGML_EXPERT_PIECES=32`, `GGML_AMX_MUL=0`, `GGML_AMX_SHARED_EXPERT=0` |
| Server | The refused tokens of a draft taken out without going through the whole context (`rhel8-b5482`) | with the draft, 27.2 generated after a short prompt, 29.2 with it; after 318,961 tokens, 24.3 and 26.2 | |
| Weights | With the draft: the experts in long runs of rows (`rhel8-b5488`); the threads that wait ask for what they will read next (`rhel8-b5489`) | after a text of 318,961 tokens, 27.7 and 27.8 generated, 29.1 with both | `GGML_EXPERT_RUNS=0`, `GGML_READ_AHEAD=0` |
| Prompt | The rotations inside the attention and its results in 16 bits, the hyper-connections written and read together, one product of the indexer before the two others (`rhel8-b5491` to `rhel8-b5497`) | on a text of 318,961 tokens, 751 read, 882 with them | `GGML_ROPE_JOIN=0`, `GGML_RESULTS_BF16=0`, `GGML_HC_JOIN=0`, `GGML_INDEXER_ROUGH=0` |
| Prompt | The experts of a batch with their inputs in 16 bits, on request (`rhel8-b5495`) | on a text of 318,961 tokens, 882 read, 950 with it (`rhel8-b5497`) | `GGML_AMX_EXPERTS_BF16=1` turns it on |
| Prompt | The indexer in one pass over its keys, the scores of the experts that can be chosen only, threads that take tokens from each other, fewer checkpoints (`rhel8-b5500` to `rhel8-b5504`) | on a text of 318,961 tokens, 950 read, 1077 with them | `GGML_INDEXER_ONE_PASS=0`, `GGML_MOE_SCORES=0`, `GGML_AMX_MUL_SHARE=0`, `LLAMA_CKPT_PLAN=0` |
| Prompt | Large results written past the caches; on request, the shared expert in 16 bits, layers 0 and 1 through Intel AMX, and batches of 4096 tokens (`rhel8-b5504`) | on a text of 318,961 tokens, 1077 read, 1221 with all four | `GGML_AMX_STREAM=0`; `GGML_AMX_SHARED_BF16=1`, `GGML_AMX_WINDOW=1` and `UBATCH=4096` turn the others on |
| Server | No walk over the whole conversation before every token, for masks no layer reads (`rhel8-b5464`) | after 318,961 tokens, 19.0 generated, 20.4 with it | |
| Server | The conversations it sets aside are files on a RAM disk: still there after a restart or a crash, and after a change of the context size | read again from the first token | `--cache-ram-dir DIR`, `CACHE_DIR` |
| Server | A conversation is set aside and taken back by several threads, its checkpoints stay in the file, in large memory pages (after `rhel8-b5517`, not yet measured) | 602,392 tokens, 5.8 GB, set aside in 1.53 s (`rhel8-b5504`) | `LLAMA_CKPT_THREADS=1`, `LLAMA_CKPT_IN_FILE=0` |
| Server | A checkpoint of a conversation no longer copies the rows of everything before it (`rhel8-b5412`); the whole ones of older files are made small when their conversation is read back (`rhel8-b5423`) | at 424,147 tokens: 1543 MiB each, 32 of them, a file of 25 GB | `LLAMA_CKPT_FULL=1` |
| Server | `GET /progress` says how far a request has got: tokens of the prompt read, rate, time left, tokens written (`rhel8-b5417`) | a long prompt is read for minutes with nothing sent | |
| Server | A streaming request gets a line every 10 s while its prompt is read, until the first token (`rhel8-b5421`) | nothing, not even the headers, for minutes | `LLAMA_SSE_KEEPALIVE=0` |
| Server | The prompt is compared with the conversations set aside on their beginnings only (`rhel8-b5421`) | 290 ms per request with five set aside, up to 803,007 tokens | |
| Server | A request larger than the context is refused without being read | read for 6 to 7 minutes | |
| Clients | Images, on request: `deepseek.sh` loads the image encoder of the model | an image is refused (`image input is not supported`) | `MMPROJ=mmproj-F16.gguf` |
| Clients | The fields of DeepSeek's API, tool arguments as JSON Schema means them, Unsloth's chat template recognized | a model could not write a Metabase query | |
| Clients | Several tool calls in one answer, which DeepSeek-V4.1-Flash-1214 makes (`rhel8-b5427`) | one call per answer unless the client asked for more | `PARALLEL_TOOLS=0` |
| Clients | A tool added during a conversation is declared where it is added, on request (after `rhel8-b5513`) | the list at the beginning of the prompt changes, and the whole conversation is read again | `LATE_TOOLS=1` turns it on |
| Clients | DeepSeek's own chat template of DeepSeek-V4.1-Flash-1214 (`rhel8-b5427`) | the server would not start with it | |
| Loading | The GGUF files of upstream llama.cpp load as they are, engram table and DSpark draft included | | |
| Draft | The DSpark draft with its own settings (4 tokens at most, stopped at the first one it is less than 75% sure of): five other settings were measured, none is faster | after a short prompt, 30.4 with it (`rhel8-b5399`) and 23.1 without (`rhel8-b5397`) | `SPEC`, `DRAFT=` |
| Tools | The time of every kind of node, and how fast the weights are read | | `GGML_PROFILE=1` |
| Packages | A CPU-only build for RHEL 8 with the scripts, for Sapphire Rapids, Zen 4 and newer (`avx512-bf16`; up to `rhel8-b5482` also `avx2` and `avx512`) | | |

What each change does, how it was checked and what else was measured: [docs/deepseek/changes.md](docs/deepseek/changes.md). What each release changed, with the charts of the speed release by release: [docs/deepseek/releases.md](docs/deepseek/releases.md).

## How far a request has got

While the server reads a long prompt it sends nothing for minutes. `GET /progress` answers at once, with the same key as the other endpoints, and gives for each slot what is read, the rate, the time left and what is written; counts and times only, never any text. To watch it every 5 seconds:

```
watch -n 5 curl -s -H "Authorization: Bearer <API_KEY>" http://127.0.0.1:8080/progress
```

The counts move by one batch (2048 tokens) at a time. The fields are in [docs/deepseek/changes.md](docs/deepseek/changes.md).

## Not measured yet

- DeepSeek-V4.1-Flash-1214 with its drafter: measured with `rhel8-b5427` and `rhel8-b5450` ([measurements](docs/deepseek/measurements.md#rhel8-b5427-against-rhel8-b5450)). Without the draft it runs at the speed of 1017 (22.8 tokens/s); with it, 26.2 instead of 30.4, its drafter giving 2.02 tokens per step instead of 2.35. A lower draft threshold (`SPEC=dspark:n_max=4,p_min=0.5` or `0.3`) does not bring it back: 26.6 and 26.7, within the noise; without a threshold, 23.9. Several tool calls in one answer: checked on the templates, not run.
- What the attention through Intel AMX (`GGML_AMX_ATTN=1`) does to the answers. Its speed is measured: a prompt is read 26% faster. It rounds queries, cache rows and attention weights to 8 significant bits, 0.26% from the exact result on random numbers, and the text generated after the same prompt is another one. Whether the answers are as good has not been compared, which is why it is not the default.
- How much passages proposed when the model writes them again (`PASSAGES=15`) give in daily work. Files written again with a name changed come at 87 tokens/s instead of 55 (`rhel8-b5504`), and nothing is lost where nothing repeats; how much of an answer is such a passage depends on the work. In one day's log of the server they wrote some 9% of the tokens. `./passages.sh` counts it on the conversations in `CACHE_DIR`, without running the model, for several values of `PASSAGES_MIN`.
- How many more tokens of a draft are kept above temperature 0 (`LLAMA_DRAFT_PICK`). `TEMPERATURE=0.8 ./profil.sh` tells, and so does the log of the server in daily work: `statistics draft: ...` gives the part of the proposed tokens that is kept both ways, on the same text.
- `UBATCH=8192`, and the prefetchers of the processor (`sudo ./prefetch.sh essai`): whether either is faster.
- What `GGML_AMX_EXPERTS_BF16=1`, `GGML_AMX_SHARED_BF16=1`, `GGML_AMX_WINDOW=1` and `UBATCH=4096` do to the answers. Their speed is measured: with `GGML_AMX_ATTN=1`, a text of 318,961 tokens read at 1221 tokens/s. Each gives another text after it; the first two are nearer to the exact products than the usual kernel, but the answers have not been compared.
- Tools declared during a conversation (`LATE_TOOLS=1`): checked on the prompts, with the templates of DeepSeek-V4.1, not run with the model. Whether the model uses such a tool as well as one of the beginning has not been compared. They are written as DeepSeek's own service writes a tool that is loaded during a conversation.
- What layer 20 on the last 256 tokens of a batch (`rhel8-b5464`, on by default) does to the answers. Its speed is measured. The experts round differently, and the text generated after a text of 318,961 tokens is another one; whether the answers are as good has not been compared. `LLAMA_REPLAY_BOUNDARY=0` gives the texts of `rhel8-b5459`.
- How long it takes to make the whole checkpoints of a long conversation small (`rhel8-b5423`), once, when it is read back: 0.36 s for 584 MiB in `reprises.sh`, not measured on the conversations of the cache (9 to 42 GB of checkpoints each); the log line `whole checkpoints made small` gives it. That it gives the same texts is checked: `reprises.sh` with `rhel8-b5423` gave the same seven texts with small checkpoints, whole ones, and whole ones made small.
- The sign of life while a prompt is read (`LLAMA_SSE_KEEPALIVE`, `rhel8-b5421`): read through, not run. A client that streams should get `: keep-alive` lines (or `event: ping`) every 10 s while its prompt is read.
- Images (`MMPROJ=mmproj-F16.gguf`). With `rhel8-b5406` the server did not start with that file: `unknown projector type: deepseek41v`. Since `rhel8-b5408` the name is known and a setting the file does not carry is no longer required; whether the file then loads is not tried yet. The rest is read in the code and was never run on this server: that an image is read right, how long it takes, the draft and the saved conversations with images.
- The non-expert tensors in `Q6_K` instead of `Q8_0` (`recompresser.sh`): fewer bytes to read per token, estimated at 8 to 12% for the generation, and it changes the model.

## More

- [docs/deepseek/changes.md](docs/deepseek/changes.md): every change in detail
- [docs/deepseek/releases.md](docs/deepseek/releases.md): release by release, with the figures and the charts
- [docs/deepseek/measurements.md](docs/deepseek/measurements.md): settings compared on one build, where the time goes
- [docs/deepseek/setup.md](docs/deepseek/setup.md): the packages, the scripts, the setup by hand
- [docs/deepseek/harness.md](docs/deepseek/harness.md): DeepSeek Harness on this server
- [README-ik_llama.cpp.md](README-ik_llama.cpp.md): the README of ik_llama.cpp itself (building, quantization types, features, options)
