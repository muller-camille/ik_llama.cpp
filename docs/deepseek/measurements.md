# Measurements on the 2-socket server

[README](../../README.md) · [changes](changes.md) · [releases](releases.md) · [setup](setup.md) · [DeepSeek Harness](harness.md)

The figures of each release are in [releases.md](releases.md). Here: the measurements that compare settings on one build, how to see where the time goes, and the one lever left once the memory sets the speed.

## One build, several settings

Measured on a server with 2 x 16 Sapphire Rapids cores and 8 DDR5 channels per socket, 200 tokens generated after a short prompt:

| Build | Threads | Draft | Tokens/s |
|---|---|---|---|
| `rhel8-b5301` | 64 | | 18.4 |
| `rhel8-b5308` (serial nodes, prefetch) | 64 | | 20.0 |
| `rhel8-b5308` | 32 | | 21.3 |
| `rhel8-b5317` (`hc_proj`, even row split, row sharing) | 64 | | 20.8 |
| `rhel8-b5317` | 32 | | 22.6 |
| `rhel8-b5301` | 64 | DSpark, `n_max=4` | 26.0 |
| `rhel8-b5308` | 64 | DSpark, `n_max=4` | 25.9 |
| `rhel8-b5317` | 32 | DSpark, `n_max=4` | 30.3 |

`rhel8-b5340` (attention sinks for a token decoded alone, attention on the rows in view), 32 threads:

| Prompt | Draft | Tokens/s | Attention per graph |
|---|---|---|---|
| short | | 22.9 | 1.9 ms |
| short | DSpark, `n_max=4` | 31.1 | 2.9 ms for 3.3 tokens |
| 3159 tokens | | 21.4 | 2.7 or 5.6 ms |

With a context of a few thousand tokens the attention is the largest cost that is not reading weights. The text differs from `rhel8-b5317` because of the sinks, and with it the share of accepted draft tokens (63% here, 74% there): a draft step takes 74.4 ms instead of 78.3 ms, for about the same tokens/s on these texts.

`rhel8-b5342` (the threads of the attention in a grid, groups of rows by groups of heads), 32 threads, and the same without groups of rows:

| Prompt | Draft | Tokens/s | Attention per graph | `GGML_FA_ROW_GROUPS=1` |
|---|---|---|---|---|
| short | | 23.1 | 1.5 ms | 22.6, 1.9 ms |
| 3165 tokens | | 21.7 | 2.9 ms | 20.6, 5.1 ms |
| short | DSpark, `n_max=4` | 30.9 | 3.0 ms for 3.4 tokens | 30.9, 3.1 ms |
| 3165 tokens | DSpark, `n_max=4` | 24.5 | 8.9 ms for 3.0 tokens | |

In the last line a draft step takes 67.2 ms, and 58% of the draft tokens were accepted on this text.

`rhel8-b5345` (the lists of a draft on the grid of threads), 32 threads:

| Prompt | Draft | Tokens/s | Attention per graph |
|---|---|---|---|
| short | | 23.1 | 1.5 ms |
| 3165 tokens | | 21.9 | 2.9 to 3.0 ms |
| short | DSpark, `n_max=4` | 31.5 | 3.0 ms for 3.4 tokens |
| 3165 tokens | DSpark, `n_max=4` | 27.7 | 7.2 ms for 3.0 tokens |

In the last line a draft step takes 64.4 ms instead of 67.2, and 68% of the draft tokens were accepted on this text (58% in the run of `rhel8-b5342`, hence most of the difference in tokens/s). The same release with the number of row groups drawn for every node (`GGML_FA_ROW_GROUPS=-1`), time of thread 0 in an attention node, in microseconds:

| Row groups | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| one token, 672 rows read in place | 99 | 73.6 | 59.5 | 65.1 |
| about 3 tokens of a draft, 640 rows of each gathered | 258 | 210.6 | 171.7 | 186.5 |

With one row group a thread does not wait for the others, so its time understates the node. Asking for the rows in advance before copying them made no difference (171.4 against 172.0 with 4 row groups) and was removed. The choice of the number of row groups goes by these figures since `rhel8-b5349`.

With `rhel8-b5317` and 32 threads, one optimization turned off at a time:

| Switch | Tokens/s | With the draft |
|---|---|---|
| none | 22.6 | 30.3 |
| `GGML_SHARE_ROWS=0` | 22.2 | 30.1 |
| `GGML_HC_PROJ=0` | 20.5 | 27.3 |

Each figure is the mean of 5 runs of 200 tokens, and the runs of one build differ by up to 3%, so the 2% of the row sharing is at the limit of what this shows. The draft was accepted at 74% in these runs (68% in the run with `GGML_HC_PROJ=0`, whose text differs), so its gain depends on the text.

## The attention through AMX, the prefetch distances, the experts (`rhel8-b5390`)

32 threads, no draft, after a prompt of 12,616 tokens; 3 tries per pass, 2 of which read a new text. One setting changed at a time:

| Setting | Prompt read, tokens/s | Generated, tokens/s (lowest and highest try) |
|---|---|---|
| none | 358.6 | 21.72 (21.19, 22.05) |
| `GGML_AMX_ATTN=1` | 452.2 | 21.73 (21.48, 21.99) |
| `IQK_PREFETCH=1024` | 352.6 | 20.37 (20.05, 20.65) |
| `IQK_PREFETCH=16384` | 356.2 | 21.36 (21.04, 21.56) |
| `IQK_PREFETCH=4096,32768` | 357.5 | 21.46 (21.18, 21.70) |
| `IQK_PREFETCH=4096,131072` | 357.7 | 20.90 (20.59, 21.28) |
| `IQK_PREFETCH=1024,16384` | 354.6 | 21.42 (21.15, 21.68) |
| `IQK_PREFETCH=16384,0,1` | 357.1 | 21.66 (21.55, 21.78) |
| `IQK_PREFETCH=65536,0,1` | 351.7 | 20.66 (20.46, 20.79) |

After a short prompt the same build generates 22.78 tokens/s (22.52, 22.99).

**The attention through AMX** reads the prompt 26% faster, and the two readings agree (452.18 and 452.25). In the profile a batch graph, 1679 tokens on average, takes 3659 ms instead of 4648, and its attention 567 ms instead of 1559, 2.75 times less. The generation does not move: a token generated alone does not go this way. The text generated after the same prompt is another one, where the seven passes with another prefetch setting all give the text of the reference, character for character. That is what a change of rounding does, and it says nothing about which text is better: that comparison has not been made.

What a batch is made of once the attention goes through AMX:

| Part of a batch graph | ms | Share |
|---|---|---|
| The experts: `ffn_up_exps` with its gate, then `ffn_down_exps` | 1024 + 566 | 43.5% |
| The `Q8_0` matrices that go through AMX (`attn_q_a`, `attn_q_b`, `attn_kv`, `attn_output_a`, `attn_output_b`, `ffn_down_shexp`, `engram_kv`) | 634 | 17.3% |
| The attention | 567 | 15.5% |
| Up and gate of the shared expert (`ffn_up_shexp`), not through AMX | 158 | 4.3% |
| The `f32` matrices (`ffn_gate_inp`, `hc_attn_fn`, `hc_ffn_fn`) | 200 | 5.5% |
| Everything else (norms, hyper-connections, indexer, RoPE...) | 510 | 13.9% |

**The prefetch**: the kernels ask for the weights 4096 bytes ahead, into the L1 cache. No other setting is faster. Asking nearer (1024), much farther (65536), or a second time from 131072 bytes ahead loses 4 to 6%; the four others are within the 3% that the runs of one build differ by. Requests sent to the L2 cache (`16384,0,1`) give the same speed as the default, so nothing here shows that a core can be made to read more than it does.

**The experts**, with the count of this build (an expert that several tokens picked is counted once): for a token alone the up and gate matrices are read at 326 GB/s and the down matrices at 320; for the 5 tokens that end a prompt, at 351 and 337 GB/s. The 543 GB/s that the profile of `rhel8-b5379` showed when a draft is verified came from counting an expert once per token. For comparison `output.weight`, one matrix of 0.7 GB read from end to end, is read at 450 GB/s.

## Rows shared in the experts (`rhel8-b5397`)

32 threads, no draft, 3 tries per pass. `rhel8-b5397` let the threads take rows from each other in the shared expert and at the end of the chunks of the routed experts. Time of these nodes for a token (the 40 layers), and how busy the threads were; after the long prompt both builds have the attention through AMX and generate the same text:

| Node, one token per graph | `rhel8-b5390` | `rhel8-b5397` | `rhel8-b5397`, `GGML_SHARE_ROWS=0` |
|---|---|---|---|
| Shared expert, up and gate (`ffn_up_shexp`) | 3.09 ms, 83% | 2.91 ms, 93% | 3.09 ms, 83% |
| Routed experts, up and gate (`ffn_up_exps`) | 9.26 ms, 91% | 9.03 ms, 96% | 9.14 ms, 92% |
| Routed experts, down (`ffn_down_exps`) | 4.69 ms, 93% | 4.80 ms, 97% | 4.73 ms, 92% |
| The whole graph | 45.46 ms | 45.48 ms | 45.90 ms |
| Tokens/s after the prompt of 12,616 tokens | 21.73 | 21.73 | 21.55 |

After a short prompt: 3.22 to 3.08 ms for the shared expert, 9.19 to 9.09 and 4.86 to 4.92 for the routed experts, 43.52 to 42.90 ms for the graph, 22.78 to 23.11 tokens/s.

- **The shared expert gains**: 0.14 to 0.19 ms per token, below every one of the nine passes of `rhel8-b5390` (3.09 to 3.33 ms).
- **The routed experts do not**: their threads are busier, as intended, and the two nodes together take 13.83 ms instead of 13.95, within what two runs differ by; the down matrices are slower in both comparisons. The memory sets the speed there: when some threads are done, the others read faster. This part is taken out again in the next release.
- **Tokens/s do not move** beyond the 3% that the runs of one build differ by. The estimate made from the profile of `rhel8-b5390`, up to 1 ms per token, was too high.
- **The values are the same**: the texts have the fingerprints of `rhel8-b5390`, with the sharing and without it.
- **The attention through AMX**, on in every pass of this run: the prompt read at 455.0 and 454.2 tokens/s (452.2 with `rhel8-b5390`).

Not explained: in the graphs of 5 tokens that end a prompt (2 to 6 per pass), one thread was held up 25 to 65 ms in an expert node, once in each of the three passes, with the sharing on and with it off; the threads were then busy 46 to 86% of that node instead of 97%. None of the ten passes of the run of `rhel8-b5390` shows it in these graphs, where single nodes of the graphs of one token do show such delays (a node at 90% instead of 96 in one pass). With so few graphs it can be chance; the graphs a draft is verified with are of this kind, and a run with the draft has hundreds of them. The run of `rhel8-b5399` with the draft, below, answers it: it is the machine, not this code.

## The settings of the draft (`rhel8-b5399`)

32 threads, with the DSpark draft, after a short prompt; 5 tries of 200 tokens per pass, each on another subject. The drafter proposes up to `n_max` tokens and stops at the first one it is less than `p_min` sure of, 0.75 when nothing is said:

| `--spec-type` | Tokens/s (lowest, highest try) | Proposed per step | Accepted | Produced per step | A step |
|---|---|---|---|---|---|
| `dspark:n_max=4`, as `deepseek.sh` starts it | 30.42 (27.99, 34.43) | 2.16 | 62% | 2.35 | 78.2 ms |
| `dspark:n_max=4,p_min=0.5` | 30.80 (28.58, 33.67) | 2.92 | 53% | 2.58 | 83.9 ms |
| `dspark:n_max=4,p_min=0.3` | 30.05 (24.89, 32.73) | 3.67 | 46% | 2.68 | 89.6 ms |
| `dspark:n_max=4,p_min=0` | 30.60 (28.80, 31.92) | 4.00 | 45% | 2.82 | 92.4 ms |
| `dspark:n_max=5,p_min=0.3` | 30.12 (27.53, 32.93) | 4.38 | 44% | 2.94 | 98.0 ms |
| `dspark:n_max=5,p_min=0` | 28.76 (26.38, 31.22) | 5.00 | 38% | 2.91 | 101.7 ms |

- **No setting is faster than the one in use.** The four nearest are within 1.2%, where a difference of less than 1 token/s between two passes with the draft says nothing; 5 tokens without a threshold is 5.5% slower.
- **Why**: a lower threshold gives more tokens per step and a step that is longer by as much. One more proposed token costs 7.5 to 8.5 ms of verification, a produced token is 33 ms of a step, so it pays when it is accepted more than about one time in four; the tokens the drafter is less than 75% sure of are accepted 15 to 30% of the time.
- The setting of `deepseek.sh` stays.

With DeepSeek-V4.1-Flash-1214 and its drafter (`dspark-DeepSeek-V4.1-Flash-1214-Q8_0-R8.gguf`), `rhel8-b5450`, 29 Dec, the same passes:

| `--spec-type` | Tokens/s (lowest, highest try) | Proposed per step | Accepted | Produced per step | A step |
|---|---|---|---|---|---|
| `dspark:n_max=4`, as `deepseek.sh` starts it | 26.44 (23.75, 29.59) | 1.79 | 56% | 2.02 | 76.9 ms |
| `dspark:n_max=4,p_min=0.5` | 26.59 (24.45, 31.25) | 2.56 | 47% | 2.23 | 84.4 ms |
| `dspark:n_max=4,p_min=0.3` | 26.74 (25.00, 30.07) | 3.38 | 42% | 2.43 | 91.0 ms |
| `dspark:n_max=4,p_min=0` | 23.93 (20.35, 31.21) | 4.00 | 31% | 2.25 | 95.9 ms |

- **The same answer as with 1017: no setting is faster than the one in use.** 0.5 and 0.3 give +0.6% and +1.1%, less than 1 token/s between two passes with the draft. Without a threshold it is 9.5% slower (with 1017, +0.6%): the tokens the 1214 drafter is unsure of are accepted less often.
- **What 1214 loses with the draft is not the threshold.** A lower one gives more tokens per step (2.23 and 2.43 instead of 2.02) and a step longer by as much (84 and 91 ms instead of 77): 26.4 to 26.7 tokens/s whatever it is, against 30.4 with 1017.
- The setting of `deepseek.sh` stays.

What a step is made of, in the pass of the setting in use (406 steps):

| Part of a step | ms |
|---|---|
| The verification of the proposed tokens: 37 layers, 3.2 tokens per graph, of which 26.7 ms for the routed experts | 60.9 |
| The last 3 layers, in three graphs of their own, the last one with the logits | 6.9 |
| The drafter: its 3 layers, its logits, and what it takes from the model | 6.8 |
| Outside the graphs: the sampling, the cache, the server | 3.7 |

The output matrix (0.7 GB) is read twice in a step, for the logits of the model and for those of the drafter: 3.3 ms.

**The threads held up in the run of `rhel8-b5397`.** In the 337 to 415 graphs of several tokens of each pass, every thread is busy 95 to 97% of the two nodes of the routed experts: none is held up there. The same pattern, one thread at work and the others waiting, does show in other nodes of some passes: the matrix through which the drafter takes the state of the model (`fc.weight`, busy 63 and 70% in two passes instead of 91 to 95), `attn_q_b` in the small graphs of one pass (60% instead of 95), the shared expert in one pass (84% instead of 92). One thread each time, the same one in two passes. So something on the machine takes a core away for some tens of ms now and then, whatever node the thread is in; it costs about half a percent of a pass at most.

## A conversation of 424,147 tokens (`rhel8-b5408`)

From the log of the server in use, not from a run of `profil.sh`: 32 threads, the DSpark draft, the image encoder loaded, `GGML_AMX_ATTN=1`, a context of 1,048,576 tokens, one conversation read up to 424,147 tokens. Single observations, with other requests on the machine.

| | |
|---|---|
| Prompt read, tokens 372,736 to 421,052 | 220 tokens/s |
| Prompt read, tokens 124,928 to 210,944 | 321 tokens/s (86,016 tokens in 268 s) |
| Prompt read, tokens 8,192 to 122,880 | 390 tokens/s (114,688 tokens in 294 s) |
| Text after 422,000 tokens, with the draft | 27.3, 26.0 and 28.9 tokens/s (91%, 83% and 96% of the draft tokens accepted) |
| State of the conversation at 424,147 tokens | 1543 MiB |
| A checkpoint at 2,048, 65,536, 301,056 and 424,147 tokens | 87, 310, 1117 and 1543 MiB |
| Time to make a checkpoint of 87, 310, 1117 and 1543 MiB | 41, 94, 281 and 387 ms |
| File of the conversation, with its 32 checkpoints | 24972 MiB (not written: no room on the RAM disk of 120 GB) |
| A conversation of 13,787 tokens: state, file with 8 checkpoints | 101 MiB, 929 MiB, written in 344 ms, read back in 662 ms |
| An image of 212 tokens | encoder 811 ms, read by the model in 898 ms |

- **A prompt is read slower as the conversation grows**: about 390 tokens/s in the first 120,000 tokens, 220 after 370,000. Most of that is the indexer, profiled since on [a text of 318,961 tokens](#a-text-of-318961-tokens-rhel8-b5459).
- **A checkpoint is the whole state**: 3.43 MiB more per 1000 tokens, the compressed rows of the conversation, over a part of 30 to 90 MiB. This is what `rhel8-b5412` takes out of a checkpoint.
- **The file had no room**, the conversation was not kept when its owner went to another one, and it was read again from token 8192 on the way back.

## A conversation of 529,651 tokens (`rhel8-b5419`)

From the log of the server in use, after a restart with the conversations set aside on a RAM disk (`CACHE_DIR`): 32 threads, the DSpark draft, a context of 1,048,576 tokens, six requests of one conversation from 511,708 to 529,651 tokens. Single observations.

| | |
|---|---|
| Conversations found in the folder at the start | 5, 96,345 MiB: 803,007, 511,708, 256,736, 96,233 and 156 tokens |
| The conversation of 511,708 tokens taken back: state and checkpoints read | 1823 MiB and 32 checkpoints in 10.3 s; the entry is 28,978 MiB, its checkpoints whole ones written before `rhel8-b5412` |
| Prompt read, tokens 511,708 to 523,984 | 196 tokens/s (12,276 tokens in 62.8 s) |
| Prompt read, 1,725 tokens twice, after 524,000 and 526,000 tokens | 194 and 192 tokens/s |
| Prompt read, 20 and 33 tokens | 0.80 s and 1.01 s |
| Text, with the draft | 21.6, 21.1, 20.3, 20.5 and 22.3 tokens/s (82%, 79%, 75%, 70% and 80% of the draft tokens accepted) |
| A checkpoint made while a prompt is read or a text written, 513,756 to 529,651 tokens | 64 to 93 MiB, made in 50 to 60 ms |
| `prompt cache load took`, on each request after the first | 289 to 291 ms |
| The checkpoint made at the end of each of the five answers | at the position after the last token the slot counts; dropped at the start of the next request |

- **The small checkpoints of `rhel8-b5412` are made**: 64 to 93 MiB at 530,000 tokens, where a whole one is the whole state (1823 MiB at 511,708 tokens), and made in 50 to 60 ms, where a whole one took 0.28 to 0.39 s at 301,056 to 424,147 tokens with `rhel8-b5408`. Whether they give the same texts as whole ones is what `reprises.sh` checks.
- **A prompt is read at 192 to 196 tokens/s** after 510,000 tokens, against 220 after 370,000 with `rhel8-b5408`.
- **0.29 s of each request went to choosing where to read it from** (`prompt cache load took`), with these five conversations set aside: `rhel8-b5421` turns only their beginnings into text.
- **The checkpoint at the end of an answer was never used**, and made room for itself by throwing out one that could be: `rhel8-b5421` no longer makes it.

## The first log of `rhel8-b5421`

From the log of the server in use: 32 threads, the DSpark draft, a context of 1,048,576 tokens, the conversations set aside on a RAM disk (`CACHE_DIR`), 55 answers in conversations of 191 to 96,519 tokens. Single observations.

| | |
|---|---|
| `prompt cache load took`, on each request after the first | 2.04 to 9.95 ms, with the same five conversations set aside as in the log of `rhel8-b5419`; 430 ms on the first request after the restart |
| Answers that end with `no context checkpoint at the end of the answer` | 46 of 55; no `dropping invalidated context checkpoint` |
| A streaming request whose prompt was read for about 233 s | the answer started about 10 s after the request (the server logs a request when its answer starts) and the prompt was read for 223 s more; the client got its text |
| The first conversation written with small checkpoints, 95,086 tokens | 2,472 MiB, of which the state 364 MiB, written in 1.05 s; the conversation of 96,233 tokens written before `rhel8-b5412` is 8,914 MiB |
| Two small checkpoints restored | 29.80 ms and 42.91 ms |
| Prompt read, 25 reads of 1000 tokens or more | 350 to 430 tokens/s; 94,025 tokens at 406 tokens/s (231.5 s) |
| Text, with the draft | 23.84 to 40.51 tokens/s, median 29.77 |
| The cache | 98,812 of 100,000 MiB, of which 96,325 MiB are the four conversations written before `rhel8-b5412`, with whole checkpoints: 803,007 tokens 42,270 MiB, 511,708 tokens 28,978 MiB, 256,736 tokens 16,163 MiB, 96,233 tokens 8,914 MiB |

- **Choosing where to read a request from takes 2 to 10 ms**, where it took 289 to 291 ms in the log of `rhel8-b5419`. Not the same conversation (96,519 tokens at most here, 529,651 there), so not an exact before and after; the five conversations set aside are the same.
- **No checkpoint made at the end of an answer is dropped any more.**
- **The sign of life works with this client**: the answer of a request whose prompt took nearly four minutes started after 10 s, and the client got its text.
- **The cache is nearly all whole checkpoints**: 96,325 of the 98,812 MiB in use are the conversations written before `rhel8-b5412`. `rhel8-b5423` makes those checkpoints small when such a conversation is read back.

`reprises.sh` with `rhel8-b5421`, on the 2-socket server next to the server in use: a text of 12,000 tokens, a context of 65,536, seven requests at temperature 0, with small and with whole checkpoints.

| | Small checkpoints | Whole checkpoints |
|---|---|---|
| Texts of the seven requests | the same as with whole ones, all seven | |
| Restores of a checkpoint | 5, none refused | 5, none refused |
| Conversations taken back from a file | 3 | 3 |
| Largest checkpoint | 85.130 MiB | 113.130 MiB |
| Largest file of the cache | 539.895 MiB | 674.904 MiB |

- **Small checkpoints give the same texts as whole ones**, after going back to them five times, with three conversations taken back from a file.

## Whole checkpoints made small (`rhel8-b5423`)

`reprises.sh` with `rhel8-b5423`, on the 2-socket server next to the server in use, the same text and requests as above, in three passes. In the third, a server with `LLAMA_CKPT_FULL=1` makes requests 1 to 3 and is stopped, with the first conversation in a file with whole checkpoints; a server without it makes requests 4 to 7 on the same cache.

| | Small | Whole | Whole, then made small |
|---|---|---|---|
| Texts of the seven requests | the same in the three passes, all seven | | |
| Restores of a checkpoint | 5, none refused | 5, none refused | 1 before the stop, 4 after, none refused |
| Whole checkpoints made small when the conversation came back from the file | | | 6 of 6: 448.636 MiB instead of 583.646 MiB, in 358.93 ms |
| Largest checkpoint | 85.130 MiB | 113.130 MiB | 113.130 MiB before the stop, 85.130 MiB after |
| Largest file of the cache | 539.895 MiB | 674.904 MiB | 674.904 MiB before the stop, 539.895 MiB written at the end |

- **Whole checkpoints made small give the same texts**, after four restores, none refused: the conversation is then written at the size it has with small checkpoints from the start, 539.895 MiB.
- **At 12,000 tokens a whole checkpoint is only 30% larger** (97 MiB on average against 75): what it carries more is the compressed rows, 22.5 MiB on average here, which grow by 3.4 MiB per 1000 tokens. In the conversations of the cache, 96,233 to 803,007 tokens long, they are most of a whole checkpoint.
- **Making them small took 0.36 s for 584 MiB.** For the conversations of the cache (8,914 to 42,270 MiB of checkpoints each) the time is in the log line `whole checkpoints made small`; it is not measured yet.

## `rhel8-b5427` against `rhel8-b5450`

`profil.sh` of `rhel8-b5450` run on both releases, 29 Dec: DeepSeek-V4.1-Flash-1214 and its drafter (`dspark-DeepSeek-V4.1-Flash-1214-Q8_0-R8.gguf`), `COPIES=2`, 32 threads, batches of 2048 tokens, 5 tries of 200 tokens per pass on five subjects. The long text (`CONTEXTE=100000`) is 78,989 tokens, read once per pass (`LECTURES=1`); the four tries after the first ask other questions on it. The same run on `rhel8-b5450` with `GGML_NUMA_BARRIER=0`, after the long text.

| Pass | `rhel8-b5427` | `rhel8-b5450` | Change |
|---|---|---|---|
| Without the draft, short prompt | 22.79 (22.52, 23.28) | 23.34 (22.72, 23.75) | +2.4% |
| Without the draft, after 78,989 tokens | 20.20 (20.07, 20.37) | 20.57 (20.33, 20.75) | +1.8% |
| With the draft, short prompt | 26.16 (23.68, 29.73) | 26.43 (23.59, 29.74) | +1.0% |
| With the draft, after 78,989 tokens | 24.95 (23.25, 26.55) | 24.90 (23.45, 26.73) | −0.2% |
| Long text read, without and with the draft | 428.1 and 428.7 | 431.7 and 431.9 | +0.8% and +0.7% |
| A step of the draft, short prompt | 77.7 ms, 2.02 tokens (56% accepted) | 76.9 ms, 2.02 tokens (56%) | |
| A step of the draft, after 78,989 tokens | 91.8 ms, 2.28 tokens (65%) | 91.1 ms, 2.26 tokens (63%) | |
| Prompt tokens in graphs of about 2,000 tokens, pass after the long text, with or without the draft | 7 × 2048 and 38 × 1931.3: 87,725 | 7 × 2048 and 31 × 1990.5: 76,042 | −11,683 |
| Graphs of a few prompt tokens, same passes | 4 of 5.0 tokens | 7 of 5.7 tokens | |

| `GGML_NUMA_BARRIER=0` on `rhel8-b5450`, after 78,989 tokens | Read | Generated |
|---|---|---|
| Without the draft | 430.3 instead of 431.7 (−0.3%) | 20.49 instead of 20.57 (−0.4%) |
| With the draft | 429.9 instead of 431.9 (−0.5%) | 24.76 instead of 24.90 (−0.6%) |

- **The same texts.** The fingerprints of the first text of each pass are the same on both releases (`3e4ab3b2b851`, `fc0e6f199ad9`, `37f9babf3536`, `1537c54da51f`), and with `GGML_NUMA_BARRIER=0`: the eight releases between the two leave what the model computes as it was.
- **The generation moves by less than the 3% that runs of one build differ by**, with one part that is not noise: after 78,989 tokens, the time of a token outside the graphs goes from about 1.64 ms to 1.14 ms (49.50 ms per token against 47.86 in the graphs of one token, then 48.61 against 47.48), and after a short prompt it stays at 0.43 ms. That is the engram lookup of `rhel8-b5438`, which went over every cell of the cache on one thread between two graphs.
- **The two-level barrier (`rhel8-b5447`) gives 0.3 to 0.6%**, below what runs of one build differ by. It stays on.
- **The indexer top-k with candidate ids (`rhel8-b5445`)** takes 0.201 ms per prompt token instead of 0.224 to 0.228 (−10 to −12%) in the 31 to 38 batches of about 2,000 tokens, where it is 9% of a batch: about 1% of the reading, the +0.7 to +0.8% above.
- **Fewer tokens read again with `lcp` (`rhel8-b5450`).** In both passes after the long text, `rhel8-b5427` read 11,683 more prompt tokens in large batches, about 2,900 for each of the four questions after the first, about 27 s at 430 tokens/s; `rhel8-b5450` read them in a few batches of a few tokens. The likely reason, from the code, not from a log: with `variance` the 32 checkpoints are spread evenly, about 2,500 tokens apart over 79,000, so a question went back to one up to that far before it; `lcp` keeps them closer near the end of the conversation, and from the second question on it goes back to the checkpoint kept where the questions part. The time of each try is not in the result, so this is computed from the batches, not timed.
- **The draft with 1214.** After a short prompt the drafter proposes 1.79 tokens per step and 56% are accepted, 2.02 tokens produced per step of 77 ms: 26.2 tokens/s. With 1017 and `rhel8-b5399`, on the same five subjects, it proposed 2.16, 62% accepted, 2.35 per step of 78 ms: 30.4. Without the draft the two models run at the same speed (22.8 here, 22.9 with 1017 and `rhel8-b5379`). A lower `p_min` does not bring it back: 26.4 to 26.7 tokens/s at 0.75, 0.5 and 0.3, 23.9 without a threshold ([the settings of the draft](#the-settings-of-the-draft-rhel8-b5399)).

## A text of 318,961 tokens (`rhel8-b5459`)

`profil.sh`, 29 Dec: 32 threads, no draft, `GGML_AMX_ATTN=1`, batches of 2048 tokens, `CONTEXTE=400000 CTX=524288`, 2 tries of 200 tokens per pass; the long text is read once. The first text of the short pass has the fingerprint it had with `rhel8-b5427` and `rhel8-b5450` (`3e4ab3b2b851`).

| | After a short prompt | After 318,961 tokens |
|---|---|---|
| Generated, tokens/s (lowest, highest try) | 23.18 (22.90, 23.47) | 19.04 (19.04, 19.05) |
| A token | 43.14 ms | 52.51 ms |
| of which in its graph | 42.78 ms | 49.30 ms |
| and outside the graphs | 0.36 ms | 3.20 ms |
| of the graph, the indexer | | 3.30 ms |
| Long text read | | 348.7 tokens/s |

A batch of the long text, the first ones and the 148 after them:

| Part of a batch graph | First 7 batches | The 148 after |
|---|---|---|
| The experts (`ffn_up_exps` with its gate, `ffn_down_exps`) | 1827 ms | 1864 ms |
| The indexer | 77 ms | 1520 ms |
| The attention | 694 ms | 773 ms |
| Everything else | 1727 ms | 1710 ms |
| The whole graph | 4325 ms | 5867 ms |

- **What slows the reading of a long text is the indexer**: 0.038 ms per token in the first 14,000 tokens, 0.745 ms on average after them, 26% of those batches. Everything else goes from 2.07 to 2.13 ms per token.
- **Outside the graphs, a token takes 2.84 ms more than after a short prompt**, and that grows with the conversation: it was 0.71 ms more after 78,989 tokens with `rhel8-b5450`, the same 9 ns per token of the conversation. In the code, the masks with a column per cell of the cache were still gone through for every token, on one thread, when no layer reads them (`--swa-compress`); taken out in `rhel8-b5464` ([measured below](#rhel8-b5464-on-the-same-text-of-318961-tokens)).
- **The indexer for a token being written** takes 3.30 ms, against 2.2 ms after 78,989 tokens with `rhel8-b5450`: 1.5 times the time for 4 times the rows. `rhel8-b5459` is the release where all the threads choose the rows; there is no pass with `GGML_INDEXER_PAR=0` at this length to compare it with.

## `rhel8-b5464` on the same text of 318,961 tokens

The same run of `profil.sh` as above, 29 Dec, on the release with the two changes that run led to: no walk over the cache for masks no layer reads, and layer 20 on the last 256 tokens of a batch. A pass with `LLAMA_REPLAY_BOUNDARY=0` turns the second one off.

| After 318,961 tokens | `rhel8-b5459` | `rhel8-b5464`, `LLAMA_REPLAY_BOUNDARY=0` | `rhel8-b5464` |
|---|---|---|---|
| Long text read, tokens/s | 348.7 | 349.8 | 392.6 |
| Generated, tokens/s (lowest, highest try) | 19.04 (19.04, 19.05) | 20.37 (20.29, 20.46) | 20.38 (20.29, 20.47) |
| A token | 52.51 ms | 49.09 ms | 49.07 ms |
| of which in its graph | 49.30 ms | 48.69 ms | 48.65 ms |
| and outside the graphs | 3.20 ms | 0.40 ms | 0.42 ms |
| Fingerprint of the first text | `5d1e3c2aeaf7` | `5d1e3c2aeaf7` | `b8b8a0b5f157` |

After a short prompt `rhel8-b5464` generates 23.43 tokens/s (23.36, 23.51), 23.18 with `rhel8-b5459`, and the same text (`3e4ab3b2b851`).

- **The generation gains 7%**, and the masks were the cause: a token spends 0.4 ms outside the graphs, as after a short prompt, instead of 3.2. The graph itself is 0.6 ms shorter, half of it the start of the threads, 0.03 ms after the call instead of 0.33 (likely because the wait between two graphs is now too short for them to go to sleep).
- **The reading gains 12%** with layer 20 on the last 256 tokens, 0.64 s per batch of 2048: the text is read in 812 s instead of 912. The figure computed beforehand was 391 tokens/s.
- **The texts are as expected**: the one of `rhel8-b5459` with `LLAMA_REPLAY_BOUNDARY=0`, another one without it. Whether the answers are as good has not been compared.
- The profile of the batches is missing for `rhel8-b5464`: with this change the graphs of the first batches and those after them have the same number of nodes, 3294, which is what the profile tells graphs apart by, so it timed the first 7 and left out 149. The pass with `LLAMA_REPLAY_LAST=0` [below](#rhel8-b5472-layers-21-to-39-in-the-last-large-batch-only) has them: it computes the same.

## `rhel8-b5472`: layers 21 to 39 in the last large batch only

The same run again, 29 Dec, with a pass where `LLAMA_REPLAY_LAST=0` has these layers run in every batch, as `rhel8-b5464` does.

| After 318,961 tokens | `rhel8-b5472`, `LLAMA_REPLAY_LAST=0` | `rhel8-b5472` |
|---|---|---|
| Long text read, tokens/s | 390.0 | 459.6 |
| Time to read it | 818 s | 694 s |
| Generated, tokens/s (lowest, highest try) | 20.51 (20.35, 20.67) | 20.45 (20.37, 20.54) |
| Fingerprint of the first text | `b8b8a0b5f157` | `b8b8a0b5f157` |

After a short prompt it generates 23.15 tokens/s (23.02, 23.29), the text of the releases before (`3e4ab3b2b851`). With `rhel8-b5459` the long text was read at 348.7 tokens/s, in 915 s: the two changes together give 32%.

What a batch is made of, on average over the text:

| Part of a batch graph | `LLAMA_REPLAY_LAST=0`, 148 batches | Without layers 21 to 39, 154 batches |
|---|---|---|
| The experts | 1797 ms | 1516 ms |
| The indexer | 996 ms | 753 ms |
| The attention | 770 ms | 673 ms |
| Everything else | 1677 ms | 1450 ms |
| The whole graph | 5242 ms | 4391 ms |

- **The reading gains 18%**, with the same text. The figure computed beforehand was 461 tokens/s.
- **Going back to a checkpoint gives the same texts.** `ESSAI=lots ./reprises.sh` on this release: the seven texts are the same with these layers in every batch and in the last large one only, after 5 returns to a checkpoint, none refused, and 3 conversations read back from a file; 5 batches were read without the layers. The checkpoints and the files have the same size (85.140 and 594.257 MiB at most).
- Not tried on the server: a prompt interrupted while it is read, then gone on with (`test-replay-cuts` covers it on random requests).

### `rhel8-b5472` with the drafter

29 Dec, 32 threads, DSpark (`n_max=4`), 5 tries, the long text read once. The pass with `LLAMA_REPLAY_LAST=0` was not finished.

| | After a short prompt | After 318,961 tokens |
|---|---|---|
| Long text read, tokens/s | | 458.3 |
| Generated, tokens/s (lowest, highest try) | 27.08 (24.64, 30.46) | 24.34 (22.92, 25.25) |
| A step of the draft | 75.0 ms, 2.02 tokens (56% accepted) | 90.0 ms, 2.19 tokens (61%) |
| of which in graphs | 70.5 ms | 86.0 ms |
| and outside them | 4.5 ms | 4.0 ms |
| the indexer | | 7.9 ms |
| the attention of the 37 first layers | 2.7 ms | 7.5 ms |
| Fingerprint of the first text | `37f9babf3536` | `51a083bb7e78` |

- **The drafter costs the reading nothing**: 458.3 tokens/s against 459.6 without it, and layers 21 to 39 are left out of as many batches, 154. The window of the drafter does not grow with the context, so this holds for any `CTX`.
- **Between its graphs a step does what a token alone does in 0.4 ms**, ten times as long. From the code: the graph of the model is built again whenever the number of tokens of the draft changes, the one of the drafter at every step.

## `rhel8-b5474`: the indexer through AMX

The run of the two releases before it, 29 Dec, without the drafter, with a pass where `GGML_INDEXER_AMX=0` has the indexer in AVX-512 as before.

| After 318,961 tokens | `GGML_INDEXER_AMX=0` | `rhel8-b5474` |
|---|---|---|
| Long text read, tokens/s | 457.0 | 505.6 |
| Time to read it | 698 s | 631 s |
| Generated, tokens/s (lowest, highest try) | 20.34 (20.29, 20.39) | 20.40 (20.38, 20.42) |
| Fingerprint of the first text | `b8b8a0b5f157` | `b8b8a0b5f157` |
| The indexer in a batch of 2048 tokens (layers 2, 8, 14) | 771 ms of 4416 | 347 ms of 3986 |
| in the last large batch (1,510 tokens, all its layers) | 1533 ms of 4843 | 732 ms of 3936 |
| in a graph of 6.5 tokens | 18.4 ms of 170.8 | 10.4 ms of 159.2 |
| in a graph of one token | 3.32 ms of 48.76 | 3.56 ms of 48.61 |

After a short prompt it generates 23.27 tokens/s (23.23, 23.31), the text of the releases before (`3e4ab3b2b851`).

- **The reading gains 10.6%**, with the same text. The figure computed beforehand was 13%, for an indexer three times faster; it is 2.2 times faster. Since `rhel8-b5459` the reading of this text went from 348.7 to 505.6 tokens/s, 45% more, in 631 s instead of 915.
- **A token alone loses 0.25 ms** in the indexer: its rows are converted for it only. That does not show in the tokens/s. The releases after `rhel8-b5475` give it the AVX-512 kernel again; on the line through the two measured points the tiles are ahead from two tokens on.
- What is left of a batch: the experts 38%, the attention 17%, the indexer 9%.

### `rhel8-b5474` with the drafter

29 Dec, 32 threads, DSpark (`n_max=4`), 5 tries, the long text read once in each pass.

| | After a short prompt | After 318,961 tokens, `GGML_INDEXER_AMX=0` | After 318,961 tokens |
|---|---|---|---|
| Long text read, tokens/s | | 455.5 | 500.7 |
| Time to read it | | 700 s | 637 s |
| Generated, tokens/s (lowest, highest try) | 27.14 (23.68, 30.36) | 24.46 (23.06, 25.31) | 24.78 (23.36, 25.87) |
| A step of the draft | 75.0 ms, 2.02 tokens (56% accepted) | 89.6 ms, 2.19 tokens (61%) | 88.4 ms, 2.19 tokens (61%) |
| The indexer in a batch of 2048 tokens | | 781 ms of 4428 | 353 ms of 4025 |
| in a graph of 3 tokens | | 7.97 ms of 70.52 | 6.43 ms of 69.61 |
| Fingerprint of the first text | `37f9babf3536` | `51a083bb7e78` | `51a083bb7e78` |

- **The reading gains 9.9%** with the drafter as well, and the texts are those of `rhel8-b5472`.
- **A draft step gains 1.2 ms**, not the 2 to 3 computed beforehand: with 3 tokens the indexer is 1.24 times as fast, against 2.2 times in a batch. The 24.78 tokens/s against 24.46 are within what two runs differ by.

## `rhel8-b5477`: the experts through AMX

30 Dec, 32 threads, DSpark (`n_max=4`), `GGML_AMX_ATTN=1`, `CONTEXTE=400000`, `CTX=1048576`, 5 tries, the long text read once in each pass.

| After 318,961 tokens | `GGML_AMX_EXPERTS=0` | `LLAMA_GRAPH_SLOTS=0` | `rhel8-b5477` |
|---|---|---|---|
| Long text read, tokens/s | 502.6 | 548.2 | 547.8 |
| Time to read it | 635 s | 582 s | 582 s |
| Generated, tokens/s (lowest, highest try) | 24.44 (22.60, 25.49) | 24.12 (22.39, 25.15) | 24.23 (22.80, 25.50) |
| A step of the draft (2.19 tokens, 61% accepted) | 89.7 ms | 90.9 ms | 90.4 ms |
| of which building graphs | 0.34 ms | 1.43 ms | 0.35 ms |
| Up and gate of the experts in a batch of 2048 tokens | 953 ms | 672 ms | 669 ms |
| Down of the experts | 548 ms | 436 ms | 435 ms |
| The whole batch | 3985 ms | 3643 ms | 3647 ms |
| Fingerprint of the first text | `51a083bb7e78` | `51a083bb7e78` | `51a083bb7e78` |

After a short prompt it generates 27.10 tokens/s (24.36, 30.50), a step of 75.0 ms, the text of the releases before (`37f9babf3536`).

- **The reading gains 9.0%**, with the same text. The figure computed beforehand was 14 to 23%, for experts 1.5 to 2 times as fast; they are 1.36 times as fast, up and gate 1.42 and down 1.26. For the down matrices a thread has 160 rows, and wrote the same tokens for the tiles three times; the releases after this one write them once. Since `rhel8-b5459` the reading of this text went from 348.7 to 547.8 tokens/s, 57% more, in 582 s instead of 915.
- **The graphs kept side by side** save 1.1 ms of building at each step, and the step was 0.5 ms shorter.
- **5.2 ms of each step go through the cells of the cache.** The profile now reports what is done outside the graphs, and one line of it was large: removing the refused tokens of a draft went through all the cells of the context, used or not, 67 MB with `CTX=1048576`. It depends on `CTX` and not on the length of the conversation: 5.2 ms after a short prompt too. The runs of `rhel8-b5472` and `rhel8-b5474` above were asked for with `CTX=524288`, half as many cells, so their steps cannot be compared with these. `rhel8-b5481` was meant to end this and did not, see below.
- What is left of a batch: the experts 30%, the attention 19%, the indexer 10%.

## `rhel8-b5481`: hyper-connections, attention rows, sums of a draft

30 Dec, the settings of the run before (32 threads, DSpark, `GGML_AMX_ATTN=1`, `CONTEXTE=400000`, `CTX=1048576`), 5 tries, the long text read once.

| | `rhel8-b5477` | `rhel8-b5481` |
|---|---|---|
| Text of 318,961 tokens read, tokens/s | 547.8 | 588.6 |
| Time to read it | 582 s | 542 s |
| Generated after it, tokens/s (lowest, highest try) | 24.23 (22.80, 25.50) | 24.33 (22.81, 25.53) |
| A step of the draft | 90.4 ms | 90.1 ms |
| Generated after a short prompt | 27.10 (24.36, 30.50) | 27.19 (24.37, 29.97) |
| A step of the draft | 75.0 ms | 74.7 ms |
| Fingerprints, short and long | `37f9babf3536`, `51a083bb7e78` | the same |

A batch of 2048 tokens:

| Part of a batch | `rhel8-b5477` | `rhel8-b5481` |
|---|---|---|
| The norm, product and collapse of the hyper-connections | 277 ms | 130 ms |
| Down of the experts | 435 ms | 368 ms |
| Up and gate of the experts | 669 ms | 668 ms |
| The gate that picks the experts | 77 ms | 50 ms |
| The attention | 693 ms | 684 ms |
| The whole batch | 3647 ms | 3389 ms |

- **The reading gains 7.4%**, with the same texts. Since `rhel8-b5459` the reading of this text went from 348.7 to 588.6 tokens/s, 69% more, in 542 s instead of 915.
- **The attention of a large batch did not get faster**, although a thread took over 48% of the rows from the token before and the cache is no longer copied. So neither the reading of the rows nor the copy is what takes its time. In small batches the copy was: with 10 tokens the attention of a layer takes 0.3 ms instead of 3.5. The releases after this one say in the profile where the time of this node goes, phase by phase.
- **The draft steps did not get shorter.** The sums shared by the threads give 0.3 ms. The 5.2 ms for the refused tokens are still there: the cache of DeepSeek-V4.1 is of the kind the engine calls hybrid, and the change left these caches out. The releases after this one include them.

## `rhel8-b5482`: the refused tokens of a draft

30 Dec, the settings of the two runs before (32 threads, DSpark, `GGML_AMX_ATTN=1`, `CONTEXTE=400000`, `CTX=1048576`), 5 tries, the long text read once.

| | `rhel8-b5481` | `rhel8-b5482` |
|---|---|---|
| Generated after a short prompt, tokens/s (lowest, highest try) | 27.19 (24.37, 29.97) | 29.20 (26.34, 32.34) |
| A step of the draft | 74.7 ms | 69.6 ms |
| Generated after the text of 318,961 tokens | 24.33 (22.81, 25.53) | 26.23 (24.72, 27.24) |
| A step of the draft | 90.1 ms | 83.5 ms |
| What was kept and refused, in the caches, per step: short, long | 5.21, 5.14 ms | 0.07, 0.08 ms |
| The long text read, tokens/s | 588.6 | 588.3 |
| Fingerprints, short and long | `37f9babf3536`, `51a083bb7e78` | the same |

- **The 5.2 ms per step are gone**, and with them 7 to 8% of generation speed is gained. After the long text a step is 6.6 ms shorter: the graphs take 1.4 ms less as well.
- **Two thirds of the attention of a batch are in two layers.** By the new table a token takes 177 µs of a thread in a layer that goes through AMX. For the 18 layers of a batch that read their rows from a list this makes 204 ms, while the threads work for about 647 ms in the attention. Layers 0 and 1 have no compressed rows (`compress_ratios` of the model), so they get no list and take the other way, which goes through all the 2,560 rows of the window of the batch for each token, masked or not, where a token sees 128. By difference that is about 440 ms, 13% of a batch of 3,396 ms. The releases after this one leave out the rows that no token of a group sees.
- In the 18 layers, the sums take 30% of the time, the scores 21%, the rows as tiles 20%, reading and converting the rows 10%.
- In the experts, 67% of the time is the products, 17% the tokens as tiles, 12% the weights as tiles.

## `rhel8-b5489`: a prompt read 28% faster

30 Dec, the settings of the runs before (32 threads, DSpark, `GGML_AMX_ATTN=1`, `CONTEXTE=400000`, `CTX=1048576`), 5 tries, the long text read once. The releases from `rhel8-b5485` to `rhel8-b5488` were not measured on their own. The last two columns are the long text with one change taken out.

| | `rhel8-b5482` | `rhel8-b5489` | `GGML_READ_AHEAD=0` | `GGML_EXPERT_RUNS=0` |
|---|---|---|---|---|
| The text of 318,961 tokens read, tokens/s | 588.3 | 751.1 | 755.0 | 746.8 |
| Generated after it (lowest, highest try) | 26.23 (24.72, 27.24) | 29.13 (27.63, 30.63) | 27.82 (25.96, 29.25) | 27.71 (26.41, 28.95) |
| A step of the draft | 83.5 ms | 75.2 ms | 78.8 ms | 79.1 ms |
| Generated after a short prompt | 29.20 (26.34, 32.34) | 33.26 (29.84, 37.17) | | |
| A step of the draft | 69.6 ms | 61.1 ms | | |
| Fingerprints, short and long | `37f9babf3536`, `51a083bb7e78` | the same | the same (long) | the same (long) |

A batch of 2048 tokens takes 2,638 ms instead of 3,396:

| Per batch, ms | `rhel8-b5482` | `rhel8-b5489` |
|---|---|---|
| Attention | 688 | 285 |
| Experts, up and gate, then down | 670 + 369 | 566 + 329 |
| Shared expert, up and gate, then down | 140 + 72 | 102 + 41 |
| `attn_output_b`, `attn_q_a`, `attn_kv` | 148, 56, 29 | 113, 25, 23 |
| `attn_q_b`, `attn_output_a` | 170, 146 | 173, 146 |
| Lists of rows, `SET_ROWS`, `GET_ROWS` | 14, 10, 9 | under 7 each |
| Indexer | 349 | 348 |

- **More than half of the gain is in layers 0 and 1**, whose attention no longer goes through the rows that no token sees: 403 of the 758 ms.
- **Two matrices gain nothing**, `attn_q_b` and `attn_output_a`, although they are shared in another way too. In `llama-amx-bench`, on their own, they take 7 and 12% less than by rows. The threads are busy 84% of `attn_q_b`, the least of the large matrices.
- **While tokens are written**, the experts in long runs of rows and the reading ahead give 5% each. The reading ahead has a price: the norms, which one thread computes, take 1.5 ms of a graph instead of 0.9, as the memory is no longer idle meanwhile.
- **The attention of a draft after the long text does not gain**: 195 µs a node instead of 190, with 8 rows asked for in advance instead of 3, or with the threads that wait asking for them. So the rows are not what its time goes to, unlike what the model in `iqk_flash_attn.cpp` says.
- **The indexer is now 13% of a batch.** With the first of its three products alone, 19% of the rows would be left in question: the two others are computed for nothing for the rest.
- **The server**: transparent huge pages `always`, governor and energy preference `performance`, two memory nodes.
- **Holding the clock of the uncore at its highest does nothing.** The L3 cache and the way to the memory run at this clock, which goes from 0.8 to 2.2 GHz by itself. With `min_freq_khz` at 2.2 GHz on both processors, after a short prompt: 32.97 tokens/s (28.90 to 36.53) instead of 33.26, a step of the draft 61.7 ms instead of 61.1, the experts read at 394 GB/s instead of 400. All within what two runs differ by, so it is best left as it was.

## `rhel8-b5497`: a prompt read 17% faster, 27% with the experts in bf16

31 Dec, the settings of the run before (32 threads, DSpark, `GGML_AMX_ATTN=1`, `CONTEXTE=400000`, `CTX=1048576`), 5 tries, the long text read once. The releases from `rhel8-b5491` to `rhel8-b5496` were not measured on their own. The last column is the long text with one option on.

| | `rhel8-b5489` | `rhel8-b5497` | `GGML_AMX_EXPERTS_BF16=1` |
|---|---|---|---|
| The text of 318,961 tokens read, tokens/s | 751.1 | 881.7 | 950.4 |
| Time to read it | 425 s | 362 s | 336 s |
| Generated after it (lowest, highest try) | 29.13 (27.63, 30.63) | 30.19 (28.30, 31.41) | 30.08 (27.67, 32.11) |
| A step of the draft | 75.2 ms | 72.6 ms | 73.3 ms |
| Generated after a short prompt | 33.26 (29.84, 37.17) | 34.39 (30.62, 39.10) | |
| A step of the draft | 61.1 ms | 59.2 ms | |
| Fingerprints, short and long | `37f9babf3536`, `51a083bb7e78` | the same | `d20cf6dbd10d` (long) |

| Per batch of 2048 tokens, ms | `rhel8-b5489` | `rhel8-b5497` | `GGML_AMX_EXPERTS_BF16=1` |
|---|---|---|---|
| Attention, with the rotations around it | 339 | 238 | 238 |
| of which layers 0 and 1, without the rotations | 58 | 38 | 38 |
| Hyper-connections | 196 | 105 | 104 |
| Indexer | 348 | 257 | 256 |
| `attn_output_a`, `attn_output_b`, `attn_q_b` | 146, 113, 173 | 108, 108, 163 | 108, 107, 163 |
| Experts, up and gate, then down | 566 + 329 | 564 + 333 | 467 + 267 |
| Shared expert, up and gate, then down | 102 + 41 | 101 + 32 | 101 + 31 |
| The whole batch | 2,638 | 2,282 | 2,114 |

- **Three changes make most of it, about 90 to 100 ms each**: the attention with its rotations and its results in 16 bits, the hyper-connections with their streams written and read together, and the indexer with one product first, which leaves 1.9% of the rows undecided.
- **The experts in bf16 give 7.8% more**, 163 ms of a batch. The text is another one, as said beforehand; whether the answers are as good is for the reader of the answers to say.
- **The pages of 2 MB do nothing for the experts here**, although `llama-amx-bench` had them 6 to 7% faster.
- **Generation gains 3.4 and 3.6%.** Between two graphs, taking the results of the model and telling how sure the drafter is went from 0.43 ms to 0.02, for 0.055 ms more in the graph of the drafter.
- **Where the attention of a draft spends its time after the long text**, by the new phases: 191 µs a layer, of which 21% waiting for the other groups of rows and 13% putting the parts together. For the indexer of a few tokens, 55% goes to choosing the rows and to waiting for the other threads.
- **13 ms per batch are spent on its inputs by one thread, 12 of them on the masks**, and 17 ms on the checkpoint after it.
- `ESSAI=lots ./reprises.sh`: the same seven texts with layers 21 to 39 in every batch and in the last large one only, after 5 returns to a checkpoint, none refused, and 3 conversations read back from a file.

`llama-amx-bench` of this release did not place its threads on the two sockets, so its figures are only good for large differences, and its reading of the memory (276 GB/s, however it is read) says nothing: half of what a thread read was on the other socket, while the server reads weights at 440 to 460 GB/s. By it, `attn_q_b` takes 39% less time with its results written past the caches (`GGML_AMX_STREAM=1`), and the experts in bf16 8 and 20%; layers 0 and 1 take 4.8 ms through AMX instead of 16.9; asking for the tiles ahead does nothing that can be told from noise.

**`GGML_AMX_STREAM=1` on the model**, the same day, with `GGML_AMX_EXPERTS_BF16=1` in both passes: the long text read at 947.5 tokens/s instead of 946.6, 29.83 tokens/s generated after it instead of 29.93, `attn_q_b` 163 ms per batch in both, the same fingerprint `d20cf6dbd10d`. The short text gives `37f9babf3536` with the experts in bf16 as well. The option acts only on results that start on a cache line, which in this release was a matter of chance, and nothing said how many did: this measurement does not tell what it gives where it acts.

## `rhel8-b5504`: a prompt read 13% faster, 19% with the results past the caches

31 Dec, 32 threads, DSpark, `CONTEXTE=400000`, `CTX=1048576`, 5 tries, the long text read once per pass, with the settings now in `~/.deepseek.conf`: `GGML_AMX_ATTN=1` and `GGML_AMX_EXPERTS_BF16=1`. `rhel8-b5500`, `rhel8-b5501` and `rhel8-b5503` were not measured on their own. `rhel8-b5497` is given with the same settings.

| | `rhel8-b5497` | `rhel8-b5504` |
|---|---|---|
| The text of 318,961 tokens read, tokens/s | 950.4 | 1076.5 |
| Time to read it | 336 s | 296 s |
| Generated after it (lowest, highest try) | 30.08 (27.67, 32.11) | 31.02 (29.07, 32.34) |
| A step of the draft | 73.3 ms | 71.0 ms |
| Generated after a short prompt | 34.39 (30.62, 39.10) | 34.73 (31.11, 39.01) |
| A step of the draft | 59.2 ms | 58.5 ms |
| Fingerprints, short and long | `37f9babf3536`, `d20cf6dbd10d` | the same |

One setting changed at a time, the long text:

| | Read, tokens/s | | A step of the draft | Fingerprint |
|---|---|---|---|---|
| as above | 1076.5 | | 71.0 ms | `d20cf6dbd10d` |
| `GGML_AMX_STREAM=1` | 1131.2 | +5.1% | 71.0 ms | the same |
| `UBATCH=4096` | 1132.0 | +5.2% | 70.0 ms | `4cf3f4e48a2b` |
| `GGML_AMX_SHARED_BF16=1` | 1097.4 | +1.9% | 70.3 ms | `9d738c63c252` |
| `GGML_AMX_WINDOW=1` | 1095.1 | +1.7% | 70.3 ms | `08ac86328f52` |

The tokens generated per second of the last three passes (30.77, 30.18 and 32.30) are those of other texts, of which the drafter guesses more or less: the steps take the same time. Whether the answers are as good was not compared.

**All of them together**, in a second run the same day, with `PASSAGES=15` as well (nothing repeats in these texts, and it proposed nothing):

| `GGML_AMX_STREAM=1`, `GGML_AMX_SHARED_BF16=1`, `GGML_AMX_WINDOW=1` | Read, tokens/s | Time to read it | Generated after it (lowest, highest try) | A step of the draft | Fingerprint |
|---|---|---|---|---|---|
| batches of 2048 tokens | 1145.9 | 278 s | 30.04 (26.67, 31.69) | 72.6 ms | `c8e2fb9716df` |
| `UBATCH=4096` | 1221.4 | 261 s | 32.51 (30.70, 34.94) | 69.6 ms | `463057ecdc29` |

After the short prompt 34.65 tokens/s, 58.6 ms a step, `37f9babf3536` as before. The gains of the four settings multiplied would be 1172 and 1233 tokens/s: with batches of 4096 tokens they nearly add up, with 2048 they do not. The threads need as long for their own work as in the passes with one setting (their phases are within 2%), but they wait for each other longer: they are busy 86% of the attention, `attn_output_a` and `attn_output_b` in both passes, and 80% of the shared expert, instead of 89 to 94% before. Whether something else ran on the machine or this comes with the settings, the figures do not say. In `attn_q_b` and `ffn_down_shexp`, where a thread that is done takes tokens from the others, they are busy 93 to 96%.

**Passages that the model writes a second time** (`PASSAGES=15`), five scripts written again with a name changed, 600 tokens of each:

| | without | `PASSAGES=15` |
|---|---|---|
| Tokens/s (lowest, highest try) | 54.63 (53.72, 56.18) | 87.14 (81.40, 89.59) |
| Tokens per step, time of a step | 4.41, 80.7 ms | 13.10, 150.5 ms |
| Proposed tokens that were kept | 95% | 96% |
| After a short question, where nothing repeats | 34.73 | 34.56 |

The first of the five texts has the same fingerprint both ways (`3698181e7a97`), and so has the answer to the short question.

| Per batch of 2048 tokens, ms | `rhel8-b5497` | `rhel8-b5504` | `GGML_AMX_STREAM=1` |
|---|---|---|---|
| Experts, up and gate, then down | 467 + 267 | 473 + 263 | 446 + 219 |
| Attention, with the rotations around it | 238 | 235 | 244 |
| Indexer | 256 | 115 | 114 |
| `attn_q_b` | 163 | 114 | 71 |
| `attn_output_a`, `attn_output_b` | 108, 107 | 103, 110 | 110, 112 |
| Shared expert, up and gate, then down | 101 + 31 | 101 + 28 | 102 + 29 |
| Hyper-connections | 104 | 105 | 105 |
| Scores of the experts | 51 | 24 | 24 |
| The whole batch | 2,114 | 1,885 | 1,794 |
| Between two batches, on one thread: inputs, checkpoint | 13.3, 16.9 | 2.2, 4.3 | 2.2, 4.2 |

- **The indexer takes less than half of the time**: 141 of the 229 ms. By `llama-amx-bench`, 14% less with one pass over the keys instead of one for every 13 tokens, and 5% less with the heads as the rows of the tiles; the rest does not show on its own.
- **`attn_q_b` 49 ms, the scores of the experts 27 ms, and 24 ms less between two batches** make the rest.
- **Asking ahead for the inputs of the experts does nothing** (`GGML_AMX_TOKENS_AHEAD`): 1.47 µs per token of an expert to put them side by side instead of 1.41, and on its own the bf16 kernel is 1.4% faster without it.
- **Results past the caches help where a matrix has many rows, and cost a little elsewhere**: 114 ms less for the experts and `attn_q_b`, some 18 ms more for the attention, `attn_output_a` and `attn_output_b`, which read or write what is needed again right away.
- **The shared expert in bf16** takes 67 ms instead of 101, and **layers 0 and 1 through AMX** save 30 ms.
- **A batch of 4096 tokens** takes 3,582 ms, 1,791 for 2048: the weights of the experts are read once for twice the tokens. A request that is stopped, or another one that comes in, waits for the batch at hand, 3.6 s instead of 1.9.
- **A draft after the long text**: its attention takes 152 µs a layer and thread instead of 194, its indexer 4.8 ms per step instead of 6.5, the graph of the model 58.3 ms instead of 60.6.

**The memory.** `llama-amx-bench` now places its threads on the two sockets: 469 GB/s, each thread reading one place on its own node, 70% of the 666 of the 16 modules. Asking further ahead gives 472 at best, and several places at a time are slower. While a draft is computed the experts are read at 396 to 404 GB/s and the output matrix at 442. With all the weights at 469 GB/s, a step of 71.0 ms would be some 7 ms shorter: that is what is left there, at most.

In the other parts of `llama-amx-bench` the line that follows `without AMX` is up to 20% slower than the lines with the same or nearly the same settings, although each way runs once before it is timed. It is the first line of each part, which the others are compared to: for a small difference, compare with the line `tokens not asked for ahead` instead.

## Where the time goes

```
GGML_PROFILE=1 ./llama-server -m model.gguf ... 2> server.log    # stop it with Ctrl+C
grep ggml_profile server.log
```

A line per kind of node, the layers added up: milliseconds per graph, share, how busy the threads were (all, the even ones, the odd ones, the least and the most busy one) and the GB/s of weights read. For the expert nodes these are the weights of the experts the tokens of a graph picked, an expert that several tokens picked counted once, since it is read once (before `rhel8-b5390` it was counted once per token, which made the experts of a graph of several tokens look read faster than they were: 543 GB/s for the 3.3 tokens of a draft verification in the run of `rhel8-b5371`, against 331 for a token alone). A node whose threads are far from 100% busy is waiting for something else than its own work.

## Fewer bytes per token

Once the memory sets the speed, the remaining lever is to read less. The `Q8_0` tensors of `UD-Q4_K_XL` that are not experts (attention, shared expert, output) are 7.9 of the 12.9 GB read per token. This requantizes them to `Q6_K` and writes only the last split file again, 7.3 GB instead of 9.2:

```
# in the output directory, link the files 1-8 under the new name first: they are not written again
./llama-quantize --allow-requantize --keep-split --partial-requant \
    --custom-q '^(blk\.[0-9]+\.(attn_kv|attn_q_[ab]|attn_output_[ab]|ffn_(up|gate|down)_shexp|engram_kv|attn_compressor_(gate|kv)|indexer\.(proj|attn_k|attn_q_b))|output)\.weight$=q6_k_r4' \
    DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-R8-00001-of-00009.gguf DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-R8Q6.gguf COPY
```

This changes the model. On random weights the error of these tensors goes from 0.5% (`Q8_0`) to 1.8%; **the effect on the quality of the answers is not measured**, and neither is the gain on the 2-socket server (estimated at 8 to 12%).
