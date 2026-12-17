since: rhel8-b5427

**A draft file whose Markov table was repacked by an older llama-quantize is refused at start, with what to do, instead of crashing the server at the first draft.**

- The Markov table of a DSpark draft (`markov_w1.weight`) is read row by row. `llama-quantize --repack` leaves it as it is since `rhel8-b5297`; an older one turned it into `bf16_r16`, whose rows are interleaved, and the server crashed with a segmentation fault at the first draft of the first answer (`iqk_quantize_any` in the matrix product of the Markov head, under `common_speculative_state_dflash::draft`). This is what happened with the 1214 drafter on the 2-socket server. The server now stops at start with `markov_w1.weight is bf16_r16 ... repack the draft file again with this version's llama-quantize`.
- To repack a drafter again: `llama-quantize --repack <dspark ...-Q8_0.gguf> <dspark ...-Q8_0-R8.gguf> Q8_0_R8` with this version, then remove its copies from `/mnt/ds0` and `/mnt/ds1`: `deepseek.sh` copies a file only when its size differs, and the repacked file has the same size.
