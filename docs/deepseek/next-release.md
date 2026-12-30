since: rhel8-b5482

- **The package holds one build, `avx512-bf16`** (Sapphire Rapids, Zen 4 and newer), and is about a third of its size. The builds for `avx2` and `avx512` are left out; `rhel8-b5482` is the last package that has them. `IK_LLAMA_VARIANT=avx512-bf16` in `~/.deepseek.conf` can stay.
- Measured with `rhel8-b5482`: 29.20 tokens/s generated with the draft after a short prompt instead of 27.19, and 26.23 after a text of 318,961 tokens instead of 24.33; the same texts ([measurements](https://github.com/muller-camille/ik_llama.cpp/blob/main/docs/deepseek/measurements.md#rhel8-b5482-the-refused-tokens-of-a-draft)).
