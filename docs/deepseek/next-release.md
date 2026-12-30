since: rhel8-b5482

- **The package holds one build, `avx512-bf16`** (Sapphire Rapids, Zen 4 and newer), and is about a third of its size. The builds for `avx2` and `avx512` are left out; `rhel8-b5482` is the last package that has them. `IK_LLAMA_VARIANT=avx512-bf16` in `~/.deepseek.conf` can stay.
