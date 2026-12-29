since: rhel8-b5474

- **A draft step spends less time between the graphs**, with the same tokens. The graphs of small batches are kept side by side, one per shape, instead of the last one only: a draft has another number of tokens at almost every step, and its graph of about 2,900 nodes was built again each time, as was the one of the drafter (`LLAMA_GRAPH_SLOTS=0` for the way before). With `rhel8-b5472` a step spent 4.0 to 4.5 ms of its 75 to 90 ms outside the graphs; what this gains is not yet measured.
- **The grammar of the tools of a request is no longer parsed again at every draft step**, and its copies share the rules. `profil.sh` sends no tools: this does not show there.
- `GGML_PROFILE` ends with what is done outside the nodes of the graphs: how often, and how long.
- Measured with `rhel8-b5472` and the drafter, on a text of 318,961 tokens: read at 458.3 tokens/s, as without it ([measurements](https://github.com/muller-camille/ik_llama.cpp/blob/main/docs/deepseek/measurements.md#rhel8-b5472-with-the-drafter)).
