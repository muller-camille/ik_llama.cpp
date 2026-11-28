since: rhel8-b5406

**The server takes the image encoder file of the model.**

- With `rhel8-b5406` and `MMPROJ=mmproj-F16.gguf` the server did not start: `unknown projector type: deepseek41v`.
- The image encoder of this code was written for a file that calls itself `deepseek41` and carries a setting `clip.vision.dsv4_max_n_token`. The files converted for llama.cpp, Unsloth's `mmproj-F16.gguf` among them, call themselves `deepseek41v` and have no such setting.
- Both are accepted now: the name, and the file without the setting (1024 tokens at most for an image, as llama.cpp reads the model).
- What was compared with llama.cpp's own `deepseek41v`, by reading both: the tensors and settings of the file (read from its header), the graph of the encoder, the resizing of the image, the number and the order of the tokens of an image. They are the same.
- Not run: the encoder is not loaded or run in the build container. Whether the file loads and an image is read right is for the first try on the server to show.
