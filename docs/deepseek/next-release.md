since: rhel8-b5415

**`GET /progress`: how far a request has got.**

- While the server reads a long prompt it sends nothing: on a cache miss at 100,000 tokens, 4 to 5 minutes of silence. DeepSeek Harness gave up on its summaries of long conversations after 5 minutes without data.
- `GET /progress` answers at once, while a request runs, with the same key as the other endpoints. For each slot: `state` (`idle`, `reading`, `writing`), when the request got the slot, the tokens of its prompt (`total_tokens`, `cached_tokens`, `processed_tokens`), the reading rate and the time left (`eta_ms`), the tokens written and their rate, and how the previous request ended (`stop`: `eos`, `word`, `context`, `limit`, `error`, `aborted`). Also `n_ctx` and `queued_requests`.
- Counts and times only, never any text of a request.
- The counts move by one batch (2048 tokens) at a time; between two batches the time left counts down.
- To watch it every 5 seconds: `watch -n 5 curl -s -H "Authorization: Bearer <API_KEY>" http://127.0.0.1:8080/progress`
- Checked without a model (`test-server-progress`); not run with the model yet. The first long prompt is that test: `processed_tokens` should grow every few seconds.
