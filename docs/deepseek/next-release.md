since: rhel8-b5417

**`GET /progress` names the request a slot holds.**

- `/progress` said how far the request in a slot had got, not which request it was. On a busy server a client could take another one for its own: DeepSeek Harness matched its summary request to the oldest busy slot started after it sent it.
- A client can now send `X-Request-Id: <id>` with a request (`/v1/messages`, `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/completion`, `/infill`): 1 to 64 characters of `[A-Za-z0-9_-]`. `/progress` shows it as `request_id` with the slot that holds the request, and as `last.request_id` once it has ended. Null without the header, or when its value is anything else.
- The id is kept with the request's task only for `/progress`: it is not written in the log and does not reach the model.
- Checked without a model (`test-server-progress`, 21 checks, a request with and without the header). Not run with the model yet.
