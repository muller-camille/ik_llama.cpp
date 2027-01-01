since: rhel8-b5513

An option for clients that add tools during a conversation, off by default. Nothing else changes in what the server does.

- **`LATE_TOOLS=1`** in `~/.deepseek.conf` (`--late-tools`): a tool added during a conversation is declared where it is added, as DeepSeek's own service does it, and the list at the beginning stays. The conversation is not read again. The model then sees another prompt, and whether it uses such a tool as well has not been measured. A tool that is removed or whose text changes still has the conversation read again.
- The README gives the speed measured with `rhel8-b5504`, and the settings that it takes.
