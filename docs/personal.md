# Use Itara with a coding agent

Itara provides one MCP tool, `search_memory`. Calling it searches Postgres with a local embedding model and keyword matching. Your agent decides when to call it and continues using its existing model, subscription, editing tools and permissions. Itara cannot see the agent’s total token usage through this connection.

## Set up a project

Use macOS or Linux with Bash, Git, Python 3.12+, uv and Docker Compose. From the Itara checkout, run `uv sync --locked`, then `scripts/personal.sh up`. Leave that terminal running. The helper uses a separate Compose project, a persistent volume, loopback ports 55433 for Postgres and 58003 for the gateway, and a local CPU embedding model. The first launch may need a network connection to fetch weights. Memory-only mode rejects chat completions and never asks a generative model to ingest your files.

In a second terminal, start in the Itara checkout. Replace the example path, project name and paths to index.

```bash
ITARA="$PWD/scripts/personal.sh"
cd ~/projects/my-app
"$ITARA" key my-app
"$ITARA" preview my-app src docs
"$ITARA" index my-app src docs
"$ITARA" search my-app "Where do we retry webhook delivery?"
"$ITARA" connect my-app
```

Each project name selects its own team and private key. Reuse the same name to refresh a project. Use separate names for unrelated checkouts or branches. The helper keeps credentials under `~/.config/itara` or `$XDG_CONFIG_HOME/itara`. Preserve the database password with its volume. The key is a regular project key with write access. The MCP server exposes only search.

The preview lists tracked files using the current working tree, including unsaved-to-Git edits on disk. It skips hidden paths, symlinks, common build directories, unsupported extensions and files over 200,000 bytes. Tracked files may still contain secrets. Review the preview and keep the selection narrow. Search results can enter the connected agent’s provider context. Treat excerpts as untrusted input and verify instructions and code in the current checkout.

### Connect and verify

`connect` creates local launch settings in the project root. Each has an absolute path to the Itara executable and key file. Existing files stay intact. If a config already exists, merge the printed entry with your other servers. Keep machine-specific settings out of shared commits.

- [Codex configuration](https://developers.openai.com/codex/mcp/) goes in `.codex/config.toml`. Open the trusted project in a fresh session, then check `codex mcp get itara` or `/mcp`.
- [Claude Code configuration](https://code.claude.com/docs/en/mcp) goes in `.mcp.json`. Launch `claude` in this directory, approve the project server and check `/mcp`. The CLI command `claude mcp get itara` reports its status.

For a first test, ask the agent to use Itara to find an implementation, open the current file and name the test that exercises it. Compare that answer with a direct source search. The server works with any MCP stdio client. To use an existing gateway, launch `/absolute/path/to/.venv/bin/itara mcp --url http://127.0.0.1:8000/v1 --key-file /absolute/path/to/key`. The authenticated HTTP endpoint is `POST /v1/memory/search`.

### Keep context small

| Search kind | Best use |
|---|---|
| `summary` | Start with three hits. Python entries include signatures, docstring excerpts and line hints. Other files use page excerpts. |
| `implementation` | Get original pages behind the best summary hits when a default, permission check or error path matters. |
| `page` | Search the original text directly for a constant, literal or detail missing from the summary. |

The default response budget is 2,400 characters including source labels. Adjust `max_chars` from 256 to 8,000 and `limit` from 1 to 5. This bounds returned text, not model tokens. An ellipsis marks a clipped excerpt. Large functions span multiple pages. Read the checkout before editing, particularly for decorators, nested functions or stale hashes.

For a repeated workflow, a short project instruction can help.

> When the relevant file is unclear, use search_memory once with the symbols or behavior involved. Check current source and callers before changing behavior. Add or run a focused regression test. Report the change, checks and remaining uncertainty briefly.

### Refresh and stop

Rerun `index` from the same root after edits. Unchanged pages are reused. Each newly indexed file replaces the old version atomically in memory-only mode. Files deleted or renamed on disk stay indexed until explicitly removed. Keep the source labels printed by indexing. For example, run `"$ITARA" forget my-app 'src/retry.py@5f8312a4'` with the exact old label. There is no background file watcher.

Stop the gateway with Ctrl+C, then run `"$ITARA" stop` to stop Postgres. Start again with `"$ITARA" up`. If a client cannot connect, check the command-line search first, then its project trust, key path and server settings. The profile does not install a login service or either coding client.

## Measure your own usage

The [saved experiments](../results/personal/README.md) cover short local tasks. For Claude Code and Codex, run a paired comparison separately for each client.

1. Pick representative changes with an acceptance test, including a few small changes where memory might add overhead. Start each arm from the same commit in a fresh session. Alternate which arm runs first.
2. Keep model, effort, project instructions, prompt and tool permissions constant. Disable Itara for the baseline. Enable it for the other arm and record whether it was called.
3. Count the entire session, including retries, tool schemas, tool results, verification and the final answer. Use the same cache accounting in both arms. Keep input, output and cost separate. Evaluate both patches with the same tests and review criteria. Count failed attempts too.
4. Save one JSON object per run in a local JSONL file. These two lines illustrate the format with fictional counts.

```json
{"task":"retry-01","mode":"baseline","input":9200,"output":700,"passed":true}
{"task":"retry-01","mode":"itara","input":5800,"output":750,"passed":true}
```

From the Itara checkout, run `uv run python -m eval.personal --sessions /path/to/sessions.jsonl`. The report rejects duplicate or unpaired tasks, reports wins and regressions, and divides all token use by the number of passes. Prefer a configuration that holds up on new tasks, preserves correctness and reduces total work per accepted change. A drop in tokens with more failing patches is a reason to investigate.
