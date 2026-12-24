# Personal memory experiments

On this checkout, the most useful result was **60.8% less input with the same 10 of 12 exact matches** on Qwen2.5-Coder 7B. Output changed by one token across all twelve tasks. This comparison retrieved original code through the matched signatures. With 3B the same strategy lost three matches. Start with signatures for navigation, then verify the relevant source and tests.

These are exploratory, single-run measurements on the repository used for development. They cannot establish a typical Claude Code or Codex saving or an improvement in production code quality.

## Local API-use tasks

For each of 12 tasks, the model wrote one Python expression using an existing project API. The baseline received the correct whole file, selected in advance. The other arms received no project text or one result from the real MCP tool with up to three hits and 2,400 characters. Each row totals Ollama’s prompt and generation counts for all twelve calls. A match requires the expected Python syntax tree, allowing whitespace and Markdown fences. No generated code was executed.

| Model | Context | Input tokens | Output tokens | Matches | Total tokens per match |
|---|---|---:|---:|---:|---:|
| 3B | Correct file | 18,585 | 87 | 12 | 1,556 |
| 3B | None | 1,671 | 94 | 0 | — |
| 3B | Signatures | 4,541 | 98 | 9 | 515 |
| 3B | Direct page search | 7,247 | 157 | 8 | 926 |
| 3B | Implementation behind signatures | 7,283 | 161 | 9 | 827 |
| 7B | Correct file | 18,585 | 129 | 10 | 1,871 |
| 7B | None | 1,671 | 96 | 1 | 1,767 |
| 7B | Signatures | 4,541 | 95 | 8 | 580 |
| 7B | Direct page search | 7,247 | 130 | 9 | 820 |
| 7B | Implementation behind signatures | 7,283 | 128 | 10 | 741 |

**Quality and output.** Signatures saved 75.6% of input on both models. Output rose 12.6% on 3B and fell 26.4% on 7B. Both lost matches against the whole file. Some misses changed behavior, including omitting `is_admin=True` and awaiting synchronous functions. The strict comparison also rejected passing an explicit default that would behave identically. The guided prompt’s async example may have biased the 7B model. The 7B implementation and whole-file arms missed the same two tasks. For a real patch, use acceptance tests and review.

**What was counted.** The harness calls MCP itself, then sends the result to Ollama. Counts include prompts and returned context, and exclude the cost of creating the index, agent tool selection, tool schemas, follow-up file reads and retries. Tokens per match includes failed attempts in the numerator. Even a high saving here may vanish if the agent rereads the files. The whole-file baseline is expensive compared with a targeted source read.

**Development experiments.** Early 3B runs with a shorter prompt produced 1/12 matches using generated summaries and 4/12 with Python signatures. That motivated the deterministic index. Giving the model a format example and caller variables helped the whole-file baseline too. In a separate one-hit trial, 3B signatures matched only 7/12. The prompt, index and hit budget were tuned on these same tasks. Only the final paired runs are archived below.

### Replay or repeat

```bash
uv run python -m eval.personal --sessions results/personal/qwen-3b.jsonl
uv run python -m eval.personal --sessions results/personal/qwen-7b.jsonl
```

To repeat with local Ollama, run the [personal service](../../docs/personal.md) and use an otherwise empty project key. Install the desired local models before running. From the Itara checkout, use the six-file corpus below.

```bash
scripts/personal.sh key api-eval
scripts/personal.sh index api-eval gateway/auth.py gateway/llm.py gateway/accounting.py memory/store.py cache/lmcache.py memory/compress.py
export ITARA_KEY="$(cat "${XDG_CONFIG_HOME:-$HOME/.config}/itara/api-eval.key")"
export ITARA_URL=http://127.0.0.1:58003/v1
uv run python -m eval.personal --local --model qwen2.5-coder:3b --guided --bindings --details
uv run python -m eval.personal --local --model qwen2.5-coder:7b --guided --bindings --details
unset ITARA_KEY ITARA_URL
```

Both models used temperature 0, seed 42, an 8,192-token context and 80 generated tokens at most. Runs may vary with checkout, tie-breaking, model build and hardware. The [3B](qwen-3b.jsonl) and [7B](qwen-7b.jsonl) rows include the generated expressions for inspection.

## Historical chat benchmark

Run `uv run python -m eval.personal` to recompute from the saved `full1` SWE-bench Lite rows. This measures Muse file localization. The full prompt averaged 11,253 input and 5,416 output tokens per issue. Compact memory averaged 1,004 and 2,822. That gives 91.1% input and 47.9% output savings. Removing the same two issues where the full-context answer reached 262,144 output tokens leaves 298 pairs, with 91.1% input and **24.5% output** savings. Compact memory found all target files in 259/300 cases versus 258/300, gaining nine and losing eight. There is little evidence of higher accuracy. None of these percentages measures the full cost of an agent completing a fix.
