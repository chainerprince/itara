"""Paired token and correctness report. Run without arguments for the saved Lite results.

--local runs short Python API-use tasks through local Ollama, with and without MCP context.
A JSONL path scores paired task measurements from your own agent sessions.
"""

import argparse
import ast
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def report(rows: list[dict]) -> None:
    if not rows:
        raise ValueError("No paired tasks")
    for r in rows:
        if type(r["passed"]) is not bool or any(
            type(r[k]) is not int or r[k] < 0 for k in ("input", "output")
        ):
            raise ValueError("Use boolean passed and nonnegative integer token counts")
    if len({(r["task"], r["mode"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate task and mode")
    base = {r["task"]: r for r in rows if r["mode"] == "baseline"}
    if not base or len({r["mode"] for r in rows}) < 2:
        raise ValueError("Need baseline and at least one comparison mode")
    for mode in sorted({r["mode"] for r in rows}, key=lambda m: (m != "baseline", m)):
        group = {r["task"]: r for r in rows if r["mode"] == mode}
        if group.keys() != base.keys():
            raise ValueError(f"Unpaired tasks in {mode}")
        passed = sum(r["passed"] for r in group.values())
        won = sum(r["passed"] and not base[t]["passed"] for t, r in group.items())
        lost = sum(not r["passed"] and base[t]["passed"] for t, r in group.items())
        print(f"{mode}: {passed}/{len(group)} passed (+{won}, -{lost})")
        total = 0
        for field in ("input", "output"):
            before = sum(r[field] for r in base.values())
            current = sum(r[field] for r in group.values())
            total += current
            savings = f"{1 - current / before:.2%}" if before else "n/a"
            print(f"  {field}: {current:,} ({current / len(group):,.1f}/task), saved {savings}")
        if passed:
            print(f"  {(total / passed):,.1f} total tokens per pass, failures included")


def saved() -> None:
    rows = []
    outliers = set()
    for run, mode in [
        ("muse_direct", "baseline"),
        ("escalate_compact", "compact"),
        ("escalate_pages", "pages"),
    ]:
        path = ROOT / f"results/runs/raw/swebench_{run}_full1-swebench-{run}.jsonl"
        # Only the full and compact paired runs ship in the public checkout.
        if mode == "pages" and not path.is_file():
            print("Skipping optional raw-page comparison (local run unavailable).")
            continue
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if mode == "baseline" and r["muse_completion_tokens"] >= 262144:
                outliers.add(r["item_id"])
            rows.append(
                {
                    "task": r["item_id"],
                    "mode": mode,
                    "passed": r["score"]["hit"],
                    "input": r["muse_prompt_tokens"],
                    "output": r["muse_completion_tokens"],
                }
            )
    print("Lite file localization, Muse only")
    report(rows)
    print("Excluding baseline output-limit cases from all modes")
    report([r for r in rows if r["task"] not in outliers])


# Task, reference file for the whole-file comparison, expected Python expression.
TASKS = [
    (
        "Use principals to look up the identity for key asynchronously.",
        "gateway/auth.py",
        "await principals.lookup(key)",
    ),
    (
        "Use principals to create an admin key for team and user asynchronously.",
        "gateway/auth.py",
        "await principals.create(team, user, is_admin=True)",
    ),
    (
        "Use ledger to calculate cost for prompt, completion and cached token counts.",
        "gateway/accounting.py",
        "ledger.cost(prompt, completion, cached)",
    ),
    (
        "Use ledger to bound the output tokens in request body before sending it.",
        "gateway/accounting.py",
        "ledger.limited(body)",
    ),
    (
        "Use store to asynchronously retrieve the raw pages behind summary IDs ids for scope.",
        "memory/store.py",
        "await store.pages(scope, ids)",
    ),
    (
        "Use store to asynchronously check if scope has a memory source named source.",
        "memory/store.py",
        "await store.has_source(scope, source)",
    ),
    (
        "Compute the KV cache scope key for scope and memories.",
        "cache/lmcache.py",
        "cache_scope(scope, memories)",
    ),
    (
        "Add memories to messages using the system message helper.",
        "cache/lmcache.py",
        "with_memory(messages, memories)",
    ),
    (
        "Get the deduplication hash of page from source.",
        "memory/compress.py",
        "page_hash(source, page)",
    ),
    (
        "Split text into memory pages with the default size.",
        "memory/compress.py",
        "split_pages(text)",
    ),
    (
        "Send body to client for an asynchronous chat completion.",
        "gateway/llm.py",
        "await client.chat(body)",
    ),
    (
        "Close the chat client named client asynchronously.",
        "gateway/llm.py",
        "await client.close()",
    ),
]


# Variable bindings supplied by the calling site, identical for all retrieval modes.
BINDINGS = [
    "principals, key",
    "principals, team, user",
    "ledger, prompt, completion, cached",
    "ledger, body",
    "store, scope, ids",
    "store, scope, source",
    "scope, memories",
    "messages, memories",
    "page, source",
    "text",
    "client, body",
    "client",
]


def matches(answer: str, expected: str) -> bool:
    """Exact syntax tree match. Never execute generated code."""
    text = answer.strip()
    if text.startswith("```") and text.endswith("```"):
        text = "\n".join(text.splitlines()[1:-1])
    try:
        return ast.dump(ast.parse(text, mode="eval")) == ast.dump(ast.parse(expected, mode="eval"))
    except SyntaxError:
        return False


async def local(args) -> None:
    import httpx
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "itara", "mcp", "--url", args.url],
        env={"ITARA_KEY": os.environ["ITARA_KEY"]},
    )
    rows = []
    async with (
        stdio_client(server) as (read, write),
        ClientSession(read, write) as session,
        httpx.AsyncClient(timeout=180, trust_env=False) as client,
    ):
        await session.initialize()
        for (task, file, expected), names in zip(TASKS, BINDINGS, strict=True):
            for mode in ("baseline", "none", "summary", "page", "implementation"):
                if mode not in ("baseline", "none"):
                    result = await session.call_tool(
                        "search_memory", {"query": task, "kind": mode, "limit": args.limit}
                    )
                    if result.isError:
                        raise RuntimeError(result.content[0].text)
                    context = result.content[0].text
                else:
                    context = (ROOT / file).read_text() if mode == "baseline" else ""
                prompt = (
                    f"Project reference:\n{context}\nTask: {task}\n"
                    "Return only one Python expression. Use positional arguments for "
                    "required parameters and keywords for optional ones. No imports."
                )
                if args.guided:
                    prompt += (
                        "\nUse existing variable names verbatim, call the project API, "
                        "and omit explanations and markdown. Example task: use db to "
                        "asynchronously fetch row_id. Example output: await db.fetch(row_id)"
                        "\nNow output just the expression for the task above."
                    )
                if args.bindings:
                    prompt += (
                        f"\nVariables in scope: {names}. Use each of these exactly once "
                        "and omit all arguments that keep their default values."
                    )
                response = await client.post(
                    "http://127.0.0.1:11434/api/chat",
                    json={
                        "model": args.model,
                        "stream": False,
                        "messages": [{"role": "user", "content": prompt}],
                        "options": {
                            "temperature": 0,
                            "num_ctx": 8192,
                            "num_predict": 80,
                            "seed": 42,
                        },
                    },
                )
                response.raise_for_status()
                data = response.json()
                row = {
                    "task": task,
                    "mode": mode,
                    "passed": matches(data["message"]["content"], expected),
                    "input": data["prompt_eval_count"],
                    "output": data["eval_count"],
                }
                if args.details:
                    row["answer"] = data["message"]["content"]
                rows.append(row)
                print(json.dumps(row), flush=True)
    report(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--local", action="store_true")
    group.add_argument("--sessions", type=Path)
    parser.add_argument(
        "--guided", action="store_true", help="add a one-example output instruction"
    )
    parser.add_argument(
        "--bindings", action="store_true", help="list the caller variables in all prompts"
    )
    parser.add_argument("--details", action="store_true", help="also print local model answers")
    parser.add_argument("--limit", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--model", default="qwen2.5-coder:3b")
    parser.add_argument("--url", default=os.getenv("ITARA_URL", "http://127.0.0.1:8000/v1"))
    args = parser.parse_args()
    if args.local:
        asyncio.run(local(args))
    elif args.sessions:
        report(
            [json.loads(line) for line in args.sessions.read_text().splitlines() if line.strip()]
        )
    else:
        saved()
