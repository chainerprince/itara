# Contributing to Itara

Start with `uv sync --locked`. Use Python 3.12 or later. The [personal setup](docs/personal.md) is separate from the original chat benchmarks. Use the smallest relevant test while editing, then run the integration suite.

```bash
docker compose up -d
ITARA_REQUIRE_DB=1 uv run pytest -q
uv run python -m eval.personal
```

The suite uses a temporary database and drops only the database it created. Override `TEST_ADMIN_URL` and `TEST_DATABASE_URL` together for another pgvector instance. They must reach the same server and support creating databases and roles. The fixture replaces the database name. CI requires Postgres so integration tests cannot silently skip. The default suite uses fake chat models. Run `uv run pytest -m 'slow or not slow'` for the six extra simulations using SWE-bench Lite data. The first slow run may download the dataset.

For dashboard changes, run `npm ci` and `npm run typecheck` in `dashboard/`. Rebuild with `npm run build` when updating the committed dashboard.

## What to include in a change

- Add a test that fails on the original bug. For retrieval changes, cover cross-team and private visibility, empty or stale data and the response budget.
- For model experiments, record the model, prompt, corpus, parameters and paired per-task results. Separate input, output, build cost, cache effects and the quality metric. Keep credentials and personal session contents out of Git.
- Keep historical results reproducible. Label exploratory changes and repeat them on held-out tasks before making broad performance claims.

## Priorities

1. Measure complete coding tasks in Claude Code and Codex with acceptance tests. Check whether targeted source reads recover the errors seen in the [local API experiment](results/personal/README.md).
2. Add a reviewed synchronization plan for deletions and renames, then branch-aware source identities. Avoid deleting memory just because an indexing command used a narrower path.
3. Add exact symbol search and syntax-aware indexing beyond Python. Measure retrieval recall and total session cost together.
4. For the chat gateway, move reservations into shared storage before using several workers. Add incremental streaming with cancellation and usage accounting.
