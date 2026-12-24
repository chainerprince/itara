"""itara: run a team's shared gateway, give people keys, add memory, watch it work.

    itara up                         # Postgres (Docker), the schema, then the gateway on :8000
    itara key add --team web --user alice [--admin]
    itara memory add src/ docs/ --key mg-…   # a team's code and docs, compressed once for all
    itara memory rm docs/old.md --key mg-…   # forget a source
    itara memory search "spend cap"       # find relevant sources without a chat call
    itara mcp                             # read-only Claude Code and Codex tool over stdio
    itara status --key mg-…          # admin: who asked what, and where it went
    itara dashboard                  # the animated demo, the live topology and the benchmark results
    itara demo                       # two teammates share memory; another team can't see it

Settings come from the environment or a .env file in the current directory (.env.example
lists them). ITARA_URL and ITARA_KEY save typing --url and --key.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).parent.parent
DEFAULT_URL = "http://localhost:8000/v1"
FAST_GATE = "results/runs/gate_full1_model.json"  # the cascade trained on the full run
FAST_POINT = "results/runs/gate_full1.json"       # its 10% operating point on code (the README's)
# Text worth remembering; code sources get @<content hash> so escalations send them as summaries.
CODE = {".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java", ".kt", ".rb", ".php", ".c",
        ".h", ".cc", ".cpp", ".hpp", ".cs", ".swift", ".scala", ".sql", ".sh", ".toml", ".yaml",
        ".yml", ".json", ".html", ".css"}
DOCS = {".md", ".rst", ".txt", ".adoc"}
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "dist", "build", ".mypy_cache",
             ".pytest_cache", ".ruff_cache"}
MAX_BYTES = 200_000


def url_option(p: argparse.ArgumentParser) -> None:
    p.add_argument("--url", default=os.environ.get("ITARA_URL", DEFAULT_URL), help="the gateway's /v1")


def key_option(p: argparse.ArgumentParser, admin: bool = False) -> None:
    p.add_argument("--key", default=os.environ.get("ITARA_KEY"),
                   help=f"a gateway key{' with admin rights' if admin else ''} (or ITARA_KEY)")


def need_key(args) -> str:
    if not args.key:
        raise SystemExit("Needs a gateway key: --key, or ITARA_KEY (itara key add makes one)")
    return args.key


# ───────── up ─────────

def wait_for_postgres(url: str, seconds: float = 60) -> None:
    import psycopg

    base = url.rsplit("/", 1)[0]
    deadline = time.monotonic() + seconds
    while True:
        try:
            psycopg.connect(f"{base}/postgres").close()
            return
        except psycopg.OperationalError:
            if time.monotonic() > deadline:
                raise SystemExit(f"Postgres isn't answering at {urlparse(url).hostname}") from None
            time.sleep(1)


def up(args) -> None:
    import uvicorn

    from gateway.config import Settings
    from memory.schema import init_database

    if args.gate and args.mode in ("local", "memory"):
        raise SystemExit("--gate cannot be combined with local or memory mode")
    mode = "fast" if args.gate else args.mode
    os.environ["MEMORY_ONLY"] = "1" if mode == "memory" else "0"
    # CLI mode wins over stale settings in .env, especially when going local.
    os.environ["ALWAYS_ESCALATE"] = "0"
    os.environ["NEVER_ESCALATE"] = "0"
    os.environ["GATE_PATH"] = ""
    if mode == "accurate":
        os.environ["ALWAYS_ESCALATE"] = "1"
    elif mode in ("local", "memory"):
        os.environ["NEVER_ESCALATE"] = "1"
    elif mode == "fast" and not args.gate:
        os.environ["GATE_PATH"] = str(ROOT / FAST_GATE)
        point = json.loads((ROOT / FAST_POINT).read_text())["cascade"]["operating_points"]["0.1"]["swebench"]
        os.environ.setdefault("GATE_THRESHOLD", str(point["threshold"]))
    elif args.gate:
        os.environ["GATE_PATH"] = args.gate
    settings = Settings()
    if urlparse(settings.database_url).hostname in ("localhost", "127.0.0.1") and not args.no_docker:
        print("Starting Postgres + pgvector (docker compose)…")
        subprocess.run(["docker", "compose", "up", "-d", "--wait"], cwd=ROOT, check=True)
    wait_for_postgres(settings.database_url)
    init_database(settings.database_url, create=True)
    gate = ("memory: local index only, no chat models" if settings.memory_only
            else "accurate: every question to Muse with team memory" if settings.always_escalate
            else "local: every question to the open model with team memory" if settings.never_escalate
            else f"fast: the confidence cascade ({settings.gate_path})" if settings.gate_path
            else "rule: the hand-written gate")
    if settings.memory_only:
        print(f"Starting Itara on http://{args.host}:{args.port}/v1 ({gate})")
    else:
        print(f"\n  itara is up on http://{args.host}:{args.port}/v1  ·  mode: {gate}"
              f"\n  dashboard:  http://localhost:{args.port}/dashboard"
              f"\n  Llama: {settings.llama_model} ({settings.llama_backend})  ·  Muse: {settings.muse_model}"
              f"{' (a local stand-in)' if settings.muse_is_standin else ''}\n")
    # One worker: the spend cap's reservations live in this process (gateway/accounting.py).
    uvicorn.run("gateway.server:app", host=args.host, port=args.port, workers=1)


# ───────── key ─────────

def key_add(args) -> None:
    from psycopg_pool import AsyncConnectionPool

    from gateway.auth import Principals
    from gateway.config import Settings

    async def create() -> str:
        async with AsyncConnectionPool(Settings().database_url) as pool:
            return await Principals(pool).create(args.team, args.user, is_admin=args.admin)

    key = asyncio.run(create())
    print(key)
    print(f"# {args.user} on team {args.team}{' (admin)' if args.admin else ''}. Shown once; only "
          "its hash is stored.", file=sys.stderr)


# ───────── memory ─────────

def collect(paths: list[str]) -> list[tuple[str, Path]]:
    """(source label, file) for every text file under paths. Code is labelled path@<hash of its
    contents>, so a file that didn't change keeps its label (and its memory) across commits."""
    files = []
    seen = set()
    roots = [Path(arg).absolute() for arg in paths]
    base = Path.cwd()
    if any(not root.is_relative_to(base) for root in roots):
        base = Path(os.path.commonpath([r.parent if r.is_file() else r for r in roots]))
    for arg in paths:
        p = Path(arg)
        if p.is_symlink():
            continue
        if p.is_file():
            found = [p]
        else:
            found = []
            for directory, dirs, names in p.walk():
                dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
                found.extend(directory / n for n in names if not n.startswith("."))
            found.sort()
        for f in found:
            if f.is_symlink() or not f.is_file() or f.absolute() in seen:
                continue
            seen.add(f.absolute())
            suffix = f.suffix.lower()
            if suffix not in CODE | DOCS or f.stat().st_size > MAX_BYTES:
                continue
            label = f.absolute().relative_to(base).as_posix()
            if suffix in CODE:
                label += f"@{hashlib.sha256(f.read_bytes()).hexdigest()[:8]}"
            files.append((label, f))
    return files


def memory_add(args) -> None:
    import httpx

    paths = args.paths
    if args.tracked:
        # Read current working-tree content, but only for files in this project's index.
        output = subprocess.check_output(["git", "ls-files", "-z", "--", *paths])
        paths = [os.fsdecode(name) for name in output.split(b"\0") if name]
        paths = [name for name in paths if Path(name).is_file()
                 and not any(part.startswith(".") or part in SKIP_DIRS for part in Path(name).parts)]
    files = collect(paths)
    if not files:
        raise SystemExit("No text files found (code, Markdown, reStructuredText or plain text)")
    if args.dry_run:
        for source, _ in files:
            print(source)
        return
    headers = {"Authorization": f"Bearer {need_key(args)}"}

    async def send() -> None:
        limit = asyncio.Semaphore(8)  # files in flight; the gateway caps compression calls
        async with httpx.AsyncClient(base_url=args.url, timeout=900, headers=headers, trust_env=False) as gw:
            async def one(source: str, path: Path) -> tuple[int, int]:
                async with limit:
                    r = await gw.post("/memory", json={"text": path.read_text(errors="replace"),
                                                       "source": source, "private": args.private,
                                                       "replace": not args.keep_old})
                r.raise_for_status()
                out = r.json()
                new = len(out["ids"]) - out.get("reused_pages", 0)
                print(f"  {source}: {new} new pages, {out.get('reused_pages', 0)} already in memory"
                      + (f", replaced {', '.join(out['replaced_sources'])}"
                         if out.get("replaced_sources") else ""))
                return len(out["ids"]), new

            start = time.monotonic()
            counts = await asyncio.gather(*(one(s, p) for s, p in files))
            pages, new = sum(c[0] for c in counts), sum(c[1] for c in counts)
            print(f"{pages} pages from {len(files)} files ({new} indexed now, the rest already "
                  f"in memory) in {time.monotonic() - start:.0f}s, "
                  f"{'private to you' if args.private else 'shared with your team'}")

    asyncio.run(send())


def search_or_serve(args) -> None:
    from itara.search import Search, lookup, serve

    if args.key_file:
        args.key = args.key_file.read_text().strip()
    key = need_key(args)
    if args.command == "mcp":
        serve(args.url, key)
    else:
        try:
            search = Search(query=args.query, kind=args.kind, limit=args.limit, max_chars=args.max_chars)
        except ValueError as e:
            raise SystemExit(str(e)) from None
        try:
            print(asyncio.run(lookup(args.url, key, search)))
        except RuntimeError as e:
            raise SystemExit(str(e)) from None


def memory_rm(args) -> None:
    import httpx

    r = httpx.delete(f"{args.url}/memory", params={"source": args.source, "private": args.private},
                     headers={"Authorization": f"Bearer {need_key(args)}"}, timeout=60)
    r.raise_for_status()
    removed = r.json()["deleted_sources"]
    print(f"Forgot {', '.join(removed)}" if removed else f"Nothing in memory from {args.source}")


# ───────── status ─────────

def status(args) -> None:
    import httpx

    r = httpx.get(f"{args.url}/usage", headers={"Authorization": f"Bearer {need_key(args)}"}, timeout=30)
    if r.status_code == 403:
        raise SystemExit("status needs an admin key (itara key add --admin)")
    r.raise_for_status()
    u = r.json()
    print(f"Llama  {u['llama_model']} ({u['llama_backend']})   Muse  {u['muse_model']}"
          f"{' (stand-in)' if u['muse_is_standin'] else ''}   gate  {u['gate']}")
    print(f"Muse spend  ${u['spent_usd']:.4f} of ${u['cap_usd']:.0f}\n")
    people: dict[tuple[str, str], dict] = {}
    for row in u["by_user_route"]:
        p = people.setdefault((row["team_id"], row["user_id"]), {
            "questions": 0, "llama": 0, "muse": 0, "cached": 0, "prompt": 0, "pages": 0, "last": ""})
        if row["route"] == "ingest":
            p["pages"] += row["calls"]
        else:
            p["questions"] += row["requests"]
            p["llama" if row["route"].startswith("local") else "muse"] += row["requests"]
            p["cached"] += row["cached_tokens"]
            p["prompt"] += row["llama_prompt_tokens"]
        p["last"] = max(p["last"], row["last_at"])
    print(f"{'TEAM':10}{'USER':14}{'QUESTIONS':>10}{'ON LLAMA':>10}{'TO MUSE':>9}{'CACHED':>9}{'PAGES':>7}  LAST")
    for (team, user), p in sorted(people.items()):
        cached = f"{p['cached'] / p['prompt']:.0%}" if p["prompt"] else "-"
        print(f"{team:10}{user:14}{p['questions']:>10}{p['llama']:>10}{p['muse']:>9}{cached:>9}"
              f"{p['pages']:>7}  {p['last'][:19].replace('T', ' ')}")
    for team, scope in sorted(u["cache_scopes"].items()):
        print(f"\nteam {team}: KV cache scope {scope[:8]}", end="")
    print()


# ───────── dashboard, demo ─────────

def dashboard(args) -> None:
    url = args.url.rsplit("/v1", 1)[0] + "/dashboard"
    print(url)
    webbrowser.open(url)


def demo(args) -> None:
    sys.exit(subprocess.run([sys.executable, "-m", "scripts.demo", "--url", args.url], cwd=ROOT, check=False).returncode)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="itara", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("up", help="start Postgres (Docker), apply the schema, run the gateway")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--mode", choices=["accurate", "fast", "local", "rule", "memory"], default="accurate",
                   help="memory: search and deterministic ingestion only; accurate: every question to Muse with team memory (the default); "
                        "fast: Llama answers what it's sure of, by the confidence cascade; "
                        "local: every request to the open model with team memory, tool calls "
                        "included; nothing goes to Muse; rule: the hand-written gate")
    p.add_argument("--gate", help="fast mode with a gate saved by eval/learn_gate.py (sets GATE_PATH)")
    p.add_argument("--no-docker", action="store_true", help="Postgres is already running")
    p.set_defaults(run=up)

    keys = sub.add_parser("key", help="gateway keys").add_subparsers(dest="action", required=True)
    p = keys.add_parser("add", help="make a key for one person on one team")
    p.add_argument("--team", required=True)
    p.add_argument("--user", required=True)
    p.add_argument("--admin", action="store_true", help="may read usage and force routes")
    p.set_defaults(run=key_add)

    mem = sub.add_parser("memory", help="team memory").add_subparsers(dest="action", required=True)
    p = mem.add_parser("add", help="add files or folders (code and docs) to memory")
    p.add_argument("paths", nargs="+")
    p.add_argument("--private", action="store_true", help="only you can read it (default: your team)")
    p.add_argument("--dry-run", action="store_true", help="list source labels without uploading")
    p.add_argument("--tracked", action="store_true", help="only tracked files under these Git paths")
    p.add_argument("--keep-old", action="store_true",
                   help="keep earlier versions of these files in memory (default: replace them)")
    url_option(p)
    key_option(p)
    p.set_defaults(run=memory_add)
    p = mem.add_parser("rm", help="forget a source (as `memory add` labelled it, e.g. src/app.py@1a2b3c4d)")
    p.add_argument("source")
    p.add_argument("--private", action="store_true", help="from your private memory")
    url_option(p)
    key_option(p)
    p.set_defaults(run=memory_rm)

    search = mem.add_parser("search", help="retrieve context without a chat completion")
    search.add_argument("query")
    search.add_argument("--kind", choices=["summary", "page", "implementation"], default="summary")
    search.add_argument("--max-chars", type=int, default=2400)
    search.add_argument("--limit", type=int, choices=range(1, 6), default=3)
    mcp = sub.add_parser("mcp", help="serve read-only memory search over MCP stdio")
    for p in (search, mcp):
        url_option(p)
        p.add_argument("--key-file", type=Path, help="read the gateway key from this file")
        p.set_defaults(run=search_or_serve, key=os.environ.get("ITARA_KEY"))

    p = sub.add_parser("status", help="who asked what, and where it went (admin)")
    url_option(p)
    key_option(p, admin=True)
    p.set_defaults(run=status)

    p = sub.add_parser("dashboard", help="open the dashboard")
    url_option(p)
    p.set_defaults(run=dashboard)

    p = sub.add_parser("demo", help="run the two-teams demo against a running gateway")
    url_option(p)
    p.set_defaults(run=demo)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
