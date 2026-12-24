#!/usr/bin/env bash
# Local memory-only gateway. Keep its database and per-project keys outside the checkout.
set -euo pipefail
umask 077
root="$(cd "$(dirname "$0")/.." && pwd)"
state="${XDG_CONFIG_HOME:-$HOME/.config}/itara"
itara="$root/.venv/bin/itara"
[[ -x "$itara" ]] || { echo 'Run uv sync in the Itara checkout first.' >&2; exit 1; }
mkdir -p "$state"
export ITARA_URL=http://127.0.0.1:58003/v1

case "${1:-}" in
  up|stop|key)
    # Do not read the research checkout's .env for local service configuration.
    cd "$state"
    if [[ ! -f postgres.password ]]; then
      (set -C; "$root/.venv/bin/python" -c 'import secrets; print(secrets.token_hex(32))' > postgres.password)
    fi
    export ITARA_DB_PASSWORD="$(cat postgres.password)"
    export DATABASE_URL="postgresql://postgres:${ITARA_DB_PASSWORD}@127.0.0.1:55433/itara"
    compose=(docker compose --env-file /dev/null -p itara-personal -f "$root/compose.personal.yaml")
    if [[ "$1" == stop ]]; then exec "${compose[@]}" stop; fi
    if [[ "$1" == up ]]; then
      "${compose[@]}" up -d --wait
      export MODEL_CACHE=""
      exec "$itara" up --mode memory --no-docker --port 58003
    fi
    ;;
esac

project="${2:-}"
if [[ ! "$project" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo 'Usage: personal.sh up | stop | key PROJECT | connect PROJECT | preview PROJECT PATH... | index PROJECT PATH... | search PROJECT QUERY | forget PROJECT SOURCE | mcp PROJECT' >&2
  exit 2
fi
key="$state/$project.key"
action="$1"
shift 2
case "$action" in
  key)
    if [[ ! -s "$key" ]]; then
      tmp="$(mktemp "$state/key.XXXXXXXX")"
      trap 'unlink "$tmp"' EXIT
      "$itara" key add --team "$project" --user me > "$tmp"
      ln "$tmp" "$key"
    fi
    echo "Key file: $key"
    ;;
  connect)
    [[ -s "$key" ]] || { echo "Run personal.sh key $project first." >&2; exit 1; }
    "$root/.venv/bin/python" - "$itara" "$key" "$ITARA_URL" <<'PYTHON'
import json
import sys
from pathlib import Path

command, key, url = sys.argv[1:]
args = ["mcp", "--url", url, "--key-file", key]
codex = Path(".codex/config.toml")
claude = Path(".mcp.json")
for path, content in (
    (codex, f"[mcp_servers.itara]\ncommand = {json.dumps(command)}\nargs = {json.dumps(args)}\n"),
    (claude, json.dumps({"mcpServers": {"itara": {"type": "stdio", "command": command,
                                                 "args": args}}}, indent=2) + "\n"),
):
    path.parent.mkdir(exist_ok=True)
    try:
        with path.open("x") as config:
            config.write(content)
        print(f"Created {path}")
    except FileExistsError:
        if path.read_text() == content:
            print(f"Already configured in {path}")
        else:
            print(f"Existing {path} left intact. Merge this entry manually:\n{content}")
PYTHON
    ;;
  preview) exec "$itara" memory add --private --tracked --dry-run -- "$@" ;;
  index)
    export ITARA_KEY="$(cat "$key")"
    exec "$itara" memory add --private --tracked -- "$@"
    ;;
  forget)
    [[ $# == 1 ]] || { echo 'Supply the exact source label, including any hash.' >&2; exit 2; }
    export ITARA_KEY="$(cat "$key")"
    exec "$itara" memory rm --private -- "$1"
    ;;
  search) exec "$itara" memory search --key-file "$key" "$@" ;;
  mcp) exec "$itara" mcp --key-file "$key" ;;
  *) echo 'Unknown command. Run personal.sh for usage.' >&2; exit 2 ;;
esac
