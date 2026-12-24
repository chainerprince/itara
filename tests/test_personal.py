import asyncio
import sys
from types import SimpleNamespace

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from eval.personal import matches, report
from itara.search import render
from memory.compress import parse_compression
from memory.outline import index, outline
from memory.store import MemoryStore, Scope
from tests.conftest import fake_embed


def test_outline_and_fallback():
    src = "class Foo:\n    def bar(self, n=4):\n        return n\n"
    summary, page = outline(src, "src/example.py@123")[1]
    assert "class Foo:" in summary and "def bar(self, n=4)" in summary and "# line 2" in summary
    assert "return n" in page
    assert outline("def broken(", "a.py") == [("def broken(", "def broken(")]
    for keywords in ("null", "42", '"word"'):
        assert parse_compression('{"summary":"s","keywords":' + keywords + "}") == ("s", [])


def test_search_budget_includes_labels():
    hit = SimpleNamespace(source="a\nb.py", content="a" * 1000)
    context = render([hit, hit, hit], 256)
    assert len(context) == 256 and context.count("[a b.py]") == 3 and context.endswith("…")


async def test_atomic_outline_and_scoped_packages(pool):
    scope = Scope("outline", "ada")
    store = MemoryStore(pool, fake_embed)
    await index(store, scope, "old", "@team/a.md", True, True)
    await index(store, scope, "other", "@team/b.md", True, True)

    def fail(_):
        raise RuntimeError("offline")

    failing = MemoryStore(pool, fail)
    with pytest.raises(RuntimeError):
        await index(failing, scope, "new", "@team/a.md", True, True)
    assert await store.has_source(scope, "@team/b.md")
    assert await store.has_source(scope, "@team/a.md")
    await asyncio.gather(
        *(index(store, scope, "update", f"src/a.py@{v}", True, True) for v in range(3))
    )
    assert sum([await store.has_source(scope, f"src/a.py@{v}") for v in range(3)]) == 1


async def test_mcp_handshake_and_validation():
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "itara", "mcp"], env={"ITARA_KEY": "test-secret"}
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        [tool] = (await session.list_tools()).tools
        assert tool.name == "search_memory" and tool.annotations.readOnlyHint
        assert "test-secret" not in str(tool)
        result = await session.call_tool(tool.name, {"query": " "})
        assert result.isError and "test-secret" not in str(result)


def test_personal_metrics(capsys):
    assert matches("```python\nawait f( x )\n```", "await f(x)")
    assert not matches("bad(", "f(x)")
    base = {"task": "one", "mode": "baseline", "passed": True, "input": 20, "output": 10}
    other = dict(base, mode="itara", input=5, output=12, passed=False)
    report([base, other])
    out = capsys.readouterr().out
    assert "75.00%" in out and "-20.00%" in out and "0/1 passed" in out
    with pytest.raises(ValueError):
        report([base, dict(other, task="two")])
