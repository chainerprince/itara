"""Deterministic indexing for coding agents. No chat model or generated summaries."""

from __future__ import annotations

import ast
import re
from uuid import UUID

from memory.compress import page_hash, split_pages
from memory.store import MemoryStore, Scope


def _symbols(tree: ast.Module) -> list[tuple[int, str]]:
    symbols = []

    def visit(body, prefix=""):
        for node in body:
            if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            start = node.decorator_list[0].lineno if node.decorator_list else node.lineno
            if isinstance(node, ast.ClassDef):
                symbols.append((start, f"class {prefix}{node.name}"))
                visit(node.body, f"{prefix}{node.name}.")
            else:
                signature = f"def {node.name}({ast.unparse(node.args)})"
                if isinstance(node, ast.AsyncFunctionDef):
                    signature = "async " + signature
                if node.returns:
                    signature += " -> " + ast.unparse(node.returns)
                signature += ": ..."
                if prefix:
                    signature = f"class {prefix[:-1]}:\n    {signature}"
                doc = ast.get_docstring(node)
                if doc:
                    signature += "  # " + doc.splitlines()[0][:180]
                symbols.append((start, signature))
                visit(node.body)

    visit(tree.body)
    return symbols


def outline(text: str, source: str | None) -> list[tuple[str, str]]:
    """Each Python definition starts a chunk. Keep raw pages for exact lookups."""
    symbols = []
    if re.search(r"\.py(?:@[^/@]+)?$", source or ""):
        try:
            symbols = _symbols(ast.parse(text))
        except (SyntaxError, ValueError, RecursionError):
            pass  # Partially written files are still searchable.
    if not symbols:
        return [(page[:600], page) for page in split_pages(text)]

    lines = text.splitlines(keepends=True)
    if symbols[0][0] > 1:
        symbols.insert(0, (1, ""))
    pages = []
    for i, (start, signature) in enumerate(symbols):
        stop = symbols[i + 1][0] - 1 if i + 1 < len(symbols) else len(lines)
        for part, page in enumerate(split_pages("".join(lines[start - 1 : stop]))):
            summary = signature if signature and not part else page[:600]
            pages.append((f"# line {start}\n{summary}" if not part else summary, page))
    return pages


async def index(
    store: MemoryStore, scope: Scope, text: str, source: str | None, private: bool, replace: bool
) -> tuple[list[UUID], int, list[str]]:
    # Separate namespace from LLM summaries, including line and enclosing class changes.
    pages = [
        (page_hash(source, f"outline-v1\0{summary}\0{page}"), summary, page)
        for summary, page in outline(text, source)
    ]
    return await store.index_pages(scope, source, private, pages, replace)
