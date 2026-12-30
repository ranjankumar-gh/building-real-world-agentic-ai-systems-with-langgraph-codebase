"""Chapter 25: count lines of code, the same way everywhere.

    uv run python scripts/count_lines.py atlas/job_plain.py atlas/job_graph.py
    uv run python scripts/count_lines.py --atlas

A line counts if it holds code. Blank lines, comments, and docstrings don't. Lines that
are broken up only to fit the page do count, so compare files in the same style.

`--atlas` starts at the front door (`atlas/door.py`) and follows the imports, which
leaves out the drafts of earlier chapters. For each file, it says how many lines there
are, and how many are in a function, a class, or another top-level statement that uses a
name from LangGraph, LangChain, or Deep Agents. Those are the ones to rewrite or check
if you moved to something else.
"""

import ast
import io
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
THEIRS = ("langgraph", "langchain", "deepagents", "langmem")
NOT_CODE = {
    tokenize.COMMENT,
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.ENDMARKER,
    tokenize.ENCODING,
}


def code_lines(source: str) -> set[int]:
    tree = ast.parse(source)
    docs = set()
    for node in ast.walk(tree):
        is_constant = isinstance(node, ast.Expr) and isinstance(
            node.value, ast.Constant
        )
        if is_constant and isinstance(node.value.value, str):  # a docstring
            docs.update(range(node.lineno, node.end_lineno + 1))
    lines = set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type not in NOT_CODE:
            lines.update(range(token.start[0], token.end[0] + 1))
    return lines - docs


def library_lines(source: str) -> set[int]:
    """The code lines of each top-level statement that uses a name from a library."""
    tree, names, found = ast.parse(source), set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(THEIRS):
            names.update(a.asname or a.name for a in node.names)
        elif isinstance(node, ast.Import):
            ours = [a for a in node.names if a.name.startswith(THEIRS)]
            names.update((a.asname or a.name).split(".")[0] for a in ours)
    for node in tree.body:
        parts = list(ast.walk(node))
        used = {n.id for n in parts if isinstance(n, ast.Name)}
        used |= {
            a.asname or a.name
            for n in parts
            if isinstance(n, (ast.Import, ast.ImportFrom))
            for a in n.names
        }
        if used & names:
            first = min(
                [node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))]
            )
            found.update(range(first, node.end_lineno + 1))
    return found & code_lines(source)


def reached_from(module: str) -> list[Path]:
    """This module and everything in the package that it imports, and so on."""
    todo, seen = [module], set()
    while todo:
        name = todo.pop()
        path = ROOT / (name.replace(".", "/") + ".py")
        if name in seen or not path.exists():
            continue
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "atlas"
            ):
                todo.append(node.module)
                todo += [f"{node.module}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Import):
                todo += [a.name for a in node.names if a.name.startswith("atlas")]
    return sorted(ROOT / (name.replace(".", "/") + ".py") for name in seen)


def main(args: list[str]) -> None:
    paths = reached_from("atlas.door") if args == ["--atlas"] else map(Path, args)
    total = theirs = 0
    for path in paths:
        source = path.read_text(encoding="utf8")
        n, used = len(code_lines(source)), len(library_lines(source))
        total, theirs = total + n, theirs + used
        print(f"{n:6} {used:6}  {path.name}")
    print(f"{total:6} {theirs:6}  in all, and in statements that use the libraries")


if __name__ == "__main__":
    main(sys.argv[1:])
