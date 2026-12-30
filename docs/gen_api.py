"""Build the API pages for mkdocs-gen-files: one page per module, grouped by topic, and an index.

Settings are ``extra.api`` of ``mkdocs.yml``: ``package``, ``src``, ``topics`` (title to list of subpackage or module
names), and optionally ``skip_views``, ``frontend`` and ``frontend_text``.
"""
import ast
import re
from pathlib import Path

import mkdocs_gen_files

CONFIG = mkdocs_gen_files.config["extra"]["api"]
PACKAGE = CONFIG["package"]
REPO = Path(mkdocs_gen_files.config["config_file_path"]).parent
ROOT = REPO / CONFIG.get("src", "src")


def summary(path: Path) -> str:
    """First line of the module docstring."""
    doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
    line = re.sub(r":\w+:(?=`)", "", doc.strip().split("\n")[0]).rstrip(":")
    return line.replace("|", "\\|")


def find_modules() -> dict:
    """Public modules of the package: ``{dotted parts: source file}``."""
    views = set()
    if CONFIG.get("skip_views"):   # topic views are thin wrappers, not documented one by one
        views = {p.parent for p in (ROOT / PACKAGE).rglob("__init__.py") if "make_view(" in p.read_text(errors="ignore")}
    modules = {}
    for path in sorted((ROOT / PACKAGE).rglob("*.py")):
        parts = path.relative_to(ROOT).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if any(p.startswith("_") for p in parts) or any(v in path.parents for v in views):
            continue
        modules[parts] = path
    return modules


def page_of(parts: tuple, path: Path) -> str:
    """Page of a module, relative to ``api/``."""
    return "/".join(parts) + ("/index.md" if path.name == "__init__.py" else ".md")


def topic_of(parts: tuple) -> str:
    """Topic of a module."""
    name = parts[1] if len(parts) > 1 else PACKAGE
    return next((title for title, names in CONFIG["topics"].items() if name in names), "Other")


modules = find_modules()
groups = {title: [] for title in [*CONFIG["topics"], "Other"]}
for parts, path in modules.items():
    doc = f"api/{page_of(parts, path)}"
    with mkdocs_gen_files.open(doc, "w") as f:
        f.write(f"# `{'.'.join(parts)}`\n\n::: {'.'.join(parts)}\n")
    mkdocs_gen_files.set_edit_path(doc, path.relative_to(REPO))
    groups[topic_of(parts)].append(parts)

index = [f"# API reference\n\nImport names of `{PACKAGE}`.\n"]
nav = ["* [Overview](index.md)\n"]
for title, members in groups.items():
    if not members:
        continue
    index.append(f"\n## {title}\n\n| Module | What |\n|---|---|\n")
    nav.append(f"* {title}\n")
    for parts in members:
        page = page_of(parts, modules[parts])
        name = ".".join(parts[1:]) or parts[0]
        nav.append(f"    * [{name}]({page})\n")
        if len(parts) <= 3:
            index.append(f"| [`{name}`]({page}) | {summary(modules[parts])} |\n")

with mkdocs_gen_files.open("api/index.md", "w") as f:
    f.write("".join(index))
with mkdocs_gen_files.open("api/SUMMARY.md", "w") as f:
    f.write("".join(nav))

if CONFIG.get("frontend"):   # one page with the header comment of each browser file
    with mkdocs_gen_files.open("browser.md", "w") as f:
        f.write(f"# Browser API\n\n{CONFIG.get('frontend_text', '')}\n\n")
        for path in sorted((REPO / CONFIG["frontend"]).glob("*.js")):
            head = path.read_text(encoding="utf-8").split("*/")[0].replace("/*", "")
            f.write(f"## `{path.name}`\n\n{' '.join(head.split())}\n\n")
