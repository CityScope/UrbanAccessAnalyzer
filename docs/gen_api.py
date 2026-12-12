"""Generate the API reference pages at build time (one page per module of the package) for mkdocs-gen-files."""
from pathlib import Path

import mkdocs_gen_files

PACKAGE = "UrbanAccessAnalyzer"
ROOT = Path(__file__).resolve().parent.parent / "."
SKIP_VIEWS = False   # topic views are thin wrappers listed in the figures, not documented one by one

nav = mkdocs_gen_files.Nav()
views = set()
if SKIP_VIEWS:
    views = {p.parent for p in (ROOT / PACKAGE).rglob("__init__.py") if "make_view(" in p.read_text(errors="ignore")}

for path in sorted((ROOT / PACKAGE).rglob("*.py")):
    rel = path.relative_to(ROOT).with_suffix("")
    parts = tuple(rel.parts)
    if any(p.startswith("_") and p != "__init__" for p in parts) or any(v in path.parents for v in views):
        continue
    if parts[-1] == "__init__":
        parts = parts[:-1]
        doc = Path("api", *parts, "index.md")
    else:
        doc = Path("api", *parts).with_suffix(".md")
    nav[parts] = doc.relative_to("api").as_posix()
    with mkdocs_gen_files.open(doc, "w") as f:
        f.write(f"# `{'.'.join(parts)}`\n\n::: {'.'.join(parts)}\n")
    mkdocs_gen_files.set_edit_path(doc, path.relative_to(ROOT.parent))

with mkdocs_gen_files.open("api/SUMMARY.md", "w") as f:
    f.writelines(nav.build_literate_nav())
