#!/usr/bin/env python3
"""Outputs of the example notebooks, kept in the GitHub release ``docs-outputs`` and not in git.

Git stores the notebooks without outputs (``nbstripout`` filter, see ``.gitattributes``). The executed notebooks and the
result pages are one file of the release, replaced at every upload, and the docs are built from it.

Usage:
    python tools/docs_outputs.py upload           # put the local outputs in the release (needs `gh auth login`)
    python tools/docs_outputs.py fetch            # fill the notebooks without outputs and write the missing pages
    python tools/docs_outputs.py fetch --force    # the same, replacing the local outputs and pages
    python tools/docs_outputs.py check            # fail if git holds a notebook with outputs
"""
from __future__ import annotations

import fnmatch
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = "docs-outputs"
ASSET = "docs_outputs.tar.gz"
NOTEBOOKS = "examples/*.ipynb"
PAGES = ("examples/*_result.html", "docs/examples/*_result.html", "docs/figures/*.html")


def git(*args: str) -> str:
    """Run a git command in this repository and return its standard output."""
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True, encoding="utf-8").stdout


def repository() -> str:
    """``owner/name`` on GitHub, from the Actions variable or the remote ``origin``."""
    return os.environ.get("GITHUB_REPOSITORY") or "/".join(re.split(r"[:/]", git("remote", "get-url", "origin").strip().removesuffix(".git"))[-2:])


def files() -> list[Path]:
    """Local notebooks and result pages (``docs/examples`` may be a link to ``examples``: each file once)."""
    found = {p.resolve(): p for pattern in (*PAGES, NOTEBOOKS) for p in sorted(ROOT.glob(pattern)) if not p.is_symlink()}
    return sorted(p.relative_to(ROOT) for p in found)


def has_outputs(notebook: dict) -> bool:
    """Whether any code cell holds an output."""
    return any(c.get("outputs") for c in notebook["cells"])


def source(cell: dict) -> str:
    """Text of a cell, stored as a string or as a list of lines."""
    s = cell.get("source", "")
    return s if isinstance(s, str) else "".join(s)


def fill(notebook: dict, executed: dict, force: bool = False) -> list[int]:
    """Copy the outputs of the executed notebook into the code cells with the same source, in place.

    Args:
        notebook: Notebook to fill.
        executed: Notebook with outputs.
        force: Replace outputs that are already there.

    Returns:
        Positions of the code cells whose source is not in the executed notebook.
    """
    done: dict[str, list[dict]] = {}
    for c in executed["cells"]:
        if c["cell_type"] == "code":
            done.setdefault(source(c), []).append(c)
    changed = []
    for i, c in enumerate(notebook["cells"]):
        if c["cell_type"] != "code":
            continue
        same = done.get(source(c))
        if not same:
            changed += [i] if source(c).strip() else []
            continue
        run = same.pop(0)
        if force or not c.get("outputs"):
            c["outputs"], c["execution_count"] = run.get("outputs", []), run.get("execution_count")
    widgets = executed.get("metadata", {}).get("widgets")
    if widgets:
        notebook.setdefault("metadata", {}).setdefault("widgets", widgets)
    return changed


def upload() -> None:
    """Replace the file of the release with the local outputs; the release is made the first time."""
    paths = files()
    empty = [str(p) for p in paths if p.suffix == ".ipynb" and not has_outputs(json.loads((ROOT / p).read_text(encoding="utf-8")))]
    if empty:
        sys.exit(f"without outputs, run them first: {', '.join(empty)}")
    repo = repository()
    with tempfile.TemporaryDirectory() as folder:
        archive = Path(folder) / ASSET
        with tarfile.open(archive, "w:gz") as tar:
            for p in paths:
                info = tarfile.TarInfo(p.as_posix())
                data = (ROOT / p).read_bytes()
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        if subprocess.run(["gh", "release", "view", TAG, "-R", repo], capture_output=True).returncode:
            subprocess.run(["gh", "release", "create", TAG, "-R", repo, "--latest=false", "--title", "Outputs of the example notebooks",
                            "--notes", "Read by the docs workflow. Replaced at every update."], check=True)
        subprocess.run(["gh", "release", "upload", TAG, str(archive), "-R", repo, "--clobber"], check=True)
        print(f"{repo}: {len(paths)} files, {archive.stat().st_size / 1e6:.1f} MB uploaded")


def restore(archive: bytes, force: bool = False) -> None:
    """Write the pages of the archive and fill the notebooks with its outputs.

    Args:
        archive: Content of the release file.
        force: Replace local outputs and pages.
    """
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar:
            name, target = member.name, ROOT / member.name
            if not member.isfile() or ".." in Path(name).parts or not any(fnmatch.fnmatch(name, p) for p in (*PAGES, NOTEBOOKS)):
                continue
            data = tar.extractfile(member).read()
            if name.endswith(".html"):
                if force or not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
            elif target.exists():
                notebook = json.loads(target.read_text(encoding="utf-8"))
                changed = fill(notebook, json.loads(data), force)
                target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
                if changed:
                    print(f"{name}: cells {changed} changed since the last upload, shown without output")


def fetch(force: bool = False) -> None:
    """Download the file of the release and restore it."""
    url = f"https://github.com/{repository()}/releases/download/{TAG}/{ASSET}"
    try:
        with urllib.request.urlopen(url, timeout=120) as answer:
            data = answer.read()
    except urllib.error.HTTPError as error:
        sys.exit(f"{url}: {error}. Upload it with `python tools/docs_outputs.py upload`.")
    restore(data, force)


def check() -> None:
    """Exit with an error if a notebook in the index of git holds outputs."""
    bad = []
    for line in git("ls-files", "-s", "--", "*.ipynb").splitlines():
        info, path = line.split("\t", 1)
        mode, blob, _ = info.split()
        if mode != "120000" and has_outputs(json.loads(git("cat-file", "blob", blob))):
            bad.append(path)
    if bad:
        sys.exit(f"notebooks with outputs in git: {', '.join(bad)}. Run `nbstripout --install`, then `git add --renormalize` on them.")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "fetch":
        fetch("--force" in sys.argv)
    elif command in ("upload", "check"):
        {"upload": upload, "check": check}[command]()
    else:
        sys.exit(__doc__)
