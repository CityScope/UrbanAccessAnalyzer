# Contributing to UrbanAccessAnalyzer

## 1. What goes here

| In | Out |
|---|---|
| street networks from OSM, routing, isochrones, access to points of interest, centrality, access against population | GTFS and transit scores, census loaders (pyCensus), generic H3 (geohierarchy), OSM reading (pygeofeatures), generic maps (fancymaps) |

```
geohierarchy < pygeofeatures | fancymaps < pyCensus | pyGTFSHandler < UrbanAccessAnalyzer < transitLOS < TransitLOSStudies
```

* Never import upward or sideways.
* Shared code goes in the lowest layer that needs it; search the lower layers before writing it.
* Check `pyproject.toml` before adding a dependency.

## 2. Structure

| Folder or file | What |
|---|---|
| `UrbanAccessAnalyzer/api.py` | `AreaOfInterest`, `StreetNetwork`, `PointsOfInterest`, `AccessibilityAnalyzer` |
| `osm_io.py` | street networks and their profiles |
| `graph_ops.py` | crop, connect, simplify, snap |
| `routing.py`, `csr_network.py` | shortest paths, compact network |
| `isochrones/` | distance matrix, node and edge access |
| `grading.py`, `scoring.py` | scores of several POI types |
| `centrality.py` | street centrality (numba) |
| `population.py` | service offered against population |
| `h3_ops.py`, `geometry_ops.py`, `raster_ops.py`, `geometry_levels.py` | geometry helpers |
| `tests/` | pytest |
| `examples/` | notebooks (default area: Cambridge, MA); git keeps them without outputs |
| `docs/` | guides, theory, `gen_api.py` (API pages) |
| `tools/check_large_files.py` | large-file check |
| `tools/docs_outputs.py` | outputs of the notebooks and result pages, kept in the release `docs-outputs` |
| `.github/workflows/` | `docs.yml` (Pages from `main`), `large_files.yml` |

## 3. Set up and test

```bash
uv sync --extra dev --extra centrality
uv run pytest
uv run --no-project --with-requirements docs/requirements.txt mkdocs build --strict
python3 tools/check_large_files.py --untracked   # over 10 MB refused once, over 49 MB always
python3 tools/check_large_files.py --install     # as git pre-commit hook
```

* Test data: `tests/fixtures/sample.osm.pbf`. No Overpass or other query server.

## 4. Standards

### Only in this package

- `api.py` is the class interface over the function modules: new computation goes in one of those.
- Graph tables are Polars with WKB geometry; lengths in metres.
- No Overpass or other query server: read the `.osm.pbf`.

<!-- shared standards: the same text in every repository -->

### Organising modules

- One folder per topic, one purpose per file. A name says what is inside: `h3_convolution.py`, not `helpers2.py`.
- Folders inside a package are layers too: general modules never import the specific ones, and no two modules import each other.
- `__init__.py` is the facade: a docstring that lists the modules, the public imports and `__all__`. No logic.
- Public functions first in the file, private helpers (`_name`) next to the function that uses them. Another module never imports a `_name`: make it public or move it.
- Keep apart: reading and downloading, computing, drawing, writing. Computing functions take tables and return tables.
- Country, city or source differences are data (a schema, a table, a settings object), not `if country == ...` in general code.
- A file near 1,000 lines becomes a folder with one file per topic and the same public names.
- New module: code file, its line in the facade, its test file, its docs. Then its row in *Structure* above.

### Code

| Topic | Practice |
|---|---|
| Size | files under about 1,000 lines, functions under about 100; a function does one thing |
| Names | full words in `snake_case`, classes in `CamelCase`, constants in `UPPER_CASE`; the unit at the end: `radius_m`, `headway_min`, `area_km2` |
| Types | on every argument and return value |
| Arguments | explicit, with safe defaults; more than about 6: a dataclass; never a mutable default |
| State | no global that changes; no environment variable, file or network read at import |
| Errors | fail early with a message that names the value and what was expected; never `except: pass`; catch only the error you expect |
| Missing data | absent or null, never 0 and never invented |
| Tables | Polars first, lazy or by columns; pandas only where a library needs it (GeoDataFrames); no Python loop over rows |
| Geometry | the coordinate system is explicit; distances and areas in a metric one, never in degrees |
| Buffers on cells | convolution on H3 (`geohierarchy.h3_convolution`), not geometric buffers |
| Speed | measure before optimising; GPU and compiled code optional, with a CPU path that gives the same numbers |
| Memory | process by chunks; write a table to a temporary name and rename it, so an interrupted run leaves no broken file |
| Randomness | a fixed seed as an argument |
| Messages | `logging` or `warnings` in library code; `print` only in scripts |
| Reuse | search this package and the ones below first; one implementation of each thing |
| Refactors | same results before and after; change every caller, leave no alias, wrapper or commented-out code |
| Paths and cache | `pathlib`; cache folder from an argument, an environment variable or a temporary folder; nothing hard-coded |
| Web | at least 0.5 s between calls, cached, with retries; stop when a site refuses |
| Dependencies | in `pyproject.toml`, heavy or rare ones as an extra imported inside the function; `uv.lock` updated |

Check: `uvx ruff check --select E9,F <changed files>` gives no new error.

### Docstrings and comments

Every module, class and public function has a Google docstring; private ones, one line.

```python
def walk_time(distance_m: float, speed_kmh: float = 5.0) -> float:
    """Minutes to walk a distance.

    Args:
        distance_m: Distance along the street, in metres.
        speed_kmh: Walking speed, in km/h.

    Returns:
        Time in minutes.

    Raises:
        ValueError: ``speed_kmh`` is not positive.
    """
    if speed_kmh <= 0:
        raise ValueError(f"speed_kmh must be positive, got {speed_kmh}")
    return 60 * distance_m / (1000 * speed_kmh)
```

- First line: what it does, in one sentence. Then only what the name and the types do not say: units, columns of a table, files written, a method's reference.
- For tables: the required columns and the ones returned.
- Comments give the reason for something unexpected. No dates, authors, history, or repetition of the code.

### Files

| Kind | Where |
|---|---|
| code, docs, small settings, small test data | tracked |
| downloads | the cache, never the repository |
| results, maps, figures, logs | untracked output folders |
| keys, passwords, server names, local paths | never, not even in a notebook output |
| private notes | `*.local.md`, ignored by git |

UTF-8, LF line ends, lower-case names without spaces. Over 10 MB a commit is refused once, over 49 MB always.

### Documentation

Markdown in `docs/`, built with Material for MkDocs.

| Page | Content |
|---|---|
| `README.md` | one line of purpose, install, table of Colab examples, link to the docs |
| `docs/index.md` | what the package is for, where to start |
| `docs/getting-started/` | installation, first result in a few lines |
| `docs/guide/` | how to do one thing per page, with code that runs |
| `docs/theory/` | formulas, meaning of each symbol, assumptions, defaults, references (`references.md`) |
| API reference | written by `docs/gen_api.py` from the docstrings; never by hand |
| `examples/*.ipynb` | Colab badge, install cell, **Area**, **Parameters**, one short text per step with its table or plot, map, download; runs by default in Cambridge, Massachusetts; run it before the upload of its outputs |

Git keeps the notebooks without outputs; the outputs and result pages are in the release `docs-outputs`, which the docs are built from.

```bash
uv tool install nbstripout && nbstripout --install   # once per clone: outputs stay on your disk, not in git
python3 tools/docs_outputs.py fetch                  # outputs of the release, to build the docs
python3 tools/docs_outputs.py upload                 # after running a notebook (needs `gh auth login`), before the push
```

A new page goes in `nav` of `mkdocs.yml`.

- Plain words, short sentences, tables, one idea per line. What it does now, not how it came to be. No praise, no repetition.
- A change of behaviour, argument or column changes its docs in the same pull request.
- Every link, path and command in the docs has been tried. `mkdocs build --strict` passes without warnings.

### Tests

- One `tests/test_<module>.py` per module, on small synthetic data whose right answer you can work out by hand.
- No network and no untracked file. A test that needs the network is marked and skipped by default.
- A bug fix comes with the test that failed before it. Test the edges: empty table, one row, nulls, border of the area.
- Slow tests are split so that they can run in parallel. A skipped test says why.

### Git

- Branch from `main`, one subject per pull request, a title that says what changes for the user.
- Do not mix a refactor with a change of results.

<!-- end of the shared standards -->

## 5. How to add things

### A street or graph step

* A function `(nodes, edges, ...) -> (nodes, edges)` in `graph_ops.py`, as `crop_by_aoi` or `simplify`.
* A network profile: `NETWORK_PROFILES` in `osm_io.py`.
* Expose it as a `StreetNetwork` method in `api.py`; test in `tests/test_graph_ops_routing.py` or `tests/test_graph_ops_connectivity.py`.

### An isochrone or access measure

* Searches: reuse `routing.multi_source_distances`.
* Distance steps: `isochrones/distance_matrix.py`; nodes: `node_access.py`; edges: `edge_access.py`.
* Large areas must work chunked (`compute_node_access_chunked`) with the same result: test in `tests/test_isochrones_chunked.py`.
* A network-wide measure: own module (as `centrality.py`), method in `api.py`, H3 output.

### A point-of-interest source

In pygeofeatures (`poi/worldwide/osm.py`); the function name is the `kind` of `PointsOfInterest.from_osm`.

* Add the name to the `from_osm` docstring.
* One-off queries need no code: `pygeofeatures.poi.tag_query(key, value)`, or `grading.query_from_file(path)`.
* A non-OSM national source belongs in pyCensus.

A new module gets an API page by itself; list it under a topic in `mkdocs.yml` (`extra.api`).

## 6. Checklist before a pull request

- [ ] Code is in the lowest layer that needs it; no duplicate.
- [ ] `uv run pytest` passes and a test covers the change.
- [ ] Docstrings and docs updated; strict docs build passes.
- [ ] Chunked and unchunked results match.
- [ ] A refactor gives the same results before and after.
- [ ] Large-file check passes; nothing private in `git status`.
