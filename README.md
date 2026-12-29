# UrbanAccessAnalyzer

Street networks and access to points of interest.

```bash
pip install "urbanaccessanalyzer @ git+https://github.com/CityScope/UrbanAccessAnalyzer.git"
```

## Try it

Nothing to install: each notebook installs the package and downloads its data on Google Colab.

| Notebook | |
|---|---|
| Walkability | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CityScope/UrbanAccessAnalyzer/blob/main/examples/walkability.ipynb) |
| Access to parks | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CityScope/UrbanAccessAnalyzer/blob/main/examples/access_to_parks.ipynb) |
| Access to schools: walk, cycle or drive | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CityScope/UrbanAccessAnalyzer/blob/main/examples/access_to_schools.ipynb) |

Documentation and API reference: https://cityscope.github.io/UrbanAccessAnalyzer/

---

Build street networks from OpenStreetMap data and compute multi-tier
accessibility (isochrone-style access scores) to points of interest —
schools, transit stops, green space, groceries, or any other OSM feature —
per street edge, node, or aggregated to H3 hexagons.

The pipeline: an **AreaOfInterest** (geocoded or loaded from file) defines
the study area; a **StreetNetwork** is cropped and built from a local or
Geofabrik-downloaded `.osm.pbf` for a given profile (`walk`, `bike`,
`drive`, `all`, ...), with connectivity/simplification handled internally
(Polars + `scipy.sparse.csgraph`); **PointsOfInterest** are read
from the same file or supplied directly; and an **AccessibilityAnalyzer** computes
per-edge/per-node access scores across configurable distance tiers, either
whole-network or in memory-bounded H3-chunked passes for large areas.

## Install

```bash
pip install -e .

# optional extras
pip install -e ".[plot]"       # matplotlib/folium/ipyleaflet mapping helpers
pip install -e ".[census]"     # WorldPop/country-level population data (pycensus)
pip install -e ".[geohierarchy]"  # aggregating street edges onto H3/other polygon layers
pip install -e ".[centrality]"  # street-network centrality per node and H3 cell (numba)
pip install -e ".[dev]"        # pre-commit, pytest, black, ruff
```

Requires Python >= 3.11. This project uses [uv](https://docs.astral.sh/uv/)
for dependency locking (`uv.lock`); `uv sync` works as an alternative to the
`pip install` commands above.

## Basic usage

```python
from UrbanAccessAnalyzer import (
    AreaOfInterest,
    StreetNetwork,
    PointsOfInterest,
    AccessibilityAnalyzer,
)

aoi = AreaOfInterest.from_name("Cambridge, MA", buffer=500)

network = StreetNetwork.from_pbf(
    "massachusetts.osm.pbf",   # downloaded from Geofabrik if missing
    aoi=aoi,
    network_type="walk",
    simplify_distance=30.0,
)

points = PointsOfInterest.from_osm("schools", aoi.gdf)

analyzer = AccessibilityAnalyzer(network, points)
node_access, edge_access = analyzer.run(distance_matrix=[400, 800, 1200])

access_gdf = analyzer.to_gdf(edge_access)   # scored street-edges GeoDataFrame
access_h3 = analyzer.to_h3(resolution=9)    # aggregated to H3 hexagons
```

Street-network centrality (local betweenness, harmonic closeness and street length within a radius, weighted by street length so networks of different size or
detail compare; the value of an H3 cell is its best node):

```python
cent = network.centrality_h3(resolution=10, radii=(1000.0, 3000.0), measures=("betweenness", "harmonic", "length"))   # polars: h3_cell, betweenness_1000m, ..., edge_distance_m
```

```python
dens = network.street_density_h3(resolution=10)   # polars: h3_cell, street_density (km of street per km2), intersection_density (nodes with >= 3 edges per km2), area_m2
```

Resample the cells to larger units with the population-weighted mean. The searches are compiled with numba and run in parallel
(`UrbanAccessAnalyzer.centrality`).

For a one-call convenience wrapper around the same pipeline, see
`UrbanAccessAnalyzer.api.compute_accessibility`. See `examples/` for full
notebooks (walkability, access to parks, access to schools).

## Tests

```bash
pytest
```

Test fixtures use a small bundled `.osm.pbf` sample (`tests/fixtures/`); no
network access or API keys are required to run the test suite.

## Large files

A pre-commit hook (`tools/check_large_files.py`, installed with `python3 tools/check_large_files.py --install`) refuses a commit with a file over 10 MB once: run the same commit again to keep it. Files over 49 MB are never committed.

## Local files

This repository is public. API keys (`api_keys.json`, `.env`), notes about a particular machine or its processes (hosting, uploads,
local paths) and upload scripts are never committed: keep notes as `*.local.md` or under `local/`, which `.gitignore` excludes.

Licence: [EUPL-1.2](LICENSE)
