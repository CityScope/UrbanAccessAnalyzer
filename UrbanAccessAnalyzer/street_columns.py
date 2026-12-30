"""Street-network centrality of H3 cells under the column names of ``pycensus`` (``census/global_schema.json``).

``streetBetweenness``, ``streetHarmonicCloseness``, ``streetLength`` (metres) and ``nNodes`` (nodes with at least 3 edges) at 1 and 3 km, betweenness also at
10 km (sampled sources), and ``*_per_km2_radius_<r>km``: the counts per km2 of the circle. Weighted by street length. A cell holds the value of its best street
node; a coarser unit is the population-weighted mean of its cells. Measures: `UrbanAccessAnalyzer.centrality`. Needs the extra ``centrality``::

    cols = street_centrality(network, cells)
    h3_table = h3_table.merge(cols, left_on="h3", right_on="h3_cell")
"""
from __future__ import annotations
from typing import Any

import math
from pathlib import Path
from typing import Optional, Sequence, Union

import pandas as pd

#: global column name -> (measure, radius in metres)
COLUMNS = {
    "streetBetweenness1km": ("betweenness", 1000.0),
    "streetHarmonicCloseness1km": ("harmonic", 1000.0),
    "streetLength1km": ("length", 1000.0),
    "streetBetweenness3km": ("betweenness", 3000.0),
    "streetHarmonicCloseness3km": ("harmonic", 3000.0),
    "streetLength3km": ("length", 3000.0),
    "streetBetweenness10km": ("betweenness", 10000.0),
    "nNodes1km": ("nodes", 1000.0),
    "nNodes3km": ("nodes", 3000.0),
}

#: radii (m) from which betweenness is estimated with this many random source nodes (an exact search at a metro-area radius is slow)
SAMPLED = {10000.0: 10000}

#: derived column -> (column it divides, radius in metres): the value per km2 of the circle of the radius
PER_KM2 = {
    "streetLength_per_km2_radius_1km": ("streetLength1km", 1000.0),
    "streetLength_per_km2_radius_3km": ("streetLength3km", 3000.0),
    "nNodes_per_km2_radius_1km": ("nNodes1km", 1000.0),
    "nNodes_per_km2_radius_3km": ("nNodes3km", 3000.0),
}


def street_centrality(
    network: Any,
    cells: Optional[Sequence[str]] = None,
    resolution: int = 10,
    columns: Sequence[str] = tuple(COLUMNS) + tuple(PER_KM2),
    sample: Optional[int] = None,
    fill_m: float = 100.0,
) -> pd.DataFrame:
    """The street-network centrality columns for H3 cells.

    Args:
        network: A ``StreetNetwork``, or the path of a folder saved with ``StreetNetwork.save``.
        cells: H3 cell ids (strings) to give values to; ``None`` gives every cell that holds a street node.
        resolution: H3 resolution of the cells (used when ``cells`` is None).
        columns: Which global columns to compute (default all eleven); a radius is searched once for all its measures.
        sample: Searches from this many random nodes only (estimate of betweenness; harmonic closeness is then only known at the searched nodes).
        fill_m: A cell with no node takes the nearest node's value within this distance in metres (0 turns it off).

    Returns:
        A table with ``h3_cell`` and the requested columns (NaN where a cell has no street node in reach).

    Raises:
        ValueError: Unknown column name.
    """
    from UrbanAccessAnalyzer import StreetNetwork

    bad = [c for c in columns if c not in COLUMNS and c not in PER_KM2]
    if bad:
        raise ValueError(f"unknown centrality columns {bad}; use {list(COLUMNS) + list(PER_KM2)}")
    columns = list(columns)
    base = list(dict.fromkeys([c for c in columns if c in COLUMNS] + [PER_KM2[c][0] for c in columns if c in PER_KM2]))
    net = StreetNetwork.load(str(network)) if isinstance(network, (str, Path)) else network
    out = None
    for radius in sorted({COLUMNS[c][1] for c in base}):
        measures = sorted({COLUMNS[c][0] for c in base if COLUMNS[c][1] == radius})
        df = net.centrality_h3(resolution=resolution, radii=(radius,), measures=measures, cells=cells, sample=sample if sample is not None else SAMPLED.get(radius), fill_m=fill_m).to_pandas()
        df = df.rename(columns={f"{COLUMNS[c][0]}_{radius:g}m": c for c in base if COLUMNS[c][1] == radius})
        out = df if out is None else out.merge(df, on="h3_cell", how="outer")
    for c in columns:
        if c in PER_KM2:
            src, radius = PER_KM2[c]
            out[c] = out[src] / 1000.0 ** (1 if c.startswith("streetLength") else 0) / (math.pi * (radius / 1000.0) ** 2)   # km of street (or nodes) per km2
    return out[["h3_cell"] + columns]
