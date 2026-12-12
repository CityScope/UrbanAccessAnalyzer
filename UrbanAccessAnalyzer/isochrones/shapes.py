"""Isochrone shapes as graphs and buffers."""
from __future__ import annotations

from typing import Optional, Sequence, Union
import numpy as np
import polars as pl
import shapely
from tqdm import tqdm
from .. import graph_ops

from .distance_matrix import (
    distance_matrix_to_processing_order,
)
from .edge_access import (
    _densify_node_access,
    exact_edge_access,
)
from .node_access import (
    _numeric_access_scores,
    compute_node_access,
    compute_node_access_chunked,
)




def graph(
    nodes: pl.DataFrame,
    edges: pl.DataFrame,
    points: pl.DataFrame,
    distance_matrix: Union[pl.DataFrame, Sequence[float]],
    poi_score_col: Optional[str] = None,
    access_score_values: Optional[Sequence] = None,
    min_edge_length: float = 0.0,
    max_dist: Optional[float] = None,
    undirected: bool = True,
    verbose: bool = True,
    unreached_access_score: Optional[float] = 0.0,
    chunk_h3_resolution: Optional[int] = None,
    chunk_buffer_m: float = 1000.0,
    crs: Optional[str] = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Compute a full multi-tier access-score isochrone over a street graph.

    Args:
        nodes: Projected node table (``node_id, x, y``).
        edges: Projected directed edge table (``u, v, length_m,
            geometry_wkb``).
        points: POI table with a ``geometry`` (shapely Point array) column
            (or an already-present ``node_id`` column if points are
            pre-snapped) and, optionally, a score column.
        distance_matrix: See :func:`distance_matrix_to_processing_order`.
        poi_score_col: Column in ``points`` with per-POI scores.
        access_score_values: Explicit access-score labels (see
            :func:`distance_matrix_to_processing_order`).
        min_edge_length: Minimum edge/sub-segment length used both when
            snapping points (:func:`UrbanAccessAnalyzer.graph_ops.snap_points`)
            and when splitting edges at tier boundaries.
        max_dist: Maximum snap distance for points onto the graph.
        undirected: Whether to ignore one-way restrictions during the search.
        verbose: Print per-tier progress.
        unreached_access_score: Score for network the isochrones never reach.
            Defaults to ``0.0``, which makes *both* returned tables dense over
            the whole input network: every node gets a row and every edge is
            represented in full, with ``access_score = 0`` where there is no
            access rather than the row being absent/``null``. ``remaining_dist``
            is a distance, not a "0 means nothing" score, so it deliberately
            stays ``null`` for unreached nodes. Pass ``None`` for the old
            sparse behaviour; ignored for categorical access scores.
        chunk_h3_resolution: If set, runs the memory-bounded
            :func:`compute_node_access_chunked` instead of
            :func:`compute_node_access` -- opt-in, additive path; ``None``
            (default) is the original, unaffected behavior. See that
            function's docstring for the H3-chunked isochrone strategy.
            Requires ``crs`` to also be given.
        chunk_buffer_m: Forwarded to :func:`compute_node_access_chunked` as
            ``buffer_m`` when ``chunk_h3_resolution`` is set. Default 1000m
            -- must be >= the largest distance in ``distance_matrix`` or
            results near chunk edges will be truncated (see that function's
            docstring).
        crs: Projected CRS of ``nodes``/``edges``, required (and only used)
            when ``chunk_h3_resolution`` is set.

    Returns:
        Tuple ``(node_access, edge_access)`` — see
        :func:`compute_node_access` and :func:`exact_edge_access`.
    """
    if "node_id" not in points.columns:
        point_geoms = shapely.from_wkb(points["geometry"].to_numpy()) if points["geometry"].dtype == pl.Binary else points["geometry"].to_numpy()
        nodes, edges, snapped_ids = graph_ops.snap_points(nodes, edges, point_geoms, max_dist=max_dist, min_edge_length=min_edge_length or 1.0)
        points = points.with_columns(pl.Series("node_id", snapped_ids))

    process_order = distance_matrix_to_processing_order(distance_matrix, access_score_values)
    if chunk_h3_resolution is not None:
        if crs is None:
            raise ValueError("isochrones.graph: crs is required when chunk_h3_resolution is set")
        node_access, tier_tables = compute_node_access_chunked(
            nodes, edges, points, process_order, crs,
            poi_score_col=poi_score_col, undirected=undirected, verbose=verbose,
            chunk_h3_resolution=chunk_h3_resolution, buffer_m=chunk_buffer_m,
        )
    else:
        node_access, tier_tables = compute_node_access(nodes, edges, points, process_order, poi_score_col, undirected, verbose)
    edge_access = exact_edge_access(
        edges, process_order, tier_tables, min_edge_length, unreached_access_score=unreached_access_score
    )
    if unreached_access_score is not None and _numeric_access_scores(process_order):
        node_access = _densify_node_access(nodes, node_access, process_order, unreached_access_score)
    return node_access, edge_access


def buffers(
    poi: pl.DataFrame,
    distance_matrix: Union[pl.DataFrame, Sequence[float]],
    poi_score_col: Optional[str] = None,
    access_score_values: Optional[Sequence] = None,
    verbose: bool = True,
) -> pl.DataFrame:
    """Compute Euclidean (no street network) buffer-ring access-score zones.

    Args:
        poi: DataFrame with a WKB ``geometry`` column (projected CRS, meters)
            and, optionally, a score column.
        distance_matrix: See :func:`distance_matrix_to_processing_order`.
        poi_score_col: Column in ``poi`` with per-POI scores.
        access_score_values: Explicit access-score labels.

    Returns:
        Polars DataFrame with columns ``access_score, rank, geometry_wkb`` —
        one non-overlapping ring per tier, best tier's ring drawn first and
        subtracted from worse tiers so no area is double-counted.
    """
    if poi_score_col is None:
        poi = poi.with_columns(pl.lit(1.0).alias("__poi_score"))
        poi_score_col = "__poi_score"

    process_order = distance_matrix_to_processing_order(distance_matrix, access_score_values)
    geoms = shapely.from_wkb(poi["geometry"].to_numpy())
    scores = poi[poi_score_col].to_numpy()

    tier_geoms: dict[float, list] = {}
    order_rows = list(process_order.iter_rows(named=True))
    for row in tqdm(order_rows, desc="[isochrones] buffers", unit="tier", disable=not verbose, mininterval=1.0):
        score_group = row["poi_score"] if isinstance(row["poi_score"], list) else [row["poi_score"]]
        mask = np.isin(scores, score_group)
        if not mask.any():
            continue
        merged = shapely.unary_union(geoms[mask])
        tier_geoms.setdefault(row["access_score"], []).append(shapely.buffer(merged, row["distance"], quad_segs=4))

    tiers_ranked = process_order.select("access_score", "rank").unique().sort("rank")
    tier_values = tiers_ranked["access_score"].to_list()
    rows, covered = [], None
    for access_score in tqdm(tier_values, desc="[isochrones] buffer rings", unit="tier", disable=not verbose, mininterval=1.0):
        parts = tier_geoms.get(access_score)
        if not parts:
            continue
        geom = shapely.unary_union(parts)
        ring = geom if covered is None else shapely.difference(geom, covered)
        covered = geom if covered is None else shapely.unary_union([covered, geom])
        rows.append({"access_score": access_score, "geometry_wkb": shapely.to_wkb(ring)})

    return pl.DataFrame(rows)
