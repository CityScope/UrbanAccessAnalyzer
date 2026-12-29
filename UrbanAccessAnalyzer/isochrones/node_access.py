"""Access of every node to the points of interest."""
from __future__ import annotations

import multiprocessing as mp
import os
import warnings
from typing import Callable, Optional
import geopandas as gpd
import h3
import numpy as np
import polars as pl
import pyproj
import shapely
from tqdm import tqdm
from .. import graph_ops, routing

from .distance_matrix import (
    logger,
)




def compute_node_access(
    nodes: pl.DataFrame,
    edges: pl.DataFrame,
    points: pl.DataFrame,
    process_order: pl.DataFrame,
    poi_score_col: Optional[str] = None,
    undirected: bool = True,
    verbose: bool = True,
) -> tuple[pl.DataFrame, dict[float, pl.DataFrame]]:
    """Best access score every node reaches, one Dijkstra search per tier.

    Args:
        nodes: ``node_id`` at least.
        edges: ``u, v, length_m``.
        points: POIs with ``node_id`` (snapped) and ``poi_score_col``.
        process_order: Output of :func:`distance_matrix_to_processing_order`.
        poi_score_col: POI score column; None puts every POI in tier 1.0.
        undirected: Ignore edge direction.
        verbose: Progress bar.

    Returns:
        ``(node_access, tier_tables)``. ``node_access``: ``node_id,
        access_score, rank, remaining_dist`` for reached nodes only.
        ``tier_tables``: ``{access_score: node_id, remaining_dist}``.
    """
    if poi_score_col is None:
        points = points.with_columns(pl.lit(1.0).alias("__poi_score"))
        poi_score_col = "__poi_score"

    # The graph topology (nodes/edges) is identical across every tier -- only
    # the source-node set and radius change -- so the CSR adjacency matrix is
    # built exactly once here and reused for every tier's Dijkstra call,
    # instead of rebuilding it from scratch per tier (which used to dominate
    # runtime when there were many distinct tiers, e.g. from continuous POI
    # scores producing dozens of near-duplicate tiers).
    csr = routing.build_csr(edges, nodes)

    tier_tables: dict[float, pl.DataFrame] = {}
    rows = list(process_order.iter_rows(named=True))
    pbar = tqdm(
        rows,
        desc="[isochrones] node access",
        unit="tier",
        disable=not verbose,
        mininterval=1.0,
    )
    for row in pbar:
        score_group = row["poi_score"] if isinstance(row["poi_score"], list) else [row["poi_score"]]
        source_ids = (
            points.filter(pl.col(poi_score_col).is_in(score_group))["node_id"].drop_nulls().unique().to_list()
        )
        if not source_ids:
            continue
        pbar.set_description(
            f"[isochrones] tier access_score={row['access_score']} distance={row['distance']}"
        )
        logger.debug(
            "[isochrones] tier access_score=%s distance=%s n_sources=%s",
            row["access_score"], row["distance"], len(source_ids),
        )

        reach = routing.multi_source_distances(
            nodes, edges, source_ids, radius=row["distance"], directed=not undirected, csr=csr
        )
        if reach.is_empty():
            continue
        reach = reach.select("node_id", (row["distance"] - pl.col("dist")).alias("remaining_dist"))

        existing = tier_tables.get(row["access_score"])
        if existing is None:
            tier_tables[row["access_score"]] = reach
        else:
            tier_tables[row["access_score"]] = (
                pl.concat([existing, reach]).group_by("node_id").agg(pl.col("remaining_dist").max())
            )

    if not tier_tables:
        return pl.DataFrame(schema={"node_id": pl.Int64, "access_score": pl.Float64, "rank": pl.Int64, "remaining_dist": pl.Float64}), {}

    rank_by_score = process_order.select("access_score", "rank").unique().to_dict(as_series=False)
    rank_map = dict(zip(rank_by_score["access_score"], rank_by_score["rank"]))

    frames = [
        table.with_columns(pl.lit(score).alias("access_score"), pl.lit(rank_map[score]).alias("rank"))
        for score, table in tier_tables.items()
    ]
    stacked = pl.concat(frames, how="vertical").filter(pl.col("remaining_dist") > 0)
    return _best_row_per_node(stacked), tier_tables


def _best_row_per_node(rows: pl.DataFrame) -> pl.DataFrame:
    """Per node, the lowest rank and then the largest remaining distance."""
    return (
        rows.sort(["node_id", "rank", "remaining_dist"], descending=[False, False, True])
        .group_by("node_id", maintain_order=True)
        .first()
    )



_CHUNK_ARGS = None


def _chunk_init(args) -> None:
    global _CHUNK_ARGS
    _CHUNK_ARGS = args


def _chunk_worker(cell):
    return _chunk_task(cell, _CHUNK_ARGS)


def _chunk_task(cell, args):
    """One chunk: crop the graph to the cell + buffer, run the unchunked access search, keep the cell's own nodes."""
    nodes_tagged, edges, points, process_order, poi_score_col, undirected, crs, buffer_m = args
    transformer = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    boundary = h3.cell_to_boundary(cell)  # list[(lat, lon)]
    xs, ys = transformer.transform([lon for _, lon in boundary], [lat for lat, _ in boundary])
    buffered = shapely.buffer(shapely.Polygon(zip(xs, ys)), buffer_m)
    aoi = gpd.GeoSeries([buffered], crs=crs)

    sub_nodes, sub_edges = graph_ops.crop_by_aoi(nodes_tagged, edges, aoi)
    if sub_nodes.is_empty() or sub_edges.is_empty():
        return None, {}
    sub_points = points.filter(pl.col("node_id").is_in(sub_nodes["node_id"].implode()))
    if sub_points.is_empty():
        return None, {}
    chunk_access, chunk_tier_tables = compute_node_access(
        sub_nodes.drop("h3_chunk_cell"), sub_edges, sub_points, process_order,
        poi_score_col=poi_score_col, undirected=undirected, verbose=False,
    )
    if chunk_access.height:
        chunk_access = chunk_access.join(
            sub_nodes.select("node_id", "h3_chunk_cell").filter(pl.col("h3_chunk_cell") == cell),
            on="node_id", how="inner",
        )
    return chunk_access, chunk_tier_tables


def _run_chunks(cells: list, args: tuple, workers: int, collect: Callable, verbose: bool) -> None:
    """:func:`_chunk_task` on every cell, in process or in spawned workers."""
    bar = tqdm(total=len(cells), desc="[isochrones] chunk", unit="cell", disable=not verbose, mininterval=1.0)
    if workers == 1:
        for cell in cells:
            collect(_chunk_task(cell, args))
            bar.update(1)
    else:
        # Spawned (not forked) workers: polars' thread pool is not fork-safe. Each worker gets the
        # graph once, via the initializer, and runs polars single-threaded so workers don't oversubscribe.
        prev = os.environ.get("POLARS_MAX_THREADS")
        os.environ["POLARS_MAX_THREADS"] = "1"
        try:
            ctx = mp.get_context("spawn")
            with ctx.Pool(workers, initializer=_chunk_init, initargs=(args,)) as pool:
                for result in pool.imap_unordered(_chunk_worker, cells, chunksize=1):
                    collect(result)
                    bar.update(1)
        finally:
            if prev is None:
                os.environ.pop("POLARS_MAX_THREADS", None)
            else:
                os.environ["POLARS_MAX_THREADS"] = prev
    bar.close()


def compute_node_access_chunked(
    nodes: pl.DataFrame,
    edges: pl.DataFrame,
    points: pl.DataFrame,
    process_order: pl.DataFrame,
    crs: str,
    poi_score_col: Optional[str] = None,
    undirected: bool = True,
    verbose: bool = True,
    chunk_h3_resolution: int = 4,
    buffer_m: float = 1000.0,
    workers: Optional[int] = None,
) -> tuple[pl.DataFrame, dict[float, pl.DataFrame]]:
    """:func:`compute_node_access` on one H3 cell (plus buffer) at a time, to bound memory.

    Args:
        nodes: ``node_id, x, y``, projected.
        edges: ``u, v, length_m`` in the same CRS.
        points: See :func:`compute_node_access`.
        process_order: See :func:`compute_node_access`.
        crs: CRS of ``nodes``.
        poi_score_col: See :func:`compute_node_access`.
        undirected: See :func:`compute_node_access`.
        verbose: Progress bar over cells.
        chunk_h3_resolution: H3 resolution of the chunks.
        buffer_m: Halo around each cell; below the longest distance of
            ``process_order`` results near cell edges are too low (warned).
        workers: Processes; None reads ``UAA_CHUNK_WORKERS`` (default 1).

    Returns:
        As :func:`compute_node_access`, ``node_access`` also with
        ``h3_chunk_cell``, the cell of the node.
    """
    if process_order.height and buffer_m < float(process_order["distance"].max()):
        warnings.warn(
            f"compute_node_access_chunked: buffer_m={buffer_m} is smaller than "
            f"the largest isochrone tier distance in process_order "
            f"({float(process_order['distance'].max())}m). Nodes near a chunk "
            "boundary will have their isochrone search truncated at the "
            "buffer edge instead of reaching this tier's true radius -- this "
            "silently produces WRONG (under-reaching) access scores near "
            "chunk edges. Pass buffer_m >= process_order['distance'].max() "
            "unless this approximation is intentional.",
            stacklevel=2,
        )
    to_lonlat = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lons, lats = to_lonlat.transform(nodes["x"].to_numpy(), nodes["y"].to_numpy())
    own_cells = np.array([h3.latlng_to_cell(lat, lon, chunk_h3_resolution) for lat, lon in zip(lats, lons)])
    nodes_tagged = nodes.with_columns(pl.Series("h3_chunk_cell", own_cells))

    cells = sorted(set(own_cells.tolist()))
    node_frames: list[pl.DataFrame] = []
    tier_frames: dict[float, list[pl.DataFrame]] = {}

    if workers is None:
        workers = int(os.environ.get("UAA_CHUNK_WORKERS", "1"))
    workers = max(1, min(int(workers), len(cells)))
    args = (nodes_tagged, edges, points, process_order, poi_score_col, undirected, crs, buffer_m)

    def _collect(result) -> None:
        chunk_access, chunk_tier_tables = result
        if chunk_access is not None and chunk_access.height:
            node_frames.append(chunk_access)
        for score, table in chunk_tier_tables.items():
            tier_frames.setdefault(score, []).append(table)

    _run_chunks(cells, args, workers, _collect, verbose)

    tier_tables = {
        score: pl.concat(frames, how="vertical").group_by("node_id").agg(pl.col("remaining_dist").max())
        for score, frames in tier_frames.items()
    }

    if not node_frames:
        empty_schema = {"node_id": pl.Int64, "access_score": pl.Float64, "rank": pl.Int64, "remaining_dist": pl.Float64, "h3_chunk_cell": pl.Utf8}
        return pl.DataFrame(schema=empty_schema), tier_tables

    return _best_row_per_node(pl.concat(node_frames, how="vertical")), tier_tables


def _numeric_access_scores(process_order: pl.DataFrame) -> bool:
    """Whether ``access_score`` is a numeric ("0 means nothing") quantity.

    The "an unreached place scores 0, not null" rule only makes sense for a
    numeric access score, where ``0`` is a real, meaningful value ("no useful
    access here"). Callers may also label tiers with arbitrary categorical
    values (``"walk"``/``"bike"``/``"bus/car"`` -- see
    ``AccessibilityAnalyzer.run``'s ``access_score_values``), and there is no
    such thing as a "zero" category, so unreached rows are left out /
    ``null`` exactly as before for those.
    """
    return process_order.schema["access_score"].is_numeric()
