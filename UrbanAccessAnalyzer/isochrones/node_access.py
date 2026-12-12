"""Access of every node to the points of interest."""
from __future__ import annotations

import warnings
from typing import Optional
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
    """Compute the best reachable access score for every graph node.

    Args:
        nodes: Node table (``node_id`` at minimum).
        edges: Directed edge table (``u, v, length_m``).
        points: POI table with a ``node_id`` column (already snapped onto
            the graph, e.g. via :func:`UrbanAccessAnalyzer.graph_ops.snap_points`)
            and, if ``poi_score_col`` is given, a matching score column.
        process_order: Output of :func:`distance_matrix_to_processing_order`.
        poi_score_col: Column in ``points`` with per-POI score values
            matching the ``poi_score`` groups in ``process_order``. If
            ``None``, every point is treated as tier ``1.0``.
        undirected: Whether to ignore edge direction during the search.
        verbose: Print progress per tier.

    Note:
        The sparse CSR adjacency matrix (:func:`UrbanAccessAnalyzer.routing.build_csr`)
        is built once, before the per-tier loop, and reused for every tier's
        Dijkstra call -- the graph topology never changes between tiers, only
        the source-node set and radius do. This is a pure performance
        optimization with no effect on results.

    Returns:
        node_access: columns ``node_id, access_score, rank,
            remaining_dist`` — one row per node with the best (lowest rank)
            access score it can reach and how much distance budget is left at
            that tier's radius. ``access_score`` is a "higher is better" score,
            so a node with no row here has no computed access at all; if you
            left-join this against a full node table for a dense result, fill
            those nulls with ``0`` (the worst score), not left as null --
            mirroring :func:`UrbanAccessAnalyzer.scoring.score_by_values`'s
            convention. ``remaining_dist``, by contrast, is a "lower is
            better"-style distance quantity and should stay ``null`` for
            unreached nodes rather than being filled with anything.
        tier_tables: dict mapping each distinct ``access_score`` value
            to a ``node_id, remaining_dist`` DataFrame, needed by
            :func:`exact_edge_access` to reproduce the same per-tier reach when
            splitting edges.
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
    node_access = (
        stacked.sort(["node_id", "rank", "remaining_dist"], descending=[False, False, True])
        .group_by("node_id", maintain_order=True)
        .first()
    )
    return node_access, tier_tables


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
) -> tuple[pl.DataFrame, dict[float, pl.DataFrame]]:
    """Memory-bounded :func:`compute_node_access`, chunked by H3 res-N cell.

    ``compute_node_access`` builds one sparse CSR adjacency matrix for the
    *entire* input graph and keeps it (plus every tier's reach table) in
    memory for the whole run -- fine for an ordinary metro, but this scales
    with total graph size regardless of how "local" any given isochrone
    search actually is, and has caused real OOM crashes on oversized AOIs
    (e.g. Boston's accidentally state-scale AOI, Shanghai's population
    scale). This function instead partitions the graph into H3 res-N cells
    (``chunk_h3_resolution``, coarse by default -- res 4 is ~1,770 km^2 per
    cell), clips ``nodes``/``edges`` to each cell **expanded by
    ``buffer_m``**, and calls the existing, *unmodified*
    :func:`compute_node_access` on just that clipped subgraph -- so the only
    new logic here is graph partitioning and result merging; the actual
    Dijkstra/tiering logic is exactly the unchunked code path, just run on
    smaller inputs, one cell at a time.

    Buffer correctness (read before changing the default): the buffer must
    be at least as large as the longest real search radius any tier in
    ``process_order`` can reach (``process_order["distance"].max()``), or a
    stop/POI near a cell's edge will have its isochrone truncated at the
    chunk boundary instead of reaching its true extent -- a silent
    correctness bug, not a crash, so this is checked and warned on (not
    silently allowed) rather than asserted, since a caller intentionally
    accepting a smaller buffer for a coarser approximation is plausible but
    should never happen by accident. The default (1000m) matches the
    project's own initial proposal but is NOT automatically correct for
    every study -- e.g. `CS_transitLOS`'s `StudyParams.walk_distance_steps`
    reaches 2000m, so studies using that config must pass
    ``buffer_m >= 2000`` explicitly.

    A node that falls within one cell's buffer-only zone (not its own core
    res-N cell) may get computed redundantly by that neighboring cell too;
    results are merged by keeping, per ``node_id``, the best (lowest rank,
    then largest remaining_dist) row across every chunk that computed it --
    the same "overlap and take the best" reconciliation
    :func:`compute_node_access` itself already uses across tiers within one
    chunk. This makes chunking a pure performance/memory strategy with no
    effect on results: a node inside a cell's buffer zone will, by
    construction, also be computed by its own home cell (whose buffer covers
    the reverse direction), and merging always picks that better-or-equal
    result -- see ``tests/test_isochrones_chunked.py`` for a chunked vs.
    unchunked equivalence test.

    Args:
        nodes: Full node table, projected (``node_id, x, y``). Each node's
            lon/lat (needed to assign it to an H3 cell, since H3 always
            operates in lon/lat) is derived by inverse-projecting ``x, y``
            back through ``crs``, so no separate lon/lat columns are
            required even after :func:`UrbanAccessAnalyzer.graph_ops.simplify`
            (which does not retain them).
        edges: Full directed edge table, projected, matching ``nodes``.
        points: POI table, see :func:`compute_node_access`.
        process_order: Output of :func:`distance_matrix_to_processing_order`.
        crs: The projected CRS ``nodes``/``edges`` are in (e.g. as returned
            by :func:`UrbanAccessAnalyzer.graph_ops.project`) -- used to
            reproject each H3 cell's lon/lat boundary into the graph's own
            CRS for clipping.
        poi_score_col: See :func:`compute_node_access`.
        undirected: See :func:`compute_node_access`.
        verbose: Print a progress bar over chunks (and disables the
            per-chunk, per-tier progress bar to avoid nested bar spam).
        chunk_h3_resolution: H3 resolution defining the chunk grid. Default
            4 (~1,770 km^2/cell) -- comfortably larger than any single
            city's dense core. Must be explicitly chosen per study/city, not
            hardcoded by a caller.
        buffer_m: Buffer distance (meters) added around each cell before
            clipping. Default 1000m. Must be >= the longest distance in
            ``process_order`` (checked, see above) or results near chunk
            edges will be truncated/wrong.

    Returns:
        Same shape as :func:`compute_node_access`: ``(node_access,
        tier_tables)``, plus one extra column on ``node_access``,
        ``h3_chunk_cell`` -- the res-``chunk_h3_resolution`` H3 cell the
        node itself (not a buffer neighbor's cell) falls in, for downstream
        chunk-labeled consumers (e.g. chunked tile generation). Unlike
        :func:`compute_node_access`, the returned ``tier_tables`` are
        per-chunk-merged-by-best only for nodes; per-tier remaining_dist
        tables are unioned across chunks with a max-reduction (same rule
        :func:`compute_node_access` itself uses to merge duplicate node_ids
        within one tier), so :func:`exact_edge_access` can still be called
        against the *original, unchunked* ``edges`` table with this
        function's ``tier_tables`` output.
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
    transformer = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)

    node_frames: list[pl.DataFrame] = []
    tier_frames: dict[float, list[pl.DataFrame]] = {}

    for cell in tqdm(cells, desc="[isochrones] chunk", unit="cell", disable=not verbose, mininterval=1.0):
        boundary = h3.cell_to_boundary(cell)  # list[(lat, lon)]
        xs, ys = transformer.transform([lon for _, lon in boundary], [lat for lat, _ in boundary])
        cell_poly = shapely.Polygon(zip(xs, ys))
        buffered = shapely.buffer(cell_poly, buffer_m)
        aoi = gpd.GeoSeries([buffered], crs=crs)

        sub_nodes, sub_edges = graph_ops.crop_by_aoi(nodes_tagged, edges, aoi)
        if sub_nodes.is_empty() or sub_edges.is_empty():
            continue
        sub_points = points.filter(pl.col("node_id").is_in(sub_nodes["node_id"].implode()))
        if sub_points.is_empty():
            continue

        chunk_access, chunk_tier_tables = compute_node_access(
            sub_nodes.drop("h3_chunk_cell"), sub_edges, sub_points, process_order,
            poi_score_col=poi_score_col, undirected=undirected, verbose=False,
        )
        if chunk_access.height:
            chunk_access = chunk_access.join(
                sub_nodes.select("node_id", "h3_chunk_cell").filter(pl.col("h3_chunk_cell") == cell),
                on="node_id", how="inner",
            )
            node_frames.append(chunk_access)
        for score, table in chunk_tier_tables.items():
            tier_frames.setdefault(score, []).append(table)

    tier_tables = {
        score: pl.concat(frames, how="vertical").group_by("node_id").agg(pl.col("remaining_dist").max())
        for score, frames in tier_frames.items()
    }

    if not node_frames:
        empty_schema = {"node_id": pl.Int64, "access_score": pl.Float64, "rank": pl.Int64, "remaining_dist": pl.Float64, "h3_chunk_cell": pl.Utf8}
        return pl.DataFrame(schema=empty_schema), tier_tables

    combined = pl.concat(node_frames, how="vertical")
    node_access = (
        combined.sort(["node_id", "rank", "remaining_dist"], descending=[False, False, True])
        .group_by("node_id", maintain_order=True)
        .first()
    )
    return node_access, tier_tables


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
