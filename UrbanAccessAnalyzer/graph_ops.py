"""Street-graph topology on Polars tables, without networkx.

``nodes``: ``node_id, x, y`` (projected metres). ``edges``: ``u, v, length_m, geometry_wkb`` plus any attributes.
Geometry is WKB, handled with vectorised shapely.

* Projection to local UTM, so lengths and thresholds are metres.
* Simplification: unprotected nodes of degree 2 are merged away, one layer of chains per pass, as
  ``osmnx.simplify_graph`` does.
* Snapping: a point goes to its nearest edge (STRtree), which is split there.
"""

from __future__ import annotations

from typing import Optional

import geopandas as gpd
import numpy as np
import polars as pl
import pyproj
import shapely
from shapely import STRtree


def project(
    nodes: pl.DataFrame, edges: pl.DataFrame, crs: Optional[str] = None
) -> tuple[pl.DataFrame, pl.DataFrame, str]:
    """Project lon/lat nodes and WKB edge geometry into a metric CRS.

    Args:
        nodes: Node table with ``node_id, lon, lat`` columns (EPSG:4326), as
            produced by :func:`UrbanAccessAnalyzer.osm_io.load_pbf`.
        edges: Edge table with a ``geometry_wkb`` column in EPSG:4326.
        crs: Target CRS (e.g. ``"EPSG:32633"``). If ``None``, the UTM zone
            covering the nodes' centroid is used.

    Returns:
        Tuple ``(nodes, edges, crs)`` where ``nodes`` gains ``x, y`` columns
        and ``edges``' ``geometry_wkb``/``length_m`` are recomputed in the
        target CRS.
    """
    if crs is None:
        lon_c, lat_c = float(nodes["lon"].mean()), float(nodes["lat"].mean())
        utm_zone = int((lon_c + 180) / 6) + 1
        hemisphere = 32600 if lat_c >= 0 else 32700
        crs = f"EPSG:{hemisphere + utm_zone}"

    transformer = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x, y = transformer.transform(nodes["lon"].to_numpy(), nodes["lat"].to_numpy())
    nodes = nodes.with_columns(pl.Series("x", x), pl.Series("y", y))

    lines = shapely.from_wkb(edges["geometry_wkb"].to_numpy())
    lines_proj = shapely.transform(lines, lambda c: np.column_stack(transformer.transform(c[:, 0], c[:, 1])))
    edges = edges.with_columns(
        pl.Series("geometry_wkb", shapely.to_wkb(lines_proj), dtype=pl.Binary),
        pl.Series("length_m", shapely.length(lines_proj)),
    )
    return nodes, edges, crs


def crop_by_aoi(nodes: pl.DataFrame, edges: pl.DataFrame, aoi: gpd.GeoDataFrame | gpd.GeoSeries) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Crop a graph to edges intersecting an AOI.

    Args:
        nodes: Node table (``node_id`` + coordinate columns).
        edges: Edge table with ``u, v, geometry_wkb`` (CRS must match ``aoi``
            or be already-projected consistently with it).
        aoi: AOI geometry.

    Returns:
        Tuple ``(nodes, edges)`` filtered to the AOI: edges intersecting it,
        and nodes referenced by at least one kept edge.
    """
    aoi_geom = aoi.union_all()
    lines = shapely.from_wkb(edges["geometry_wkb"].to_numpy())
    shapely.prepare(aoi_geom)
    keep = shapely.intersects(lines, aoi_geom)
    edges = edges.filter(pl.Series(keep))
    used_ids = pl.concat([edges.select(pl.col("u").alias("node_id")), edges.select(pl.col("v").alias("node_id"))]).unique()
    nodes = nodes.join(used_ids, on="node_id", how="inner")
    return nodes, edges


def connected_component_labels(nodes: pl.DataFrame, edges: pl.DataFrame) -> pl.DataFrame:
    """Label every node with its (undirected) connected-component id.

    Uses `scipy.sparse.csgraph.connected_components` (the same
    sparse-matrix graph-algorithm family `UrbanAccessAnalyzer.routing`
    already relies on for Dijkstra, rather than adding a networkx
    dependency this package deliberately avoids -- see this module's own
    docstring). Cheap: builds one sparse adjacency matrix over `len(nodes)`
    nodes and `len(edges)` edges, no all-pairs work.

    Args:
        nodes: Node table with a `node_id` column.
        edges: Edge table with `u`, `v` columns (values must be `node_id`s
            present in `nodes`).

    Returns:
        `nodes` with an added `_component` column (`int`, arbitrary
        labeling -- only equality between two rows' labels is meaningful).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components as _sparse_connected_components

    node_ids = nodes["node_id"].to_numpy()
    n = len(node_ids)
    if n == 0:
        return nodes.with_columns(pl.Series("_component", [], dtype=pl.Int64))
    pos = pl.DataFrame({"node_id": node_ids, "_pos": np.arange(n)})
    # Real bug (caught by this function's own test suite): two SEPARATE
    # `.join()` calls -- one for `u`, one for `v` -- do NOT guarantee
    # matching row order with each other. A plain inner join is free to
    # reorder rows internally (hash-join bucket order), so `u_pos[i]` and
    # `v_pos[i]` could silently end up describing TWO DIFFERENT edges
    # instead of the two endpoints of edge `i` -- fabricating bogus
    # adjacency pairs and real ones going missing, both without error.
    # `maintain_order="left"` pins each join's output to `edges`' own
    # original row order, so both position arrays stay aligned edge-for-edge.
    edge_pos = (
        edges.select("u", "v")
        .join(pos.rename({"node_id": "u", "_pos": "u_pos"}), on="u", how="inner", maintain_order="left")
        .join(pos.rename({"node_id": "v", "_pos": "v_pos"}), on="v", how="inner", maintain_order="left")
    )
    u_pos = edge_pos["u_pos"].to_numpy()
    v_pos = edge_pos["v_pos"].to_numpy()
    m = min(len(u_pos), len(v_pos))
    adjacency = coo_matrix(
        (np.ones(m, dtype=np.int8), (u_pos[:m], v_pos[:m])), shape=(n, n)
    )
    _n_components, labels = _sparse_connected_components(csgraph=adjacency, directed=False)
    return nodes.with_columns(pl.Series("_component", labels))


def _simple_polygons(aoi: gpd.GeoDataFrame) -> list:
    """The single polygons of ``aoi``; other geometry types are skipped."""
    polygons = []
    for geom in aoi.geometry:
        if geom is None or geom.is_empty:
            continue
        if geom.geom_type == "MultiPolygon":
            polygons.extend(list(geom.geoms))
        elif geom.geom_type == "Polygon":
            polygons.append(geom)
    return polygons


def _largest_component_ids(labeled: pl.DataFrame) -> set:
    """Node ids of the biggest ``_component``."""
    sizes = labeled.group_by("_component").len().sort("len", descending=True)
    largest = sizes["_component"][0]
    return set(labeled.filter(pl.col("_component") == largest)["node_id"].to_list())


def _keep_nodes(nodes: pl.DataFrame, edges: pl.DataFrame, ids: set) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The subgraph on ``ids``."""
    return (
        nodes.filter(pl.col("node_id").is_in(ids)),
        edges.filter(pl.col("u").is_in(ids) & pl.col("v").is_in(ids)),
    )


# The wider network is rarely one component, so its largest one is always preferred: requiring a single component
# silently fell back to small islands of the narrow network.
def _connect_polygon(
    nodes: pl.DataFrame,
    edges: pl.DataFrame,
    poly_gdf: gpd.GeoDataFrame,
    all_nodes: Optional[pl.DataFrame],
    all_edges: Optional[pl.DataFrame],
) -> Optional[tuple[pl.DataFrame, pl.DataFrame]]:
    """One connected graph for one polygon, or None if it has no edges."""
    poly_nodes, poly_edges = crop_by_aoi(nodes, edges, poly_gdf)
    if poly_edges.height == 0:
        return None
    labeled = connected_component_labels(poly_nodes, poly_edges)
    n_components = labeled["_component"].n_unique()

    if n_components > 1 and all_edges is not None and all_nodes is not None:
        wide_nodes, wide_edges = crop_by_aoi(all_nodes, all_edges, poly_gdf)
        if wide_edges.height > 0:
            # The wider graph is rarely one single component, so take its
            # largest one and use it if it is at least as big.
            wide_labeled = connected_component_labels(wide_nodes, wide_edges)
            wide_nodes_kept, wide_edges_kept = _keep_nodes(
                wide_nodes, wide_edges, _largest_component_ids(wide_labeled)
            )
            if wide_nodes_kept.height >= poly_nodes.height:
                poly_nodes, poly_edges = wide_nodes_kept, wide_edges_kept
                n_components = 1

    if n_components > 1:
        poly_nodes, poly_edges = _keep_nodes(poly_nodes, poly_edges, _largest_component_ids(labeled))
    return poly_nodes, poly_edges


def crop_by_aoi_connected(
    nodes: pl.DataFrame,
    edges: pl.DataFrame,
    aoi: gpd.GeoDataFrame | gpd.GeoSeries,
    all_nodes: Optional[pl.DataFrame] = None,
    all_edges: Optional[pl.DataFrame] = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """:func:`crop_by_aoi`, keeping one connected graph per single polygon of ``aoi``.

    A fragmented polygon takes the largest component of the wider graph
    (``all_nodes``/``all_edges``) if it has at least as many nodes, else the
    largest component of its own.

    Args:
        nodes: Node table.
        edges: Edge table, ``geometry_wkb`` in the CRS of ``aoi``.
        aoi: One or more (multi)polygons.
        all_nodes: Nodes of a wider network, e.g. ``network_type="all"``.
        all_edges: Edges of that network.

    Returns:
        ``(nodes, edges)`` of all polygons, without duplicates.
    """
    if isinstance(aoi, gpd.GeoSeries):
        aoi = gpd.GeoDataFrame(geometry=aoi)

    out_nodes: list[pl.DataFrame] = []
    out_edges: list[pl.DataFrame] = []
    for poly in _simple_polygons(aoi):
        poly_gdf = gpd.GeoDataFrame(geometry=[poly], crs=aoi.crs)
        part = _connect_polygon(nodes, edges, poly_gdf, all_nodes, all_edges)
        if part is None:
            continue
        out_nodes.append(part[0])
        out_edges.append(part[1])

    if not out_nodes:
        return nodes.clear(), edges.clear()

    result_nodes = pl.concat(out_nodes, how="diagonal_relaxed").unique(subset=["node_id"])
    result_edges = pl.concat(out_edges, how="diagonal_relaxed").unique(subset=["u", "v"])
    return result_nodes, result_edges


def grid_cluster_labels(
    points: pl.DataFrame,
    cell_size: float,
    id_col: str = "node_id",
    x_col: str = "x",
    y_col: str = "y",
    protected_ids: Optional[set] = None,
) -> pl.DataFrame:
    """Cluster points on two square grids offset by half a cell; a cluster spans at most about ``cell_size``.

    Each point has one cell in each grid and joins the one whose mean position is nearer, so close points on either side of
    a grid line still meet, and chains of short links cannot collapse a long curved street into one cluster (as connected
    components would). Average the coordinates by ``_cluster`` to get cluster positions.

    Args:
        points: Table with `id_col`, `x_col`, `y_col` (projected, meters).
        cell_size: Grid cell side length (meters). Every cluster's extent
            is bounded to roughly this scale.
        id_col: Unique id column name.
        x_col: X-coordinate column name.
        y_col: Y-coordinate column name.
        protected_ids: Ids that must stay their own singleton cluster
            (never merged with another point).

    Returns:
        Polars DataFrame with `id_col` and `_cluster` (a label, not
        necessarily numeric) -- one row per input point.
    """
    protected_ids = protected_ids or set()
    protected_mask = pl.col(id_col).is_in(protected_ids)
    protected_rows = points.filter(protected_mask).select(
        id_col, (pl.lit("p") + pl.col(id_col).cast(pl.Utf8)).alias("_cluster")
    )
    free = points.filter(~protected_mask)
    if free.is_empty():
        return protected_rows

    half = cell_size / 2.0
    free = free.with_columns(
        (pl.col(x_col) / cell_size).floor().cast(pl.Int64).alias("_gxa"),
        (pl.col(y_col) / cell_size).floor().cast(pl.Int64).alias("_gya"),
        ((pl.col(x_col) - half) / cell_size).floor().cast(pl.Int64).alias("_gxb"),
        ((pl.col(y_col) - half) / cell_size).floor().cast(pl.Int64).alias("_gyb"),
    ).with_columns(
        (pl.lit("a") + pl.col("_gxa").cast(pl.Utf8) + "_" + pl.col("_gya").cast(pl.Utf8)).alias("_cell_a"),
        (pl.lit("b") + pl.col("_gxb").cast(pl.Utf8) + "_" + pl.col("_gyb").cast(pl.Utf8)).alias("_cell_b"),
    )
    mean_a = free.group_by("_cell_a").agg(pl.col(x_col).mean().alias("_mxa"), pl.col(y_col).mean().alias("_mya"))
    mean_b = free.group_by("_cell_b").agg(pl.col(x_col).mean().alias("_mxb"), pl.col(y_col).mean().alias("_myb"))
    free = free.join(mean_a, on="_cell_a").join(mean_b, on="_cell_b")
    free = free.with_columns(
        ((pl.col(x_col) - pl.col("_mxa")) ** 2 + (pl.col(y_col) - pl.col("_mya")) ** 2).alias("_da"),
        ((pl.col(x_col) - pl.col("_mxb")) ** 2 + (pl.col(y_col) - pl.col("_myb")) ** 2).alias("_db"),
    ).with_columns(
        pl.when(pl.col("_da") <= pl.col("_db")).then(pl.col("_cell_a")).otherwise(pl.col("_cell_b")).alias("_cluster")
    )
    return pl.concat([free.select(id_col, "_cluster"), protected_rows])


def _straightest_per_pair(edges: pl.DataFrame) -> pl.DataFrame:
    """Per pair of clusters, the ``edge_uid`` closest in length to the straight line."""
    straight_dist = (
        (pl.col("new_u_x") - pl.col("new_v_x")) ** 2 + (pl.col("new_u_y") - pl.col("new_v_y")) ** 2
    ).sqrt()
    edges = edges.with_columns((pl.col("length_m") - straight_dist).abs().alias("_straightness"))

    pair_key = pl.when(pl.col("new_u") < pl.col("new_v")).then(pl.col("new_u")).otherwise(pl.col("new_v")).alias("_pair_a")
    pair_key2 = pl.when(pl.col("new_u") < pl.col("new_v")).then(pl.col("new_v")).otherwise(pl.col("new_u")).alias("_pair_b")
    edges = edges.with_columns(pair_key, pair_key2)

    best_uid = (
        edges.group_by("_pair_a", "_pair_b")
        .agg(pl.col("edge_uid").sort_by("_straightness").first().alias("_best_uid"))
    )
    return edges.join(best_uid, on=["_pair_a", "_pair_b"]).filter(pl.col("edge_uid") == pl.col("_best_uid"))


def _move_edge_ends(edges: pl.DataFrame) -> pl.DataFrame:
    """Put each line's end points on the cluster centroids and redo its length."""
    lines = shapely.from_wkb(edges["geometry_wkb"].to_numpy())
    coords, index = shapely.get_coordinates(lines, return_index=True)
    first_mask = np.concatenate(([True], index[1:] != index[:-1]))
    last_mask = np.concatenate((index[:-1] != index[1:], [True]))
    coords[first_mask, 0] = edges["new_u_x"].to_numpy()
    coords[first_mask, 1] = edges["new_u_y"].to_numpy()
    coords[last_mask, 0] = edges["new_v_x"].to_numpy()
    coords[last_mask, 1] = edges["new_v_y"].to_numpy()
    lines = shapely.transform(lines, lambda c: c)  # copy before in-place set_coordinates
    shapely.set_coordinates(lines, coords)

    return edges.with_columns(
        pl.Series("geometry_wkb", shapely.to_wkb(lines), dtype=pl.Binary),
        pl.Series("length_m", shapely.length(lines)),
        pl.col("new_u").alias("u"),
        pl.col("new_v").alias("v"),
    ).drop("new_u", "new_v", "new_u_x", "new_u_y", "new_v_x", "new_v_y", "_straightness", "_pair_a", "_pair_b", "_best_uid")


def simplify(
    nodes: pl.DataFrame,
    edges: pl.DataFrame,
    cluster_distance: float,
    protected_node_ids: Optional[list[int]] = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Merge the nodes of each grid cell and keep one edge per pair of cells.

    The kept edge is the straightest one; its end points move to the merged
    nodes.

    Args:
        nodes: ``node_id, x, y``, projected.
        edges: ``u, v, length_m, geometry_wkb, edge_uid`` plus any columns;
            both directions of a segment share ``edge_uid``.
        cluster_distance: Grid cell size in metres.
        protected_node_ids: Nodes never merged.

    Returns:
        ``(nodes, edges)``: one node per cluster (the lowest member id) that
        has an edge, or all cluster nodes if no edge is left.
    """
    protected = set(int(p) for p in (protected_node_ids or []))
    clusters = grid_cluster_labels(nodes, cluster_distance, protected_ids=protected)
    cluster_reps = (
        nodes.join(clusters, on="node_id")
        .group_by("_cluster")
        .agg(pl.col("x").mean(), pl.col("y").mean(), pl.col("node_id").min().alias("cluster_id"))
    )
    node_to_cluster = (
        clusters.join(cluster_reps.select("_cluster", "cluster_id"), on="_cluster")
        .select("node_id", "cluster_id")
    )
    new_nodes = cluster_reps.select(pl.col("cluster_id").alias("node_id"), "x", "y")

    edges = (
        edges.join(node_to_cluster.rename({"node_id": "u", "cluster_id": "new_u"}), on="u")
        .join(node_to_cluster.rename({"node_id": "v", "cluster_id": "new_v"}), on="v")
        .filter(pl.col("new_u") != pl.col("new_v"))
    )
    if edges.is_empty():
        return new_nodes, edges.drop("new_u", "new_v")

    edges = edges.join(new_nodes.rename({"node_id": "new_u", "x": "new_u_x", "y": "new_u_y"}), on="new_u")
    edges = edges.join(new_nodes.rename({"node_id": "new_v", "x": "new_v_x", "y": "new_v_y"}), on="new_v")
    edges = _move_edge_ends(_straightest_per_pair(edges))

    used_ids = pl.concat([edges.select(pl.col("u").alias("node_id")), edges.select(pl.col("v").alias("node_id"))]).unique()
    new_nodes = new_nodes.join(used_ids, on="node_id", how="inner")

    return new_nodes, edges


def snap_points(
    nodes: pl.DataFrame,
    edges: pl.DataFrame,
    point_geoms: np.ndarray,
    max_dist: Optional[float] = None,
    min_edge_length: float = 1.0,
) -> tuple[pl.DataFrame, pl.DataFrame, list[Optional[int]]]:
    """Snap external points onto the nearest graph edge, splitting it.

    Args:
        nodes: Node table (``node_id, x, y`` at minimum, projected CRS
            matching ``edges``).
        edges: Directed edge table (``u, v, length_m, geometry_wkb``, plus
            extra attribute columns).
        point_geoms: Array of shapely geometries, in the same CRS as
            ``nodes``/``edges``; lines and polygons use a point on them.
        max_dist: Maximum snap distance; points farther than this from every
            edge are not snapped (returned as ``None``).
        min_edge_length: If the projected point falls within this distance of
            an existing edge endpoint, it is snapped to that endpoint instead
            of creating a near-duplicate node.

    Returns:
        Tuple ``(nodes, edges, point_node_ids)``: updated node/edge tables
        with new nodes/edges inserted at each split, and a list the same
        length as ``point_geoms`` giving the node id each point was snapped
        to (``None`` where no edge was within ``max_dist``).
    """
    point_geoms = shapely.point_on_surface(point_geoms)  # places may be lines or polygons
    if len(point_geoms) == 0:
        return nodes, edges, []

    lines = shapely.from_wkb(edges["geometry_wkb"].to_numpy())
    tree = STRtree(lines)
    nearest_idx = tree.nearest(point_geoms)
    nearest_lines = lines[nearest_idx]

    if max_dist is not None:
        dists = shapely.distance(point_geoms, nearest_lines)
        within = dists <= max_dist
    else:
        within = np.ones(len(point_geoms), dtype=bool)

    proj_dist = shapely.line_locate_point(nearest_lines, point_geoms)
    edge_len = shapely.length(nearest_lines)

    next_node_id = int(nodes["node_id"].max()) + 1
    edges = edges.with_row_index("_row")
    new_edge_rows: list[dict] = []
    drop_edge_rows: set[int] = set()
    point_node_ids: list[Optional[int]] = [None] * len(point_geoms)

    extra_cols = [c for c in edges.columns if c not in ("u", "v", "length_m", "geometry_wkb", "_row")]
    row_lookup = {r["_row"]: r for r in edges.iter_rows(named=True)}

    for i, (row_idx, d, elen, is_within) in enumerate(zip(nearest_idx, proj_dist, edge_len, within)):
        if not is_within:
            continue
        edge_row = row_lookup[int(row_idx)]

        if d <= min_edge_length:
            point_node_ids[i] = edge_row["u"]
            continue
        if (elen - d) <= min_edge_length:
            point_node_ids[i] = edge_row["v"]
            continue

        line = shapely.from_wkb(edge_row["geometry_wkb"])
        part1 = shapely.ops.substring(line, 0, d)
        part2 = shapely.ops.substring(line, d, elen)
        new_id = next_node_id
        next_node_id += 1

        new_edge_rows.append(
            {"u": edge_row["u"], "v": new_id, "length_m": float(d), "geometry_wkb": shapely.to_wkb(part1),
             **{c: edge_row[c] for c in extra_cols}}
        )
        new_edge_rows.append(
            {"u": new_id, "v": edge_row["v"], "length_m": float(elen - d), "geometry_wkb": shapely.to_wkb(part2),
             **{c: edge_row[c] for c in extra_cols}}
        )
        drop_edge_rows.add(int(row_idx))
        point_node_ids[i] = new_id

        pt = shapely.line_interpolate_point(line, d)
        nodes = pl.concat(
            [nodes, pl.DataFrame({"node_id": [new_id], "x": [pt.x], "y": [pt.y]}).select(
                [c for c in nodes.columns if c in ("node_id", "x", "y")]
            )],
            how="diagonal_relaxed",
        )

    if new_edge_rows:
        edges = edges.filter(~pl.col("_row").is_in(list(drop_edge_rows))).drop("_row")
        edges = pl.concat([edges, pl.DataFrame(new_edge_rows, schema=edges.schema)], how="vertical")
    else:
        edges = edges.drop("_row")

    return nodes, edges, point_node_ids


def nearest_nodes(nodes: pl.DataFrame, point_geoms: np.ndarray, max_dist: Optional[float] = None) -> list[Optional[int]]:
    """Find the nearest graph node to each query point.

    Args:
        nodes: Node table (``node_id, x, y``), projected CRS.
        point_geoms: Array of shapely geometries in the same CRS; lines and
            polygons use a point on them.
        max_dist: Maximum search distance; points with no node within this
            distance return ``None``.

    Returns:
        List (same length as ``point_geoms``) of nearest ``node_id`` or
        ``None``.
    """
    point_geoms = shapely.point_on_surface(point_geoms)  # places may be lines or polygons
    node_points = shapely.points(nodes["x"].to_numpy(), nodes["y"].to_numpy())
    tree = STRtree(node_points)
    idx = tree.nearest(point_geoms)
    node_ids = nodes["node_id"].to_numpy()
    result: list[Optional[int]] = []
    for i, pt in zip(idx, point_geoms):
        if max_dist is not None and shapely.distance(node_points[i], pt) > max_dist:
            result.append(None)
        else:
            result.append(int(node_ids[i]))
    return result
