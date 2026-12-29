"""Points, polygons and rasters to H3 cells, cell aggregation and resampling, in Polars.

:func:`cells_in_geometry`, :func:`from_df` and :func:`from_raster` fill cells; :func:`resample` moves cell data to
another resolution; :func:`to_gdf` builds the hexagons. Street edges to any polygon layer (H3 or not) go through
:mod:`UrbanAccessAnalyzer.geometry_levels` and ``AccessibilityAnalyzer.to_level`` / ``to_h3`` (``geohierarchy``).

* Cell ids are 64-bit; each resolution (0-15) splits a cell into about 7 (https://h3geo.org/docs).
* ``center`` containment uses ``h3.h3shape_to_cells``; ``full``, ``overlap``, ``bbox_overlap`` and ``center_overlap``
  use H3's experimental polyfill (https://h3geo.org/docs/library/experimental). Both loop over the geometries.
* :func:`aggregate` supports ``first/last/min/max/mean/sum``, ``density`` (value per m2 of cell) and ``distribute``
  (a value split evenly over the cells its geometry overlaps).
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Dict, List, Literal, Optional, Union

import h3
import math

import numpy as np
import polars as pl
import shapely

from . import geometry_ops, raster_ops

if TYPE_CHECKING:
    from geohierarchy import AggregationStrategy

POLYGON_TYPES = ("Polygon", "MultiPolygon")
POINT_TYPES = ("Point",)
BUFFER_TYPES = ("LineString", "MultiLineString", "LinearRing", "MultiPoint")
GEOMETRY_COLLECTION_TYPE = "GeometryCollection"

ContainMode = Literal["center", "full", "overlap", "bbox_overlap", "centroid", "center_overlap"]


def cells_in_geometry(
    df: pl.DataFrame,
    resolution: int,
    geometry_col: str = "geometry",
    buffer: float = 0.0,
    contain: ContainMode = "center_overlap",
) -> pl.DataFrame:
    """Rasterize WKB geometries into lists of H3 cell ids.

    Args:
        df: Polars DataFrame with a WKB geometry column (projected CRS if
            ``buffer > 0``, EPSG:4326 otherwise -- H3 always operates in
            lon/lat).
        resolution: H3 resolution (0-15); higher is smaller/finer cells.
        geometry_col: Name of the WKB geometry column.
        buffer: Buffer distance (CRS units) applied before rasterization;
            required for line/point geometries to acquire any area.
        contain: Containment rule -- ``"center"`` (cell center inside
            geometry, stable API), ``"full"``/``"overlap"``/``"bbox_overlap"``
            (experimental API), ``"centroid"`` (rasterize each geometry's
            centroid point instead of its shape), or ``"center_overlap"``
            (try ``"center"``, fall back to ``"overlap"`` for geometries that
            match no cell, e.g. slivers smaller than one hexagon).

    Returns:
        ``df`` with an added ``h3_cells (list[str])`` column.
    """
    geoms = shapely.from_wkb(df[geometry_col].to_numpy())

    if buffer > 0:
        geoms = shapely.buffer(geoms, buffer)
    geom_types = shapely.get_type_id(geoms)  # 0=Point,1=LineString,3=Polygon,4=MultiPoint,5=MultiLineString,6=MultiPolygon,7=GeometryCollection

    if contain == "centroid":
        geoms = shapely.centroid(geoms)
        geom_types = shapely.get_type_id(geoms)

    gc_mask = geom_types == 7
    if gc_mask.any():
        geoms[gc_mask] = np.array(
            [shapely.union_all([g for g in geoms[i].geoms if not g.is_empty]) for i in np.nonzero(gc_mask)[0]]
        )
        geom_types = shapely.get_type_id(geoms)

    buffer_mask = np.isin(geom_types, [1, 4, 5])  # LineString, MultiPoint, MultiLineString
    if buffer_mask.any():
        geoms[buffer_mask] = shapely.buffer(geoms[buffer_mask], max(buffer, 1e-6))
        geom_types = shapely.get_type_id(geoms)

    h3_cells: list[list[str]] = [None] * len(geoms)
    polygon_mask = np.isin(geom_types, [3, 6])
    point_mask = geom_types == 0

    contain_mode = "center" if contain == "center_overlap" else ("center" if contain == "centroid" else contain)
    for i in np.nonzero(polygon_mask)[0]:
        shape = h3.geo_to_h3shape(geoms[i])
        if contain_mode == "center":
            cells = h3.h3shape_to_cells(shape, res=resolution)
        else:
            cells = h3.h3shape_to_cells_experimental(shape, res=resolution, contain=contain_mode)
        if contain == "center_overlap" and len(cells) == 0:
            cells = h3.h3shape_to_cells_experimental(shape, res=resolution, contain="overlap")
        h3_cells[i] = cells

    for i in np.nonzero(point_mask)[0]:
        h3_cells[i] = [h3.latlng_to_cell(geoms[i].y, geoms[i].x, res=resolution)]

    return df.with_columns(pl.Series("h3_cells", h3_cells, dtype=pl.List(pl.Utf8)))


def aggregate(
    h3_df: pl.DataFrame,
    columns: Optional[List[str]] = None,
    value_order: Optional[Union[List, Dict[str, List]]] = None,
    method: Union[str, Dict[str, str]] = "max",
    h3_column: str = "h3_cell",
) -> pl.DataFrame:
    """Explode list-valued H3 cell columns and aggregate values per cell.

    Args:
        h3_df: DataFrame with an ``h3_column`` holding either a single cell
            id per row or a ``list[str]`` of cell ids (e.g. from
            :func:`cells_in_geometry`'s ``h3_cells``).
        columns: Columns to aggregate; defaults to every column except
            ``h3_column``.
        value_order: Explicit category ordering for ``first``/``last``/etc.
            on non-numeric columns, either one list shared by all
            ``columns`` or a ``{column: order}`` dict.
        method: Aggregation method per column, one of ``first``, ``last``,
            ``min``, ``max``, ``mean``, ``sum``, ``density`` (requires an
            ``area`` column in m², normalizes by H3 cell area), or
            ``distribute`` (splits a value evenly across every cell a row's
            source geometry maps to).
        h3_column: Name of the cell-id column (renamed to ``h3_cell``
            internally if different).

    Returns:
        Polars DataFrame with one row per distinct H3 cell (``h3_cell``
        column) and one aggregated column per entry in ``columns``.
    """
    columns = columns or []
    method = method if isinstance(method, dict) else {col: method for col in (columns or [c for c in h3_df.columns if c != h3_column])}

    if h3_column != "h3_cell":
        if "h3_cell" in h3_df.columns:
            warnings.warn(f"'h3_cell' column already exists; dropping it and renaming {h3_column!r}.")
            h3_df = h3_df.drop("h3_cell")
        h3_df = h3_df.rename({h3_column: "h3_cell"})

    if "density" in method.values() and "area" not in h3_df.columns:
        # H3-specific: density normalizes by the target cell's own area, not
        # a per-row source area (geometry_ops.aggregate's generic meaning).
        # Cell area only depends on the id itself, so it's cheap to attach
        # per row before delegating to the shared aggregator.
        cell_id_col = pl.col("h3_cell").list.first() if h3_df.schema["h3_cell"] == pl.List(pl.Utf8) else pl.col("h3_cell")
        h3_df = h3_df.with_columns(
            cell_id_col.map_elements(lambda c: h3.cell_area(c, unit="m^2"), return_dtype=pl.Float64).alias("area")
        )

    return geometry_ops.aggregate(h3_df, id_column="h3_cell", columns=columns or None, value_order=value_order, method=method)


def from_df(
    df: pl.DataFrame,
    resolution: int,
    geometry_col: str = "geometry",
    columns: Optional[List[str]] = None,
    value_order: Optional[Union[List, Dict[str, List]]] = None,
    buffer: float = 0.0,
    contain: ContainMode = "center_overlap",
    method: Union[str, Dict[str, str]] = "max",
) -> pl.DataFrame:
    """Rasterize a Polars DataFrame with WKB geometry directly into aggregated H3 cells.

    Combines :func:`cells_in_geometry` and :func:`aggregate`.

    Args:
        df: DataFrame with a WKB ``geometry_col`` column and attribute columns.
        resolution: H3 resolution.
        geometry_col: Name of the WKB geometry column.
        columns: Attribute columns to aggregate.
        value_order: See :func:`aggregate`.
        buffer: Buffer distance applied before rasterization.
        contain: Containment rule, see :func:`cells_in_geometry`.
        method: Aggregation method(s), see :func:`aggregate`. If ``"density"``
            is used for any column, per-row geometry area (m²) is computed
            automatically.

    Returns:
        Polars DataFrame aggregated per H3 cell (see :func:`aggregate`).
    """
    h3_df = cells_in_geometry(df, resolution=resolution, geometry_col=geometry_col, buffer=buffer, contain=contain)
    h3_df = h3_df.drop(geometry_col)
    return aggregate(h3_df, columns=columns, value_order=value_order, method=method, h3_column="h3_cells")


def from_raster(
    raster: Union[np.ndarray, str],
    aoi: object = None,
    resolution: int = 10,
    contain: ContainMode = "center_overlap",
    method: Union[str, Dict[str, str]] = "distribute",
    value_order: Optional[List] = None,
    transform: object = None,
    crs: object = None,
    nodata: object = None,
) -> pl.DataFrame:
    """Rasterize a raster dataset into aggregated H3 cells.

    Args:
        raster: Either a file path (read via
            :func:`UrbanAccessAnalyzer.raster_ops.read_raster`) or an
            in-memory NumPy array (requires ``transform``/``crs``).
        aoi: AOI to crop to when ``raster`` is a file path.
        resolution: H3 resolution.
        contain: Containment rule, see :func:`cells_in_geometry`.
        method: Aggregation method, see :func:`aggregate`.
        value_order: Explicit ordering for categorical raster values.
        transform: Affine transform (required for array input).
        crs: CRS (required for array input).
        nodata: Nodata value to exclude.

    Returns:
        Polars DataFrame aggregated per H3 cell, from the ``value`` column.
    """
    if isinstance(raster, str):
        raster, transform, crs = raster_ops.read_raster(raster, aoi=aoi, nodata=nodata)
        vec = raster_ops.vectorize(raster, transform=transform, crs=crs, aoi=None, keep_nodata=False, nodata=nodata)
    else:
        if transform is None or crs is None:
            raise ValueError("transform and crs are required when passing a raster array directly.")
        vec = raster_ops.vectorize(raster, transform=transform, crs=crs, aoi=aoi, keep_nodata=False, nodata=None)

    vec = vec.filter(pl.col("value").is_not_null())
    order = {"value": value_order} if value_order is not None else None
    return from_df(vec, resolution=resolution, columns=["value"], value_order=order, contain=contain, method=method)


def _is_sum_agg(agg: Union[str, "AggregationStrategy"]) -> bool:
    """Whether ``agg`` is a sum (string or ``geohierarchy.Sum``)."""
    is_sum = isinstance(agg, str) and agg == "sum"
    try:
        from geohierarchy import Sum as _Sum

        is_sum = is_sum or isinstance(agg, _Sum)
    except ImportError:
        pass
    return is_sum


def _sum_assignment(transform, crs, height: int, width: int, resolution: int) -> tuple[int, int]:
    """``(resolution to assign pixels at, sub-points per pixel side)`` for a sum."""
    import h3

    pixel_area_m2 = _pixel_area_m2(transform, crs, height, width)
    best_res = _best_matching_resolution(pixel_area_m2)
    if best_res > resolution:
        # Pixels smaller than the target cells: assign finer, sum up later.
        return best_res, 1
    # Pixels larger than the cells: split them into n x n sub-points, or cells
    # under a pixel but away from its centre get no population.
    target_area_m2 = h3.average_hexagon_area(resolution, unit="m^2")
    return resolution, max(1, math.ceil(math.sqrt(pixel_area_m2 / target_area_m2)))


def _block_cells(
    block: np.ndarray, row_off: int, transform, to_wgs84, resolution: int, oversample_n: int
) -> Optional[pl.DataFrame]:
    """``h3_cell, value`` of every finite pixel (or sub-point) of a row band."""
    import h3ronpy
    import h3ronpy.vector as h3v

    finite = np.isfinite(block)
    if not finite.any():
        return None

    rows, cols = np.nonzero(finite)
    values = block[rows, cols]
    if oversample_n > 1:
        n = oversample_n
        sub = (np.arange(n) + 0.5) / n
        off_r, off_c = np.meshgrid(sub, sub, indexing="ij")
        off_r, off_c = off_r.ravel(), off_c.ravel()
        rows = np.repeat(rows, n * n) + np.tile(off_r, len(values))
        cols = np.repeat(cols, n * n) + np.tile(off_c, len(values))
        values = np.repeat(values, n * n) / (n * n)
    else:
        rows = rows + 0.5
        cols = cols + 0.5
    px = transform.a * cols + transform.b * (rows + row_off) + transform.c
    py = transform.d * cols + transform.e * (rows + row_off) + transform.f
    lon, lat = to_wgs84.transform(px, py)

    cells = h3v.coordinates_to_cells(np.asarray(lat), np.asarray(lon), resolution)
    # .to_pylist() is needed: wrapping the arro3 array directly in polars used
    # many GB and crashed in group_by.
    cell_list = h3ronpy.cells_to_string(cells).to_pylist()
    return pl.DataFrame({"h3_cell": cell_list, "value": values})


def from_raster_centroid(
    raster_path: str,
    aoi: object = None,
    resolution: int = 10,
    agg: Union[str, "AggregationStrategy"] = "sum",
    row_chunk: int = 500,
) -> pl.DataFrame:
    """Put each raster pixel in the H3 cell of its centre, without polygons.

    Cheaper than :func:`from_raster` when pixels are not much smaller than the
    cells. For a sum, pixels smaller than the cells are assigned at a finer
    resolution and rolled up, and larger pixels are split into sub-points.

    Args:
        raster_path: Raster file.
        aoi: Area the raster is cropped to.
        resolution: H3 resolution of the result.
        agg: ``geohierarchy`` strategy or polars reducer name.
        row_chunk: Raster rows per batch (bounds memory).

    Returns:
        ``h3_cell, value``, one row per cell with data.
    """
    import pyproj

    # Not projected=True: resampling the array would not keep its sum.
    array, transform, crs = raster_ops.read_raster(raster_path, aoi=aoi)
    height, width = array.shape[-2], array.shape[-1]
    to_wgs84 = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    agg_expr = _resolve_pixel_agg(agg)

    assign_resolution = resolution
    oversample_n = 1
    if _is_sum_agg(agg):
        assign_resolution, oversample_n = _sum_assignment(transform, crs, height, width, resolution)

    parts: List[pl.DataFrame] = []
    for row_off in range(0, height, row_chunk):
        row_end = min(row_off + row_chunk, height)
        block = array[..., row_off:row_end, :]
        part = _block_cells(block, row_off, transform, to_wgs84, assign_resolution, oversample_n)
        if part is not None:
            parts.append(part.group_by("h3_cell").agg(agg_expr))

    if not parts:
        return pl.DataFrame({"h3_cell": [], "value": []}, schema={"h3_cell": pl.Utf8, "value": pl.Float64})
    fine = pl.concat(parts).group_by("h3_cell").agg(agg_expr)

    if assign_resolution == resolution:
        return fine
    return resample(fine, target_resolution=resolution, columns=["value"], method="sum")


# Pixel area is computed geodesically: reprojecting the array (projected=True) resamples it and changes its sum.
def _pixel_area_m2(transform, crs, height: int, width: int) -> float:
    """Approximate area of one raster pixel in m^2, without reprojecting/touching the data array.

    If `crs` is already projected (metric), this is exact:
    `abs(transform.a * transform.e)`. If geographic (degrees, the common
    case for WorldPop), pixel width/height are converted at the raster
    window's center latitude via a geodesic (`pyproj.Geod`) calculation --
    accurate to a fraction of a percent for a single pixel, and exact
    enough for *choosing a matching H3 resolution*, which only needs to be
    right to within a factor of a few.
    """
    if crs is not None and crs.is_projected:
        return abs(transform.a * transform.e)

    import pyproj

    center_col, center_row = width / 2.0, height / 2.0
    lon0 = transform.a * center_col + transform.b * center_row + transform.c
    lat0 = transform.d * center_col + transform.e * center_row + transform.f
    lon1 = transform.a * (center_col + 1) + transform.b * center_row + transform.c
    lat1 = transform.d * center_col + transform.e * (center_row + 1) + transform.f

    geod = pyproj.Geod(ellps="WGS84")
    _, _, width_m = geod.inv(lon0, lat0, lon1, lat0)
    _, _, height_m = geod.inv(lon0, lat0, lon0, lat1)
    return abs(width_m * height_m)


def _best_matching_resolution(pixel_area_m2: float, max_resolution: int = 15) -> int:
    """H3 resolution whose average cell area is closest (in log-space) to `pixel_area_m2`."""
    import h3

    best_r, best_diff = 0, float("inf")
    for r in range(max_resolution + 1):
        diff = abs(np.log(h3.average_hexagon_area(r, unit="m^2")) - np.log(pixel_area_m2))
        if diff < best_diff:
            best_r, best_diff = r, diff
    return best_r


def _resolve_pixel_agg(agg: Union[str, "AggregationStrategy"]) -> pl.Expr:
    """Turn `agg` into the single polars aggregation expression `from_raster_centroid` group-by's on."""
    if isinstance(agg, str):
        return getattr(pl.col("value"), agg)().alias("value")
    # A `geohierarchy.aggregation.AggregationStrategy` (e.g. Sum()/Mean()/Max()) --
    # its `upscale_aggs` already returns exactly this kind of expression list.
    exprs = agg.upscale_aggs(["value"])
    return exprs[0]


def resample(
    df: pl.DataFrame,
    target_resolution: int,
    columns: Optional[List[str]] = None,
    value_order: Optional[Dict] = None,
    method: Union[str, Dict[str, str]] = "max",
    h3_column: str = "h3_cell",
) -> pl.DataFrame:
    """Re-aggregate H3 cell data onto a coarser resolution's parent cells.

    Args:
        df: DataFrame with an ``h3_column`` of H3 cell ids.
        target_resolution: Target (coarser) H3 resolution.
        columns: Columns to aggregate; see :func:`aggregate`.
        value_order: See :func:`aggregate`.
        method: Aggregation method(s); see :func:`aggregate`.
        h3_column: Name of the cell-id column.

    Returns:
        Polars DataFrame aggregated at ``target_resolution``.
    """
    try:
        import h3ronpy

        parent_cells = h3ronpy.cells_to_string(
            h3ronpy.change_resolution(h3ronpy.cells_parse(df[h3_column]), target_resolution)
        )
        # `pl.Series(name, values)` silently ignores `name` when `values` is an
        # arro3/Arrow array (an interop quirk) and the resulting Series ends up named
        # `""` instead -- `.with_columns()` then *adds* a bogus empty-named column
        # rather than replacing `h3_column`, leaving cells at their original
        # resolution with no error raised. `.alias(...)` after construction forces
        # the name unambiguously.
        df = df.with_columns(pl.Series(parent_cells).alias(h3_column))
    except ImportError:
        # `h3ronpy` (an optional transitive dep, e.g. via the `geohierarchy` extra) gives an
        # Arrow-native vectorized resolution change -- ~2-3x faster than the per-cell Python
        # loop below, verified to produce identical output to `h3.cell_to_parent`. Fall back
        # to the always-available `h3` package if it isn't installed.
        df = df.with_columns(
            pl.col(h3_column).map_elements(lambda c: h3.cell_to_parent(c, target_resolution), return_dtype=pl.Utf8).alias(h3_column)
        )
    return aggregate(df, columns=columns, value_order=value_order, method=method, h3_column=h3_column)


from geohierarchy.h3_table import _CELL_POLYGON_CHUNK_SIZE, _cell_polygons, to_gdf  # noqa: E402,F401  (one implementation, in geohierarchy)
