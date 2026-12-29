"""Aggregate UAA's edge results onto any polygon layer (H3 grid, boundaries) with ``geohierarchy.edges_to_level``.

Converts the Polars / WKB edge table to a GeoDataFrame and handles non-numeric columns, which geohierarchy's
``Max`` / ``Min`` cannot take. ``geohierarchy`` is an optional dependency (extra ``geohierarchy``), imported only when
a function here is called.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Union

import geopandas as gpd
import numpy as np
import polars as pl
import shapely

NUMERIC_DTYPES = (
    pl.Int8, pl.Int16, pl.Int32, pl.Int64,
    pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
    pl.Float32, pl.Float64,
)


def _import_geohierarchy():
    try:
        from geohierarchy import edges_to_level as gh_edges_to_level
        from geohierarchy.aggregation import Max, Min
    except ImportError as e:
        raise ImportError(
            "Polygon/H3 aggregation requires the 'geohierarchy' extra: "
            "pip install urbanaccessanalyzer[geohierarchy]"
        ) from e
    return gh_edges_to_level, Max, Min


def edges_to_level(
    edges_df: pl.DataFrame,
    level_gdf: gpd.GeoDataFrame,
    id_col: str,
    columns: Union[str, List[str]],
    agg: object = None,
    geometry_col: str = "geometry",
    crs: object = None,
) -> gpd.GeoDataFrame:
    """Aggregate columns of a Polars WKB edge table onto polygons, weighted by length (``geohierarchy.edges_to_level``).

    Non-numeric columns under ``Max`` / ``Min`` are encoded as sorted integer codes and decoded back, so labels work.

    Args:
        edges_df: Polars DataFrame with a WKB ``geometry_col`` column plus
            the attribute columns to aggregate.
        level_gdf: Target polygon GeoDataFrame to aggregate onto -- an H3
            grid, an administrative boundary layer, or any other polygon
            layer.
        id_col: Name of the unique id column in ``level_gdf``.
        columns: Column name or list of column names in ``edges_df`` to
            aggregate onto ``level_gdf``.
        agg: Aggregation strategy (a
            :class:`~geohierarchy.aggregation.AggregationStrategy` instance)
            applied to every column, or a per-column
            ``{column: AggregationStrategy}`` mapping. Defaults to
            :class:`~geohierarchy.aggregation.Mean` for every column, per
            :func:`geohierarchy.edges_to_level`.
        geometry_col: Name of the WKB geometry column in ``edges_df``.
        crs: Coordinate reference system the result should use. Defaults to
            ``level_gdf``'s own CRS.

    Returns:
        A copy of ``level_gdf`` with ``id_col``, geometry, and the
        aggregated ``columns`` -- one row per polygon.

    Raises:
        ImportError: If the optional ``geohierarchy`` dependency isn't
            installed.
    """
    gh_edges_to_level, Max, Min = _import_geohierarchy()

    if isinstance(columns, str):
        columns = [columns]

    geoms = shapely.from_wkb(edges_df[geometry_col].to_numpy())
    edges_gdf = gpd.GeoDataFrame(
        edges_df.drop(geometry_col).to_pandas(), geometry=geoms, crs=crs or level_gdf.crs
    )

    agg_by_col: Dict[str, object] = agg if isinstance(agg, dict) else {col: agg for col in columns}

    decoders: Dict[str, np.ndarray] = {}
    for col in columns:
        strategy = agg_by_col.get(col)
        if isinstance(strategy, (Max, Min)) and edges_gdf[col].dtype.kind not in "iuf":
            categories = np.sort(edges_gdf[col].dropna().unique())
            code_map = {v: i for i, v in enumerate(categories)}
            edges_gdf[col] = edges_gdf[col].map(code_map)
            decoders[col] = categories

    result = gh_edges_to_level(
        edges_gdf,
        level_gdf,
        id_col=id_col,
        columns=columns,
        agg=agg,
        geometry_col="geometry",
        crs=crs,
    )

    for col, categories in decoders.items():
        codes = result[col].to_numpy()
        valid = ~np.isnan(codes.astype(float)) if codes.dtype.kind == "f" else np.ones(len(codes), dtype=bool)
        decoded = np.full(len(codes), None, dtype=object)
        rounded = np.where(valid, np.nan_to_num(codes).round().astype(int), 0)
        decoded[valid] = categories[rounded[valid]]
        result[col] = decoded

    return result
