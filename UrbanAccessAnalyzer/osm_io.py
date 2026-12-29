"""OpenStreetMap into Polars.

* Street networks (:func:`load_pbf`): a ``.osm.pbf`` read by DuckDB's ``ST_ReadOSM`` into a directed edge table
  (``u, v, length_m, highway, oneway, geometry_wkb``); lengths are haversine (r = 6371008.8 m), no projection.
* Points of interest (:func:`load_pois` and wrappers such as :func:`schools`): features by tag from the same extract
  (``pygeofeatures.osm``). Downloads and reads are cached; very small areas without an extract are asked to Overpass.

Highway profiles follow https://wiki.openstreetmap.org/wiki/Key:highway; extracts come from Geofabrik
(https://download.geofabrik.de/index-v1.json); tags: https://wiki.openstreetmap.org/wiki/Map_features.
"""

from __future__ import annotations

from typing import Optional

import duckdb
import geopandas as gpd
import polars as pl
import shapely
from pygeofeatures.osm import duckdb_connection, load_features, tag_columns

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable


EARTH_RADIUS_M = 6_371_008.8

WALK_HIGHWAYS = {
    "footway", "pedestrian", "path", "living_street", "steps",
    "residential", "service", "unclassified", "track",
    # Pedestrians can legally walk along (usually via a sidewalk/shoulder) every
    # vehicle-carrying road type except motorways/motorway_links -- the previous
    # narrower set silently dropped primary/secondary/tertiary/trunk roads from
    # the walk network, which fragments pedestrian routing anywhere those are
    # the only road serving a block (a real issue in car-oriented street grids
    # like Guadalajara's, where sidewalks along arterials are the only walkable
    # connection between residential clusters).
    #
    # network_type="all", the default for street networks, does not use this set.
    "trunk", "trunk_link", "primary", "primary_link",
    "secondary", "secondary_link", "tertiary", "tertiary_link",
}
BIKE_HIGHWAYS = {
    "cycleway", "path", "residential", "living_street",
    "unclassified", "service", "track",
}
DRIVE_HIGHWAYS = {
    "motorway", "motorway_link", "trunk", "trunk_link", "primary",
    "primary_link", "secondary", "secondary_link", "tertiary",
    "tertiary_link", "residential", "unclassified", "service", "living_street",
}
PRIMARY_HIGHWAYS = {
    "trunk", "trunk_link", "primary", "primary_link", "secondary",
    "secondary_link", "tertiary", "tertiary_link", "residential",
    "unclassified", "service", "living_street",
}

NETWORK_PROFILES = {
    "walk": {"highways": WALK_HIGHWAYS, "extra_tags": {"foot": {"yes"}}},
    "bike": {"highways": BIKE_HIGHWAYS, "extra_tags": {"bicycle": {"yes"}}},
    "drive": {"highways": DRIVE_HIGHWAYS, "extra_tags": {}},
    "all": {"highways": None, "extra_tags": {}},
    "walk+bike": {
        "highways": WALK_HIGHWAYS | BIKE_HIGHWAYS,
        "extra_tags": {"foot": {"yes"}, "bicycle": {"yes"}},
    },
    "walk+bike+primary": {
        "highways": WALK_HIGHWAYS | BIKE_HIGHWAYS | PRIMARY_HIGHWAYS,
        "extra_tags": {"foot": {"yes"}, "bicycle": {"yes"}},
    },
}


def _write_poly_file(aoi: gpd.GeoDataFrame | gpd.GeoSeries, poly_path: str) -> None:
    """Write AOI geometry to a .poly file in Osmosis format.

    Handles Polygons, MultiPolygons, and interior rings (holes). Kept for
    compatibility with Geofabrik/osmium-style clipping workflows; the
    duckdb-based loader in this module clips by bounding box + point-in-polygon
    instead and does not need this file.

    Args:
        aoi: AOI geometry.
        poly_path: Destination path for the .poly file.
    """
    geom = aoi.to_crs(4326).union_all()
    with open(poly_path, "w") as f:
        f.write("aoi\n")

        def write_ring(coords, ring_id, is_hole=False):
            prefix = "!" if is_hole else ""
            f.write(f"{prefix}{ring_id}\n")
            for x, y in coords:
                f.write(f"  {x:.7f} {y:.7f}\n")
            f.write("END\n")

        ring_counter = 1
        polygons = []
        if geom.geom_type == "Polygon":
            polygons.append(geom)
        elif geom.geom_type == "MultiPolygon":
            polygons.extend(geom.geoms)
        else:
            raise ValueError(f"Unsupported geometry type for .poly file: {geom.geom_type}")

        for poly in polygons:
            write_ring(poly.exterior.coords, ring_counter)
            ring_counter += 1
            for interior in poly.interiors:
                write_ring(interior.coords, ring_counter, is_hole=True)
                ring_counter += 1
        f.write("END\n")


def _tag_value(column: str, key: str) -> pl.Expr:
    """Polars expression extracting a single OSM tag value from a tags-list column.

    Args:
        column: Name of the ``list[struct[key, value]]`` column produced by
            ``ST_ReadOSM``.
        key: OSM tag key to extract (e.g. ``"highway"``).

    Returns:
        A ``pl.Expr`` yielding the tag's string value, or ``null`` if absent.
    """
    return (
        pl.col(column)
        .list.eval(pl.element().filter(pl.element().struct.field("key") == key).struct.field("value"))
        .list.first()
    )


def _empty_network() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Node and edge tables with no rows."""
    return (
        pl.DataFrame(schema={"node_id": pl.Int64, "lon": pl.Float64, "lat": pl.Float64}),
        pl.DataFrame(
            schema={
                "u": pl.Int64, "v": pl.Int64, "length_m": pl.Float64,
                "highway": pl.Utf8, "oneway": pl.Boolean, "geometry_wkb": pl.Binary,
                "edge_uid": pl.Int64,
            }
        ),
    )


def _read_pbf_nodes(
    con, pbf_path: str, aoi: Optional[gpd.GeoDataFrame | gpd.GeoSeries], bbox_margin_deg: float
) -> pl.DataFrame:
    """OSM nodes, limited to the padded bounding box of ``aoi``."""
    where_bbox = ""
    if aoi is not None:
        minx, miny, maxx, maxy = aoi.to_crs(4326).total_bounds
        where_bbox = (
            f" AND lat BETWEEN {miny - bbox_margin_deg} AND {maxy + bbox_margin_deg}"
            f" AND lon BETWEEN {minx - bbox_margin_deg} AND {maxx + bbox_margin_deg}"
        )

    return con.sql(   # sql(): in duckdb 2 execute() no longer gives a result with .pl()
        f"SELECT id AS node_id, lat, lon FROM ST_ReadOSM('{pbf_path}') WHERE kind = 'node'{where_bbox}"
    ).pl()


def _read_pbf_ways(con, pbf_path: str, nodes: pl.DataFrame) -> pl.DataFrame:
    """Ways with a ``highway`` tag that use at least one of ``nodes``."""
    # Filter inside SQL: loading every way of a large extract ran out of memory.
    # Only the tags used below are extracted, not the full tag map.
    con.register("_nodes_bbox", nodes)
    return con.sql(
        """
        SELECT
            id AS way_id,
            refs,
            tags['highway'] AS highway,
            tags['foot'] AS foot,
            tags['access'] AS access_tag,
            tags['bicycle'] AS bicycle,
            tags['oneway'] AS oneway_tag
        FROM ST_ReadOSM(?) w
        WHERE kind = 'way' AND refs IS NOT NULL
          AND tags['highway'] IS NOT NULL
          AND EXISTS (
              SELECT 1 FROM UNNEST(w.refs) AS ref(node_id)
              WHERE ref.node_id IN (SELECT node_id FROM _nodes_bbox)
          )
        """,
        params=[pbf_path],
    ).pl()


def _filter_ways(ways: pl.DataFrame, profile: dict) -> pl.DataFrame:
    """Ways allowed by a network profile."""
    allowed_highways = profile["highways"]
    keep_mask = pl.lit(True) if allowed_highways is None else pl.col("highway").is_in(list(allowed_highways))
    for tag_key, allowed_values in profile["extra_tags"].items():
        keep_mask = keep_mask | pl.col(tag_key).is_in(list(allowed_values))
    # Walking profiles (those with "foot" tags) also drop ways that forbid pedestrians.
    if "foot" in profile["extra_tags"]:
        # fill_null(False): a null mask would drop every untagged way.
        foot_prohibited = pl.col("foot").is_in(["no", "private", "use_sidepath"]).fill_null(False)
        access_prohibited = pl.col("access_tag").is_in(["no", "private"]).fill_null(False) & ~pl.col(
            "foot"
        ).is_in(["yes", "permissive", "designated"]).fill_null(False)
        keep_mask = keep_mask & ~foot_prohibited & ~access_prohibited
    return ways.filter(keep_mask & pl.col("highway").is_not_null())


def _way_segments(ways: pl.DataFrame, nodes: pl.DataFrame) -> pl.DataFrame:
    """One row per consecutive node pair of each way, with end coordinates."""
    segments = (
        ways.with_row_index("way_row")
        .explode("refs")
        .rename({"refs": "u"})
        .with_columns(pl.col("u").shift(-1).over("way_row").alias("v"))
        .filter(pl.col("v").is_not_null())
    )
    # The inner joins drop segments that use out-of-bbox nodes.
    return (
        segments.join(nodes.rename({"node_id": "u", "lon": "u_lon", "lat": "u_lat"}), on="u", how="inner")
        .join(nodes.rename({"node_id": "v", "lon": "v_lon", "lat": "v_lat"}), on="v", how="inner")
    )


def _measure_segments(segments: pl.DataFrame, use_oneway: bool) -> pl.DataFrame:
    """Add haversine ``length_m``, ``is_oneway`` and ``edge_uid``."""
    lat1, lat2 = pl.col("u_lat").radians(), pl.col("v_lat").radians()
    dlat = lat2 - lat1
    dlon = (pl.col("v_lon") - pl.col("u_lon")).radians()
    a = (dlat / 2).sin() ** 2 + lat1.cos() * lat2.cos() * (dlon / 2).sin() ** 2
    length_expr = 2 * EARTH_RADIUS_M * a.sqrt().arcsin()
    return segments.with_columns(
        length_expr.alias("length_m"),
        (pl.lit(use_oneway) & (pl.col("oneway_tag") == "yes")).fill_null(False).alias("is_oneway"),
        pl.int_range(pl.len()).alias("edge_uid"),
    )


def _directed_edges(segments: pl.DataFrame) -> pl.DataFrame:
    """One edge per travel direction, with WKB line geometry."""
    forward = segments.select("u", "v", "length_m", "highway", "u_lon", "u_lat", "v_lon", "v_lat", "is_oneway", "edge_uid")
    backward = (
        segments.filter(~pl.col("is_oneway"))
        .select(
            pl.col("v").alias("u"), pl.col("u").alias("v"), "length_m", "highway",
            pl.col("v_lon").alias("u_lon"), pl.col("v_lat").alias("u_lat"),
            pl.col("u_lon").alias("v_lon"), pl.col("u_lat").alias("v_lat"),
            "is_oneway", "edge_uid",
        )
    )
    edges = pl.concat([forward, backward], how="vertical")

    coords = edges.select("u_lon", "u_lat", "v_lon", "v_lat").to_numpy()
    lines = shapely.linestrings(coords.reshape(-1, 2, 2))
    wkb = shapely.to_wkb(lines)

    return edges.with_columns(
        pl.Series("geometry_wkb", wkb, dtype=pl.Binary),
        pl.col("is_oneway").alias("oneway"),
    ).drop("u_lon", "u_lat", "v_lon", "v_lat", "is_oneway")


def load_pbf(
    pbf_path: str,
    aoi: Optional[gpd.GeoDataFrame | gpd.GeoSeries] = None,
    network_type: str = "walk",
    bbox_margin_deg: float = 0.02,
    ignore_oneway: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Read a street network from a ``.osm.pbf`` file (DuckDB + Polars).

    Args:
        pbf_path: Local ``.osm.pbf`` file.
        aoi: Nodes are limited to its bounding box; None reads the whole file.
        network_type: A key of :data:`NETWORK_PROFILES`.
        bbox_margin_deg: Padding of the bounding box in degrees.
        ignore_oneway: Emit both directions of every way. ``oneway`` tags are
            never applied when ``network_type`` is ``"walk"``.

    Returns:
        ``(nodes, edges)``. Nodes: ``node_id, lon, lat``. Edges: ``u, v,
        length_m, highway, oneway, geometry_wkb, edge_uid``, one row per
        travel direction; both directions of a segment share ``edge_uid``.

    Raises:
        ValueError: If ``network_type`` is not a known profile.
    """
    if network_type not in NETWORK_PROFILES:
        raise ValueError(f"Unknown network_type: {network_type!r}. Choose one of {list(NETWORK_PROFILES)}.")
    profile = NETWORK_PROFILES[network_type]

    con = duckdb_connection()
    nodes_all = _read_pbf_nodes(con, pbf_path, aoi, bbox_margin_deg)
    if nodes_all.is_empty():
        con.close()
        return _empty_network()

    ways = _read_pbf_ways(con, pbf_path, nodes_all)
    con.close()
    if ways.is_empty():
        return _empty_network()

    ways = _filter_ways(ways, profile)
    if ways.is_empty():
        return _empty_network()

    segments = _way_segments(ways, nodes_all)
    if segments.is_empty():
        return _empty_network()

    # oneway binds vehicles, not pedestrians: walking graphs ignore it.
    segments = _measure_segments(segments, network_type != "walk" and not ignore_oneway)
    edges = _directed_edges(segments)

    used_node_ids = pl.concat([edges.select(pl.col("u").alias("node_id")), edges.select(pl.col("v").alias("node_id"))]).unique()
    nodes = nodes_all.join(used_node_ids, on="node_id", how="inner")

    return nodes, edges


def load_pois(tags: object, bounds: object, pbf_path: Optional[str] = None) -> pl.DataFrame:
    """The OSM features with some tags that touch an area.

    Args:
        tags: ``{key: value}``, ``{key: [values]}`` or ``{key: "*"}`` for any
            value; all the tags of a mapping must be there. A list of mappings
            asks for any of them, e.g.
            ``[{"amenity": ["pharmacy", "dentist"]}, {"healthcare": "*"}]``.
        bounds: GeoDataFrame, GeoSeries, geometry in EPSG:4326 or
            ``(west, south, east, north)``.
        pbf_path: The ``.osm.pbf`` file; None finds the smallest Geofabrik
            extract of the area in the shared cache, downloaded if missing.

    Returns:
        One row per feature: WKB ``geometry`` (EPSG:4326), ``osm_type``,
        ``osm_id`` and one column per OSM tag.
    """
    return tag_columns(load_features(tags, bounds, pbf_path))


def _gdf_to_polars(gdf: gpd.GeoDataFrame) -> pl.DataFrame:
    """Convert a GeoDataFrame to a Polars DataFrame with a WKB ``geometry`` column.

    This is the sanctioned conversion point from the geopandas I/O boundary
    into the package's internal Polars representation.

    Args:
        gdf: Source GeoDataFrame.

    Returns:
        Polars DataFrame with all non-geometry columns preserved and a binary
        ``geometry`` column holding WKB.
    """
    wkb = shapely.to_wkb(gdf.geometry.to_numpy())
    df = pl.from_pandas(gdf.drop(columns=[gdf.geometry.name]))
    return df.with_columns(pl.Series("geometry", wkb, dtype=pl.Binary))


def green_areas(bounds: object, min_area: float = 200, min_width: float = 10, buffer: float = 5, pbf_path: Optional[str] = None) -> pl.DataFrame:
    """Read green-space polygons (parks, gardens, forests, grass) from OSM.

    Applies an erosion-dilation-erosion sequence (shrink by ``min_width``,
    grow back by ``buffer + min_width``, shrink by ``buffer``) to merge
    adjacent slivers and drop features narrower than ``min_width``, matching
    common walkable-green-space definitions used in accessibility studies.

    Args:
        bounds: AOI geometry.
        min_area: Minimum polygon area (m²) to keep.
        min_width: Minimum feature width (m) to keep (erosion radius).
        buffer: Extra buffer (m) applied during the dilation step.
        pbf_path: See :func:`load_pois`.

    Returns:
        Polars DataFrame with a WKB ``geometry`` column, in the CRS of ``bounds``.
    """
    tags = [{"leisure": ["garden", "park"]}, {"landuse": ["greenfield", "grass", "forest"]}]
    gdf = _polars_wkb_to_gdf(load_features(tags, bounds, pbf_path).select("geometry"), crs=4326)
    out_crs = getattr(bounds, "crs", None) or 4326
    if gdf.empty:
        return _gdf_to_polars(gdf.to_crs(out_crs))
    crs = gdf.estimate_utm_crs()
    gdf = gdf.to_crs(crs)
    gdf = gdf[gdf.geometry.area > min_area]
    merged = gdf.geometry.union_all()
    merged = shapely.buffer(merged, -min_width, quad_segs=2)
    merged = shapely.buffer(merged, buffer + min_width, quad_segs=2)
    merged = shapely.buffer(merged, -buffer, quad_segs=2)
    result = gpd.GeoDataFrame({}, geometry=shapely.get_parts(merged), crs=crs).to_crs(out_crs)
    return _gdf_to_polars(result)


def _polars_wkb_to_gdf(df: pl.DataFrame, crs) -> gpd.GeoDataFrame:
    """Reconstruct a GeoDataFrame from a Polars DataFrame with a WKB ``geometry`` column."""
    geom = shapely.from_wkb(df["geometry"].to_numpy())
    return gpd.GeoDataFrame(df.drop("geometry").to_pandas(), geometry=geom, crs=crs)


def bus_stops(bounds: object, pbf_path: Optional[str] = None) -> pl.DataFrame:
    """Read bus stop points from OSM (``highway=bus_stop``).

    Args:
        bounds: See :func:`load_pois`.
        pbf_path: See :func:`load_pois`.

    Returns:
        One row per POI (WKB geometry in EPSG:4326 and its OSM tags).
    """
    return load_pois({"highway": "bus_stop"}, bounds, pbf_path)


def schools(bounds: object, pbf_path: Optional[str] = None) -> pl.DataFrame:
    """Read school points/polygons from OSM (``amenity=school``).

    Args:
        bounds: See :func:`load_pois`.
        pbf_path: See :func:`load_pois`.

    Returns:
        One row per POI (WKB geometry in EPSG:4326 and its OSM tags).
    """
    return load_pois({"amenity": "school"}, bounds, pbf_path)


def healthcare(bounds: object, pbf_path: Optional[str] = None) -> pl.DataFrame:
    """Read healthcare facilities from OSM (hospitals, clinics, doctors, ``healthcare=*``).

    Args:
        bounds: See :func:`load_pois`.
        pbf_path: See :func:`load_pois`.

    Returns:
        One row per POI (WKB geometry in EPSG:4326 and its OSM tags).
    """
    return load_pois([{"amenity": ["hospital", "clinic", "doctors", "healthcare"]}, {"healthcare": "*"}], bounds, pbf_path)


def groceries(bounds: object, pbf_path: Optional[str] = None) -> pl.DataFrame:
    """Read grocery/supermarket/market POIs from OSM (``shop=supermarket|grocery|convenience``, ``amenity=marketplace``).

    Args:
        bounds: See :func:`load_pois`.
        pbf_path: See :func:`load_pois`.

    Returns:
        One row per POI (WKB geometry in EPSG:4326 and its OSM tags).
    """
    return load_pois([{"shop": ["supermarket", "grocery", "convenience"]}, {"amenity": "marketplace"}], bounds, pbf_path)


def shops(bounds: object, pbf_path: Optional[str] = None) -> pl.DataFrame:
    """Read all shop POIs from OSM (``shop=*``).

    Args:
        bounds: See :func:`load_pois`.
        pbf_path: See :func:`load_pois`.

    Returns:
        One row per POI (WKB geometry in EPSG:4326 and its OSM tags).
    """
    return load_pois({"shop": "*"}, bounds, pbf_path)


def restaurants(bounds: object, pbf_path: Optional[str] = None) -> pl.DataFrame:
    """Read restaurant/bar/pub/cafe/fast-food POIs from OSM (``amenity=...``).

    Args:
        bounds: See :func:`load_pois`.
        pbf_path: See :func:`load_pois`.

    Returns:
        One row per POI (WKB geometry in EPSG:4326 and its OSM tags).
    """
    return load_pois({"amenity": ["restaurant", "bar", "pub", "cafe", "fast_food"]}, bounds, pbf_path)


def libraries(bounds: object, pbf_path: Optional[str] = None) -> pl.DataFrame:
    """Read library POIs from OSM (``amenity=library``).

    Args:
        bounds: See :func:`load_pois`.
        pbf_path: See :func:`load_pois`.

    Returns:
        One row per POI (WKB geometry in EPSG:4326 and its OSM tags).
    """
    return load_pois({"amenity": "library"}, bounds, pbf_path)


def pharmacies(bounds: object, pbf_path: Optional[str] = None) -> pl.DataFrame:
    """Read pharmacy POIs from OSM (``amenity=pharmacy``).

    Args:
        bounds: See :func:`load_pois`.
        pbf_path: See :func:`load_pois`.

    Returns:
        One row per POI (WKB geometry in EPSG:4326 and its OSM tags).
    """
    return load_pois({"amenity": "pharmacy"}, bounds, pbf_path)


def gyms(bounds: object, pbf_path: Optional[str] = None) -> pl.DataFrame:
    """Read gym POIs from OSM (``leisure=fitness_centre``, ``amenity=gym``).

    Args:
        bounds: See :func:`load_pois`.
        pbf_path: See :func:`load_pois`.

    Returns:
        One row per POI (WKB geometry in EPSG:4326 and its OSM tags).
    """
    return load_pois([{"leisure": "fitness_centre"}, {"amenity": "gym"}], bounds, pbf_path)


def cinemas(bounds: object, pbf_path: Optional[str] = None) -> pl.DataFrame:
    """Read cinema POIs from OSM (``amenity=cinema``).

    Args:
        bounds: See :func:`load_pois`.
        pbf_path: See :func:`load_pois`.

    Returns:
        One row per POI (WKB geometry in EPSG:4326 and its OSM tags).
    """
    return load_pois({"amenity": "cinema"}, bounds, pbf_path)


def tag_query(key: str, value: str) -> Callable:
    """Build a POI query function for any OSM tag, e.g. ``tag_query("amenity", "dentist")``.

    The returned function has the same signature as the named queries above
    (:func:`schools`, :func:`groceries`, ...):
    ``query(bounds, pbf_path=None) -> pl.DataFrame``. Use ``value="*"`` to
    match any value of ``key``.
    Tag reference: https://wiki.openstreetmap.org/wiki/Map_features

    Args:
        key: OSM tag key, e.g. ``"amenity"``.
        value: Tag value, or ``"*"`` for any value.

    Returns:
        A function ``query(bounds, pbf_path=None) -> pl.DataFrame``.
    """

    def _query(bounds, pbf_path: Optional[str] = None) -> pl.DataFrame:
        return load_pois({key: value}, bounds, pbf_path)

    _query.__name__ = f"{key}_{value}".replace("*", "any")
    return _query
