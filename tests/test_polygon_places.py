"""Places that are polygons (schools in OSM) snap to the network like points."""

import numpy as np
import polars as pl
import shapely

from UrbanAccessAnalyzer import graph_ops


def test_polygon_places_snap():
    nodes = pl.DataFrame({"node_id": [0, 1], "x": [0.0, 100.0], "y": [0.0, 0.0]})
    edges = pl.DataFrame(
        {"u": [0], "v": [1], "length_m": [100.0], "geometry_wkb": shapely.to_wkb([shapely.LineString([(0, 0), (100, 0)])])},
        schema_overrides={"geometry_wkb": pl.Binary},
    )
    places = np.array([shapely.box(40, 5, 60, 25), shapely.Point(100, 3)])
    new_nodes, _, ids = graph_ops.snap_points(nodes, edges, places)
    assert new_nodes.filter(pl.col("node_id") == ids[0])["x"].item() == 50.0
    assert ids[1] == 1
    assert graph_ops.nearest_nodes(nodes, places[1:]) == [1]
