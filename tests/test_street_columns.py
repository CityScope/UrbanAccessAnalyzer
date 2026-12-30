import math
import pandas as pd
import polars as pl
import pytest
import shapely

pytest.importorskip("numba")
pytest.importorskip("h3ronpy")
from UrbanAccessAnalyzer import StreetNetwork

from UrbanAccessAnalyzer.street_columns import COLUMNS, PER_KM2, street_centrality

CRS = "EPSG:32618"
X0, Y0 = 327000.0, 4690000.0


def line_network(n=9, step=100.0):
    nodes = pl.DataFrame({"node_id": list(range(n)), "x": [X0 + i * step for i in range(n)], "y": [Y0] * n})
    geom = [shapely.to_wkb(shapely.LineString([(X0 + i * step, Y0), (X0 + (i + 1) * step, Y0)])) for i in range(n - 1)]
    edges = pl.DataFrame({"u": list(range(n - 1)), "v": list(range(1, n)), "length_m": [step] * (n - 1), "geometry_wkb": geom})
    return StreetNetwork(nodes, edges, CRS)


def test_columns_are_in_the_global_schema_with_population_weighted_means():
    import json
    from pycensus.canonical import GLOBAL_SCHEMA_PATH

    schema = {c["feature_name"]: c for c in json.load(open(GLOBAL_SCHEMA_PATH))}
    for name in list(COLUMNS) + list(PER_KM2):
        assert schema[name]["category"] == "transport" and schema[name]["resampling_up"] == "weighted_mean" and schema[name]["resampling_weight"] == "population"
        assert schema[name]["count"] is False


def test_street_centrality_gives_the_columns_and_the_middle_of_a_street_is_most_between():
    df = street_centrality(line_network(), resolution=10)
    assert isinstance(df, pd.DataFrame) and set(COLUMNS) | set(PER_KM2) <= set(df.columns) and df["h3_cell"].is_unique
    assert 0 < df["streetBetweenness1km"].max() <= 1 and df["streetHarmonicCloseness1km"].max() > 0
    assert df["streetLength1km"].max() == pytest.approx(800.0)      # 9 nodes 100 m apart: the street within 1 km of the middle, 800 m


def test_a_column_subset_and_unknown_columns():
    df = street_centrality(line_network(), columns=["streetBetweenness1km"])
    assert list(df.columns) == ["h3_cell", "streetBetweenness1km"]
    with pytest.raises(ValueError):
        street_centrality(line_network(), columns=["streetPagerank"])


def test_per_km2_columns_divide_by_the_area_of_the_circle():
    df = street_centrality(line_network(), columns=["streetLength_per_km2_radius_1km", "nNodes_per_km2_radius_1km"])
    assert list(df.columns) == ["h3_cell", "streetLength_per_km2_radius_1km", "nNodes_per_km2_radius_1km"]
    assert df["streetLength_per_km2_radius_1km"].max() == pytest.approx(0.8 / math.pi)      # 800 m of street in a circle of pi km2
    assert df["nNodes_per_km2_radius_1km"].max() == 0      # a line has no node with 3 edges
