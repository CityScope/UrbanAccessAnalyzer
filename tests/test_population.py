import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
import pytest
import shapely
from affine import Affine
from rasterio.crs import CRS

from UrbanAccessAnalyzer import population, raster_ops
from UrbanAccessAnalyzer.isochrones.edge_access import exact_edge_access

UTM = CRS.from_epsg(32630)
TRANSFORM = Affine(100, 0, 500000, 0, -100, 4400000)
LEVELS = ["A100", "F"]


def _offer():
    line = shapely.LineString([(500000, 4399950), (500400, 4399950)])
    return gpd.GeoDataFrame({"level_of_service": ["A100"]}, geometry=[line], crs=UTM)


def _matrix():
    return pd.DataFrame({"density": [0.0], 200: ["A100"]})


def test_level_of_service_on_pixels():
    out = population.level_of_service(
        np.full((4, 4), 10.0), _offer(), _matrix(), LEVELS, transform=TRANSFORM, crs=UTM
    )
    assert len(out) == 16
    assert set(out["level_of_service_demand"]) == {"A100"}
    assert "A100" in set(out["level_of_service_offer"])
    with pytest.raises(NotImplementedError):
        population.level_of_service(np.ones((2, 2)), _offer(), _matrix(), LEVELS, polygons=_offer())


def test_density_of_polygons_with_a_buffer():
    big = shapely.box(500000, 4399000, 501000, 4400000)
    tiny = shapely.box(501000, 4399000, 501010, 4399010)
    data = gpd.GeoDataFrame({"pop": [1000.0, 5.0]}, geometry=[big, tiny], crs=UTM)
    raster, transform, _, _ = population._rasterize_population(data, "pop", 100)
    assert raster.sum() == pytest.approx(1005)
    out = population.density(data, buffer=200, population_column="pop", return_raster=False)
    assert out["pop_density"].iloc[0] > out["pop_density"].iloc[1] > 0


def test_density_polygons_from_array():
    out = population.density(np.full((3, 3), 1.0), transform=TRANSFORM, crs=UTM, return_raster=False)
    assert len(out) == 9 and "pop_density" in out


def test_rasterize_text_background():
    data = gpd.GeoDataFrame({"v": ["a"]}, geometry=[shapely.box(500010, 4399910, 500090, 4399990)], crs=UTM)
    out = raster_ops.rasterize(data, TRANSFORM, (2, 2), UTM, value_column="v", background_value="none")
    assert out[0, 0] == "a" and out[1, 1] == "none"


def test_exact_edge_access_ignores_unknown_nodes():
    edges = pl.DataFrame(
        {"u": [1], "v": [2], "length_m": [10.0], "geometry_wkb": [shapely.to_wkb(shapely.LineString([(0, 0), (10, 0)]))]}
    )
    order = pl.DataFrame({"access_score": [1.0], "rank": [0]})
    tiers = {1.0: pl.DataFrame({"node_id": [1, 99], "remaining_dist": [100.0, 100.0]})}
    assert exact_edge_access(edges, order, tiers)["access_score"].to_list() == [1.0]
