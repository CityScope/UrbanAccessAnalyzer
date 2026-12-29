"""Level of service offered against level of service demanded by population density, on rasters.

:func:`level_of_service` rasterises an offer layer (e.g. isochrone access scores), derives the demand from smoothed
population density and reports ``difference`` = demand level index minus offer level index.

WorldPop download and region lookup live in :mod:`pycensus.demography.population.worldwide.worldpop` (extra
``urbanaccessanalyzer[census]``) and are re-exported here.
"""

from __future__ import annotations

import copy
import os
from typing import Optional

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import polars as pl
from affine import Affine
from rasterio.features import geometry_mask, rasterize as rio_rasterize
from rasterio.transform import from_origin

from . import raster_ops as raster_utils

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Union

try:
    from pycensus.demography.population.worldwide.worldpop import download_worldpop_population, get_country_region
except ImportError:

    def download_worldpop_population(*args: object, **kwargs: object) -> None:
        """Raise ``ImportError`` because the ``census`` extra is not installed.

        Args:
            *args: Ignored.
            **kwargs: Ignored.

        Raises:
            ImportError: Always -- install ``urbanaccessanalyzer[census]``
                (which pulls in ``pycensus``) to use this function.
        """
        raise ImportError(
            "WorldPop functionality requires the 'census' extra: pip install urbanaccessanalyzer[census]"
        )

    def get_country_region(*args: object, **kwargs: object) -> None:
        """Raise ``ImportError`` because the ``census`` extra is not installed.

        Args:
            *args: Ignored.
            **kwargs: Ignored.

        Raises:
            ImportError: Always -- install ``urbanaccessanalyzer[census]``
                (which pulls in ``pycensus``) to use this function.
        """
        raise ImportError(
            "WorldPop functionality requires the 'census' extra: pip install urbanaccessanalyzer[census]"
        )

def ls_str_to_int(arr: np.ndarray,ref_list: list) -> np.ndarray:
    # Create a mapping dict from value -> index
    """Encode level-of-service labels as their index in ``ref_list`` (labels not in the list get ``len(ref_list)``).

    Args:
        arr: Array of labels.
        ref_list: The labels from best to worst.

    Returns:
        Integer array of the same shape.
    """
    mapping = {v: i for i, v in enumerate(ref_list)}

    # Vectorized mapping using np.vectorize
    map_func = np.vectorize(lambda x: mapping.get(x, len(ref_list)))

    result = map_func(arr)
    return result

def ls_int_to_str(arr: np.ndarray,ref_list: list) -> np.ndarray:
    # Make lookup table with extra '' for out-of-list values
    """Decode indices back to level-of-service labels (``len(ref_list)`` becomes ``""``).

    Args:
        arr: Integer array from :func:`ls_str_to_int`.
        ref_list: The labels from best to worst.

    Returns:
        Array of labels.
    """
    lut = np.array(ref_list + [""])

    # Map values back
    decoded = lut[arr]
    return decoded

def level_of_service_difference(offer: np.ndarray,demand: np.ndarray,level_of_services: list) -> np.ndarray:
    """Level steps from offer to demand (positive: more service offered than the density calls for).

    Args:
        offer: Level-of-service labels offered.
        demand: Level-of-service labels the population density calls for.
        level_of_services: The labels from best to worst.

    Returns:
        Integer array: demand index minus offer index.
    """
    difference = ls_str_to_int(demand,level_of_services) - ls_str_to_int(offer,level_of_services)
    return difference


def filter_population_by_streets(streets_gdf: gpd.GeoDataFrame,population: PathOrRaster,street_buffer: float,aoi: object = None,transform: Optional[Affine] = None,crs: object = None,min_population:float=0,scale:bool=True,population_column: str = 'population') -> Union[np.ndarray, gpd.GeoDataFrame, tuple]:
    """Keep only the population that lives within ``street_buffer`` metres of a street, rescaled to the original total.

    Args:
        streets_gdf: Street lines.
        population: Population raster path, array, or GeoDataFrame.
        street_buffer: Distance from the streets, in metres.
        aoi: Optional area to crop to.
        transform: Affine transform (needed when ``population`` is an array).
        crs: CRS (needed when ``population`` is an array).
        min_population: Pixels below this population are dropped.
        scale: Rescale the kept population to the original total.
        population_column: Population column when ``population`` is a GeoDataFrame.

    Returns:
        The filtered population, in the same form as the input.
    """
    streets_gdf = streets_gdf.to_crs(streets_gdf.estimate_utm_crs())
    streets_gdf.geometry = streets_gdf.geometry.simplify(street_buffer/2).buffer(street_buffer,resolution=4)
    
    if isinstance(population,str):
        raster, transform, crs = raster_utils.read_raster(population,aoi,nodata=0, projected=False)
    elif isinstance(population,np.ndarray):
        if (transform is None) or (crs is None):
            raise Exception("If providing a population np.ndarray transform and crs are required")
        
        raster = copy.copy(population)
    else:
        if scale:
            total_population = np.nansum(population[population_column])

        population = population.to_crs(streets_gdf.crs)
        population = population[~population[population_column].isna()]
        population = population[population[population_column] > min_population]
        population = population[population.intersects(streets_gdf.union_all())]

        if scale:
            population[population_column] *= total_population / np.sum(population[population_column])

        return population
    
    streets_gdf['value'] = 1
    streets_raster = raster_utils.rasterize(gdf=streets_gdf[['value','geometry']].to_crs(crs),shape=raster,transform=transform,crs=crs,value_column='value',background_value=0)
    
    if scale:
        total_population = np.nansum(raster)

    raster[np.isnan(raster)] = 0
    raster[raster <= min_population] = 0 
    raster[streets_raster == 0] = 0 
    if scale:
        raster *= total_population / np.sum(raster)

    if isinstance(population,str):
        return raster, transform, crs 
    
    return raster


def _rasterize_population(
    population: gpd.GeoDataFrame, column: str, resolution: float, aoi: object = None
) -> tuple[np.ndarray, Affine, object, np.ndarray]:
    """People per pixel on a UTM grid (totals kept), and each pixel's row number (0: none)."""
    utm = population.to_crs(population.estimate_utm_crs())
    xmin, ymin, xmax, ymax = utm.total_bounds
    shape = (max(int(np.ceil((ymax - ymin) / resolution)), 1), max(int(np.ceil((xmax - xmin) / resolution)), 1))
    transform = from_origin(xmin, ymax, resolution, resolution)
    ids = rio_rasterize(
        ((geom, i + 1) for i, geom in enumerate(utm.geometry)),
        out_shape=shape, transform=transform, fill=0, dtype="int32",
    )
    values = utm[column].to_numpy(dtype=float)
    count = np.bincount(ids.ravel(), minlength=len(utm) + 1)[1:]
    raster = np.concatenate([[0.0], values / np.maximum(count, 1)])[ids]

    # A geometry with no pixel centre puts its people at one inner point.
    small = np.flatnonzero(count == 0)
    if small.size:
        points = utm.geometry.iloc[small].representative_point()
        rows = np.clip(((ymax - points.y.to_numpy()) / resolution).astype(int), 0, shape[0] - 1)
        cols = np.clip(((points.x.to_numpy() - xmin) / resolution).astype(int), 0, shape[1] - 1)
        np.add.at(raster, (rows, cols), values[small])

    if aoi is not None:
        raster[geometry_mask(aoi.to_crs(utm.crs).geometry, out_shape=shape, transform=transform)] = 0
    return raster, transform, utm.crs, ids


def _mean_per_geometry(
    data: np.ndarray, ids: np.ndarray, transform: Affine, crs: object, geometries: gpd.GeoDataFrame
) -> np.ndarray:
    """Mean of ``data`` over each geometry's pixels; at its inner point when it has none."""
    total = np.bincount(ids.ravel(), weights=data.ravel(), minlength=len(geometries) + 1)[1:]
    count = np.bincount(ids.ravel(), minlength=len(geometries) + 1)[1:]
    mean = total / np.maximum(count, 1)
    small = np.flatnonzero(count == 0)
    if small.size:
        points = geometries.geometry.iloc[small].to_crs(crs).representative_point()
        cols, rows = ~transform * (points.x.to_numpy(), points.y.to_numpy())
        rows = np.clip(rows.astype(int), 0, data.shape[0] - 1)
        cols = np.clip(cols.astype(int), 0, data.shape[1] - 1)
        mean[small] = data[rows, cols]
    return mean


def _pixel_frame(pixels: pl.DataFrame | gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """The output of ``vectorize`` as a GeoDataFrame."""
    if isinstance(pixels, gpd.GeoDataFrame):
        return pixels
    return gpd.GeoDataFrame(
        {"id": pixels["id"].to_numpy(), "value": pixels["value"].to_numpy()},
        geometry=gpd.GeoSeries.from_wkb(pixels["geometry"].to_numpy()),
        crs="EPSG:4326",
    )


def density(population_data:str|gpd.GeoDataFrame|np.ndarray,aoi: object = None,buffer:float=0, kernel_shape: str = "disk", resolution:float=None, population_column:str=None, min_value:float=0, transform: Optional[Affine] = None, crs: object = None, return_raster:bool=True) -> Union[np.ndarray, pd.Series, gpd.GeoDataFrame]:
    """Population density (people per km2), optionally averaged within ``buffer`` metres of each pixel.

    Args:
        population_data: Population raster path, array, or GeoDataFrame.
        aoi: Optional area to crop to.
        buffer: Averaging radius in metres (0: per pixel).
        kernel_shape: Shape of the averaging window (``"disk"`` or ``"square"``).
        resolution: Pixel size in metres when rasterising a GeoDataFrame.
        population_column: Population column when ``population_data`` is a GeoDataFrame.
        min_value: Pixels below this population get no density.
        transform: Affine transform (needed for an array).
        crs: CRS (needed for an array).
        return_raster: Return the raster instead of polygons.

    Returns:
        The density raster, or a GeoDataFrame with a ``pop_density`` column.
    """
    if isinstance(population_data,np.ndarray):
        if (transform is None) or (crs is None):
            raise Exception("If provinding raster array transform and crs are required")
        
        raster = copy.copy(population_data)
            
        raster[np.isnan(raster)] = 0 
        raster[np.isinf(raster)] = 0
        raster[raster < 0] = 0 
    else:
        if isinstance(population_data,str):
            population_data_path = population_data 
        else:
            if population_column is None:
                raise Exception("If population_data is a DataFrame the arg population_column is required")
            
            population_data[population_column] = (
                pd.to_numeric(population_data[population_column], errors="coerce")
                .replace([np.inf, -np.inf], 0)
                .fillna(0)
            )
            population_data = population_data[population_data[population_column] > 0]

            pop_utm = population_data.to_crs(population_data.estimate_utm_crs())
            if buffer == 0:
                return population_data[population_column] / (pop_utm.area / (10**6))
            
        if isinstance(population_data,str):
            raster, transform, crs = raster_utils.read_raster(population_data_path,aoi=aoi,nodata=0, projected=False)
        else:
            raster, transform, crs, ids = _rasterize_population(
                population_data, population_column, resolution or 100, aoi
            )
        raster[np.isnan(raster)] = 0 
        raster[raster < 0] = 0 

    if crs.is_projected:
        raster_utm, transform_utm, crs_utm = raster, transform, crs
    else:
        raster_utm, transform_utm, crs_utm = raster_utils.reproject(raster,transform,crs,dst_crs='utm')
    
            
    new_raster = raster_utils.buffer_mean(raster_utm,transform_utm,buffer=buffer,kernel_shape=kernel_shape)
    new_raster, _, _ = raster_utils.reproject(
        new_raster,
        transform_utm,
        crs_utm,
        dst_transform=transform,
        dst_crs=crs,
        height=raster.shape[0],
        width=raster.shape[1]
    )
    

    if return_raster:
        return new_raster
    
    if isinstance(population_data,gpd.GeoDataFrame):
        gdf = population_data.assign(
            pop_density=_mean_per_geometry(new_raster, ids, transform, crs, population_data)
        )
    else:
        new_raster *= (raster >= min_value)
        gdf = _pixel_frame(raster_utils.vectorize(new_raster,transform,crs,aoi=aoi))
        gdf = gdf.rename(columns={'value':'pop_density'})

    return gdf
    

def density_matrix_to_processing_order(density_matrix: pd.DataFrame, level_of_services: list) -> pd.DataFrame:
    # Melt the DataFrame into long format
    """Order the (density, distance, level) rules of a density matrix so that better levels are written last and win.

    Args:
        density_matrix: Table with a ``density`` column and one column per distance, holding the level required.
        level_of_services: The labels from best to worst.

    Returns:
        DataFrame with ``density``, ``distance``, ``ls`` in processing order.
    """
    melted = density_matrix.melt(
        id_vars="density", var_name="distance", value_name="ls"
    ).dropna(subset=["ls"])
    
    # Map levels of service to an importance ranking
    importance_map = {ls: i for i, ls in enumerate(level_of_services)}
    melted["importance"] = melted["ls"].map(importance_map)
    
    # Sort by importance (A1 highest → F lowest), then by distance descending
    melted = melted.sort_values(["importance", "distance"], ascending=[False, True])
    
    return melted[["density", "distance", "ls"]]


PathOrRaster = str | np.ndarray | gpd.GeoDataFrame


def _read_population(
    population: PathOrRaster, aoi: object, transform: Optional[Affine], crs: object
) -> tuple[np.ndarray, Affine, object]:
    """Raster, transform and CRS of a population path, array or GeoDataFrame."""
    if isinstance(population,str):
        return raster_utils.read_raster(population,aoi=aoi,nodata=0)
    if isinstance(population,np.ndarray):
        if (transform is None) or (crs is None):
            raise Exception("If providing a population np.ndarray transform and crs are required")
        return copy.copy(population), transform, crs
    raster, transform, crs, _ = _rasterize_population(population, "population", resolution=100, aoi=aoi)
    return raster, transform, crs


def _rasterize_offer(
    offer: gpd.GeoDataFrame, pop_raster: np.ndarray, transform: Affine, crs: object,
    level_of_services: list, level_of_service_column: str,
) -> np.ndarray:
    """Offer levels on the population grid."""
    return raster_utils.rasterize(
        gdf=offer,
        shape=pop_raster,
        transform=transform,
        crs=crs,
        value_column=level_of_service_column,
        value_order=level_of_services
    )


def _demand_rasters(
    pop_raster: np.ndarray, density_matrix: pd.DataFrame, level_of_services: list,
    min_population: float, transform: Affine, crs: object,
) -> tuple[list[int], list[np.ndarray], np.ndarray]:
    """Buffers, the density raster of each buffer and the demanded levels."""
    population_buffers = np.unique([0,*density_matrix.columns[1:]])
    population_buffers = [int(i) for i in population_buffers]

    density_array = []
    for b in population_buffers:
        density_b = density(pop_raster,buffer=b,min_value=min_population,transform=transform,crs=crs,return_raster=True)
        density_array.append(density_b)
        if b == 0:
            continue

        # A wider buffer never exceeds a narrower one.
        for i in range(len(density_array)):
            density_array[-1] = np.minimum(density_array[-1], density_array[i])

    process_order = density_matrix_to_processing_order(density_matrix,level_of_services)

    width = max(len(str(ls)) for ls in level_of_services)
    demand_raster = np.zeros(density_array[0].shape,dtype=f'<U{width}')
    for density_i, distance, ls in process_order[['density', 'distance', 'ls']].itertuples(index=False, name=None):
        index = population_buffers.index(distance)
        demand_raster[density_array[index] > density_i] = ls

    return population_buffers, density_array, demand_raster


def _write_geotiff(path: str, data: np.ndarray, transform: Affine, crs: object, nodata: Optional[float]) -> None:
    """One-band LZW GeoTIFF."""
    with rasterio.open(
        os.path.normpath(path),
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=data.dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
        compress="lzw"
    ) as dst:
        dst.write(data, 1)


def _write_web_mercator(
    path: str, data: np.ndarray, transform: Affine, crs: object, nodata: float, resolution: float
) -> tuple[np.ndarray, Affine, object]:
    """Reproject to EPSG:3857, write, and return the reprojected raster."""
    new_data, new_transform, new_crs = raster_utils.reproject_global(data,transform,crs,dst_crs=3857,dst_nodata=nodata,resolution=resolution)
    _write_geotiff(path, new_data, new_transform, new_crs, nodata)
    return new_data, new_transform, new_crs


def level_of_service_raster(
        save_path: str,
        population: PathOrRaster,
        offer: gpd.GeoDataFrame,
        density_matrix:pd.DataFrame,
        level_of_services:list,
        min_population:float=0,
        polygons: Optional[gpd.GeoDataFrame]=None,
        aoi: object=None,
        transform: Optional[Affine]=None,
        crs: object=None,
        resolution: float=100,
        street_buffer:float=50,
        level_of_service_column:str='level_of_service',
    ) -> None:
    """Write population, density, offer, demand and difference GeoTIFFs to ``save_path``.

    Args:
        save_path: Output folder.
        population: Raster path, array, or GeoDataFrame.
        offer: Lines or polygons with a level column (not both types).
        density_matrix: Density thresholds per distance and level.
        level_of_services: Labels from best to worst.
        min_population: Passed to :func:`density`.
        polygons: Unused.
        aoi: Area to crop a raster file to.
        transform: Needed for an array.
        crs: Needed for an array.
        resolution: Output pixel size in metres.
        street_buffer: Buffer (m) around line offers.
        level_of_service_column: Level column of ``offer``.

    Raises:
        ValueError: If ``offer`` mixes lines and polygons.
    """
    pop_raster, transform, crs = _read_population(population, aoi, transform, crs)

    offer = offer.to_crs(offer.estimate_utm_crs())

    geom_types = offer.geometry.geom_type.unique()

    if set(geom_types).issubset({'LineString', 'MultiLineString'}):
        offer.geometry = offer.geometry.simplify(street_buffer / 2).buffer(street_buffer, resolution=4)

    elif not set(geom_types).issubset({'Polygon', 'MultiPolygon', 'GeometryCollection'}):
        raise ValueError(f"Mixed geometry types (Poygons and Lines) detected for offer geometry: {geom_types}")

    offer_raster = _rasterize_offer(offer, pop_raster, transform, crs, level_of_services, level_of_service_column)

    population_buffers, density_array, demand_raster = _demand_rasters(
        pop_raster, density_matrix, level_of_services, min_population, transform, crs
    )

    os.makedirs(save_path,exist_ok=True)
    _write_web_mercator(save_path+"/population.tif", pop_raster, transform, crs, 0, resolution)

    for i in range(len(density_array)):
        b = population_buffers[i]
        _write_web_mercator(save_path+f"/population_density_{b}.tif", density_array[i], transform, crs, 0, resolution)

    missing = len(level_of_services)
    new_offer_raster, _, _ = _write_web_mercator(
        save_path+"/offer.tif", ls_str_to_int(offer_raster,level_of_services), transform, crs, missing, resolution
    )
    new_demand_raster, new_transform, new_crs = _write_web_mercator(
        save_path+"/demand.tif", ls_str_to_int(demand_raster,level_of_services), transform, crs, missing, resolution
    )

    difference = new_demand_raster - new_offer_raster
    _write_geotiff(save_path+"/difference.tif", difference, new_transform, new_crs, None)

    return None


def level_of_service(
        population: PathOrRaster,
        offer: gpd.GeoDataFrame,
        density_matrix:pd.DataFrame,
        level_of_services:list,
        min_population:float=0,
        polygons: Optional[gpd.GeoDataFrame]=None,
        aoi: object=None,
        transform: Optional[Affine]=None,
        crs: object=None,
        resolution: float=100,
        street_buffer:float=50,
        level_of_service_column:str='level_of_service',
    ) -> gpd.GeoDataFrame:
    """Offered and demanded level of service per pixel or polygon, and their difference.

    Args:
        population: Raster path, array, or GeoDataFrame.
        offer: Geometries with a level column; all are buffered.
        density_matrix: Density thresholds per distance and level.
        level_of_services: Labels from best to worst.
        min_population: Places with this population or less are dropped.
        polygons: Not supported.
        aoi: Area to crop a raster file to.
        transform: Needed for an array.
        crs: Needed for an array.
        resolution: Unused.
        street_buffer: Buffer (m) around the offer geometries.
        level_of_service_column: Level column of ``offer``.

    Returns:
        ``id``, ``population``, densities per buffer and
        ``level_of_service_offer/demand/difference``.

    Raises:
        NotImplementedError: If ``polygons`` is given.
    """
    if polygons is not None:
        raise NotImplementedError("level_of_service reports on pixels only")
    pop_raster, transform, crs = _read_population(population, aoi, transform, crs)

    offer = offer.to_crs(offer.estimate_utm_crs())
    offer.geometry = offer.geometry.simplify(street_buffer/2).buffer(street_buffer,resolution=4)
    offer_raster = _rasterize_offer(offer, pop_raster, transform, crs, level_of_services, level_of_service_column)

    population_buffers, density_array, demand_raster = _demand_rasters(
        pop_raster, density_matrix, level_of_services, min_population, transform, crs
    )

    gdf = _pixel_frame(raster_utils.vectorize(pop_raster,transform,crs,keep_nodata=True,nodata=0))
    gdf = gdf.rename(columns={'value':'population'})

    gdf['population'] = gdf['population'].astype(float).fillna(0)
    for i in range(len(population_buffers)):
        gdf[f'pop_density_{population_buffers[i]}'] = density_array[i].flatten()

    difference = ls_str_to_int(demand_raster,level_of_services) - ls_str_to_int(offer_raster,level_of_services)

    gdf['level_of_service_offer'] = offer_raster.flatten()
    gdf['level_of_service_demand'] = demand_raster.flatten()
    gdf['level_of_service_difference'] = difference.flatten()

    gdf = gdf[['id','population', *gdf.columns[3:],'geometry']]
    gdf = gdf[gdf['population'] > min_population].reset_index(drop=True)

    return gdf
