# Quickstart

Walking access to bus stops in Cambridge, Massachusetts. The first run downloads the Geofabrik extract of the state.

```python
from pygeofeatures.osm import download_geofabrik
from UrbanAccessAnalyzer import api

aoi = api.AreaOfInterest.from_name("Cambridge, MA", buffer=500)
pbf = download_geofabrik(aoi.gdf)          # downloaded once into the cache
network = api.StreetNetwork.from_pbf(pbf, aoi=aoi, network_type="walk", simplify_distance=30.0)
stops = api.PointsOfInterest.from_osm("bus_stops", aoi.gdf, pbf_path=pbf)

analyzer = api.AccessibilityAnalyzer(network, stops)
nodes, edges = analyzer.run(distance_matrix=[400, 800, 1200], poi_score_col=None)
streets = analyzer.to_gdf(edges)           # scored streets
cells = analyzer.to_h3(resolution=9)       # the same on H3 cells
print(streets.head())
```

Next: [workflow](../guide/workflow.md).
