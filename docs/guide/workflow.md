# Workflow

| Step | Class (`UrbanAccessAnalyzer.api`) | Input |
|---|---|---|
| Area | `AreaOfInterest` | `from_name` (geocoded) or a file |
| Streets | `StreetNetwork` | `from_pbf`: `walk`, `bike`, `drive`, `all` |
| Places | `PointsOfInterest` | `from_osm` or your table |
| Access | `AccessibilityAnalyzer` | `run(distance_matrix)`: best place within each distance, per node and edge |

* Results: `to_gdf` (streets), `to_h3` (cells).
* Scores from 0 to 1 are read from `poi_score`; pass `poi_score_col=None` for distance steps only.
* Large areas: `run(..., chunk_h3_resolution=...)` bounds memory.
* `UrbanAccessAnalyzer.population`: offered service against the service the population density calls for.
