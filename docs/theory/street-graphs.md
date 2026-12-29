# Street graphs

Nodes joined by edges with lengths in metres, from OpenStreetMap (`StreetNetwork.from_pbf`, `osm_io.load_pbf`, [Boeing 2017](references.md#boeing)). `graph_ops.simplify` merges nodes on a grid (faster, may join unconnected streets). `snap_points` puts places on the nearest edge.

`centrality.local_centrality`, within a radius, weighted by street length:

- betweenness: share of shortest paths through a node ([Freeman 1977](references.md#freeman), algorithm [Brandes 2001](references.md#brandes));
- harmonic closeness: mean of radius / max(distance, 50 m) ([Marchiori & Latora 2000](references.md#march));
- street length and intersections in reach.

Radius limits make places comparable ([Crucitti et al. 2006](references.md#crucitti)). Load a margin around the area.

**Example.** Three nodes 100 m apart on a Cambridge street: the middle one has the highest betweenness and stands for 100 m, the ends 50 m.
