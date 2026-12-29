# Isochrones

Shortest distances from many sources by Dijkstra ([Dijkstra 1959](references.md#dijkstra)), cut at a radius: `routing.multi_source_distances`.

For each score tier, `isochrones.compute_node_access` keeps the remaining distance $\rho_u=D-d(u)$; each node keeps its best tier. `exact_edge_access` cuts edges: $\rho_u$ metres from $u$ and $\rho_v$ before $v$ are covered. Unreached = 0.

`isochrones.buffers` uses circles, which ignore barriers and overstate access. `compute_node_access_chunked` saves memory; `buffer_m` ≥ largest distance.

**Example.** A 300 m Cambridge street with $\rho_u=100$, $\rho_v=50$: 0-100 m and 250-300 m are covered.
