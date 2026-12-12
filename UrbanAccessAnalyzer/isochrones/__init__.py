"""Multi-tier accessibility isochrones on top of the Polars routing core.

An isochrone here is not just "reachable within N meters" — points of
interest (POIs) can have different *access scores* (e.g. a large well-staffed
school scores higher than a one-room schoolhouse), and each score tier
reaches a different distance before its contribution to accessibility drops
off. This module computes, for every street node and every point along every
edge, the best access score reachable within that tier's distance budget from
any POI, using :mod:`UrbanAccessAnalyzer.routing` (scipy CSR Dijkstra) as the
distance engine and Polars for all tabular orchestration.

Methodology:

1. A *distance matrix* maps ``(poi_score tier, distance threshold) ->
   access_score``. :func:`default_distance_matrix` builds a simple diagonal
   matrix; callers may also supply their own (e.g. calibrated with
   :mod:`UrbanAccessAnalyzer.scoring`).
2. :func:`distance_matrix_to_processing_order` collapses that matrix to one
   row per distinct ``access_score``, carrying the *maximum* distance at
   which each POI-score tier still earns that access_score, and ranks
   access_score values from best (rank 0) to worst.
3. For each row, :func:`compute_node_access` runs
   ``routing.multi_source_distances`` from the POIs in that tier, at that
   tier's radius, and keeps, per node, the largest "remaining distance"
   (``radius - shortest_dist``) seen for that access_score across all rows
   that share it. A node's final access score is the best (lowest rank) tier
   for which it has positive remaining distance — ties broken by whichever
   tier has more remaining distance, matching the original "keep the larger
   remaining distance" reconciliation rule.
4. Edges get split at the exact point where the best-reaching tier gives out
   and a worse tier picks up: for each tier from best to worst, the portion
   of an edge within ``remaining_dist`` of either endpoint that is not
   already claimed by a better tier is assigned to that tier and its
   sub-segment geometry cut with ``shapely.ops.substring`` (this replaces
   the old WKT-string / pandas ``__exact_isochrones`` pass in
   ``graph_processing.py`` with a vectorized NumPy pass over the small
   ``n_edges x n_tiers`` matrix).
5. :func:`buffers` computes the pure Euclidean (no street network) equivalent
   for cases where a network isn't available or wanted: nested tier buffers
   around POIs with `shapely.difference` used to keep only the outermost
   ring not already covered by a better tier.

This package is scoped to general OSM-derived accessibility, so there is no
transit/GTFS-specific code here — a GTFS feed's stops are just another POI
input with precomputed access scores."""
from __future__ import annotations

import logging
import warnings
from typing import Optional, Sequence, Union
import geopandas as gpd
import h3
import numpy as np
import polars as pl
import pyproj
import shapely
from tqdm import tqdm
from .. import graph_ops, routing
from .distance_matrix import (  # noqa: F401
    default_distance_matrix,
    distance_matrix_to_processing_order,
    logger,
)
from .edge_access import (  # noqa: F401
    _LineCutter,
    _densify_node_access,
    exact_edge_access,
    exact_edge_access_reference,
)
from .node_access import (  # noqa: F401
    _numeric_access_scores,
    compute_node_access,
    compute_node_access_chunked,
)
from .shapes import (  # noqa: F401
    buffers,
    graph,
)
