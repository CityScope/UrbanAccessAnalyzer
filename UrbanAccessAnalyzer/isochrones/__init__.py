"""Multi-tier accessibility isochrones: the best access score of every street node and edge point.

Points of interest have a score; each score tier reaches its own distances. Steps:

1. A distance matrix maps ``(poi_score, distance) -> access_score`` (:func:`default_distance_matrix`, or your own).
2. :func:`distance_matrix_to_processing_order` gives, per access score (best first), the largest distance of each
   POI tier.
3. :func:`compute_node_access` runs :func:`UrbanAccessAnalyzer.routing.multi_source_distances` per tier; a node takes
   the best score with remaining distance (``radius - shortest distance``), the larger remainder on ties.
4. Edges are cut where a tier runs out: from the best tier down, each takes the length it reaches from either end
   that no better tier has.
5. :func:`buffers` is the straight-line version without a network: nested rings around the POIs.

Any point data with scores is a POI input, GTFS stops included.
"""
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
