"""Distance matrices between nodes and their processing order."""
from __future__ import annotations

import logging
from typing import Optional, Sequence, Union
import numpy as np
import polars as pl





logger = logging.getLogger(__name__)


def _score_ranks(poi_scores: np.ndarray, score_bins: Optional[int]) -> np.ndarray:
    """Rank of each score (0 best); binned scores share their bucket's mean rank.

    ``poi_scores`` is distinct and descending.
    """
    nonzero_mask = poi_scores != 0
    n_nonzero = int(nonzero_mask.sum())
    # Ranks of binned scores must not be renumbered to 0..n_bins-1: divided by max_idx they would all be close to 1.
    rank = np.arange(len(poi_scores), dtype=float)
    if score_bins is None or n_nonzero <= score_bins:
        return rank
    ascending = poi_scores[nonzero_mask][::-1]
    quantile_edges = np.unique(np.quantile(ascending, np.linspace(0, 1, score_bins + 1)))
    n_buckets = len(quantile_edges) - 1
    bucket_idx_ascending = np.clip(np.searchsorted(quantile_edges, ascending, side="right") - 1, 0, n_buckets - 1)
    orig_rank_ascending = np.arange(n_nonzero - 1, -1, -1, dtype=float)
    # Mean ranks stay on the original scale: max_idx is on that scale too.
    bucket_mean_rank = np.array([orig_rank_ascending[bucket_idx_ascending == b].mean() for b in range(n_buckets)])
    rank[nonzero_mask] = bucket_mean_rank[bucket_idx_ascending][::-1].astype(float)
    return rank


def default_distance_matrix(
    poi: pl.DataFrame,
    distance_steps: Sequence[float],
    poi_score_col: str = "poi_score",
    score_bins: Optional[int] = None,
) -> tuple[pl.DataFrame, list[float]]:
    """Access score per POI score and distance step (both better is higher).

    Score 0 gets access 0 and is left out of the matrix.

    Args:
        poi: Table of POIs.
        distance_steps: Distances in metres, any order.
        poi_score_col: Score column of ``poi``.
        score_bins: Most quantile groups of distinct scores that get their own
            rank (fewer tiers to search, small error); None ranks every score.

    Returns:
        ``(matrix, access_score_values)``: ``poi_score`` plus one column per
        distance, and the distinct access scores, best first.
    """
    poi_scores = poi[poi_score_col].drop_nulls().unique().to_numpy()
    poi_scores = np.unique(np.append(poi_scores, 0.0))
    poi_scores = np.sort(poi_scores)[::-1]
    distance_steps = sorted(distance_steps)

    n_sq, n_dist = len(poi_scores), len(distance_steps)

    rank = _score_ranks(poi_scores, score_bins)

    max_idx = rank.max() + n_dist - 1 if n_sq else 1

    rows = []
    for i, sq in enumerate(poi_scores):
        row = {"poi_score": float(sq)}
        for j, dist in enumerate(distance_steps):
            value = 0.0 if sq == 0 else max(1.0 - ((rank[i] + j) / max_idx), 0.0)
            row[str(dist)] = round(value, 3)
        rows.append(row)

    matrix = pl.DataFrame(rows).filter(pl.col("poi_score").abs() > 1e-9)
    access_score_values = sorted(
        {v for row in rows for k, v in row.items() if k != "poi_score"}, reverse=True
    )
    return matrix, access_score_values


def distance_matrix_to_processing_order(
    distance_matrix: Union[pl.DataFrame, Sequence[float]],
    access_score_values: Optional[Sequence] = None,
) -> pl.DataFrame:
    """Collapse a distance matrix into one row per distinct access_score.

    Args:
        distance_matrix: Either a Polars DataFrame (as returned by
            :func:`default_distance_matrix`, with a ``poi_score`` column and
            one column per distance) or a flat sequence of distances (in
            which case every POI is treated as a single undifferentiated
            tier, ``poi_score = 1``, one access_score per distance).
        access_score_values: Explicit access-score labels. When
            ``distance_matrix`` is a plain list of distances, must be the
            same length and positionally aligned (``access_score_values[i]``
            is awarded within ``distance_matrix[i]``); rank is then assigned
            by first-appearance order in ``access_score_values`` (index 0 =
            best/rank 0). When ``distance_matrix`` is a DataFrame, used only
            to control rank order for otherwise-inferred access_score
            values (must align with the matrix's own distinct values).

    Returns:
        Polars DataFrame with columns ``poi_score (list[f64])``,
        ``distance (f64)``, ``access_score``, ``rank (i64, 0=best)``,
        sorted best-rank-first.
    """
    if not isinstance(distance_matrix, pl.DataFrame):
        distances = [float(d) for d in distance_matrix]
        labels = list(access_score_values) if access_score_values is not None else list(range(len(distances), 0, -1))
        if len(labels) != len(distances):
            raise ValueError("access_score_values must be the same length as distance_matrix")
        rank_by_label = {v: i for i, v in enumerate(dict.fromkeys(labels))}
        order = pl.DataFrame({"poi_score": [[1.0]] * len(distances), "distance": distances, "access_score": labels})
        order = order.with_columns(pl.col("access_score").replace_strict(rank_by_label, default=len(rank_by_label)).cast(pl.Int64).alias("rank"))
        return order.sort("rank")

    dist_cols = [c for c in distance_matrix.columns if c != "poi_score"]
    melted = distance_matrix.unpivot(index="poi_score", on=dist_cols, variable_name="distance", value_name="access_score")
    melted = melted.with_columns(pl.col("distance").cast(pl.Float64))

    if access_score_values is None:
        access_score_values = sorted(melted["access_score"].unique().to_list(), reverse=True)
    rank_map = {v: i for i, v in enumerate(access_score_values)}

    order = (
        melted.group_by("poi_score", "access_score")
        .agg(pl.col("distance").max())
        .group_by("access_score", "distance")
        .agg(pl.col("poi_score").alias("poi_score"))
        .with_columns(pl.col("access_score").replace_strict(rank_map, default=len(access_score_values)).cast(pl.Int64).alias("rank"))
        .sort(["rank", "distance"], descending=[True, True])
    )
    return order.select("poi_score", "distance", "access_score", "rank").sort("rank")
