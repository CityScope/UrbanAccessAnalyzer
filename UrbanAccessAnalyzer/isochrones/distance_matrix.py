"""Distance matrices between nodes and their processing order."""
from __future__ import annotations

import logging
from typing import Optional, Sequence, Union
import numpy as np
import polars as pl





logger = logging.getLogger(__name__)


def default_distance_matrix(
    poi: pl.DataFrame,
    distance_steps: Sequence[float],
    poi_score_col: str = "poi_score",
    score_bins: Optional[int] = None,
) -> tuple[pl.DataFrame, list[float]]:
    """Build a diagonal poi-score x distance access-score matrix.

    Higher poi_score and shorter distance both push the resulting
    access_score towards 1.0; poi_score == 0 always yields access_score 0.

    Args:
        poi: DataFrame with a ``poi_score_col`` column of POI quality/score
            values in some numeric range.
        distance_steps: Distance thresholds (e.g. ``[200, 400, 800, 1200]``
            meters), best (shortest) first or any order — sorted internally.
        poi_score_col: Column in ``poi`` holding the per-POI score.
        score_bins: Optional number of quantile buckets used to collapse
            *how many distinct rank positions* continuous ``poi_score``
            values are spread across, before computing each row's access
            score. Defaults to ``None``, which preserves the exact current
            behavior: each distinct ``poi_score`` gets its own rank and thus
            (generally) its own access-score tier. When POI scores are
            continuous floats (e.g. a computed score in ``[0, 1]``), this can
            produce dozens of near-duplicate tiers -- each requiring a full
            network search in :func:`compute_node_access` /
            :func:`exact_edge_access` -- for little accuracy benefit, since
            nearly-identical scores yield nearly-identical access outcomes
            anyway. Setting ``score_bins`` (``20``-``50`` is a reasonable
            range) quantile-buckets the distinct nonzero scores into at most
            that many rank groups (scores in the same bucket share one rank
            and therefore one access-score value per distance step, so they
            collapse into the same downstream tier), which can turn a step
            that used to build ~90 tiers into ~10-20. The ``poi_score``
            column of the returned matrix still contains the *original,
            unbucketed* score values -- so it still joins correctly against
            a ``points``/``poi`` table with continuous scores -- only the
            *value assigned* to nearby scores is quantized, at the cost of a
            small approximation error in the resulting access scores for
            POIs whose scores fall in the same bucket. This parameter is
            opt-in and ``score_bins=None`` leaves today's behavior bit-for-bit
            unchanged.

            Measured tradeoff (real Cambridge, MA street network + GTFS
            stops, 866 distinct continuous ``stop_score`` values, distance
            steps ``(400, 800, 1200)``, error measured on the ``[0, 1]``
            per-node ``access_score`` scale vs. the ``score_bins=None``
            baseline): ``score_bins=50`` -> mean abs error 0.0045, max error
            0.010, ~2.9x speedup; ``score_bins=100`` -> mean abs error
            0.0028, max error 0.005, ~2.6x speedup. See
            ``transitlos.level_of_service.compute_level_of_service``'s
            docstring for the full table across more bin counts -- that
            function defaults to ``score_bins=50`` for transitLOS's public
            pipeline (this library-level default stays ``None``).

            Note: prior to a fix, the bucket-rank normalization here
            re-ranked binned scores down to small contiguous integers while
            the access-score formula's denominator (``max_idx``) stayed at
            the *original* (unbucketed) scale -- this made every binned
            access_score collapse toward the same value regardless of bin
            count, with errors of 0.3-0.9 on realistic data instead of the
            small quantization error described above. Bucket ranks now keep
            their original-scale mean rank position instead of being
            re-ranked to contiguous small integers.

    Returns:
        distance_matrix: one row per distinct poi_score (excluding 0),
            one column per distance step plus a ``poi_score`` column, values
            are access scores in ``[0, 1]``.
        access_score_values: sorted distinct access score values found
            in the matrix, best first.
    """
    poi_scores = poi[poi_score_col].drop_nulls().unique().to_numpy()
    poi_scores = np.unique(np.append(poi_scores, 0.0))
    poi_scores = np.sort(poi_scores)[::-1]
    distance_steps = sorted(distance_steps)

    n_sq, n_dist = len(poi_scores), len(distance_steps)

    # `rank[i]` is normally just `i` (each distinct poi_score gets its own
    # rank, 0 = best). With `score_bins` set, nonzero scores are grouped by
    # quantile into at most `score_bins` buckets and every score in a bucket
    # shares the same rank -- collapsing many near-identical continuous
    # scores onto a handful of ranks/tiers -- while `poi_scores` itself keeps
    # every original distinct value so the matrix still joins exactly
    # against the caller's raw per-POI scores.
    nonzero_mask = poi_scores != 0
    n_nonzero = int(nonzero_mask.sum())
    rank = np.arange(n_sq, dtype=float)
    if score_bins is not None and n_nonzero > score_bins:
        nonzero_scores = poi_scores[nonzero_mask]  # descending, all distinct
        ascending = nonzero_scores[::-1]
        quantile_edges = np.unique(np.quantile(ascending, np.linspace(0, 1, score_bins + 1)))
        n_buckets = len(quantile_edges) - 1
        bucket_idx_ascending = np.clip(np.searchsorted(quantile_edges, ascending, side="right") - 1, 0, n_buckets - 1)
        # Higher score -> lower (better) bucket rank; use each bucket's mean
        # rank position among the original per-score ranks so spacing in the
        # access-score formula below stays proportional to bucket population.
        orig_rank_ascending = np.arange(n_nonzero - 1, -1, -1, dtype=float)  # descending scores get rank n-1..0 reversed to align w/ ascending order
        bucket_mean_rank = np.array([orig_rank_ascending[bucket_idx_ascending == b].mean() for b in range(n_buckets)])
        rank_ascending = bucket_mean_rank[bucket_idx_ascending]
        rank_nonzero_descending = rank_ascending[::-1]
        # IMPORTANT: keep `rank_nonzero_descending` at its original
        # full-resolution scale (0..n_nonzero-1, just quantized to each
        # bucket's mean position) rather than re-ranking it down to small
        # contiguous bucket indices (0..n_buckets-1). `max_idx` below is
        # computed from the *unbinned* rank scale (dominated by the zero-score
        # entry, which always keeps its full-resolution rank), so plugging in
        # small contiguous bucket ranks against that large-scale max_idx used
        # to make every binned access_score collapse toward 1.0 (values were
        # divided by a denominator ~n_sq while the numerator only ranged over
        # ~n_buckets), producing errors of 0.3-0.9 on real/synthetic score
        # distributions -- not the intended small quantization error. Keeping
        # the mean-rank's original scale preserves proportional spacing.
        rank[nonzero_mask] = rank_nonzero_descending.astype(float)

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
