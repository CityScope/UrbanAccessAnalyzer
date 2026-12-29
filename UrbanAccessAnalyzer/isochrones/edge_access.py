"""Access along the edges, exact and approximate."""
from __future__ import annotations

from typing import Iterator, Optional
import numpy as np
import polars as pl
import shapely

from .node_access import (
    _numeric_access_scores,
)


def exact_edge_access_reference(
    edges: pl.DataFrame,
    process_order: pl.DataFrame,
    tier_tables: dict[float, pl.DataFrame],
    min_edge_length: float = 0.0,
    unreached_access_score: Optional[float] = 0.0,
) -> pl.DataFrame:
    """Slow row-by-row version of :func:`exact_edge_access`, same result.

    Args:
        edges: ``u, v, length_m, geometry_wkb`` plus columns copied to every piece.
        process_order: Output of :func:`distance_matrix_to_processing_order`.
        tier_tables: ``node_id, remaining_dist`` per score, from :func:`compute_node_access`.
        min_edge_length: Shorter pieces are dropped.
        unreached_access_score: Score of the unreached parts; None drops them.
            Ignored for non-numeric scores.

    Returns:
        ``edges`` columns plus ``access_score``, one row per piece.
    """
    state = _EdgeState(edges, process_order)
    out_rows: list[dict] = []
    edges_named = list(edges.select(state.extra_cols).iter_rows(named=True)) if state.extra_cols else [{}] * state.n

    for tier, avail_u, avail_v in state.tiers(tier_tables):
        out_rows.extend(_tier_rows(state, edges_named, tier, avail_u, avail_v, min_edge_length))
        state.claim(avail_u, avail_v)

    # Parts no tier reached: whole edges are sliced from the input at once,
    # only partly covered edges are cut one by one.
    untouched_frame = None
    if unreached_access_score is not None and _numeric_access_scores(process_order) and bool(state.n):
        untouched_frame, partial = state.unreached(edges, min_edge_length, unreached_access_score)
        out_rows.extend(_partial_rows(state, edges_named, partial, unreached_access_score))

    out_schema = state.out_schema
    if untouched_frame is not None:
        untouched_frame = untouched_frame.select(list(out_schema)).cast(out_schema)  # type: ignore[arg-type]
    if not out_rows:
        return untouched_frame if untouched_frame is not None else pl.DataFrame(schema=out_schema)
    # Explicit schema: inference fails when `u` or `v` starts with many nulls.
    result = pl.DataFrame(out_rows, schema=out_schema)
    if untouched_frame is not None:
        result = pl.concat([result, untouched_frame], how="vertical")
    return result


def _tier_rows(
    state: "_EdgeState", edges_named: list, tier: float, avail_u: np.ndarray, avail_v: np.ndarray, min_edge_length: float
) -> list[dict]:
    """The pieces of one tier as dicts: per edge the u side, then the v side."""
    rows: list[dict] = []
    # The interleaved u/v row order is part of the output.
    touched = np.nonzero((avail_u > min_edge_length) | (avail_v > min_edge_length))[0]
    dist_u, dist_v, length, lines = state.dist_u, state.dist_v, state.length, state.lines
    for i in touched:
        if avail_u[i] > min_edge_length:
            start, end = dist_u[i], dist_u[i] + avail_u[i]
            seg = shapely.ops.substring(lines[i], start, end)
            rows.append({"u": int(state.u_ids[i]), "v": None, "length_m": float(end - start),
                         "geometry_wkb": shapely.to_wkb(seg), "access_score": tier, **edges_named[i]})
        if avail_v[i] > min_edge_length:
            start, end = length[i] - dist_v[i] - avail_v[i], length[i] - dist_v[i]
            seg = shapely.ops.substring(lines[i], start, end)
            rows.append({"u": None, "v": int(state.v_ids[i]), "length_m": float(end - start),
                         "geometry_wkb": shapely.to_wkb(seg), "access_score": tier, **edges_named[i]})
    return rows


def _partial_rows(state: "_EdgeState", edges_named: list, partial: np.ndarray, score: float) -> list[dict]:
    """The unreached middle of partly covered edges, as dicts."""
    rows: list[dict] = []
    dist_u, dist_v = state.dist_u, state.dist_v
    for i in np.nonzero(partial)[0]:
        start, end = dist_u[i], state.length[i] - dist_v[i]
        seg = shapely.ops.substring(state.lines[i], start, end)
        rows.append(
            {
                # The endpoint id stays on an uncut side.
                "u": int(state.u_ids[i]) if dist_u[i] <= 0 else None,
                "v": int(state.v_ids[i]) if dist_v[i] <= 0 else None,
                "length_m": float(end - start),
                "geometry_wkb": shapely.to_wkb(seg),
                "access_score": score,
                **edges_named[i],
            }
        )
    return rows


class _EdgeState:
    """Edge arrays and the length already claimed from each end."""

    def __init__(self, edges: pl.DataFrame, process_order: pl.DataFrame) -> None:
        self.order = process_order.select("access_score", "rank").unique().sort("rank")["access_score"].to_list()
        self.extra_cols = [c for c in edges.columns if c not in ("u", "v", "length_m", "geometry_wkb")]
        self.n = edges.height
        self.length = edges["length_m"].to_numpy().astype(float)
        self.dist_u = np.zeros(self.n)
        self.dist_v = np.zeros(self.n)
        self.lines = shapely.from_wkb(edges["geometry_wkb"].to_numpy())
        self.u_ids = edges["u"].to_numpy().astype(np.int64)
        self.v_ids = edges["v"].to_numpy().astype(np.int64)
        # Dense node positions, so tier lookups are array indexing.
        self.node_ids = (
            np.unique(np.concatenate([self.u_ids, self.v_ids])) if self.n else np.array([], dtype=np.int64)
        )
        self.u_pos = np.searchsorted(self.node_ids, self.u_ids)
        self.v_pos = np.searchsorted(self.node_ids, self.v_ids)
        self.out_schema = {
            **{c: edges.schema[c] for c in ["u", "v", "length_m", "geometry_wkb"]},
            **{c: edges.schema[c] for c in self.extra_cols},
            "access_score": process_order.schema["access_score"],
        }

    def tiers(self, tier_tables: dict[float, pl.DataFrame]) -> Iterator[tuple[float, np.ndarray, np.ndarray]]:
        """Yield ``(score, length from u, length from v)`` newly reached, best tier first."""
        all_node_ids = self.node_ids
        for tier in self.order:
            table = tier_tables.get(tier)
            if table is None:
                continue
            table_node_ids = table["node_id"].to_numpy().astype(np.int64)
            table_rem = table["remaining_dist"].to_numpy().astype(float)
            pos = np.searchsorted(all_node_ids, table_node_ids)
            valid = pos < len(all_node_ids)
            valid[valid] = all_node_ids[pos[valid]] == table_node_ids[valid]
            rem_dense = np.zeros(len(all_node_ids))
            rem_dense[pos[valid]] = table_rem[valid]

            avail_u = np.clip(rem_dense[self.u_pos] - self.dist_u, 0, None)
            avail_v = np.clip(rem_dense[self.v_pos] - self.dist_v, 0, None)
            remaining_len = np.clip(self.length - self.dist_u - self.dist_v, 0, None)
            avail_u = np.minimum(avail_u, remaining_len)
            avail_v = np.minimum(avail_v, np.clip(remaining_len - avail_u, 0, None))
            yield tier, avail_u, avail_v

    def claim(self, avail_u: np.ndarray, avail_v: np.ndarray) -> None:
        """Mark the lengths of a tier as used."""
        self.dist_u = np.clip(self.dist_u + avail_u, 0, self.length)
        self.dist_v = np.clip(self.dist_v + avail_v, 0, self.length)

    def unreached(
        self, edges: pl.DataFrame, min_edge_length: float, score: float
    ) -> tuple[Optional[pl.DataFrame], np.ndarray]:
        """The wholly unreached edges and the mask of partly reached ones."""
        leftover = np.clip(self.length - self.dist_u - self.dist_v, 0, None)
        untouched = (self.dist_u <= 0) & (self.dist_v <= 0) & (leftover > min_edge_length)
        partial = (~untouched) & (leftover > min_edge_length)
        frame = None
        if untouched.any():
            frame = edges.filter(pl.Series(untouched)).with_columns(pl.lit(score).alias("access_score"))
        return frame, partial


def exact_edge_access(
    edges: pl.DataFrame,
    process_order: pl.DataFrame,
    tier_tables: dict[float, pl.DataFrame],
    min_edge_length: float = 0.0,
    unreached_access_score: Optional[float] = 0.0,
) -> pl.DataFrame:
    """Cut edges at the exact tier limits and score every piece.

    From the best tier down, each tier takes the length it still reaches from
    either end of an edge.

    Args:
        edges: ``u, v, length_m, geometry_wkb`` plus columns copied to every piece.
        process_order: Output of :func:`distance_matrix_to_processing_order`.
        tier_tables: ``node_id, remaining_dist`` per score, from :func:`compute_node_access`.
        min_edge_length: Shorter pieces are dropped.
        unreached_access_score: Score of the unreached parts; None drops them.
            Ignored for non-numeric scores.

    Returns:
        ``edges`` columns plus ``access_score``, one row per piece. A piece has
        ``u`` or ``v`` null on a cut side.
    """
    state = _EdgeState(edges, process_order)
    emit = _PieceEmitter(edges, state)
    pieces: list[pl.DataFrame] = []

    for tier, avail_u, avail_v in state.tiers(tier_tables):
        frame = emit.tier(tier, avail_u, avail_v, min_edge_length)
        if frame is not None:
            pieces.append(frame)
        state.claim(avail_u, avail_v)

    untouched_frame = None
    if unreached_access_score is not None and _numeric_access_scores(process_order) and bool(state.n):
        untouched_frame, partial = state.unreached(edges, min_edge_length, unreached_access_score)
        ip = np.nonzero(partial)[0]
        if len(ip):
            pieces.append(emit.partial(ip, unreached_access_score))

    out_schema = state.out_schema
    if untouched_frame is not None:
        untouched_frame = untouched_frame.select(list(out_schema)).cast(out_schema)  # type: ignore[arg-type]
    if not pieces:
        return untouched_frame if untouched_frame is not None else pl.DataFrame(schema=out_schema)
    result = pl.concat(pieces, how="vertical")
    if untouched_frame is not None:
        result = pl.concat([result, untouched_frame], how="vertical")
    return result


class _PieceEmitter:
    """Builds frames of cut pieces, cutting all geometries of a tier at once."""

    def __init__(self, edges: pl.DataFrame, state: _EdgeState) -> None:
        self.state = state
        self.cutter = _LineCutter(state.lines)
        self.extra = edges.select(state.extra_cols) if state.extra_cols else None

    def _frame(
        self, edge_idx: np.ndarray, start: np.ndarray, end: np.ndarray, score: float,
        u_val: np.ndarray, v_val: np.ndarray,
    ) -> pl.DataFrame:
        """Pieces in the given order."""
        out_schema = self.state.out_schema
        geoms = self.cutter.cut(edge_idx, start, end)
        cols = {
            "u": pl.Series("u", u_val, dtype=out_schema["u"]), "v": pl.Series("v", v_val, dtype=out_schema["v"]),
            "length_m": pl.Series("length_m", (end - start).astype(float), dtype=out_schema["length_m"]),
            "geometry_wkb": pl.Series("geometry_wkb", shapely.to_wkb(geoms), dtype=out_schema["geometry_wkb"]),
        }
        frame = pl.DataFrame(cols)
        if self.extra is not None:
            frame = pl.concat([frame, self.extra[edge_idx]], how="horizontal")
        return frame.with_columns(pl.lit(score).cast(out_schema["access_score"]).alias("access_score")).select(list(out_schema))

    def tier(
        self, score: float, avail_u: np.ndarray, avail_v: np.ndarray, min_edge_length: float
    ) -> Optional[pl.DataFrame]:
        """Pieces of one tier: per edge the u side, then the v side."""
        s = self.state
        has_u = avail_u > min_edge_length
        has_v = avail_v > min_edge_length
        iu, iv = np.nonzero(has_u)[0], np.nonzero(has_v)[0]
        if not (len(iu) or len(iv)):
            return None
        edge_idx = np.concatenate([iu, iv])
        side = np.concatenate([np.zeros(len(iu), np.int8), np.ones(len(iv), np.int8)])
        # u then v per edge: the row order callers have always had.
        order = np.argsort(edge_idx * 2 + side, kind="stable")
        edge_idx, side = edge_idx[order], side[order]
        is_u = side == 0
        start = np.where(is_u, s.dist_u[edge_idx], s.length[edge_idx] - s.dist_v[edge_idx] - avail_v[edge_idx])
        end = np.where(is_u, s.dist_u[edge_idx] + avail_u[edge_idx], s.length[edge_idx] - s.dist_v[edge_idx])
        frame = self._frame(edge_idx, start, end, score, np.where(is_u, s.u_ids[edge_idx], 0), np.where(is_u, 0, s.v_ids[edge_idx]))
        return frame.with_columns(
            pl.when(pl.Series(~is_u)).then(pl.col("v")).otherwise(None).cast(s.out_schema["v"]).alias("v"),
            pl.when(pl.Series(is_u)).then(pl.col("u")).otherwise(None).cast(s.out_schema["u"]).alias("u"),
        ).select(list(s.out_schema))

    def partial(self, ip: np.ndarray, score: float) -> pl.DataFrame:
        """The unreached middle of the edges ``ip``."""
        s = self.state
        u_end, v_end = s.dist_u[ip] <= 0, s.dist_v[ip] <= 0
        frame = self._frame(ip, s.dist_u[ip], s.length[ip] - s.dist_v[ip], score, np.where(u_end, s.u_ids[ip], 0), np.where(v_end, s.v_ids[ip], 0))
        return frame.with_columns(
            pl.when(pl.Series(u_end)).then(pl.col("u")).otherwise(None).cast(s.out_schema["u"]).alias("u"),
            pl.when(pl.Series(v_end)).then(pl.col("v")).otherwise(None).cast(s.out_schema["v"]).alias("v"),
        ).select(list(s.out_schema))


class _LineCutter:
    """`shapely.ops.substring` for many (line, start, end) triples at once: the vertices strictly between the two distances plus the two interpolated end points."""

    def __init__(self, lines):
        self.lines = lines
        n = len(lines)
        coords, idx = shapely.get_coordinates(lines, return_index=True)
        self.coords = coords
        same = np.r_[False, idx[1:] == idx[:-1]]
        step = np.zeros(len(coords))
        step[1:] = np.hypot(*(coords[1:] - coords[:-1]).T)
        step[~same] = 0.0
        cum = np.cumsum(step)
        first = np.r_[0, np.flatnonzero(~same[1:]) + 1] if len(coords) else np.array([], dtype=np.int64)
        base = np.zeros(len(coords))
        if len(first):
            base = np.repeat(cum[first], np.diff(np.r_[first, len(coords)]))
        self.D = cum - base                      # distance of every vertex from the start of its own line
        self.line_of = idx
        self.first = np.full(n, -1, dtype=np.int64)
        self.first[idx[first]] = first
        self.count = np.bincount(idx, minlength=n)
        self.total = np.zeros(n)
        last = self.first + self.count - 1
        ok = self.first >= 0
        self.total[ok] = self.D[last[ok]]
        big = float(self.total.max() + 1.0) * 4 if n else 1.0
        self.big = big
        self.key = idx.astype(float) * big + self.D   # sorted globally: lines are in order and D increases along each line

    def _point(self, e, d):
        """Interpolated point at distance d on line e, and the index of the last vertex at or before it."""
        j = np.searchsorted(self.key, e * self.big + d, side="right") - 1
        j = np.clip(j, self.first[e], self.first[e] + self.count[e] - 2)
        seg = np.maximum(self.D[j + 1] - self.D[j], 1e-300)
        t = np.clip((d - self.D[j]) / seg, 0.0, 1.0)[:, None]
        return self.coords[j] + (self.coords[j + 1] - self.coords[j]) * t

    def cut(self, edge_idx, start, end):
        e = np.asarray(edge_idx, dtype=np.int64)
        a = np.clip(np.asarray(start, float), 0.0, self.total[e])
        b = np.clip(np.asarray(end, float), 0.0, self.total[e])
        degenerate = (b <= a) | (self.count[e] < 2)
        lo = np.searchsorted(self.key, e * self.big + a, side="right")   # first vertex strictly after `a`
        hi = np.searchsorted(self.key, e * self.big + b, side="left")    # first vertex at or after `b`
        interior = np.maximum(hi - lo, 0)
        interior[degenerate] = 0
        sizes = interior + 2
        pa, pb = self._point(e, a), self._point(e, b)
        m = len(e)
        starts = np.r_[0, np.cumsum(sizes)[:-1]]
        flat = np.empty((int(sizes.sum()), 2))
        flat[starts] = pa
        flat[starts + sizes - 1] = pb
        tot_int = int(interior.sum())
        if tot_int:
            owner = np.repeat(np.arange(m), interior)
            within = np.arange(tot_int) - np.repeat(np.cumsum(interior) - interior, interior)
            flat[starts[owner] + 1 + within] = self.coords[lo[owner] + within]
        geoms = shapely.linestrings(flat, indices=np.repeat(np.arange(m), sizes))
        if degenerate.any():   # a zero-length piece is a point in shapely.ops.substring: keep that exact behaviour for those rare rows
            geoms = np.asarray(geoms, dtype=object)
            for k in np.flatnonzero(degenerate):
                geoms[k] = shapely.ops.substring(self.lines[e[k]], float(start[k]) if np.ndim(start) else float(start), float(end[k]) if np.ndim(end) else float(end))
        return geoms


def _densify_node_access(
    nodes: pl.DataFrame,
    node_access: pl.DataFrame,
    process_order: pl.DataFrame,
    unreached_access_score: float,
) -> pl.DataFrame:
    """Give every graph node a row; unreached ones score ``unreached_access_score``, so they are not dropped or null.

    Their ``rank`` is one worse than the worst tier and ``remaining_dist`` null.
    """
    if "node_id" not in nodes.columns:
        return node_access
    worst_rank = int(process_order["rank"].max() or 0) + 1
    dense = nodes.select("node_id").unique().join(node_access, on="node_id", how="left")
    return dense.with_columns(
        pl.col("access_score").fill_null(unreached_access_score),
        pl.col("rank").fill_null(worst_rank),
    ).select(node_access.columns)
