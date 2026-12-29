"""Street-network centrality per node and per H3 cell, fast enough for a whole metro area, comparable between cities.

Four measures, all *local* (paths and distances are cut at a radius in metres, so they describe a place and not the size of the whole network) and all
weighted by **street length**: every node stands for the street length around it (half the length of its edges), so a network mapped with more nodes, or
simplified, gives the same values, and a bigger network is not "more central".

* ``betweenness`` -- the share of the pairs of street length (a point on the street and another one less than ``radius`` apart) whose shortest path passes through the
  node, 0 to 1 (Brandes' algorithm, searches cut at ``radius``). High on the streets that carry the through-movement of their surroundings.
* ``harmonic`` -- the mean of ``radius`` / network distance over the street length within ``radius`` (distances under 50 m count as 50 m, the street length of the node itself included): dimensionless, high where
  much street is close.
* ``length`` -- the street length (metres) within ``radius`` network distance of the node: divided by the area of the circle it is the street density.
* ``nodes`` -- the number of nodes with at least 3 edges (intersections) within ``radius`` network distance: divided by the area of the circle it is the intersection density.

The searches are compiled with numba (extra ``centrality``) and run in parallel over the source nodes on a :class:`~UrbanAccessAnalyzer.csr_network.CsrNetwork`.
Betweenness can be estimated from a random sample of source nodes (``sample``) when the radius is so large that the exact value is slow; the three measures are
then only known at the sampled nodes.

:func:`h3_centrality` gives every H3 cell the value of the **best node inside it** (the largest value among the nodes in the cell); a cell with no node takes
the value of the nearest node when one lies within ``fill_m`` metres, otherwise it stays empty. Resample the cells to coarser units with the
population-weighted mean.

References: Brandes (2001), "A faster algorithm for betweenness centrality", J. Math. Sociol. 25(2); Marchiori and Latora (2000) for the harmonic form of
closeness; local (radius-limited) centralities are the usual choice in street-network studies (e.g. Crucitti, Latora and Porta, 2006, Phys. Rev. E 73).
"""
from __future__ import annotations

import functools
from typing import Iterable, Optional, Sequence

import numpy as np
import polars as pl

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from UrbanAccessAnalyzer.csr_network import CsrNetwork

EPS_M = 1e-3   # two path lengths closer than this (metres) are the same length: their paths both count
MIN_DIST_M = 50.0   # in the harmonic sum a node closer than this counts as this far, and the street length of the node itself counts at this distance: street nodes
#                    a few metres apart are one place, and the mapping detail (node spacing) below this scale must not change the value

MEASURES = ("betweenness", "harmonic", "length", "nodes")


@functools.cache
def _kernel():
    """The compiled search (built on first use)."""
    try:
        import numba
    except ImportError as e:   # pragma: no cover
        raise ImportError("centrality needs numba: pip install 'UrbanAccessAnalyzer[centrality]'") from e
    import heapq

    @numba.njit(parallel=True, cache=True)
    def run(indptr, adj, w, sources, radius, n_blocks, eps, floor, mass, cw):
        n = len(indptr) - 1
        ns = len(sources)
        bet_part = np.zeros((n_blocks, n))
        harm = np.full(n, np.nan)
        length = np.full(n, np.nan)
        nodes = np.full(n, np.nan)
        for b in numba.prange(n_blocks):
            dist = np.full(n, np.inf)
            sigma = np.zeros(n)
            delta = np.zeros(n)
            done = np.zeros(n, np.bool_)
            order = np.empty(n, np.int32)
            for k in range(b, ns, n_blocks):
                s = sources[k]
                dist[s] = 0.0
                sigma[s] = 1.0
                heap = [(0.0, s)]
                cnt = 0
                while len(heap) > 0:
                    d, u = heapq.heappop(heap)
                    if done[u]:
                        continue
                    done[u] = True
                    order[cnt] = u
                    cnt += 1
                    for e in range(indptr[u], indptr[u + 1]):
                        v = adj[e]
                        if done[v]:
                            continue
                        nd = d + w[e]
                        if nd > radius:
                            continue
                        if nd < dist[v] - eps:
                            dist[v] = nd
                            sigma[v] = sigma[u]
                            heapq.heappush(heap, (nd, v))
                        elif nd <= dist[v] + eps:
                            sigma[v] += sigma[u]
                h = mass[s] / floor
                tot = mass[s]
                cnt_nodes = cw[s]
                for i in range(1, cnt):
                    j = order[i]
                    h += mass[j] / max(dist[j], floor)
                    tot += mass[j]
                    cnt_nodes += cw[j]
                harm[s] = h
                length[s] = tot
                nodes[s] = cnt_nodes
                for i in range(cnt - 1, 0, -1):
                    x = order[i]
                    c = (mass[x] + delta[x]) / sigma[x]
                    bet_part[b, x] += mass[s] * delta[x]
                    for e in range(indptr[x], indptr[x + 1]):
                        v = adj[e]
                        if done[v] and dist[v] < dist[x] - eps and abs(dist[v] + w[e] - dist[x]) <= eps:
                            delta[v] += sigma[v] * c
                for i in range(cnt):
                    x = order[i]
                    dist[x] = np.inf
                    sigma[x] = 0.0
                    delta[x] = 0.0
                    done[x] = False
        return bet_part.sum(axis=0), harm, length, nodes

    return run


def node_mass(net: CsrNetwork) -> np.ndarray:
    """The street length (metres) each node stands for: half the length of its edges."""
    src = np.repeat(np.arange(net.n), np.diff(net.indptr))
    return 0.5 * np.bincount(src, weights=net.w.astype(np.float64), minlength=net.n)


def local_centrality(net: CsrNetwork, radius: float, sample: Optional[int] = None, seed: int = 0, n_blocks: Optional[int] = None, normalize: bool = True) -> dict[str, np.ndarray]:
    """Betweenness, harmonic closeness, street length and number of intersections of every node within ``radius`` metres, weighted by street length.

    Args:
        net: A :class:`~UrbanAccessAnalyzer.csr_network.CsrNetwork` (undirected, lengths in metres).
        radius: Radius of the searches in metres (paths and distances beyond it are ignored).
        sample: ``None`` searches from every node (exact). An integer searches from that many random nodes: betweenness is the estimate scaled up to all
            nodes (normalized by the ball of the nearest searched node); harmonic and length are ``NaN`` at the nodes not searched from.
        seed: Seed of the sample.
        n_blocks: Parallel blocks (default: the number of numba threads); memory grows with it (about 30 bytes per node and block).
        normalize: ``True`` (default): betweenness as the share of the street-length pairs within the radius that pass through the node, harmonic as the mean of
            radius / distance over the street length in reach. ``False``: the raw sums (betweenness in m2 of street-length pairs, harmonic in m / m).

    Returns:
        ``{"betweenness", "harmonic", "length", "nodes"}``: float arrays with one value per node of ``net`` (the order of ``net.xy``); ``length`` is metres of street, ``nodes`` the number of nodes with at least 3 edges (intersections) within the radius.
    """
    import numba

    n = net.n
    if sample is None or sample >= n:
        sources, scale = np.arange(n, dtype=np.int32), 1.0
    else:
        sources = np.sort(np.random.default_rng(seed).choice(n, size=int(sample), replace=False)).astype(np.int32)
        scale = n / len(sources)
    nb = int(n_blocks or numba.get_num_threads())
    bet, harm, length, nodes = _kernel()(net.indptr, net.adj, net.w, sources, float(radius), nb, EPS_M, MIN_DIST_M, node_mass(net), (np.diff(net.indptr) >= 3).astype(np.float64))
    bet = bet * 0.5 * scale   # every unordered pair was counted from both ends
    if normalize:
        with np.errstate(all="ignore"):
            ball = length
            if scale != 1.0:   # sampled: the length of the ball is only known at the searched nodes; the other nodes take the nearest searched node's
                from scipy.spatial import cKDTree

                ball = length[sources][cKDTree(net.xy[sources]).query(net.xy)[1]]
            ok = ball > 0
            bet = np.where(ok, bet / (ball * ball / 2.0), np.nan)   # all pairs through a node lie in its own ball: at most length^2 / 2
            harm = np.where(length > 0, radius * harm / length, np.nan)
    return {"betweenness": bet, "harmonic": harm, "length": length, "nodes": nodes}


def _cell_ids(lat: np.ndarray, lon: np.ndarray, resolution: int) -> np.ndarray:
    from h3ronpy.vector import coordinates_to_cells   # extra: UrbanAccessAnalyzer[h3index]

    return np.asarray(coordinates_to_cells(lat, lon, resolution)).astype(np.uint64)


def h3_centrality(
    net: CsrNetwork,
    resolution: int = 10,
    radii: Sequence[float] = (1000.0,),
    measures: Iterable[str] = ("betweenness", "harmonic", "length", "nodes"),
    cells: Optional[Sequence[str]] = None,
    sample: Optional[int] = None,
    fill_m: float = 100.0,
    seed: int = 0,
) -> pl.DataFrame:
    """Centrality of the street network per H3 cell: the value of the best node inside each cell.

    Args:
        net: A :class:`~UrbanAccessAnalyzer.csr_network.CsrNetwork`.
        resolution: H3 resolution of the cells.
        radii: Radii in metres; every radius gives one column per measure, named ``<measure>_<radius>m``.
        measures: Any of ``betweenness``, ``harmonic``, ``length``, ``nodes``.
        cells: The H3 cell ids (strings) to give values to; ``None`` gives every cell that holds a node.
        sample: Searches from this many random nodes only (see :func:`local_centrality`); with a sample the measures are only known at the searched
            nodes, so the cell value is the best of those.
        fill_m: A cell with no node (or no searched node) takes the nearest node's value when it is within this distance (m) of the cell centre; ``0`` or
            less turns the fill off.
        seed: Seed of the sample.

    Returns:
        A polars frame with ``h3_cell`` and the centrality columns (``NaN`` where a cell has no node within reach).
    """
    import h3
    from pyproj import Transformer
    from scipy.spatial import cKDTree

    measures = tuple(measures)
    bad = set(measures) - set(MEASURES)
    if bad:
        raise ValueError(f"unknown measures {sorted(bad)}; use {MEASURES}")
    cols = {}
    for r in radii:
        res = local_centrality(net, r, sample, seed)
        cols.update({f"{m}_{r:g}m": res[m] for m in measures})
    lon, lat = Transformer.from_crs(net.crs, 4326, always_xy=True).transform(net.xy[:, 0], net.xy[:, 1])
    node_cell = _cell_ids(np.asarray(lat), np.asarray(lon), resolution)
    if cells is None:
        target = np.unique(node_cell)
        target_ids = [h3.int_to_str(int(c)) for c in target]
    else:
        target_ids = list(cells)
        target = np.array([h3.str_to_int(c) for c in target_ids], dtype=np.uint64)
    pos = {int(c): i for i, c in enumerate(target)}
    row = np.fromiter((pos.get(int(c), -1) for c in node_cell), dtype=np.int64, count=len(node_cell))
    inside = row >= 0
    out = {"h3_cell": target_ids}
    centres = None
    for name, v in cols.items():
        best = np.full(len(target), np.nan)
        ok = inside & np.isfinite(v)
        if ok.any():
            frame = pl.DataFrame({"r": row[ok], "v": v[ok]}).group_by("r").agg(pl.col("v").max())
            best[frame["r"].to_numpy()] = frame["v"].to_numpy()
        if fill_m > 0 and np.isnan(best).any():
            if centres is None:
                ll = np.array([h3.cell_to_latlng(c) for c in target_ids])
                cx, cy = Transformer.from_crs(4326, net.crs, always_xy=True).transform(ll[:, 1], ll[:, 0])
                centres = np.column_stack([cx, cy])
            miss = np.flatnonzero(np.isnan(best))
            finite = np.flatnonzero(np.isfinite(v))
            if len(finite):
                d, j = cKDTree(net.xy[finite]).query(centres[miss], distance_upper_bound=fill_m)
                got = np.isfinite(d)
                best[miss[got]] = v[finite[j[got]]]
        out[name] = best
    return pl.DataFrame(out)

