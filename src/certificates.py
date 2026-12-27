"""Separation certificates for two threshold models with unknown fixed scales.

At scale a in the closed interval [L,U], model 0 must return 1 if a>x[q],
0 if a<x[q], and can choose either bit at equality. Model 1 uses z and its
own scale. Equal thresholds in one model may break ties independently.
A slot is one allowed call. All returned indices are zero-based.

Finite-library comparisons are strict comparisons of the supplied binary64
values, with no epsilon or threshold bucketing. Any common increasing scale
coordinate works (e.g. fees divided by critical fees, or their logarithms).
Recheck the actual deliverable prices after rounding. The continuous theorem
uses only *log* coordinates and exact arithmetic on represented inputs.
"""

from __future__ import annotations

import math
import operator
from collections import deque
from fractions import Fraction
from typing import Callable, Iterator, NamedTuple

import networkx as nx
import numpy as np


class Witness(NamedTuple):
    distance: int
    a: float
    b: float


class Chain(NamedTuple):
    indices: tuple[int, ...]
    start: int  # Model forced to return 1 on the first slot.

    @property
    def depth(self) -> int:
        """Optimal worst-case binary search depth for a shortest chain."""
        return len(self.indices).bit_length()


class Decision(NamedTuple):
    model: int
    trace: tuple[tuple[int, int], ...]  # (original slot, observed answer)


def _bounds(L, U):
    L, U = float(L), float(U)
    if not (math.isfinite(L) and math.isfinite(U) and L <= U):
        raise ValueError("require finite L <= U")
    return L, U


def _inputs(x, z, L, U):
    L, U = _bounds(L, U)
    x, z = np.asarray(x, dtype=np.float64), np.asarray(z, dtype=np.float64)
    if x.ndim != 1 or z.shape != x.shape:
        raise ValueError("threshold arrays must be 1-D and of equal length")
    # +/- infinity encodes a permanently off/on response on a finite interval.
    if np.isnan(x).any() or np.isnan(z).any():
        raise ValueError("NaN cannot represent a threshold")
    return x, z, L, U


class _MinimumTree:
    """Range increments and exact minimum over a fixed array of integers."""

    def __init__(self, values):
        self.size = 1 << (len(values) - 1).bit_length()
        self.low = [math.inf] * (2 * self.size)
        self.shift = [0] * (2 * self.size)
        self.low[self.size:self.size + len(values)] = values.tolist()
        for i in range(self.size - 1, 0, -1):
            self.low[i] = min(self.low[2 * i], self.low[2 * i + 1])

    def add(self, left, right, delta):
        """Add delta on the half-open interval [left,right)."""
        if left >= right:
            return
        left, right = left + self.size, right + self.size
        p, q = left // 2, (right - 1) // 2
        while left < right:
            if left & 1:
                self.low[left] += delta
                self.shift[left] += delta
                left += 1
            if right & 1:
                right -= 1
                self.low[right] += delta
                self.shift[right] += delta
            left //= 2
            right //= 2
        # Only the two boundary paths can have partially covered ancestors.
        while p:
            self.low[p] = self.shift[p] + min(self.low[2 * p], self.low[2 * p + 1])
            if p != q:
                self.low[q] = self.shift[q] + min(self.low[2 * q], self.low[2 * q + 1])
            p //= 2
            q //= 2

    def argmin(self):
        p = 1
        while p < self.size:
            p *= 2
            if self.low[p + 1] < self.low[p]:
                p += 1
        return p - self.size


def closest_pair(x, z, L, U) -> Witness:
    """Minimum Hamming distance and adverse scales, O(m log m) time, O(m) space.

    Moving either scale to an adjacent threshold or interval endpoint can
    only release forced answers. The sweep removes *all* contributions that
    tie at the current first scale before reading the minimum over the second.
    """
    x, z, L, U = _inputs(x, z, L, U)
    grid = np.unique(np.r_[L, U, z[(L <= z) & (z <= U)]])
    n = len(grid)
    lo = np.searchsorted(grid, z, side="left").tolist()
    hi = np.searchsorted(grid, z, side="right").tolist()

    # Initialize at a=L. A forced 1 disagrees for b<z; a forced 0 for b>z.
    diff = np.zeros(n + 1, dtype=np.int64)
    for j, t in enumerate(x):
        if t < L:
            diff[0] += 1
            diff[lo[j]] -= 1
        elif t > L:
            diff[hi[j]] += 1
    tree = _MinimumTree(diff[:-1].cumsum())
    best = Witness(tree.low[1], L, float(grid[tree.argmin()]))
    if not best.distance:
        return best

    events = np.flatnonzero((L <= x) & (x <= U))
    order = events[np.argsort(x[events], kind="stable")].tolist()
    i = 0
    while i < len(order):
        end = i + 1
        a = x[order[i]]
        while end < len(order) and x[order[end]] == a:
            end += 1
        if a > L:
            for j in order[i:end]:
                tree.add(hi[j], n, -1)
            if tree.low[1] < best.distance:
                best = Witness(tree.low[1], float(a), float(grid[tree.argmin()]))
                if not best.distance:
                    return best
        if a < U:
            for j in order[i:end]:
                tree.add(0, lo[j], 1)
        i = end
    # Between threshold events there is no improvement on the preceding tie.
    return best


def minimum_distance(x, z, L, U) -> int:
    """Minimum distance between the two entire sets of admissible replies."""
    return closest_pair(x, z, L, U).distance


def _graph(x, z, L, U):
    """Linear-size implication graph after sorting; node 2*q+side is one bit."""
    m = len(x)
    s, t = 2 * m, 2 * m + 1
    g = nx.DiGraph()
    g.add_nodes_from(range(2 * m + 2))
    big = m + 1

    def imply(u, v):
        g.add_edge(u, v, capacity=big, weight=0)

    # Every gap between successive distinct threshold groups has a connector.
    # The lower group receives implications from the upper one. Within a group
    # there is NO implication, even if all its thresholds coincide.
    gap = t + 1
    for side, h in enumerate((x, z)):
        levels, labels = np.unique(h, return_inverse=True)
        groups = len(levels)
        for j in range(1, groups - 1):
            imply(gap + j, gap + j - 1)
        for q, group in enumerate(labels.tolist()):
            v = 2 * q + side
            if h[q] < L:
                imply(s, v)
            if h[q] > U:
                imply(v, t)
            if group > 0:
                imply(v, gap + group - 1)
            if group < groups - 1:
                imply(gap + group, v)
        gap += max(0, groups - 1)
    for q in range(m):
        u, v = 2 * q, 2 * q + 1
        g.add_edge(u, v, capacity=1, weight=1)
        g.add_edge(v, u, capacity=1, weight=1)
    return g, s, t


def cut_witness(x, z, L, U) -> Witness:
    """Alternative exact distance oracle via a minimum cut, including tie cases."""
    x, z, L, U = _inputs(x, z, L, U)
    g, s, t = _graph(x, z, L, U)
    value, (ones, _) = nx.minimum_cut(g, s, t)
    bounds = [L, L]
    for side, h in enumerate((x, z)):
        for q, threshold in enumerate(h):
            if 2 * q + side in ones:
                bounds[side] = max(bounds[side], float(threshold))
    return Witness(int(value), *bounds)


def shortest_chain(x, z, L, U) -> Chain | None:
    """Return an ordered shortest separation certificate or None if impossible.

    A crossing costs one question. Same-side implications cost zero. The
    starting model is forced to answer 1, the last model is forced to answer
    0, and the intervening implications alternate between the two models.
    """
    x, z, L, U = _inputs(x, z, L, U)
    g, s, t = _graph(x, z, L, U)
    dist, prev = {s: 0}, {}
    todo = deque([(s, 0)])
    while todo:
        u, du = todo.popleft()
        if du != dist[u]:
            continue
        if u == t:
            break
        for v, attrs in g[u].items():
            weight = attrs["weight"]
            dv = du + weight
            if dv < dist.get(v, math.inf):
                dist[v], prev[v] = dv, u
                if weight:
                    todo.append((v, dv))
                else:
                    todo.appendleft((v, dv))
    if t not in prev:
        return None
    crossings = []
    v = t
    while v != s:
        u = prev[v]
        if g[u][v]["weight"]:
            crossings.append(u)
        v = u
    crossings.reverse()
    return Chain(tuple(u // 2 for u in crossings), crossings[0] % 2)


def decode_adaptive(chain: Chain, ask: Callable[[int], int]) -> Decision:
    """Decode a noiseless member of the known pair by querying selected slots.

    The end bits are virtual 1 and 0. Any adjacent 1-to-0 transition excludes
    one side, even if the entire observed word is not monotone. This procedure
    does not test membership in the candidate set or detect corrupted answers.
    """
    if not chain.indices or chain.start not in (0, 1):
        raise ValueError("expected a nonempty valid chain")
    left, right = 0, len(chain.indices) + 1
    trace = []
    while right - left > 1:
        middle = (left + right) // 2
        q = chain.indices[middle - 1]
        bit = ask(q)
        if bit not in (0, 1):
            raise ValueError("answers must be binary")
        trace.append((q, int(bit)))
        if bit:
            left = middle
        else:
            right = middle
    eliminated = chain.start ^ (left & 1)
    return Decision(1 - eliminated, tuple(trace))


def minimum_panel(x, z, L, U, k=1) -> tuple[int, ...] | None:
    """Smallest subset of distinct slots with worst-case distance >= k.

    Set k=2*flips+erasures+1 for adversarial flips and marked erasures.
    Returns sorted indices, or None when the supplied library is insufficient.
    Costs are per slot. There is no restriction coupling slots of one object.
    """
    k = operator.index(k)
    if k < 0:
        raise ValueError("distance must be nonnegative")
    x, z, L, U = _inputs(x, z, L, U)
    if k == 0:
        return ()
    if k > len(x):
        return None
    if k == 1:
        chain = shortest_chain(x, z, L, U)
        return None if chain is None else tuple(sorted(chain.indices))
    g, s, t = _graph(x, z, L, U)
    g.nodes[s]["demand"], g.nodes[t]["demand"] = -k, k
    try:
        cost, flow = nx.network_simplex(g)
    except nx.NetworkXUnfeasible:
        return None
    # Positive costs forbid simultaneous use of the two opposite arcs.
    selected = tuple(q for q in range(len(x))
                     if flow[2 * q][2 * q + 1] or flow[2 * q + 1][2 * q])
    if cost != len(selected):
        raise RuntimeError("flow cost disagrees with the number of selected slots")
    return selected


def minimum_questions(x, z, L, U, k=1) -> int | float:
    """Minimum number of finite-library queries, or math.inf if infeasible."""
    panel = minimum_panel(x, z, L, U, k)
    return math.inf if panel is None else len(panel)


def _continuous_data(delta, L, U):
    L, U = _bounds(L, U)
    delta = np.asarray(delta, dtype=np.float64)
    if delta.ndim != 1 or not delta.size or not np.isfinite(delta).all():
        raise ValueError("require a nonempty 1-D array of finite log ratios")
    i, j = int(delta.argmin()), int(delta.argmax())
    # Exact arithmetic on the binary64 inputs prevents a rounded quotient
    # near an integer from silently changing a strict feasibility inequality.
    p, r = -Fraction(float(delta[i])), Fraction(float(delta[j]))
    return Fraction(L), Fraction(U), (i, j), (p, r)


def _continuous_count(width, p, r):
    span, peak = p + r, max(p, r)
    if span == 0:
        return 1 if peak > width else math.inf
    even = 2 * (width // span + 1)
    odd = 2 * max(0, (width - peak) // span + 1) + 1
    return min(even, odd)


def continuous_minimum(delta, L, U) -> int | float:
    """Exact count for unrestricted positive fees and reusable objects.

    delta[i] = log(d_B[i]/d_A[i]). L and U are log-scale endpoints. Ties
    are independent. With distance target k>=1 the count is k times this
    number when arbitrary distinct prices are available.
    """
    L, U, _, (p, r) = _continuous_data(delta, L, U)
    return _continuous_count(U - L, p, r)


def continuous_queries(delta, L, U) -> Iterator[tuple[int, Fraction, Fraction]]:
    """Yield (object, x, z) for the continuous optimum using exact log arithmetic.

    Convert x to a fee as d_A[object]*exp(x). Binary64 rounding or a discrete
    price channel can invalidate a strict chain, so verify the actual fees.
    The output is lazy because the optimal number can be extremely large.
    """
    L, U, objects, (p, r) = _continuous_data(delta, L, U)
    count = _continuous_count(U - L, p, r)
    if count == math.inf:
        raise ValueError("no separating scale-independent panel exists")
    side = int(r > p)
    total = (count // 2) * (p + r) + (count % 2) * max(p, r)
    slack = (total - (U - L)) / (2 * count)
    bound = L
    for _ in range(count):
        before = bound - slack
        bound = before + (p, r)[side]
        x, z = (before, bound) if side == 0 else (bound, before)
        yield objects[side], x, z
        side = 1 - side
