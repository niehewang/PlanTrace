"""Offline figure witnesses only. Never pass these records to a query policy or scorer.

All indices are zero based. Supply costs in the same units as the toll, including
any service scaling. Missing optima are JSON null. At an exact switch, display
the avoiding optimum and flag that both answers are possible.
"""
from heapq import heappop, heappush
from math import isfinite
from operator import index

import numpy as np


def _id(x):
    if isinstance(x, (bool, np.bool_)) or index(x) < 0:
        raise ValueError("expected a nonnegative integer index")
    return int(x)


def _fee(x):
    x = float(x)
    if not isfinite(x) or x < 0:
        raise ValueError("the toll must be finite and nonnegative")
    return x


def _finite(x):
    if not isfinite(x):
        raise OverflowError("non-finite objective")
    return float(x)


def _decision(take, skip, toll):
    # Each conditional optimum is (cost, multiplicity, complete witness) or None.
    a = _finite(take[0] + toll) if take else None
    b = skip[0] if skip else None
    gap = _finite(b - take[0]) if take and skip else None
    both = gap is not None and gap == toll
    use = take is not None and (skip is None or gap > toll)
    win = take if use else skip
    count = take[1] + skip[1] if both else win[1] if win else 0
    return dict(toll=toll, feasible=bool(win), uses=use if win else None,
                optimal_cost=a if use else b, base_cost=win[0] if win else None,
                forced_in=a, forced_out=b, critical_toll=gap,
                n_optimal=count, tie=count > 1, bit_tie=both,
                **(win[2] if win else {}))


def _suffix(adj, start, goal):
    # Positive weights make every shortest-path predecessor strictly closer.
    best = {start: 0.0}
    count = {start: 1}
    parent = {}
    queue = [(0.0, start)]
    while queue:
        dist, a = heappop(queue)
        if dist != best[a]:
            continue
        if a == goal:
            nodes, edges = [a], []
            while a != start:
                a, e = parent[a]
                nodes.append(a)
                edges.append(e)
            return dist, count[goal], nodes[::-1], edges[::-1]
        for b, w, e in adj.get(a, ()):
            d = _finite(dist + w)
            if d == dist:
                raise ArithmeticError("positive edge lost to rounding")
            if b not in best or d < best[b]:
                best[b], count[b], parent[b] = d, count[a], (a, e)
                heappush(queue, (d, b))
            elif d == best[b]:
                count[b] += count[a]
    return None


def _compare(before, after, key):
    left, right = before.get(key, []), after.get(key, [])
    old, new = set(left), set(right)
    return {"removed_" + key: [e for e in left if e not in new],
            "added_" + key: [e for e in right if e not in old],
            "shared_" + key: [e for e in left if e in new]}


def road_case(u, v, cost, s, t, edge, toll):
    """Compare full directed routes with and without a toll on one outgoing edge."""
    s, t, edge, toll = _id(s), _id(t), _id(edge), _fee(toll)
    u, v, cost = list(map(_id, u)), list(map(_id, v)), list(map(float, cost))
    if len(u) != len(v) or len(u) != len(cost) or edge >= len(u) or u[edge] != s:
        raise ValueError("expected aligned edge arrays and an outgoing edge at s")
    if any(not isfinite(w) or w <= 0 for w in cost):
        raise ValueError("all road costs must be finite and strictly positive")
    adj, starts = {}, []
    for e, (a, b, w) in enumerate(zip(u, v, cost)):
        if b == s:
            continue  # Never return to the origin, including an initial self-loop.
        if a == s:
            starts.append((e, b, w))
        else:
            adj.setdefault(a, []).append((b, w, e))

    take = skip = None
    if s == t:
        skip = (0.0, 1, dict(nodes=[s], edges=[]))
    else:
        for e, head, w in starts:
            result = _suffix(adj, head, t)
            if result is None:
                continue
            d, count, nodes, edges = result
            total = _finite(w + d)
            path = dict(nodes=[s] + nodes, edges=[e] + edges)
            if e == edge:
                take = (total, count, path)
            elif skip is None or total < skip[0]:
                skip = (total, count, path)
            elif total == skip[0]:
                skip = (total, skip[1] + count, skip[2])
    before, after = _decision(take, skip, 0.0), _decision(take, skip, toll)
    for state in (before, after):
        state.setdefault("nodes", [])
        state.setdefault("edges", [])
    diff = _compare(before, after, "edges")
    diff.update(_compare(before, after, "nodes"))
    diff.update(diverge_at=None, rejoin_at=None)
    if before["edges"] != after["edges"]:
        k = next(i for i, pair in enumerate(zip(before["edges"], after["edges"]))
                 if pair[0] != pair[1])
        tail = set(after["nodes"][k + 1:])
        diff.update(diverge_at=before["nodes"][k],
                    rejoin_at=next(a for a in before["nodes"][k + 1:] if a in tail))
    return dict(s=s, t=t, edge=edge, before=before, after=after, diff=diff)


def energy_case(price24, h, toll):
    """Compare complete daily plans. Runs are half-open hour intervals [start, end)."""
    from scheduling import PLANS

    h, toll = _id(h), _fee(toll)
    p = np.asarray(price24, dtype=float)
    if h >= 24 or p.shape != (24,) or not np.isfinite(p).all():
        raise ValueError("expected a finite 24-hour vector and h in 0..23")
    totals = p @ PLANS.T
    if not np.isfinite(totals).all():
        raise OverflowError("non-finite schedule cost")

    def conditional(bit):
        ids = np.flatnonzero(PLANS[:, h] == bit)
        if not ids.size:
            return None
        value = float(totals[ids].min())
        opt = ids[totals[ids] == value]
        i = int(opt[0])
        mask = PLANS[i].astype(int)
        endpoints = np.flatnonzero(np.diff(np.r_[0, mask, 0]))
        plan = dict(plan_id=i, mask=mask.tolist(), hours=np.flatnonzero(mask).tolist(),
                    runs=endpoints.reshape(-1, 2).tolist())
        return value, int(len(opt)), plan

    take, skip = conditional(1), conditional(0)
    before, after = _decision(take, skip, 0.0), _decision(take, skip, toll)
    return dict(h=h, before=before, after=after, diff=_compare(before, after, "hours"))


def self_test():
    """Hand-built directed graphs and synthetic prices only."""
    import json

    # Two optimal suffixes with the same first bit, plus a longer alternative.
    u = [0, 0, 1, 1, 2, 3, 4, 5, 1, 6]
    v = [1, 2, 0, 3, 3, 4, 5, 7, 6, 3]
    c = [1, 3, .1, 1, 2, 2, 1, 1, .5, .5]
    r = road_case(u, v, c, 0, 5, 0, 4)
    a, b = r["before"], r["after"]
    assert a["nodes"] == [0, 1, 3, 4, 5] and a["edges"] == [0, 3, 5, 6]
    assert a["n_optimal"] == 2 and a["tie"] and not a["bit_tie"]
    assert a["uses"] and a["optimal_cost"] == 5 and a["forced_out"] == 8
    assert b["nodes"] == [0, 2, 3, 4, 5] and b["edges"] == [1, 4, 5, 6]
    assert not b["uses"] and b["forced_in"] == 9 and b["optimal_cost"] == 8
    assert r["diff"]["shared_edges"] == [5, 6]
    assert r["diff"]["diverge_at"] == 0 and r["diff"]["rejoin_at"] == 3
    tie = road_case(u, v, c, 0, 5, 0, 3)["after"]
    assert tie["bit_tie"] and not tie["uses"] and tie["n_optimal"] == 3
    assert road_case(u, v, c, 0, 5, 0, 2)["after"]["uses"]
    loop = road_case([0, 1, 0], [1, 0, 2], [1, 1, 3], 0, 2, 0, 4)
    assert loop["before"]["forced_in"] is None and loop["after"]["edges"] == [2]
    required = road_case([0], [1], [2], 0, 1, 0, 3)["after"]
    assert required["forced_out"] is None and required["optimal_cost"] == 5
    none = road_case([0], [1], [2], 0, 2, 0, 3)
    assert not none["before"]["feasible"] and none["after"]["uses"] is None
    assert road_case([0], [1], [2], 0, 0, 0, 3)["after"]["nodes"] == [0]
    for w in (0, -1, float("inf"), float("nan")):
        try:
            road_case([0], [1], [w], 0, 1, 0, 1)
        except ValueError:
            continue
        raise AssertionError("invalid road weight accepted")

    p = np.full(24, 5.0)
    p[[0, 1, 2, 4, 5, 6]] = -1
    e = energy_case(p, np.int64(0), 13)
    a, b = e["before"], e["after"]
    assert a["runs"] == [[0, 3], [4, 7]] and a["optimal_cost"] == -6
    assert b["runs"] == [[1, 4], [5, 8]] and b["optimal_cost"] == 6
    assert e["diff"]["removed_hours"] == [0, 4] and e["diff"]["added_hours"] == [3, 7]
    assert energy_case(p, 0, 12)["after"]["bit_tie"]
    assert energy_case(p + 40, 0, 13)["after"]["mask"] == b["mask"]
    flat = energy_case(np.zeros(24), 0, 1)
    assert flat["before"]["n_optimal"] == 171 and flat["before"]["bit_tie"]
    assert flat["after"]["n_optimal"] == 153 and not flat["after"]["bit_tie"]
    json.dumps([r, tie, loop, required, none, e, flat], allow_nan=False)
    return "Offline route and schedule witnesses, ties, unreachable cases, JSON passed"


if __name__ == "__main__":
    print(self_test())
