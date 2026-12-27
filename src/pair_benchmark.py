"""Pairwise planning-cost benchmark (no data loading or file writes).

Protocol PAIR-1. The input consists of two aligned per-object critical-fee
arrays, with a single fixed log multiplier in [-0.5,0.5] under each model.
Use only jointly finite, strictly positive fees. Sort by signed log(B/A)
and then original index. Take <=13 uniformly spaced ranks including both
ends, rounding to nearest rank (half up). Each retained object has 19 calls
with log price log(sqrt(A*B)) + j/16, j=-9,...,9. Slot IDs are zero-based
in object-major, increasing-j order. A slot may be selected once. Different
prices on one object are allowed. Quantization uses nested steps 9,3,1 in
j, keeping the same endpoints and midpoint. No result-dependent menu tuning.

The exact channel here is in centered binary64 log coordinates. Computed
thresholds are j/16 +/- log(B/A)/2 and have independent choices at equality.
The serialized native-unit price approximations are for display, not rounded
API quotes. A quote rounded by an external service needs a fresh certificate.
The continuous optimum uses ALL common positive objects (both extrema are
always retained in the menu). All three controls use only the fixed menu.

Compare each control once at each feasible minimum budget for k=1 and k=3.
Random samples without replacement. Uniform distributes calls evenly over
both the offset grid and the objects via midpoint strata and a shuffled cycle.
Disagreement ranks by mismatch probability for a *common* uniform log scale
and breaks ties by a seeded permutation. All panels are judged against two
independent worst-case scales. The minimum-distance requirement k=3 protects
against one adversarial flip. No matched row exists for an impossible target.

evaluate_pair returns a strict JSON object. Infeasible query counts, missing
evidence, and unmatched budgets use None. full_witness and each panel's
witness are [a,b] attaining the exact minimum distance. chain.indices is in
implication order. decoding.leaves enumerates feasible adaptive transcripts,
including all allowed ties, with the corresponding closed scale intervals.
Model 0 means d; model 1 means other. A unique pairwise decision carries no
open-world guarantee or attribution of historical ownership.
"""

from __future__ import annotations

import itertools
import json
import math
import operator

import numpy as np

if __package__:
    from . import certificates as cert
else:
    import certificates as cert


L, U = -0.5, 0.5
MAX_OBJECTS = 13
TICKS = np.arange(-9, 10, dtype=np.int64)
OFFSETS = TICKS / 16.0
LEVELS = len(TICKS)


def _rng(seed, stream):
    # Keep independent fixed streams; negative and positive seeds are distinct.
    state = np.random.SeedSequence([abs(seed), int(seed < 0), stream])
    return np.random.Generator(np.random.PCG64(state))


def _display_fee(log_price):
    try:
        fee = math.exp(log_price)
    except OverflowError:
        return None
    return fee if fee > 0.0 and math.isfinite(fee) else None


def _menu(a, b):
    finite = np.isfinite(a) & np.isfinite(b)
    ids = np.flatnonzero(finite & (a > 0) & (b > 0))
    # Subtract logs rather than dividing very different positive fees.
    la, lb = np.log(a[ids]), np.log(b[ids])
    delta = lb - la
    order = np.argsort(delta, kind="stable")
    n = len(ids)
    size = min(n, MAX_OBJECTS)
    if n <= MAX_OBJECTS:
        ranks = np.arange(n, dtype=np.int64)
    else:
        # Integer nearest-rank rounding, half up.
        ranks = (2 * np.arange(size) * (n - 1) + size - 1) // (2 * (size - 1))
    pick = order[ranks]
    half = delta[pick, None] * 0.5
    x = (OFFSETS[None, :] + half).ravel()
    z = (OFFSETS[None, :] - half).ravel()
    entries = []
    for rank, p in zip(ranks, pick):
        center = float((la[p] + lb[p]) * 0.5)
        entries.append({
            "object": int(ids[p]), "rank": int(rank), "delta": float(delta[p]),
            "log_center": center,
            "prices": [_display_fee(center + float(u)) for u in OFFSETS],
        })
    menu = {
        "offsets": OFFSETS.tolist(), "objects": entries,
        "rank_cap": MAX_OBJECTS, "coordinates": "centered_binary64_log",
    }
    return delta, x, z, menu, int((~finite).sum())


def _decoder_audit(chain, x, z):
    """All decision-tree leaves via binary tapes, then independent feasibility.

    A reply of 1 gives a closed lower bound; 0 gives a closed upper bound.
    Using intervals on each complete trace avoids enumerating every full word.
    """
    depth = chain.depth
    leaves = {}
    for tape in itertools.product((0, 1), repeat=depth):
        cursor = iter(tape)
        predicted, trace = cert.decode_adaptive(chain, lambda _: next(cursor))
        if trace in leaves:
            continue
        admissible = []
        for model, thresholds in enumerate((x, z)):
            low, high = L, U
            for slot, bit in trace:
                t = float(thresholds[slot])
                if bit:
                    low = max(low, t)
                else:
                    high = min(high, t)
            if low <= high:
                admissible.append((model, low, high))
        if len(admissible) > 1 or (admissible and admissible[0][0] != predicted):
            raise ArithmeticError("adaptive leaf does not identify a unique correct model")
        leaves[trace] = admissible[0] if admissible else None

    rows, counts = [], [0, 0]
    for trace, support in leaves.items():
        if support is not None:
            model, low, high = support
            counts[model] += 1
            rows.append({"model": model, "interval": [low, high],
                         "trace": [[int(q), int(bit)] for q, bit in trace]})
    max_used = max((len(row["trace"]) for row in rows), default=0)
    if not all(counts) or max_used != depth or len(leaves) != len(chain.indices) + 1:
        raise ArithmeticError("unexpected adaptive tree coverage or depth")
    return {
        "verified": True, "depth": depth, "max_queries": max_used,
        "feasible_per_model": counts, "unreachable": len(leaves) - len(rows),
        "leaves": rows,
    }


def _control_orders(x, z, seed):
    m = len(x)
    random_order = _rng(seed, 0).permutation(m)
    object_cycle = _rng(seed, 1).permutation(m // LEVELS)
    shuffle = _rng(seed, 2).permutation(m)
    # Length of the intersection of the strict discrepancy interval with [L,U].
    score = np.maximum(0., np.minimum(U, np.maximum(x, z)) -
                       np.maximum(L, np.minimum(x, z))) / (U - L)
    disagreement = shuffle[np.argsort(-score[shuffle], kind="stable")]
    return random_order, object_cycle, disagreement


def _uniform(cycle, budget):
    # For fixed offset, its consecutive run has at most len(cycle) entries,
    # hence the product of strata and a repeating permutation is duplicate-free.
    j = np.arange(budget, dtype=np.int64)
    bins = ((2 * j + 1) * LEVELS) // (2 * budget)
    return LEVELS * cycle[j % len(cycle)] + bins


def _panel(x, z, slots, budget, target):
    selected = [int(q) for q in slots]
    if (len(selected) != budget or len(set(selected)) != budget or
            any(q < 0 or q >= len(x) for q in selected)):
        raise ArithmeticError("invalid slot, duplicate call, or mismatched budget")
    distance, a, b = cert.closest_pair(x[selected], z[selected], L, U)
    return {"indices": selected, "distance": distance, "witness": [a, b],
            "separable": distance >= 1, "guaranteed": distance >= target}


def _matched(x, z, chosen, target, orders):
    if chosen is None:
        return None
    n = len(chosen)
    random_order, cycle, disagreement = orders
    panels = {"certificate": chosen, "random": random_order[:n],
              "uniform": _uniform(cycle, n), "disagreement": disagreement[:n]}
    results = {name: _panel(x, z, slots, n, target)
               for name, slots in panels.items()}
    # In a minimum-cardinality panel, distance cannot exceed the target:
    # otherwise deleting any one slot would retain feasibility.
    if results["certificate"]["distance"] != target:
        raise ArithmeticError("selected panel failed independent distance check")
    return {"budget": n, "target": target, "policies": results}


def evaluate_pair(d, other, seed):
    """Evaluate one aligned pair. No randomized data generation or I/O."""
    a = np.asarray(d, dtype=np.float64)
    b = np.asarray(other, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("expected aligned one-dimensional critical-fee arrays")
    seed = operator.index(seed)
    delta, x, z, menu, omitted = _menu(a, b)
    full_distance, scale_a, scale_b = cert.closest_pair(x, z, L, U)
    if cert.cut_witness(x, z, L, U).distance != full_distance:
        raise ArithmeticError("distance sweep and minimum cut disagree")

    continuous = cert.continuous_minimum(delta, L, U) if len(delta) else math.inf
    chain = cert.shortest_chain(x, z, L, U)
    one = chain.indices if chain is not None else None
    three = cert.minimum_panel(x, z, L, U, k=3) if full_distance >= 3 else None
    if (one is not None) != (full_distance >= 1) or (three is not None) != (full_distance >= 3):
        raise ArithmeticError("full-library distance disagrees with certificate feasibility")
    if ((one is not None and len(one) < continuous) or
            (three is not None and len(three) < 3 * continuous)):
        raise ArithmeticError("continuous lower bound violated; inspect numerical precision")
    orders = _control_orders(x, z, seed)

    sensitivity = []
    for stride in (9, 3, 1):
        keep = np.tile(TICKS % stride == 0, len(menu["objects"]))
        if stride == 1:
            dist, probe = full_distance, chain
        else:
            dist = cert.minimum_distance(x[keep], z[keep], L, U)
            probe = cert.shortest_chain(x[keep], z[keep], L, U)
        if (probe is not None) != (dist > 0):
            raise ArithmeticError("quantized menu feasibility check failed")
        sensitivity.append({
            "levels": int(np.count_nonzero(TICKS % stride == 0)),
            "menu_size": int(keep.sum()), "full_distance": dist,
            "finite_n": len(probe.indices) if probe is not None else None,
        })

    if not len(delta):
        status = "no_common_positive"
    elif continuous == math.inf:
        status = "continuous_infeasible"
    elif chain is None:
        status = "menu_infeasible"
    elif three is None:
        status = "k3_infeasible"
    else:
        status = "ok"
    return {
        "protocol": "PAIR-1", "seed": seed, "status": status,
        "log_scale": [L, U], "input_objects": len(a), "nonfinite_pairs": omitted,
        "nonpositive_finite_pairs": len(a) - len(delta) - omitted,
        "common_positive": len(delta),
        "delta_min": float(delta.min()) if len(delta) else None,
        "delta_max": float(delta.max()) if len(delta) else None,
        "menu_size": len(x), "menu": menu,
        "continuous_n": None if continuous == math.inf else continuous,
        "continuous_k3_n": None if continuous == math.inf else 3 * continuous,
        "finite_n": len(one) if one is not None else None,
        "k3_n": len(three) if three is not None else None,
        "full_distance": full_distance, "full_witness": [scale_a, scale_b],
        "chain": None if chain is None else {
            "indices": list(one), "start": chain.start, "depth": chain.depth,
        },
        "decoding": None if chain is None else _decoder_audit(chain, x, z),
        "matched": {"k1": _matched(x, z, one, 1, orders),
                    "k3": _matched(x, z, three, 3, orders)},
        "quantization": sensitivity,
    }


def self_test():
    """Outcome-blind controls with manually specified critical fees and answers."""
    def check(condition, message):
        if not condition:
            raise AssertionError(message)

    empty = evaluate_pair([0, -2, 1, np.nan], [1, 1, 0, 1], 0)
    check(empty["status"] == "no_common_positive" and empty["menu_size"] == 0
          and empty["nonfinite_pairs"] == 1 and empty["nonpositive_finite_pairs"] == 3,
          "filtering of invalid objects")
    check(empty["matched"] == {"k1": None, "k3": None}, "no fabricated budgets")
    # Equal offset and width allows matching replies at a=U, b=L.
    boundary = evaluate_pair([1.], [math.exp(1.)], 0)
    check(boundary["status"] == "continuous_infeasible"
          and boundary["full_distance"] == 0, "strict boundary")
    # delta=2 forces disagreement for exactly j=-7,...,7 at worst.
    easy = evaluate_pair([1.], [math.exp(2.)], 13)
    check((easy["common_positive"], easy["finite_n"], easy["k3_n"],
           easy["full_distance"]) == (1, 1, 3, 15), "single-object margins")
    check(easy["decoding"]["depth"] == 1, "one-call decision")
    # A tiny positive excess over the width leaves just the midpoint active.
    narrow = evaluate_pair([1.], [math.exp(1.0625)], 77)
    check(narrow["status"] == "k3_infeasible" and narrow["finite_n"] == 1
          and narrow["full_distance"] == 1, "no three-slot certificate")
    # The two directions each gain 1/2. Two calls only reach equality.
    # Three disjoint triples of ticks (-6,0,6),(-7,-1,5),(-5,1,7) suffice.
    a = [math.exp(.5), -3., 1.]
    b = [1., 2., math.exp(.5)]
    pair = evaluate_pair(a, b, -9)
    check(pair["common_positive"] == 2 and pair["menu_size"] == 38,
          "alignment and rank count")
    check([row["object"] for row in pair["menu"]["objects"]] == [0, 2],
          "original IDs after filtering")
    check((pair["continuous_n"], pair["finite_n"], pair["k3_n"]) == (3, 3, 9),
          "exact lower bound and minimum panel")
    check(pair["decoding"]["depth"] == 2 and pair["decoding"]["verified"],
          "two-call adaptive decision")
    check([row["levels"] for row in pair["quantization"]] == [3, 7, 19]
          and pair["quantization"][0]["finite_n"] is None, "nested quantization")
    for comparison in pair["matched"].values():
        for panel in comparison["policies"].values():
            check(len(set(panel["indices"])) == comparison["budget"], "matched costs")
        check(comparison["policies"]["certificate"]["guaranteed"], "panel validity")
    # The finer continuous design exists even when the finite menu cannot separate.
    small = evaluate_pair([1., 1.], [math.exp(-.01), math.exp(.01)], 17)
    check(small["status"] == "menu_infeasible" and small["continuous_n"] is not None,
          "continuous and finite availability must remain distinct")
    # Directly test the deterministic rank rule without generating new observations.
    _, _, _, ranks, _ = _menu(np.ones(17), np.ones(17))
    ids = [r["object"] for r in ranks["objects"]]
    check(len(ids) == 13 and (ids[0], ids[6], ids[-1]) == (0, 8, 16),
          "rank extrema, midpoint, and deterministic tie order")
    check(pair == evaluate_pair(a, b, -9), "seed reproducibility")
    json.dumps([empty, boundary, easy, narrow, pair, small], allow_nan=False)
    try:
        evaluate_pair([1], [1, 2], 1)
    except ValueError:
        pass
    else:
        raise AssertionError("misaligned inputs accepted")
    return {"status": "PASS", "protocol": "PAIR-1",
            "controls": ["filter", "tie", "one_call", "k3_infeasible",
                         "strict_chain", "quantization", "menu_infeasible",
                         "rank_selection", "determinism", "strict_json", "alignment"]}
