"""Numerical verification of stored known-pair supports and certificates.
Reconstruct exact affine quantizer costs using two dyadic constants in each
source record. No new menus, panels, policies, data, fits or queries.
"""

import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import json, heapq, itertools, hashlib, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

A = Path(__file__).resolve().parent
B = A.parent / "artifacts" / "trees"
N = B.parent / "nearby"
TASKS = ("Barcelona", "NP", "Winnipeg", "DE", "Chicago-Sketch", "FR", "chicago-regional", "BE")


def safe(f):
    if f.is_symlink() or f.resolve() != f or not f.is_file():
        raise ValueError("missing or redirected input")
    return f


def sha(f):
    with safe(f).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(f):
    return json.loads(safe(f).read_text(encoding="utf8"))


def getindex(p):
    r = read(p / "inventory.json")
    if (
        r["format"] != "planning-artifact-v1"
        or r["name"] != p.name
        or sha(p / "index.json") != r["index_sha256"]
    ):
        raise ValueError("inconsistent input inventory")
    return read(p / "index.json")


def road(data, codes, base, step):
    # Positive integer cost per directed arc. No rounding of products or sums.
    b, x = base.as_integer_ratio()
    d, y = step.as_integer_ratio()
    D = max(x, y)
    weights = [b * (D // x) + d * (D // y) * int(v) for v in codes]
    assert min(weights) > 0
    n = int(data["n"])
    u, v = data["u"].tolist(), data["v"].tolist()
    adj = [[] for _ in range(n)]
    for i in range(len(u)):
        adj[u[i]].append((v[i], weights[i]))
    ids = data["ids"].tolist()
    groups = defaultdict(list)
    bypair = defaultdict(list)
    for pos, (s, t, e) in enumerate(ids):
        assert u[e] == s and s != t
        groups[e].append((pos, t))
        bypair[s, t].append(pos)
    Q = [None] * len(ids)
    for e, rows in groups.items():
        s = u[e]
        banned = {s}
        need = {t for _, t in rows}
        dist = {v[e]: weights[e]}
        queue = [(weights[e], v[e])]
        while queue and need:
            z, i = heapq.heappop(queue)
            if i in banned:
                continue
            banned.add(i)
            need.discard(i)
            for h, w in adj[i]:
                if h in banned:
                    continue
                new = z + w
                if h not in dist or new < dist[h]:
                    dist[h] = new
                    heapq.heappush(queue, (new, h))
        assert not need
        for pos, t in rows:
            Q[pos] = dist[t]
    out = [None] * len(ids)
    for positions in bypair.values():
        for i in positions:
            out[i] = (min(Q[h] for h in positions if h != i) - Q[i]) / D
    return np.array(out)


def power(data, codes, step):
    # Each profile includes exactly six slots, so the intercept cancels.
    m = np.zeros((171, 24), dtype="int64")
    for i, (a, b) in enumerate(
        (a, b) for a, b in itertools.combinations(range(22), 2) if b - a >= 4
    ):
        m[i, a : a + 3] = m[i, b : b + 3] = 1
    assert np.all(m.sum(1) == 6)
    total = codes @ m.T
    delta = np.column_stack([total[:, h == 0].min(1) - total[:, h == 1].min(1) for h in m.T])
    return delta.ravel() * step


def check(t, j, bank, near):
    root = B / t
    f = root / f"owner_{j:02d}.npz"
    hashes = read(root / "bank.json")["sha256"]
    assert sha(f) == hashes[f.name] and sha(root / "instances.npz") == hashes["instances.npz"]
    with np.load(f, allow_pickle=False) as arr:
        assert arr["kind"][[0, 32]].tolist() == ["exact", "round"]
        old, round_pred = arr["pred"][[0, 32]]
        a, g = arr["gap"][[0, 32]]
        step = float(arr["quantum"])
    base = float(old.min())
    assert step == max(1e-12, float(np.ptp(old)) / 255.0)
    codes = np.rint((old - base) / step).astype("int64")
    assert 0 == codes.min() and codes.max() == 255
    np.testing.assert_array_equal(round_pred, base + codes * step)
    with np.load(root / "instances.npz", allow_pickle=False) as data:
        exact = power(data, codes, step) if old.ndim == 2 else road(data, codes, base, step)
    err = float(abs(exact - g).max())
    assert err < 1e-9 and np.array_equal(abs(g) < 1e-9, exact == 0)
    # The cutoff here validates a posteriori separation. No epsilon decision rule.
    assert np.all(np.sign(g[exact != 0]) == np.sign(exact[exact != 0]))
    rec = dict(task=t, j=j, scope="power" if old.ndim == 2 else "road", max_error=err)
    n = Counter(
        total=len(g),
        ties=int((exact == 0).sum()),
        pos=int(((exact == 0) & (g > 0)).sum()),
        neg=int(((exact == 0) & (g < 0)).sum()),
        zero=int((g == 0).sum()),
    )
    rec["nonzero_floor"] = float(np.min(abs(exact[exact != 0])))
    for support in ("all", "stable"):
        rel = f"cases/{t}/owner_{j:02d}_{support}.json"
        p = N / rel
        assert sha(p) == near["sha256"][rel]
        arch = read(p)
        assert arch["input_sha256"][f.name] == sha(f) and arch["bank_manifest_sha256"] == bank[t]
        assert arch["input_sha256"]["instances.npz"] == hashes["instances.npz"]
        assert (arch["task"], arch["source"], arch["support"], arch["output_quantum"]) == (
            t,
            j,
            support,
            step,
        )
        assert (arch["source_row"], arch["other_row"]) == (0, 32)
        part = arch["result"]
        q = part["primary"]
        if q is None:
            raise ValueError(f"No archived menu for {t}, source {j}, support {support}")
        src = a > 0
        if support == "stable":
            src = src & (a >= np.median(a[src]))
        keep = src & (g > 0)
        np.testing.assert_array_equal(np.flatnonzero(keep), part["usable_indices"])
        bad = keep & (exact == 0)
        chosen = np.array([o["object"] for o in q["menu"]["objects"]])
        assert len(chosen) == 13 and keep[chosen].all()
        assert len(q["menu"]["offsets"]) == 19 and len(np.unique(chosen)) == 13
        key = support + "_"
        n[key + "artifacts"] = int(bad.sum())
        n[key + "support"] = int(bad.any())
        n[key + "selected"] = int(bad[chosen].any())
        for kind in ("k1", "k3"):
            panel = q["matched"][kind]
            if panel is None:
                continue
            ix = panel["policies"]["certificate"]["indices"]
            assert all(0 <= i < 247 for i in ix)
            use = chosen[np.asarray(ix) // 19]
            n[key + kind] = int(bad[use].any())
            if kind == "k1" and len(ix) == 1 and bad[use].any():
                rec[support + "_object_index"] = int(use[0])
                rec[support + "_gap"] = float(g[use[0]])
        clean = src & (exact > 0)
        if not clean.any():
            raise ValueError(f"No shared positive gaps for {t}, source {j}, support {support}")
        peak = float(abs(np.log(exact[clean] / a[clean])).max())
        difference_peak = float(abs(np.log(exact[clean]) - np.log(a[clean])).max())
        if (peak > 1.0) != (difference_peak > 1.0):
            raise ArithmeticError(f"Log evaluations disagree for {t}, source {j}, support {support}")
        rec[support + "_reconstructed_C"] = peak
        rec[support + "_stored_C"] = max(abs(q["delta_min"]), abs(q["delta_max"]))
        assert (q["finite_n"] == 1) == (rec[support + "_stored_C"] > 1.0)
        n[key + "reconstructed_single"] = int(peak > 1.0)
        n[key + "new_single"] = int(q["finite_n"] != 1 and peak > 1.0)
        if q["finite_n"] == 1 and peak <= 1:
            rec[support + "_peak"] = peak
            n[key + "peak_at_most_1_previously_single"] = 1
        n[key + "previously_single"] = int(q["finite_n"] == 1)
    rec["counts"] = dict(n)
    return rec


def self_test():
    # Two routes with equal integer sums and the same number of edges.
    data = {
        "n": 4,
        "u": np.array([0, 0, 1, 2]),
        "v": np.array([1, 2, 3, 3]),
        "ids": np.array([[0, 3, 0], [0, 3, 1]]),
    }
    np.testing.assert_array_equal(road(data, [1, 2, 2, 1], 0.1, 0.25), [0, 0])
    np.testing.assert_array_equal(road(data, [1, 2, 2, 2], 0.1, 0.25), [0.25, -0.25])
    # Unequal lengths require including the offset, even at equal code sums.
    data = {
        "n": 3,
        "u": np.array([0, 0, 1]),
        "v": np.array([2, 1, 2]),
        "ids": np.array([[0, 2, 0], [0, 2, 1]]),
    }
    np.testing.assert_array_equal(road(data, [2, 1, 1], 0.125, 0.25), [0.125, -0.125])
    v = np.zeros((1, 24), dtype=np.int64)
    np.testing.assert_array_equal(power({}, v, 0.125), np.zeros(24))
    v[0, 0] = 1
    np.testing.assert_array_equal(power({}, v, 0.125), np.r_[-0.125, np.zeros(23)])
    print("Integer costs, tied routes, unequal lengths and hourly codes verified.")


def main():
    bank, near = getindex(B), getindex(N)
    if read(N / "inventory.json")["inputs"]["computed/trees"] != sha(B / "inventory.json"):
        raise ValueError("Candidate records refer to another tree collection")
    if (
        bank != near["datasets"]
        or set(bank) != set(TASKS)
        or near["pair_count"] != 192
        or len(near["sha256"]) != 192
    ):
        raise ValueError("inconsistent model index")
    cases = []
    for t, manifest in bank.items():
        assert sha(B / t / "bank.json") == manifest
        assert sha(B / t / "instances.npz") == read(B / t / "bank.json")["sha256"]["instances.npz"]
        for j in range(12):
            cases.append(check(t, j, bank, near))

    sums = {}
    for group in ["road", "power", "both"]:
        items = [q for q in cases if group == "both" or q["scope"] == group]
        counts = Counter()
        for q in items:
            counts.update(q["counts"])
        sums[group] = dict(
            counts=dict(counts),
            min_abs_nonzero=min(r["nonzero_floor"] for r in items),
            max_err=max(r["max_error"] for r in items),
        )
    record = dict(
        script=sha(Path(__file__)),
        inputs={p.name: sha(p / "index.json") for p in (B, N)},
        scope="Post hoc verification of arithmetic for archived 8-bit costs. Dyadic offset and step; fixed stored sources and original menus. No fresh responses, models or certificates. Peak evaluates the existing one-query inequality on the positive support using exact quantized costs.",
        summary=sums,
        detail=cases,
    )
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable Python assertions")
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit("expected optional --self-test")
