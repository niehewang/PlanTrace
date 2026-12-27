"""Fixed MLP pools for day-ahead scheduling. Run without arguments for synthetic tests."""
import os
for _key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import hashlib
import shutil
import sys
import time
from typing import NamedTuple

import numpy as np
import pandas as pd

from model_bank import Task, save_arrays
from public_runtime import load, digest, record, stamp
from scheduling import PLANS, labels, self_test_schedule


MARKETS = ("NP", "DE", "FR", "BE")
NREF, NCAL, NNEG, NSOURCE, NPAIR = 24, 99, 100, 6, 4
NBASE, NCONTROL = NREF + NCAL + NNEG, NCAL + NNEG
MODES = ("base", "ft02", "ft10", "prune", "int8")
POOL = NBASE + 4*NCONTROL
WIDTHS = (105, 64, 32, 24)
SHAPES = tuple(shape for a, b in zip(WIDTHS, WIDTHS[1:]) for shape in ((a, b), (b,)))
OFFSETS = np.cumsum([0] + [int(np.prod(shape)) for shape in SHAPES])
NPARAM = int(OFFSETS[-1])
MATRIX = np.concatenate([np.arange(OFFSETS[i], OFFSETS[i+1]) for i in (0, 2, 4)])
EPOCHS, BATCH = 30, 64
LR, TAIL_LR = .001, .0002
BLOCK = 6


def market_seed(key):
    return 400000 + 70000*MARKETS.index(key)


def roles():
    return ["ref"]*NREF + ["cal"]*NCAL + ["ind"]*NNEG


def families():
    return (["exact"] + ["ft02"]*NPAIR + ["ft10"]*NPAIR + ["prune", "int8"]
            + ["fresh"]*NPAIR + ["fresh02"]*NPAIR + ["fresh10"]*NPAIR)


def layout():
    """Half-open pool offsets. Within each block calibration precedes test."""
    blocks = {"base": [0, NBASE]}
    for i, mode in enumerate(MODES[1:]):
        blocks[mode] = [NBASE + i*NCONTROL, NBASE + (i+1)*NCONTROL]
    return blocks


def _stats(z):
    z = np.asarray(z, dtype=np.float64)
    mean, sd = z.mean(axis=0), z.std(axis=0)
    sd[sd == 0] = 1
    return mean, sd


class Standard:
    def __init__(self, task):
        self.x_mean, self.x_sd = _stats(task.X)
        self.y_mean, self.y_sd = _stats(task.Y)
        self.x = np.ascontiguousarray((task.X-self.x_mean)/self.x_sd, dtype=np.float32)
        self.y = np.ascontiguousarray((task.Y-self.y_mean)/self.y_sd, dtype=np.float32)
        self.test = np.ascontiguousarray((task.Xall-self.x_mean)/self.x_sd, dtype=np.float32)
        if (self.x.shape[1] != WIDTHS[0] or self.y.shape != (len(self.x), WIDTHS[-1])
                or self.test.shape[1] != WIDTHS[0]):
            raise ValueError("unexpected scheduling dimensions")
        if not all(np.isfinite(a).all() for a in (self.x, self.y, self.test)):
            raise ValueError("nonfinite standardized values")

    def predict(self, weights):
        z = forward(self.test, weights)[-1]
        return z.astype(np.float64)*self.y_sd + self.y_mean

    def stats(self):
        return {k: getattr(self, k) for k in ("x_mean", "x_sd", "y_mean", "y_sd")}


def unpack(flat):
    """Views of W1, b1, W2, b2, W3, b3 in a single contiguous parameter vector."""
    return tuple(flat[OFFSETS[i]:OFFSETS[i+1]].reshape(shape)
                 for i, shape in enumerate(SHAPES))


def initialize(rng):
    weights = np.zeros(NPARAM, dtype=np.float32)
    for i, w in enumerate(unpack(weights)[::2]):
        w[:] = rng.standard_normal(w.shape)*np.sqrt((2. if i < 2 else 1.)/w.shape[0])
    return weights


def forward(x, weights):
    w1, b1, w2, b2, w3, b3 = unpack(weights)
    a = np.maximum(x @ w1 + b1, 0)
    b = np.maximum(a @ w2 + b2, 0)
    return a, b, b @ w3 + b3


def gradient(x, y, weights, dest):
    """Gradient of half the mean squared error across examples and hours."""
    a, b, z = forward(x, weights)
    _, _, w2, _, w3, _ = unpack(weights)
    dw1, db1, dw2, db2, dw3, db3 = unpack(dest)
    dz = (z-y)/y.size
    np.matmul(b.T, dz, out=dw3)
    np.sum(dz, axis=0, out=db3)
    db = dz @ w3.T
    db[b <= 0] = 0
    np.matmul(a.T, db, out=dw2)
    np.sum(db, axis=0, out=db2)
    da = db @ w2.T
    da[a <= 0] = 0
    np.matmul(x.T, da, out=dw1)
    np.sum(da, axis=0, out=db1)


def _adam(x, y, start, rng, lr, checkpoints):
    """Restart Adam on a private copy. Emit immutable snapshots by epoch."""
    w = start.copy()
    grad, mom, var = np.empty_like(w), np.zeros_like(w), np.zeros_like(w)
    snapshots = []
    step = 0
    for epoch in range(1, checkpoints[-1]+1):
        order = rng.permutation(len(x))
        for lo in range(0, len(order), BATCH):
            rows = order[lo:lo+BATCH]
            gradient(x[rows], y[rows], w, grad)
            step += 1
            mom *= .9
            mom += .1*grad
            var *= .999
            var += .001*(grad*grad)
            w -= ((lr/(1-.9**step))*mom)/(np.sqrt(var/(1-.999**step)) + 1.e-8)
        if epoch in checkpoints:
            if not np.isfinite(w).all():
                raise FloatingPointError("nonfinite MLP weights")
            snapshots.append(w.copy())
    return tuple(snapshots)


def fit(data, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    initial = initialize(rng)
    return _adam(data.x, data.y, initial, rng, LR, (EPOCHS,))[0]


def tune(data, base, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    return _adam(data.x, data.y, base, rng, TAIL_LR, (2, 10))


def prune(weights):
    """Global magnitude pruning of 30% of non-bias positions."""
    out = weights.copy()
    order = np.argsort(np.abs(weights[MATRIX]), kind="stable")
    out[MATRIX[order[:3*len(MATRIX)//10]]] = 0
    return out


def int8(weights):
    """Symmetric tensorwise signed 8-bit weight quantization, float inference."""
    out = weights.copy()
    scales = []
    for w in unpack(out)[::2]:
        bound = np.max(np.abs(w))
        scale = np.float32(bound/127 if bound else 1.)
        quantized = np.clip(np.rint(w/scale), -127, 127).astype(np.int8)
        w[:] = quantized.astype(np.float32)*scale
        scales.append(scale)
    return out, np.asarray(scales)


class Row(NamedTuple):
    weights: np.ndarray
    kind: str
    role: str
    variant: str
    seed: int
    tail_seed: int = -1
    quantum: tuple = (0., 0., 0.)


def rebuild(data, seed, variant, tail_seed=-1):
    """Recreate a row from its two seed fields and variant, without test data."""
    w = fit(data, int(seed))
    if variant == "base":
        return w
    if variant in ("ft02", "ft10") and tail_seed >= 0:
        return tune(data, w, int(tail_seed))[int(variant == "ft10")]
    if variant == "prune":
        return prune(w)
    if variant == "int8":
        return int8(w)[0]
    raise ValueError("unknown variant or missing continuation seed")


def pool_rows(data, base_seed, i):
    """Make all transformations of one independent model before discarding it."""
    role, seed = roles()[i], base_seed+100+i
    w = fit(data, seed)
    yield Row(w, role, role, "base", seed)
    if role != "ref":
        tail = base_seed+1000+i
        short, long = tune(data, w, tail)
        q, scale = int8(w)
        yield Row(short, role+"_ft02", role, "ft02", seed, tail)
        yield Row(long, role+"_ft10", role, "ft10", seed, tail)
        yield Row(prune(w), role+"_prune", role, "prune", seed)
        yield Row(q, role+"_int8", role, "int8", seed, quantum=tuple(scale))


def owner_rows(data, base_seed, j):
    """Pair continuation schedules with independently initialized controls."""
    seed = base_seed + 2000 + j
    w = fit(data, seed)
    q, scale = int8(w)
    out = [Row(w, "exact", "derived", "base", seed)]
    controls = {"ft02": [], "ft10": [], "fresh": [], "fresh02": [], "fresh10": []}
    for a in range(NPAIR):
        pair = NPAIR*j+a
        tail, fresh = base_seed+4000+pair, base_seed+5000+pair
        short, long = tune(data, w, tail)
        ctrl = fit(data, fresh)
        short_c, long_c = tune(data, ctrl, tail)
        controls["ft02"].append(Row(short, "ft02", "derived", "ft02", seed, tail))
        controls["ft10"].append(Row(long, "ft10", "derived", "ft10", seed, tail))
        controls["fresh"].append(Row(ctrl, "fresh", "scratch", "base", fresh))
        controls["fresh02"].append(Row(short_c, "fresh02", "scratch", "ft02", fresh, tail))
        controls["fresh10"].append(Row(long_c, "fresh10", "scratch", "ft10", fresh, tail))
    out += controls["ft02"] + controls["ft10"]
    out += [Row(prune(w), "prune", "derived", "prune", seed),
            Row(q, "int8", "derived", "int8", seed, quantum=tuple(scale))]
    out += controls["fresh"] + controls["fresh02"] + controls["fresh10"]
    assert [r.kind for r in out] == families()
    return out


def arrays(task, data, rows):
    """Pack one small block of complete forecasts, weights and planning outcomes."""
    if not 0 < len(rows) <= 30:
        raise ValueError("invalid block size")
    pred = np.asarray([data.predict(r.weights) for r in rows])
    results = [task.measure(p) for p in pred]
    gap = np.asarray([v[0] for v in results])
    utility = np.asarray([v[1:] for v in results])
    assert gap.shape == (len(rows), len(task.ids)) and np.isfinite(utility).all()
    metadata = {k: np.asarray([getattr(r, k) for r in rows])
                for k in ("kind", "role", "variant", "seed", "tail_seed", "quantum")}
    return dict(pred=pred, gap=gap, utility=utility,
                weights=np.asarray([r.weights for r in rows]),
                weight_sha256=np.asarray([hashlib.sha256(r.weights.tobytes()).hexdigest()
                                          for r in rows]),
                post_epochs=np.asarray([{"ft02": 2, "ft10": 10}.get(r.variant, 0)
                                        for r in rows]), **metadata)


def build(key, root):
    folder = root/key
    folder.mkdir(exist_ok=False)
    seed = market_seed(key)
    started = time.perf_counter()

    def mark(stage, count):
        if shutil.disk_usage(folder).free < 3*2**30:
            raise OSError("disk reserve")
        record(folder/"progress.json", dict(task=key, updated=stamp(),
                                            stage=stage, count=count,
                                            elapsed=time.perf_counter()-started))

    mark("loading", 0)
    task = Task(key, seed)
    data = Standard(task)
    assert data.x.shape == (1449, 105) and data.test.shape == (182, 105)
    assert len(task.ids) == 182*24 and task.measure(task.actual)[2] < 1.e-7
    _, base_mae, base_regret = task.measure(task.naive)
    save_arrays(folder/"instances.npz", actual=task.actual, ids=task.ids,
                **task.extra, **data.stats())
    parts = {mode: [] for mode in MODES}
    written = 0
    for lo in range(0, NBASE, BLOCK):
        hi = min(NBASE, lo+BLOCK)
        blocks = {mode: [] for mode in MODES}
        for i in range(lo, hi):
            for row in pool_rows(data, seed, i):
                blocks[row.variant].append(row)
        assert sum(map(len, blocks.values())) <= 30
        for mode, rows in blocks.items():
            if not rows:
                continue
            start = lo if mode == "base" else layout()[mode][0] + lo - NREF
            name = f"pool_{start:04d}.npz"
            save_arrays(folder/name, **arrays(task, data, rows))
            parts[mode].append(name)
            written += len(rows)
        mark("trained controls", hi)
    assert written == POOL
    for j in range(NSOURCE):
        rows = owner_rows(data, seed, j)
        scale_seed = seed+6000+j
        scales = np.random.Generator(np.random.PCG64(scale_seed)).uniform(-.5, .5, POOL+len(rows))
        save_arrays(folder/f"owner_{j:02d}.npz", **arrays(task, data, rows),
                    root_seed=seed+2000+j, scale_seed=scale_seed, log_scale=scales)
        mark("trained sources", j+1)
    checksums = {p.name: digest(p) for p in folder.glob("*.npz")}
    summary = dict(task=key, source=NSOURCE, reference=NREF, calibration=NCAL,
                   independent=NNEG, paired_scratch=NPAIR*NSOURCE, pool_services=POOL,
                   source_services=len(families()), items=len(task.ids), labels=len(task.Y),
                   seed=seed, base_mae=base_mae, base_regret=base_regret,
                   initial_fits=NBASE+NSOURCE*(1+NPAIR),
                   continuation_paths=NCONTROL+2*NPAIR*NSOURCE,
                   seconds=time.perf_counter()-started)
    record(folder/"bank.json", dict(summary=summary, parts=sum(parts.values(), []),
                                     layout=layout(), families=families(), sha256=checksums))
    mark("complete", NSOURCE)
    return summary


def run(out):
    results = []
    for key in MARKETS:
        results.append(build(key, out))
        print(key, "done", results[-1]["items"], flush=True)
        pd.DataFrame(results).to_csv(out/"summary.csv", index=False)
    record(out/"index.json", {key: digest(out/key/"bank.json") for key in MARKETS})
    return dict(datasets=len(results), source_count=NSOURCE*len(results),
                initial_fits=sum(r["initial_fits"] for r in results),
                continuation_paths=sum(r["continuation_paths"] for r in results),
                stored_rows=len(results)*(POOL+NSOURCE*len(families())))


def tests():
    """Purely synthetic controls. No market or experiment file is opened."""
    seeds = set()
    for key in MARKETS:
        base = market_seed(key)
        for start, n in ((100, NBASE), (1000+NREF, NCONTROL), (2000, NSOURCE),
                         (4000, NSOURCE*NPAIR), (5000, NSOURCE*NPAIR), (6000, NSOURCE)):
            block = set(range(base+start, base+start+n))
            assert not block.intersection(seeds) and min(block) >= 400000 and max(block) < 700000
            seeds.update(block)
    assert len(families()) == 23 and NREF % BLOCK == 0 and layout()["int8"][1] == POOL == 1019
    rng = np.random.default_rng(480012)
    task = Task.__new__(Task)
    task.power = True
    task.X = rng.normal(size=(71, WIDTHS[0]))
    task.X[:, 0] = 3
    task.Y = rng.normal(size=(71, WIDTHS[-1]))
    task.Y[:, 0] = -2
    task.Xall = rng.normal(size=(3, WIDTHS[0]))
    task.Xall[:, 0] = 3
    task.actual = rng.normal(size=(3, 24))
    task.test = slice(None)
    task.ids = labels(np.arange(3))
    task.truth = task.actual @ PLANS.T
    data = Standard(task)
    assert np.all(data.x[:, 0] == 0) and np.all(data.y[:, 0] == 0)
    altered = Task.__new__(Task)
    altered.X, altered.Y, altered.Xall = task.X, task.Y, task.Xall+100
    alt = Standard(altered)
    assert all(np.array_equal(data.stats()[k], alt.stats()[k]) for k in data.stats())
    w = initialize(rng).astype(float)
    grad = np.empty_like(w)
    x, y = data.x[:7].astype(float), data.y[:7].astype(float)
    gradient(x, y, w, grad)
    direction = rng.normal(size=w.shape)
    direction /= np.linalg.norm(direction)
    def loss(weights):
        return .5*np.mean((forward(x, weights)[-1]-y)**2)
    eps = 1.e-6
    assert abs((loss(w+eps*direction)-loss(w-eps*direction))/(2*eps) - grad @ direction) < 1.e-7
    base = market_seed("NP")
    ref = list(pool_rows(data, base, 0))
    independent = list(pool_rows(data, base, NREF+NCAL))
    assert len(ref) == 1 and [r.variant for r in independent] == list(MODES)
    for r in independent:
        assert np.array_equal(rebuild(data, r.seed, r.variant, r.tail_seed), r.weights)
    rows = owner_rows(data, base, 0)
    pack = arrays(task, data, rows)
    assert pack["pred"].shape == (23, 3, 24) and pack["gap"].shape == (23, 72)
    assert pack["utility"].shape == (23, 2)
    assert np.array_equal(pack["tail_seed"][1:9], pack["tail_seed"][15:23])
    assert len(set(pack["seed"][11:15])) == NPAIR and rows[0].seed not in pack["seed"][11:15]
    src, sparse, quant = rows[0].weights, rows[9].weights, rows[10].weights
    assert np.count_nonzero(sparse[MATRIX] == 0) == 3*len(MATRIX)//10
    for i in range(1, 6, 2):
        assert np.array_equal(unpack(src)[i], unpack(sparse)[i])
        assert np.array_equal(unpack(src)[i], unpack(quant)[i])
    for a, b, step in zip(unpack(src)[::2], unpack(quant)[::2], rows[10].quantum):
        assert np.max(np.abs(a-b)) <= step*.5001 and len(np.unique(b)) <= 255
    assert np.array_equal(src, fit(data, rows[0].seed))
    assert not np.array_equal(src, rows[1].weights) and not np.array_equal(rows[1].weights, rows[5].weights)
    assert np.array_equal(rows[1].weights, _adam(
        data.x, data.y, src, np.random.default_rng(rows[1].tail_seed), TAIL_LR, (2,))[0])
    assert np.array_equal(rows[15].weights, rebuild(data, rows[15].seed, "ft02", rows[15].tail_seed))
    return (self_test_schedule() + "; finite differences, train-only scaling, reproducible "
            "checkpoints, matched continuation, compression, planning, seed and layout checks")
