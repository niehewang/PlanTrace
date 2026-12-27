"""Calibration against two retraining families on a fixed clean 16-query design."""
import os
for variable in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import hashlib
import io
import json
import shutil
import sys
import time
import zipfile

import numpy as np
import pandas as pd

from model_bank import (Task, TASKS, NSOURCE, NREF, NCAL, NNEG, NDONOR,
                        families)
from one_bit import Panel, Service, query, evaluate_all, pvalue
from pathlib import Path
from public_runtime import stamp

ROOT = Path(__file__).resolve().parents[1] / "artifacts"
ORDER = ("Proposed", "EC2", "GBS", "InfoGain", "IPGuard", "ModelDiff", "SAC")
B = 16
RF_CAL, RF_TEST, CHUNK = 39, 40, 5
RF_N = RF_CAL + RF_TEST
LEVEL = .05
RESERVE = 3 * 2**30
TRIALS = ("ind", "rf", "share50")
SIZES = (NNEG, RF_TEST, NDONOR)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def attempts(action):
    """Retry transient storage operations only. Never re-enter training or evaluation."""
    for delay in (0, .05, .1, .2, .4, .8, 1.6, 3.2, 6.4):
        if delay:
            time.sleep(delay)
        try:
            return action()
        except OSError as error:
            if delay == 6.4 or not (isinstance(error, PermissionError)
                                    or getattr(error, "winerror", None) in (5, 32, 33)):
                raise


def commit(path, payload, mutable=False):
    """Use an adjacent file so the rename cannot cross a volume boundary."""
    if not mutable and path.exists():
        raise FileExistsError(path)
    temp = path.with_name(path.name + ".partial")

    def write():
        with temp.open("wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())

    attempts(write)
    attempts(lambda: temp.replace(path))


def archive(path, **arrays):
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    commit(path, buf.getvalue())


def report(path, value, mutable=False):
    commit(path, json.dumps(value, ensure_ascii=False, indent=2,
                            allow_nan=False).encode("utf-8"), mutable)


def frame(path, rows, mutable=False):
    text = pd.DataFrame(rows).to_csv(index=False, lineterminator="\n")
    commit(path, text.encode("utf-8"), mutable)


def seeds(z):
    return 850000 + 15000*z + np.arange(RF_N, dtype=np.int64)


def scale_seed(z, j):
    return 970000 + 100*z + j


def blocks():
    # The last calibration block is intentionally short. Do not cross roles.
    for a, b in ((0, RF_CAL), (RF_CAL, RF_N)):
        for start in range(a, b, CHUNK):
            yield start, min(start + CHUNK, b)


def role(i):
    return "rf_cal" if i < RF_CAL else "rf_test"


def prefix(zipped, key, count):
    """Decode only the requested leading 1-D NPY rows, never the historical RF tail."""
    with zipped.open(key + ".npy") as member:
        fmt = np.lib.format
        version = fmt.read_magic(member)
        reader = {(1, 0): fmt.read_array_header_1_0, (2, 0): fmt.read_array_header_2_0}
        require(version in reader, "unsupported score header")
        shape, _, dtype = reader[version](member)
        require(len(shape) == 1 and shape[0] >= count and dtype.kind in "fU",
                "unexpected score or role vector")
        return np.frombuffer(member.read(count*dtype.itemsize), dtype, count).copy()


def original_scores(owner, positive, negative):
    """Only old calibration and IID scores from a mixed archive, positives from comparison's kernel."""
    count = NCAL + NNEG
    with zipfile.ZipFile(owner) as source:
        names = prefix(source, "kind", count)
        require(names.tolist() == ["cal"]*NCAL + ["ind"]*NNEG, "old role layout")
        scores = np.stack([prefix(source, "clean16_" + k + "_score", count)
                           for k in ORDER])
    require(np.array_equal(scores[:, NCAL:], negative), "old independent score alignment")
    require(positive.shape == (len(ORDER), NDONOR), "old positive shape")
    return scores[:, :NCAL], scores[:, NCAL:], positive


def get_design(root, key, j, z, ids, refs, owner):
    with np.load(root / "trees" / key / f"owner_{j:02d}.npz", allow_pickle=False) as f:
        require(f["kind"].tolist() == families(), "owner roles")
        source = f["gap"][0].copy()
    design = Panel(source, refs, ids, 200000 + 100*z + j)
    design.reference = refs
    # These fields describe only the design, with no target rows.
    with np.load(owner, allow_pickle=False) as x:
        for name, array in (("eligible", design.ix), ("anchor", design.ix[design.anchor]),
                            ("chosen", design.ix[design.chosen]),
                            ("mu", design.mu), ("sd", design.sd)):
            require(np.array_equal(x[name], array), "changed design " + name)
    return design


def acquire(design, gap, z, j):
    """Seven independent, reset conversations with shared per-service scales."""
    a = np.random.default_rng(scale_seed(z, j)).uniform(-.5, .5, len(gap))
    # The service seed is unused for clean replies. Keep it separate from fitting.
    svc = Service(gap, a, B, "clean", 975000 + 100*z + j,
                  .05*np.median(design.d[design.ix]))
    primary, _, _ = query(design, svc, B)
    policies = {"Proposed": primary, **evaluate_all(design, svc, B)}
    require(tuple(policies) == ORDER and svc.n == len(ORDER)*B, "query budget or order")
    score, case, toll, bit = (np.stack(col) for col in zip(*policies.values()))
    require(score.shape == (len(ORDER), len(gap)) and np.isfinite(score).all(),
            "invalid fresh scores")
    require(case.shape == bit.shape == toll.shape == score.shape + (B,), "trace shape")
    require(np.isfinite(toll).all() and (toll > 0).all(), "invalid nominal fee")
    index = np.arange(len(gap))[None, :, None]
    replay = np.exp(a)[None, :, None] * gap[index, case] > toll
    require(np.array_equal(bit, replay), "one-bit replay")
    for v in (case, toll, bit):
        require(np.all(v[:, :, :6] == v[:1, :, :6]), "anchor prefix mismatch")
    return dict(method=np.array(ORDER), log_scale=a, scale_seed=scale_seed(z, j),
                score=score, case=case.astype(np.int32), toll=toll, bit=bit,
                calls=svc.n*len(gap))


def compare(original, independent, half, fresh):
    """Evaluate the identical test vector against both independent calibration groups."""
    for array, width in zip((original, independent, half, fresh),
                            (NCAL, NNEG, NDONOR, RF_N)):
        require(array.shape == (len(ORDER), width) and np.isfinite(array).all(),
                "invalid panel")
    tested = np.concatenate((independent, fresh[:, RF_CAL:], half), axis=1)
    sides = [np.stack([pvalue(c, x) for c, x in zip(pool, tested)])
             for pool in (original, fresh[:, :RF_CAL])]
    old, rf = sides
    joint = np.maximum(old, rf)
    require(np.array_equal(joint <= LEVEL, (old <= LEVEL) & (rf <= LEVEL)),
            "intersection failure")
    return dict(original_cal=original, evaluated=tested, p_old=old, p_rf=rf, p_max=joint,
                evaluated_kind=np.repeat(TRIALS, SIZES),
                evaluated_index=np.concatenate([np.arange(n) for n in SIZES]))


def rows_for(key, j, panel):
    rows = []
    for m, name in enumerate(ORDER):
        for target, count in zip(TRIALS, SIZES):
            take = panel["evaluated_kind"] == target
            old = panel["p_old"][m, take] <= LEVEL
            new = panel["p_max"][m, take] <= LEVEL
            require(len(old) == count and not np.any(new & ~old), "unpaired test rows")
            rows.append(dict(task=key, source=j, method=name, population=target,
                             metric="tpr" if target == "share50" else "fpr", n=count,
                             original=int(old.sum()), composite=int(new.sum()),
                             lost=int((old & ~new).sum()), old_rate=float(old.mean()),
                             max_rate=float(new.mean()),
                             reduction=float((old & ~new).mean())))
    return rows


def summarize(rows):
    columns = ["method", "population", "metric"]
    rates = ["old_rate", "max_rate", "reduction"]
    ds = pd.DataFrame(rows).groupby(["task"] + columns, sort=False)
    table = ds[rates].mean().join(ds.size().rename("sources")).reset_index()
    macro = table.groupby(columns, sort=False)[rates].mean().reset_index()
    return table, macro


def reference_pool(root, key):
    values = []
    for i in range(0, NREF, 15):
        with np.load(root / "trees" / key / f"pool_{i:03d}.npz", allow_pickle=False) as x:
            selected = min(15, NREF - i)
            require(x["kind"][:selected].tolist() == ["ref"]*selected, "design roles")
            values.append(x["gap"][:selected].copy())
    return np.concatenate(values)


def original_task(root, key, z):
    task = Task(key, 20000 + 10000*z)
    with np.load(root / "trees" / key / "instances.npz", allow_pickle=False) as data:
        for field, v in dict(actual=task.actual, ids=task.ids, **task.extra).items():
            require(np.array_equal(data[field], v), "different task or split " + field)
    return task


def fit_block(task, path, z, start, end):
    batch = seeds(z)[start:end]
    pred, gap, utility = [], [], []
    for seed in batch:
        # Task.train releases the fitted forest after obtaining its predictions.
        y = task.transform(task.train(int(seed), rf=True))
        d, mae, regret = task.measure(y)
        pred.append(y)
        gap.append(d)
        utility.append((mae, regret))
    archive(path, seed=batch, kind=np.array([role(i) for i in range(start, end)]),
            pred=np.stack(pred), gap=np.stack(gap), utility=np.array(utility))


def load_block(task, path, z, start, end):
    with np.load(path, allow_pickle=False) as data:
        require(np.array_equal(data["seed"], seeds(z)[start:end]), "unexpected RF seeds")
        require(data["kind"].tolist() == [role(i) for i in range(start, end)],
                "RF roles")
        pred = data["pred"]
        gap = data["gap"]
        utility = data["utility"]
        require(pred.shape == (end-start,) + task.actual.shape and
                gap.shape == (end-start, len(task.ids)) and utility.shape == (end-start, 2)
                and all(np.isfinite(x).all() for x in (pred, gap, utility)), "RF output")
    return gap, utility


def progress(out, folder, stage, z, n, elapsed):
    packet = dict(task=TASKS[z], dataset=z, stage=stage, done=n, at=stamp(),
                  elapsed=time.perf_counter()-elapsed)
    for p in (folder, out):
        report(p / "progress.json", packet, mutable=True)
    print(TASKS[z], stage, n, stamp(), flush=True)


def archive_checked(out, folder, name, writer):
    """Store one new block and verify its byte digest."""
    require(shutil.disk_usage(out).free >= RESERVE, "disk reserve")
    path = folder / name
    writer(path)
    return path, attempts(lambda: sha(path))


def run(out, root=ROOT):
    """Use a new output directory and a verified model library plus the comparison scores."""
    with np.load(root / "comparison" / "resamples.npz", allow_pickle=False) as x:
        pos, neg = x["positive"], x["negative"]
    shape = (len(TASKS), NSOURCE, len(ORDER))
    require(pos.shape == shape + (NDONOR,) and neg.shape == shape + (NNEG,),
            "comparison paired array layout")
    metrics, utilities, manifest = [], [], {}
    fitted = calls = 0
    for z, key in enumerate(TASKS):
        started = time.perf_counter()
        folder = out / key
        folder.mkdir()
        progress(out, folder, "checking", z, 0, started)
        task = original_task(root, key, z)
        ids = task.ids
        refs = reference_pool(root, key)
        gap = np.empty((RF_N, len(ids)), dtype=float)
        hashes = {}
        for a, b in blocks():
            name = f"rf_{a:03d}.npz"
            dest, hashes[name] = archive_checked(
                out, folder, name, lambda p: fit_block(task, p, z, a, b))
            part, utility = attempts(lambda: load_block(task, dest, z, a, b))
            gap[a:b] = part
            for i, (mae, regret) in enumerate(utility, start=a):
                utilities.append(dict(task=key, row=i, seed=int(seeds(z)[i]), kind=role(i),
                                      mae=float(mae), regret=float(regret)))
            fitted += b-a
            progress(out, folder, "models", z, b, started)
        del task
        for j in range(NSOURCE):
            name = f"owner_{j:02d}.npz"
            old_owner = root / "comparison" / key / name
            original = original_scores(old_owner, pos[z, j], neg[z, j])
            design = get_design(root, key, j, z, ids, refs, old_owner)

            def save_trace(p):
                record = acquire(design, gap, z, j)
                scores = compare(*original, record["score"])
                archive(p, **record, **scores, rf_seed=seeds(z), rf_kind=np.array(
                    [role(i) for i in range(RF_N)]))

            dest, hashes[name] = archive_checked(out, folder, name, save_trace)
            with np.load(dest, allow_pickle=False) as f:
                require(f["method"].tolist() == list(ORDER) and
                        np.array_equal(f["rf_seed"], seeds(z)) and
                        int(f["scale_seed"]) == scale_seed(z, j) and
                        int(f["calls"]) == len(ORDER)*B*RF_N, "trace metadata")
                scaled = np.random.default_rng(scale_seed(z, j)).uniform(-.5, .5, RF_N)
                require(np.array_equal(f["log_scale"], scaled), "service scales")
                index = np.arange(RF_N)[None, :, None]
                replay = np.exp(scaled)[None, :, None] * gap[index, f["case"]] > f["toll"]
                require(np.array_equal(replay, f["bit"]), "recorded trace replay")
                panel = compare(*original, f["score"])
                require(all(np.array_equal(f[k], v) for k, v in panel.items()),
                        "calibration replay")
                metrics.extend(rows_for(key, j, panel))
                calls += int(f["calls"])
            progress(out, folder, "sources", z, j+1, started)
        require(len(hashes) == len(list(blocks())) + NSOURCE, "incomplete task")
        report(folder / "index.json", dict(task=key, files=hashes, models=RF_N,
               sources=NSOURCE, seconds=time.perf_counter()-started))
        manifest[key] = sha(folder / "index.json")
        frame(out / "per_source.csv", metrics, mutable=True)
        frame(out / "utility.csv", utilities, mutable=True)
        progress(out, folder, "complete", z, j+1, started)
        del refs, gap, design
    require(len(metrics) == len(TASKS)*NSOURCE*len(ORDER)*len(TRIALS) and
            len(utilities) == len(TASKS)*RF_N, "incomplete summary")
    table, macro = summarize(metrics)
    require((table["sources"] == NSOURCE).all(), "missing source")
    frame(out / "summary.csv", table)
    frame(out / "macro.csv", macro)
    report(out / "index.json", manifest)
    return dict(models=len(TASKS)*RF_N, fitted_now=fitted, calls_now=calls,
                calls=len(TASKS)*NSOURCE*len(ORDER)*B*RF_N,
                datasets=len(manifest), source_rows=len(metrics))


def self_test():
    """No model fitting, files, registered data access or historical scores."""
    issued = []
    for z in range(len(TASKS)):
        issued.extend(seeds(z).tolist())
        issued.extend(scale_seed(z, j) for j in range(NSOURCE))
        issued.extend(975000 + 100*z + j for j in range(NSOURCE))
    require(len(set(issued)) == len(issued) and 850000 <= min(issued) <= max(issued) < 980000,
            "seed collision")
    require([i for a, b in blocks() for i in range(a, b)] == list(range(RF_N)) and
            all(role(a) == role(b-1) for a, b in blocks()), "block layout")
    rng = np.random.default_rng(19021)
    x = np.exp(rng.normal(0, .16, size=(1+NREF+RF_N, 36)))
    ids = np.tile((np.arange(36) % 5)[:, None], (1, 3))
    design = Panel(x[0], x[1:1+NREF], ids, 200000)
    design.reference = x[1:1+NREF]
    trace = acquire(design, x[1+NREF:], 0, 0)
    require(trace["calls"] == 8848, "synthetic budget")
    # Exercise the read boundary. A surplus row would introduce a NaN.
    mem = io.BytesIO()
    v = np.arange(NCAL + NNEG, dtype=float)
    fields = {"clean16_" + k + "_score": np.r_[v, np.nan] for k in ORDER}
    np.savez_compressed(mem, **fields, kind=np.array(["cal"]*NCAL + ["ind"]*NNEG + ["other"]))
    old = np.tile(v, (len(ORDER), 1))
    half = np.tile(np.arange(NDONOR) + 95., (len(ORDER), 1))
    prior = original_scores(mem, half, old[:, NCAL:])
    records = compare(*prior, trace["score"])
    for m in range(len(ORDER)):
        for cal, k in ((prior[0][m], "p_old"), (trace["score"][m, :RF_CAL], "p_rf")):
            expected = [(1 + np.count_nonzero(cal >= t))/(1 + len(cal))
                        for t in records["evaluated"][m]]
            require(np.array_equal(records[k][m], expected), "right-tail rank")
    # With 99 calibration rows, four ties are allowed. With 39, only one is.
    require(pvalue(np.arange(99.), np.array([95., 94.])).tolist() == [.05, .06] and
            pvalue(np.arange(39.), np.array([38., 37.])).tolist() == [.05, .075],
            "cutoff ties")
    zeros = [np.zeros_like(a) for a in prior]
    identical = compare(*zeros, np.zeros_like(trace["score"]))
    require((identical["p_max"] == 1.).all(), "all-tied null")
    altered = trace["score"].copy()
    altered[:, RF_CAL:] += 100.
    alt = compare(*prior, altered)
    fixed = records["evaluated_kind"] != "rf"
    require(np.array_equal(records["p_max"][:, fixed], alt["p_max"][:, fixed]),
            "RF test influenced other decisions")
    rows = rows_for("synthetic", 0, records)
    table, macro = summarize(rows)
    require(len(table) == len(macro) == 3*len(ORDER) and (macro.reduction >= 0).all(),
            "summary structure")
    return "synthetic traces, seed disjointness, score boundaries, right tails, paired decisions"
