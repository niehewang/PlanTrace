"""Unrestricted task selection with zero-fee, one-bit planning observations."""
import os
for name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
import model_bank as tree
import neural_bank as neural
from one_bit import Service, pvalue, auc


BUDGETS = (8, 16, 32)
METHODS = ("PassiveAll", "PassiveRare")
LEVEL = .05
RESERVE = 3*2**30


def require(ok, message):
    if not ok:
        raise ValueError(message)


def structure(family):
    require(family in ("trees", "neural"), "unknown task family")
    return tree if family == "trees" else neural


def task_names(family):
    return tuple(tree.TASKS) if family == "trees" else tuple(neural.MARKETS)


def service_seed(family, z, j, budget):
    # The clean service uses no random perturbations. Supply a unique stream
    # identifier nevertheless. The actual per-model scales come from the pool.
    return 1410000 + 100000*int(family == "neural") + 1000*z + 10*j + BUDGETS.index(budget)


def group_ids(ids, *, days=None, starts=None):
    """One group per calendar day or directed origin-destination pair."""
    require(ids.ndim == 2 and ids.shape[1] == 3 and ids.dtype.kind in "iu",
            "invalid task identifiers")
    require((days is None) != (starts is None), "specify exactly one task family")
    require(len(ids) and len(np.unique(ids, axis=0)) == len(ids), "duplicate task")
    if days is not None:
        require(days.ndim == 1 and len(np.unique(days)) == len(days)
                and len(ids) == 24*len(days)
                and np.array_equal(ids[:, 0], np.repeat(days, 24))
                and np.array_equal(ids[:, 1], np.tile(np.arange(24), len(days)))
                and np.array_equal(ids[:, 2], ids[:, 0]), "day/hour layout")
        keys = ids[:, :1]
    else:
        require(starts.ndim == 1 and (ids >= 0).all() and (ids[:, 0] != ids[:, 1]).all()
                and (ids[:, 2] < len(starts)).all()
                and np.array_equal(starts[ids[:, 2]], ids[:, 0]), "route/edge alignment")
        keys = ids[:, :2]
    return np.unique(keys, axis=0, return_inverse=True)[1].reshape(-1)


def select(source, refs, groups, count):
    """Use only source and design rows. Neither positivity nor agreement is required."""
    require(source.ndim == 1 and refs.shape == (24, len(source))
            and groups.shape == source.shape and np.isfinite(source).all()
            and np.isfinite(refs).all(), "unaligned design")
    bit = source > 0
    disagree = np.count_nonzero((refs > 0) != bit[None, :], axis=0)
    order = np.argsort(-disagree, kind="stable")
    seen, selected = set(), []
    for i in order:
        key = int(groups[i])
        if key in seen:
            continue
        seen.add(key)
        selected.append(i)
        if len(selected) == count:
            break
    require(len(selected) == count, "too few distinct task groups")
    return np.asarray(selected, dtype=np.intp), bit, disagree


def scores(bits, expected, counts):
    """Match fraction and Laplace-smoothed self-information weighted agreement."""
    require(bits.ndim == 2 and bits.shape[1] == len(expected) == len(counts)
            and (counts >= 0).all() and (counts <= 24).all(), "score dimensions")
    hit = bits == expected[None, :]
    # Use a fixed summation order over the 25 possible count bins. This
    # preserves exact score ties for equal counts of hits in each bin.
    classes = (counts[:, None] == np.arange(25)).astype(np.int32)
    weights = -np.log((25.-np.arange(25))/26.)
    matched = hit.astype(np.int32) @ classes
    weighted = (matched*weights).sum(1)/(classes.sum(0)*weights).sum()
    return hit.mean(1), weighted


def observe(oracle, selected):
    """One vector call per question. Both scores share the same responses."""
    toll = np.zeros(oracle.size, dtype=float)
    return np.column_stack([oracle(np.full(oracle.size, i, dtype=np.intp), toll)
                            for i in selected])


def assess(family, score):
    """Source-specific calibration, matching every neural transformation."""
    bank = structure(family)
    start = bank.POOL - bank.NREF
    group = np.asarray(bank.families())
    require(score.shape == (start+len(group),) and np.isfinite(score).all(), "score layout")
    owner = score[start:]
    rows, fields = [], {}
    if family == "trees":
        blocks = [(variant, 0) for variant in dict.fromkeys(group.tolist())]
    else:
        blocks = [("exact" if mode == "base" else mode, max(0, lo-bank.NREF))
                  for mode, (lo, _) in bank.layout().items()]
    for variant, lo in blocks:
        cal, neg = score[lo:lo+99], score[lo+99:lo+199]
        pos = owner[group == variant]
        require(len(cal) == 99 and len(neg) == 100 and len(pos), "empty comparison")
        field = "base" if family == "trees" else variant
        if field not in fields:
            fields[field] = pvalue(cal, score)
        p = fields[field]
        fp = p[lo+99:lo+199] <= LEVEL
        tp = p[start:][group == variant] <= LEVEL
        row = dict(variant=variant, n_pos=len(pos), n_neg=len(neg),
                   auc=auc(pos, neg), tie=float((pos[:, None] == neg).mean()),
                   tp=int(tp.sum()), tpr=float(tp.mean()), fp=int(fp.sum()), fpr=float(fp.mean()))
        if family == "trees":
            shifted = p[199:start] <= LEVEL
            require(len(shifted) == 32, "missing alternative forests")
            row.update(shifted_fp=int(shifted.sum()), shifted_fpr=float(shifted.mean()))
        else:
            row["base_auc"] = auc(pos, score[99:199])
            control = {"exact": "fresh", "ft02": "fresh02", "ft10": "fresh10"}.get(variant)
            if control is not None:
                independent = owner[group == control]
                row["fresh_hits"] = int((p[start:][group == control] <= LEVEL).sum())
                if variant != "exact":
                    require(len(pos) == len(independent) == 4, "unpaired continuations")
                    row["paired"] = float((pos > independent).mean()+.5*(pos == independent).mean())
        rows.append(row)
    return rows, fields


def evaluate(family, z, j, ids, groups, source, refs, targets, scales, names):
    bank = structure(family)
    start = bank.POOL-bank.NREF
    require(targets.shape == (len(names), len(source)) and scales.shape == (len(names),)
            and np.isfinite(targets).all() and (np.abs(scales) <= .5).all()
            and names[start] == "exact" and np.array_equal(source, targets[start]), "target layout")
    order, expected, counts = select(source, refs, groups, max(BUDGETS))
    require(len(np.unique(groups[order])) == len(order), "reused task group")
    raw = dict(kind=names, chosen=order, item_ids=ids[order], group=groups[order],
               source_bit=expected[order], disagreement=counts[order], log_scale=scales,
               weights=-np.log((25.-counts[order])/26.))
    metrics, coverage = [], []
    total = 0
    previous = None
    for budget in BUDGETS:
        selected = order[:budget]
        seed = service_seed(family, z, j, budget)
        svc = Service(targets, scales, budget, "clean", seed, 1.)
        answer = observe(svc, selected)
        require(svc.n == budget and answer.shape == (len(names), budget), "access count")
        require(np.array_equal(answer, targets[:, selected] > 0)
                and np.array_equal(answer[start], expected[selected]), "zero-fee replay")
        if previous is not None:
            require(np.array_equal(previous, answer[:, :previous.shape[1]]), "prefix disagreement")
        previous = answer
        total += svc.n*len(names)
        key = f"B{budget}_"
        raw[key+"case"], raw[key+"bit"] = selected, answer
        raw[key+"toll"] = np.zeros(budget)
        raw[key+"seed"], raw[key+"calls"] = seed, svc.n*len(names)
        chosen = counts[selected]
        coverage.append(dict(B=budget, input_items=len(ids), groups=len(np.unique(groups)),
                             source_yes=int(expected.sum()), source_ties=int((source == 0).sum()),
                             any_disagreement=int((counts > 0).sum()),
                             selected_yes=int(expected[selected].sum()),
                             selected_zero=int((source[selected] == 0).sum()),
                             selected_disagreement=float(chosen.mean()),
                             minimum_disagreement=int(chosen.min()),
                             cutoff_ties=int((counts == chosen[-1]).sum())))
        for method, score in zip(METHODS, scores(answer, expected[selected], chosen)):
            require(score[start] == 1 and ((0 <= score) & (score <= 1)).all(), "agreement range")
            rows, fields = assess(family, score)
            metrics.extend(dict(B=budget, method=method, **r) for r in rows)
            raw[key+method+"_score"] = score
            for field, p in fields.items():
                raw[key+method+"_"+field+"_p"] = p
    return raw, metrics, coverage, total


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(folder, meta, name, *fields):
    path = folder/name
    require(path.parent == folder and path.resolve() == path.absolute(), "unexpected array path")
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == meta["sha256"][name],
                "array digest changed")
        f.seek(0)
        with np.load(f, allow_pickle=False) as a:
            return tuple(a[k] for k in fields)


def commit(path, payload, mutable=False):
    """Write each block once. Only retry a transient rename conflict."""
    if path.exists() and not mutable:
        raise FileExistsError(path)
    tmp = path.with_name(path.name+".partial")
    with tmp.open("xb") as f:
        f.write(payload)
    for delay in (0., .05, .1, .2, .4, .8, 1.6, 3.2):
        time.sleep(delay)
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if delay == 3.2:
                raise


def report(path, value, mutable=False):
    commit(path, (json.dumps(value, allow_nan=False, indent=2)+"\n").encode(), mutable)


def table(path, frame):
    commit(path, frame.to_csv(index=False, lineterminator="\n").encode())


def read_pool(family, key, z, folder, meta):
    bank = structure(family)
    energy = key in tree.MARKETS
    ids, aux = checked(folder, meta, "instances.npz", "ids", "day" if energy else "u")
    groups = group_ids(ids, **({"days": aux} if energy else {"starts": aux}))
    base = 20000+10000*z if family == "trees" else neural.market_seed(key)
    require(meta["summary"]["task"] == key and meta["summary"]["seed"] == base
            and meta["summary"]["items"] == len(ids)
            and meta["summary"]["source"] == bank.NSOURCE, "model pool identity")
    cols = ["gap", "kind", "seed"] + (["role", "variant"] if family == "neural" else [])
    parts = [checked(folder, meta, file, *cols) for file in meta["parts"]]
    arrays = [np.concatenate(x) for x in zip(*parts)]
    gaps, names, seeds = arrays[:3]
    require(gaps.shape == (bank.POOL, len(ids)) and np.isfinite(gaps).all(), "pool layout")
    if family == "trees":
        require(names.tolist() == tree.roles()
                and np.array_equal(seeds, base+100+np.arange(tree.POOL)), "tree control identity")
    else:
        role, variant = arrays[3:]
        for mode, (l, r) in neural.layout().items():
            offset = 0 if mode == "base" else neural.NREF
            require((variant[l:r] == mode).all() and role[l:r].tolist() == neural.roles()[offset:]
                    and np.array_equal(seeds[l:r], base+100+offset+np.arange(r-l)),
                    "neural control identity")
    return ids, groups, base, gaps, names


def run(out, root):
    started = time.perf_counter()
    metrics, coverage, index = [], [], {}
    total = 0
    for family, base_folder in (("trees", Path(root)/"trees"), ("neural", Path(root)/"neural")):
        bank = structure(family)
        tasks = task_names(family)
        sources = json.loads((base_folder/"index.json").read_text(encoding="utf8"))
        require(tuple(sources) == tasks, "task order")
        for z, key in enumerate(tasks):
            folder = base_folder/key
            require(digest(folder/"bank.json") == sources[key], "model catalog digest")
            meta = json.loads((folder/"bank.json").read_text(encoding="utf8"))
            ids, groups, base, gp, kinds = read_pool(family, key, z, folder, meta)
            dest = out/family/key
            dest.mkdir(parents=True, exist_ok=False)
            for j in range(bank.NSOURCE):
                require(shutil.disk_usage(out).free >= RESERVE, "disk reserve")
                name = f"owner_{j:02d}.npz"
                owner, names, scales, root_seed = checked(
                    folder, meta, name, "gap", "kind", "log_scale", "root_seed")
                require(names.tolist() == bank.families() and
                        int(root_seed) == base+(500 if family == "trees" else 2000)+j,
                        "source identity")
                scale_seed = base+(3000 if family == "trees" else 6000)+j
                require(np.array_equal(scales, np.random.default_rng(scale_seed).uniform(
                    -.5, .5, bank.POOL+len(names))), "service scale identity")
                raw, rows, selected, paid = evaluate(
                    family, z, j, ids, groups, owner[0], gp[:bank.NREF],
                    np.vstack((gp[bank.NREF:], owner)), scales[bank.NREF:], np.r_[kinds[bank.NREF:], names])
                buf = io.BytesIO()
                np.savez_compressed(buf, root_seed=root_seed, scale_seed=scale_seed, **raw)
                commit(dest/name, buf.getvalue())
                index[(dest/name).relative_to(out).as_posix()] = digest(dest/name)
                metrics.extend(dict(family=family, task=key, source=j, **r) for r in rows)
                coverage.extend(dict(family=family, task=key, source=j, **r) for r in selected)
                total += paid
                report(out/"progress.json", dict(family=family, task=key, source=j, calls=total,
                                                 elapsed=time.perf_counter()-started), True)
            print(family, key, bank.NSOURCE, "sources", flush=True)
            del gp
    require(len(index) == 120 and len(coverage) == 360 and len(metrics) == 4752
            and total == (96*265+24*1018)*sum(BUDGETS), "incomplete output")
    frame = pd.DataFrame(metrics)
    columns = ["auc", "tie", "tpr", "fpr", "shifted_fpr", "base_auc", "fresh_hits", "paired"]
    keys = ["family", "B", "method", "variant"]
    summary = frame.groupby(["task"]+keys, sort=False)[columns].mean().reset_index()
    macro = summary.groupby(keys, sort=False)[columns].mean().reset_index()
    for file, value in (("per_source.csv", frame), ("coverage.csv", pd.DataFrame(coverage)),
                        ("summary.csv", summary), ("macro.csv", macro)):
        table(out/file, value)
    report(out/"index.json", index)
    return dict(sources=len(index), calls=total, metrics=len(metrics), groups=len(macro))


def self_test():
    """Synthetic, CPU-only controls for the entire zero-price scoring interface."""
    ids = np.array([[0,2,0], [0,2,1], [0,3,0], [1,2,2], [1,3,2]])
    groups = group_ids(ids, starts=np.array([0,0,1]))
    require(groups[0] == groups[1] and len(np.unique(groups)) == 4, "OD grouping")
    src = np.array([1., 0., -1., 2., 0.])
    refs = np.tile(src, (24,1))
    for i, n in enumerate((2, 24, 24, 0, 16)):
        refs[:n,i] = -1 if src[i] > 0 else 1
    order, bit, count = select(src, refs, groups, 4)
    require(order.tolist() == [1,2,4,3] and count.tolist() == [2,24,24,0,16]
            and bit.tolist() == [True,False,False,True,False], "stable order or tie")
    sample = np.array([[1,0,1,1],[1,1,0,1],[0,0,0,0]], bool)
    score, weighted = scores(sample, bit[order], count[order])
    for k, row in enumerate(sample):
        w = [-np.log((1+np.sum((refs[:,i]>0) == bit[i]))/26) for i in order]
        expected = [x == bit[i] for x,i in zip(row,order)]
        require(score[k] == np.mean(expected)
                and abs(weighted[k]-np.average(expected, weights=w)) < 1e-12, "score check")
    days = np.arange(32)
    ids = np.asarray([(day,h,day) for day in days for h in range(24)])
    groups = group_ids(ids, days=days)
    require(len(np.unique(groups)) == 32, "daily grouping")
    rng = np.random.default_rng(1234567)
    source = rng.integers(-1,2,len(ids)).astype(float)
    refs = rng.integers(-1,2,(24,len(ids))).astype(float)
    for family in ("trees","neural"):
        bank = structure(family)
        prefix = bank.roles()[24:]
        if family == "neural":
            prefix *= 5
        names = np.array(prefix+bank.families())
        y = np.tile(-np.where(source > 0, 1., -1.), (len(names),1))
        first = bank.POOL-bank.NREF
        stop = len(y) if family == "trees" else first+11
        y[first:stop] = source
        raw, rows, cov, calls = evaluate(family, 0, 0, ids, groups, source, refs, y,
                                         rng.uniform(-.5,.5,len(y)), names)
        require(calls == len(y)*56 and len(cov) == 3 and len(np.unique(raw["group"])) == 32,
                "query allocation")
        require(all(r["auc"] == r["tpr"] == 1 and r["fpr"] == 0 for r in rows), "separation")
        null, _ = assess(family, np.ones(len(y)))
        require(all(r["auc"] == .5 and r["fpr"] == r["tpr"] == 0 for r in null), "calibration ties")
        if family == "neural":
            require(all(r["paired"] == 1 for r in rows if "paired" in r), "matching continuation")
    streams = [service_seed(f, z, j, b) for f in ("trees","neural")
               for z in range(len(task_names(f))) for j in range(structure(f).NSOURCE) for b in BUDGETS]
    require(len(set(streams)) == len(streams) == 360, "service seed reuse")
    return "zero-fee replay, sign at zero, ordering, group uniqueness, weighting, budgets and calibration"
