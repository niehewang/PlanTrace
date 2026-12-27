"""Known-pair certificates for an original predictor and its rounded outputs.

Evaluate both all common positive thresholds and a source-defined stability
filter. The two supports are paired views of the same pair. The continuous
minimum is a scalar, never a request to allocate an unbounded chain.
"""
import os
for _name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
from statistics import median
import time

import numpy as np

if __package__:
    from . import pair_benchmark as pb
    from . import certificates as cert
else:
    import pair_benchmark as pb
    import certificates as cert

TASKS = ("Barcelona", "NP", "Winnipeg", "DE", "Chicago-Sketch", "FR",
         "chicago-regional", "BE")
SUPPORTS = ("all", "stable")
POLICIES = ("certificate", "random", "uniform", "disagreement")
LEVELS = (3, 7, 19)
SOURCES, MIN_SUPPORT = 12, 32
EXPECTED = len(TASKS)*SOURCES*len(SUPPORTS)
FLOOR = 2*1024**3


def require(ok, why):
    if not ok:
        raise ValueError(why)


def metadata(task, source, support):
    i = TASKS.index(task)
    require(source in range(SOURCES), "source out of range")
    return dict(case=f"{task}/owner_{source:02d}_{support}",
                task=task, family="schedule" if i%2 else "route",
                source=source, kind="round", support=support,
                source_seed=20000+10000*i+500+source, source_row=0, other_row=32,
                seed=710000+24*i+2*source+SUPPORTS.index(support))


def support_mask(a, b, support):
    positive = np.isfinite(a) & (a > 0)
    # Compute this before seeing which objects are also positive in b.
    threshold = float(np.median(a[positive])) if positive.any() else None
    keep = positive.copy()
    if support == "stable" and threshold is not None:
        keep &= a >= threshold
    require(support in SUPPORTS, "unknown support rule")
    common = positive & np.isfinite(b) & (b > 0)
    valid = keep & common
    return valid, dict(source_median=threshold, source_positive=int(positive.sum()),
                       source_allowed=int(keep.sum()), common_before_filter=int(common.sum()),
                       removed_by_filter=int((common & ~keep).sum()),
                       nonfinite_pairs=int((~(np.isfinite(a) & np.isfinite(b))).sum()),
                       common_positive=int(valid.sum()), input_objects=len(a))


def continuous_audit(a, b, original, n):
    # Verify the strict capacity at n and n-1 in exact arithmetic, without
    # enumerating even a prefix of the optimal continuous chain.
    d = np.log(b)-np.log(a)
    lo, hi = int(d.argmin()), int(d.argmax())
    left, right = -Fraction(float(d[lo])), Fraction(float(d[hi]))
    span, peak = left+right, max(left, right)
    info = dict(extrema=[int(original[lo]), int(original[hi])],
                span=str(span), peak=str(peak), continuous_depth=None)
    if n is None:
        require(span == 0 and peak <= 1, "unsubstantiated continuous failure")
    else:
        def reach(k):
            return (k//2)*span + (k%2)*peak
        # A one-sided difference can make even and odd capacities nonmonotone.
        require(n >= 1 and reach(n) > 1 and reach(n-1) <= 1
                and (n < 2 or reach(n-2) <= 1), "continuous capacity bracket")
        info.update(excess=str(reach(n)-1), slack_before=str(1-reach(n-1)),
                    slack_two_before=str(1-reach(n-2)) if n > 1 else None,
                    continuous_depth=int(n).bit_length())
    # A sensitivity diagnostic only. The benchmark uses the same differences
    # of binary64 logs as PAIR-1, including any equal represented values.
    alt = d.copy()
    near = np.abs(a-b) <= .5*a
    alt[near] = np.log1p((b[near]-a[near])/a[near])
    accurate = cert.continuous_minimum(alt, pb.L, pb.U)
    accurate = None if accurate == math.inf else int(accurate)
    info.update(collapsed_differences=int(((a != b) & (d == 0)).sum()),
                max_log_change=float(np.max(np.abs(alt-d))),
                log1p_n=accurate, count_changed=accurate != n)
    return info


def verify_distance(x, z, distance, witness):
    a, b = witness
    require(pb.L <= a <= pb.U and pb.L <= b <= pb.U, "invalid adverse scale")
    forced = ((x < a) & (z > b)) | ((x > a) & (z < b))
    require(int(forced.sum()) == distance, "invalid minimum-distance witness")


def matched_level(x, z, levels, seed, solution, target):
    if solution is None:
        return None
    # Same stratified rule as PAIR-1, now using the local number of levels.
    m = len(x)
    n = len(solution)
    idx = np.arange(n)
    cycle = pb._rng(seed, 1).permutation(m//levels)
    offset = ((2*idx+1)*levels)//(2*n)
    order = pb._rng(seed, 2).permutation(m)
    agreement_gap = np.maximum(0., np.minimum(pb.U, np.maximum(x,z))
                                - np.maximum(pb.L, np.minimum(x,z)))
    top = order[np.argsort(-agreement_gap[order], kind="stable")]
    ids = (solution, pb._rng(seed, 0).permutation(m)[:n],
           levels*cycle[idx % len(cycle)]+offset, top[:n])
    policies = {name: pb._panel(x,z,chosen,n,target) for name,chosen in zip(POLICIES,ids)}
    require(policies["certificate"]["distance"] == target, "invalid minimal panel")
    return dict(budget=n, target=target, policies=policies)


def restricted_menu(primary, row, seed):
    levels = row["levels"]
    delta = np.asarray([o["delta"] for o in primary["menu"]["objects"]])
    stride = 18//(levels-1)
    full = np.flatnonzero(np.tile(pb.TICKS % stride == 0, len(delta)))
    x = (pb.OFFSETS + .5*delta[:, None]).ravel()[full]
    z = (pb.OFFSETS - .5*delta[:, None]).ravel()[full]
    require(len(x) == row["menu_size"] <= 247, "menu bound")
    if levels == 19:
        result = {k: primary[k] for k in ("chain", "decoding", "matched",
                  "full_distance", "full_witness", "finite_n", "k3_n")}
    else:
        distance, a, b = cert.closest_pair(x, z, pb.L, pb.U)
        require(cert.cut_witness(x, z, pb.L, pb.U).distance == distance,
                "restricted minimum cut disagrees with sweep")
        chain = cert.shortest_chain(x, z, pb.L, pb.U)
        one = None if chain is None else chain.indices
        three = cert.minimum_panel(x, z, pb.L, pb.U, k=3) if distance >= 3 else None
        result = dict(full_distance=distance, full_witness=[a,b],
                      finite_n=len(one) if one is not None else None,
                      k3_n=len(three) if three is not None else None,
                      chain=None if chain is None else dict(indices=list(one),
                          start=chain.start, depth=chain.depth),
                      decoding=None if chain is None else pb._decoder_audit(chain, x, z),
                      matched={"k1": matched_level(x, z, levels, seed, one, 1),
                               "k3": matched_level(x, z, levels, seed, three, 3)})
    dist = result["full_distance"]
    require(dist == row["full_distance"] and result["finite_n"] == row["finite_n"],
            "inconsistent quantization result")
    verify_distance(x,z,dist,result["full_witness"])
    for k, col in ((1,"finite_n"), (3,"k3_n")):
        group = result["matched"][f"k{k}"]
        require((group is not None) == (result[col] is not None) == (dist >= k),
                "incorrect coverage of matched panels")
        if group is None:
            continue
        require(group["budget"] == result[col] >= k*primary["continuous_n"],
                "continuous bound or matched budget violated")
        for policy in group["policies"].values():
            ids = policy["indices"]
            require(len(ids) == len(set(ids)) == result[col], "duplicate slot")
            verify_distance(x[ids],z[ids],policy["distance"],policy["witness"])
    if result["chain"] is not None:
        require(result["chain"]["depth"] == int(result["finite_n"]).bit_length() <= 8,
                "invalid decoding depth")
    result.update(levels=levels, menu_size=len(x), local_to_full=full.tolist())
    return result


def evaluate_case(key, a, b, ids):
    a, b, ids = np.asarray(a, float), np.asarray(b, float), np.asarray(ids)
    require(a.ndim == 1 and a.shape == b.shape and ids.shape == (len(a),3)
            and ids.dtype.kind in "iu", "misaligned pair or problem IDs")
    valid, info = support_mask(a, b, key["support"])
    ix = np.flatnonzero(valid)
    report = dict(protocol="NEARBY-1", **info, usable_indices=ix.tolist(),
                  item_ids=ids[ix].tolist(), status="insufficient_common",
                  primary=None, precision=None, restricted=[])
    if len(ix) < MIN_SUPPORT:
        return report
    # Preserve global object indices for every panel. Excluded objects cannot
    # be selected. Filtering counts in the outer record use the original arrays.
    masked = np.where(np.isfinite(a) & ~valid, 0., a)
    p = pb.evaluate_pair(masked, b, key["seed"])
    require(p["common_positive"] == len(ix), "support mismatch")
    for obj in p["menu"]["objects"]:
        j = obj["object"]
        require(valid[j], "unsupported menu object")
        obj.update(item_id=ids[j].tolist(), source_fee=float(a[j]), other_fee=float(b[j]))
    precision = continuous_audit(a[ix], b[ix], ix, p["continuous_n"])
    restricted = []
    for i, row in enumerate(p["quantization"]):
        level = restricted_menu(p, row, key["seed"])
        if i:
            prev = restricted[-1]
            require(prev["full_distance"] <= level["full_distance"], "non-nested distances")
            for k in ("finite_n","k3_n"):
                require(prev[k] is None or (level[k] is not None and level[k] <= prev[k]),
                        "non-nested minimum budget")
        restricted.append(level)
    require([row["levels"] for row in restricted] == list(LEVELS), "missing level")
    # Level 19 is already stored under primary, preserving all original witnesses.
    report.update(status=p["status"], primary=p, precision=precision,
                  restricted=restricted[:2])
    return report

def rows(key, r, elapsed):
    common = dict(**key, status=r["status"], common_positive=r["common_positive"])
    p, prec = r["primary"] or {}, r["precision"] or {}
    case = dict(**common, elapsed_seconds=elapsed,
                **{f:r[f] for f in ("input_objects", "source_positive", "source_median",
                   "source_allowed", "nonfinite_pairs", "common_before_filter", "removed_by_filter")},
                **{f:p.get(f) for f in ("menu_size", "delta_min", "delta_max", "continuous_n",
                   "continuous_k3_n", "finite_n", "k3_n", "full_distance")},
                **{f:prec.get(f) for f in ("continuous_depth", "collapsed_differences",
                   "max_log_change", "log1p_n", "count_changed")},
                adaptive_depth=(p.get("chain") or {}).get("depth"))
    local = {v["levels"]:v for v in r["restricted"]}
    local[19] = p
    quant, matched = [], []
    for level in LEVELS:
        q = local.get(level,{})
        quant.append(dict(**common, levels=level,
                          **{f:q.get(f) for f in ("menu_size","full_distance","finite_n","k3_n")},
                          adaptive_depth=(q.get("chain") or {}).get("depth")))
        for k in (1,3):
            group = q.get("matched",{}).get(f"k{k}")
            for name in POLICIES:
                x = group["policies"][name] if group else None
                matched.append(dict(**common, levels=level, target=k, policy=name,
                    budget=group["budget"] if group else None,
                    distance=x["distance"] if x else None,
                    separable=int(x["separable"]) if x else None,
                    guaranteed=int(x["guaranteed"]) if x else None))
    return case, quant, matched


def average(values):
    return sum(values)/len(values) if values else None


def summarize(cases, quant, matched):
    summary = []
    for task in TASKS:
        for support in SUPPORTS:
            def group(table):
                return [r for r in table if r["task"] == task and r["support"] == support]
            c, q, m = group(cases), group(quant), group(matched)
            if not c:
                continue
            n = len(c)
            require(len(q) == 3*n and len(m) == 24*n, "incomplete tables")
            status = [r["status"] for r in c]
            available = n-status.count("insufficient_common")
            row = dict(task=task, family=c[0]["family"], kind="round", support=support,
                       pairs=n, available=available, unavailable=n-available,
                       continuous_impossible=status.count("continuous_infeasible"),
                       menu_only_failure=status.count("menu_infeasible"),
                       only_k3_failure=status.count("k3_infeasible"),
                       continuous_feasible=sum(r["continuous_n"] is not None for r in c),
                       log1p_count_changes=sum(bool(r["count_changed"]) for r in c))
            for col in ("common_positive", "continuous_n", "continuous_k3_n", "continuous_depth",
                        "finite_n", "adaptive_depth", "k3_n", "full_distance", "elapsed_seconds"):
                values = [r[col] for r in c if r[col] is not None]
                row[col+"_median"] = median(values) if values else None
                row[col+"_max"] = max(values) if values else None
            for level in LEVELS:
                qr = [v for v in q if v["levels"] == level]
                for k, col in ((1,"finite_n"),(3,"k3_n")):
                    feasible = sum(v[col] is not None for v in qr)
                    prefix = f"levels_{level}_k{k}"
                    row[prefix+"_feasible"] = feasible
                    row[prefix+"_infeasible_rate_available"] = (
                        (available-feasible)/available if available else None)
                    if level != 19:
                        continue
                    prefix = f"k{k}"
                    row[prefix+"_feasible"] = feasible
                    row[prefix+"_infeasible"] = available-feasible
                    row[prefix+"_feasible_of_all"] = feasible/n
                    row[prefix+"_infeasible_rate_available"] = (
                        (available-feasible)/available if available else None)
                    for name in POLICIES:
                        ps = [v for v in m if v["levels"] == level and v["target"] == k
                              and v["policy"] == name and v["budget"] is not None]
                        require(len(ps) == feasible, "matched denominator changed")
                        tag = prefix+"_"+name
                        row[tag+"_guaranteed"] = sum(u["guaranteed"] for u in ps)
                        row[tag+"_rate_matched"] = average([u["guaranteed"] for u in ps])
                        row[tag+"_distance_mean"] = average([u["distance"] for u in ps])
            summary.append(row)
    return summary


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def checked_json(path, expected=None):
    data = path.read_bytes()
    if expected is not None:
        require(hashlib.sha256(data).hexdigest() == expected, "manifest digest mismatch")
    return json.loads(data.decode("utf-8-sig"))


def arrays(folder, manifest, name, fields):
    with (folder / name).open("rb") as stream:
        require(hashlib.file_digest(stream,"sha256").hexdigest() == manifest["sha256"][name],
                "input digest mismatch")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            return tuple(data[f] for f in fields)


def pair_arrays(kind, seeds, gaps, quantum, key, n):
    require(kind.shape == seeds.shape == (34,) and gaps.shape == (34,n),
            "invalid source shape")
    require(kind[[0,32]].tolist() == ["exact","round"] and
            seeds[[0,32]].tolist() == [key["source_seed"]]*2, "role or seed mismatch")
    require(np.ndim(quantum) == 0 and math.isfinite(float(quantum)) and float(quantum) > 0,
            "invalid output quantizer")
    return gaps[0], gaps[32]


def write_json(path, data):
    tmp = path.with_suffix(".writing")
    with tmp.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, separators=(",",":"))
    tmp.replace(path)


def write_csv(path, data):
    tmp = path.with_suffix(".writing")
    with tmp.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    tmp.replace(path)


def run(out, root):
    base = Path(root) / "trees"
    out = Path(out)
    index = checked_json(base / "index.json")
    require(set(index) == set(TASKS), "incomplete task list")
    start = time.perf_counter()
    cases, quant, matched, hashes = [], [], [], {}
    require(not (out / "index.json").exists(), "existing result")
    (out / "cases").mkdir(parents=True, exist_ok=False)

    def progress(stage, key):
        sec = time.perf_counter()-start
        n = len(cases)
        write_json(out / "progress.json", dict(stage=stage, case=key,
                   completed=n, total=EXPECTED, seconds=sec,
                   eta_seconds=(EXPECTED-n)*sec/n if n else None))
        if shutil.disk_usage(out).free < FLOOR:
            raise OSError("insufficient disk reserve")

    progress("loading", None)
    for task in TASKS:
        folder = base / task
        manifest = checked_json(folder / "bank.json", index[task])
        info = manifest["summary"]
        require(info["task"] == task and info["source"] == SOURCES
                and info["seed"] == 20000 + 10000*TASKS.index(task), "wrong source bank")
        n = info["items"]
        ids, = arrays(folder, manifest, "instances.npz", ["ids"])
        require(ids.shape == (n,3) and ids.dtype.kind in "iu", "wrong item IDs")
        (out / "cases" / task).mkdir()
        for j in range(SOURCES):
            name = f"owner_{j:02d}.npz"
            arr = arrays(folder, manifest, name, ["kind", "seed", "gap", "quantum"])
            a, b = pair_arrays(*arr, metadata(task,j,"all"), n)
            for support in SUPPORTS:
                key = metadata(task, j, support)
                progress("evaluating", key["case"])
                t0 = time.perf_counter()
                result = evaluate_case(key, a, b, ids)
                elapsed = time.perf_counter()-t0
                c, q, m = rows(key, result, elapsed)
                c["output_quantum"] = float(arr[-1])
                packet = dict(**key, elapsed_seconds=elapsed, output_quantum=float(arr[-1]),
                              bank_manifest_sha256=index[task],
                              input_sha256={v:manifest["sha256"][v] for v in (name,"instances.npz")},
                              result=result)
                rel = "cases/"+key["case"]+".json"
                require(rel not in hashes and not (out / rel).exists(), "duplicate pair")
                write_json(out / rel, packet)
                hashes[rel] = digest(out / rel)
                cases.append(c)
                quant.extend(q)
                matched.extend(m)
                progress("case_saved",key["case"])
                if len(cases)%6 == 0:
                    print("known pairs",len(cases),"/",EXPECTED,key["case"],flush=True)
        summary = summarize(cases, quant, matched)
        tables = {"cases.csv":cases, "quantization.csv":quant, "summary.csv":summary,
                  "matched_levels.csv":matched,
                  "matched.csv":[v for v in matched if v["levels"] == 19]}
        for name, table in tables.items():
            write_csv(out / name, table)
        write_json(out / "index.json", dict(pair_count=len(cases), datasets=index,
                   sha256=hashes, tables={name:digest(out / name) for name in tables}))
    require(len(hashes) == len(cases) == EXPECTED and len(summary) == 16 and
            all(v["pairs"] == SOURCES for v in summary), "incomplete experiment")
    saved = checked_json(out / "index.json")
    require(saved["sha256"] == hashes, "index readback")
    for path, h in hashes.items():
        require(digest(out / path) == h, "case digest changed")
    for name, size in (("cases.csv",192), ("matched.csv",1536), ("quantization.csv",576),
                       ("matched_levels.csv",4608), ("summary.csv",16)):
        with (out / name).open(encoding="utf8", newline="") as f:
            require(sum(1 for _ in csv.DictReader(f)) == size, "incorrect row count")
        require(saved["tables"][name] == digest(out / name), "table digest changed")
    progress("complete",None)
    return dict(pairs=EXPECTED, sources=96, datasets=len(TASKS),
                available=sum(v["available"] for v in summary),
                k1_feasible=sum(v["k1_feasible"] for v in summary),
                k3_feasible=sum(v["k3_feasible"] for v in summary),
                case_manifest=digest(out / "index.json"), seconds=time.perf_counter()-start)

def self_test():
    """No files, data, model fitting, or oracle calls."""
    base = pb.self_test()
    keys = [metadata(t,j,s) for t in TASKS for j in range(SOURCES) for s in SUPPORTS]
    require(len({k["case"] for k in keys}) == len({k["seed"] for k in keys}) == 192,
            "duplicate pair keys")
    a = np.arange(1,65,dtype=float)
    b = a.copy()
    b[:16] = -1.
    mask, info = support_mask(a,b,"stable")
    require(info["source_median"] == 32.5 and np.array_equal(np.flatnonzero(mask),np.arange(32,64)),
            "eligibility threshold depends on other model")
    ids = np.column_stack([np.arange(64),np.arange(64)+100,np.arange(64)+200])
    key = keys[1]
    r = evaluate_case(key,a,b,ids)
    require(r["common_positive"] == 32 and r["status"] == "continuous_infeasible"
            and r["primary"]["menu"]["objects"][0]["object"] == 32, "32 or ID boundary")
    b[-1] = 0.
    missing = evaluate_case(key,a,b,ids)
    require(missing["status"] == "insufficient_common" and missing["common_positive"] == 31,
            "incorrect support floor")
    one = np.ones(64)
    close = one.copy()
    close[1::2] = np.nextafter(1.,2.)
    long = evaluate_case(key,one,close,ids)
    require(long["status"] == "menu_infeasible"
            and long["primary"]["continuous_n"] > 10**15 and len(long["restricted"]) == 2,
            "close pair must not generate the continuous chain")
    high = one*math.exp(512.)
    neighbor = high.copy()
    neighbor[1::2] = np.nextafter(high[1::2],math.inf)
    sensitive = evaluate_case(key,high,neighbor,ids)
    require(sensitive["precision"]["collapsed_differences"] == 32
            and sensitive["precision"]["count_changed"], "lost near-equality diagnostic")
    profile = np.tile(np.exp([-.5,.5]),32)
    hard = evaluate_case(key,one,profile,ids)
    require(hard["primary"]["continuous_n"] == 3 and hard["primary"]["finite_n"] == 3
            and hard["primary"]["k3_n"] == 9 and hard["primary"]["chain"]["depth"] == 2,
            "strict width or one-flip minimum")
    easy = evaluate_case(key,one,one*math.exp(2.),ids)
    require(easy["primary"]["finite_n"] == 1 and easy["primary"]["k3_n"] == 3,
            "one-call pair")
    # At (a,b)=(.5,-.5), 63 objects allow matching bits and one has one active tick.
    narrow = evaluate_case(key,one,np.exp(np.r_[one[:-1],1.0625]),ids)
    require(narrow["status"] == "k3_infeasible", "single active tick")
    all_c, all_q, all_m = [], [], []
    for result in (r, missing, long, sensitive, hard, easy, narrow):
        c, q, m = rows(key,result,0.)
        all_c.append(c)
        all_q.extend(q)
        all_m.extend(m)
        json.dumps(result,allow_nan=False)
    s = summarize(all_c,all_q,all_m)[0]
    require((s["pairs"],s["available"],s["k1_feasible"],s["k3_feasible"]) == (7,6,3,2)
            and s["k3_certificate_rate_matched"] == 1, "invalid matched denominators")
    labels, seeds = np.array(["exact"]*34),np.full(34,key["source_seed"])
    labels[32] = "round"
    test = np.arange(34*3).reshape(34,3)
    x,y = pair_arrays(labels,seeds,test,np.array(.5),key,3)
    require(x[0] == 0 and y[0] == 96, "owner row index")
    labels[32] = "wrong"
    try:
        pair_arrays(labels,seeds,test,np.array(.5),key,3)
    except ValueError:
        pass
    else:
        raise AssertionError("wrong rounded row accepted")
    return dict(pair_test=base, support="source-only median, ties and 31/32",
                precision="near equality, >10^15 optimum, log cancellation",
                menu="three levels, one-flip, tree, support, controls",
                alignment="row, seed and source identities", accounting="all denominators")
