"""Known-pair separation with locally reconstructed thresholds."""
import os
for _var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import csv
import hashlib
import io
import json
import shutil
import sys
import time
from contextlib import contextmanager
from statistics import median

import numpy as np

from pathlib import Path
from public_runtime import load, record, stamp, digest
from pair_benchmark import evaluate_pair, self_test as test_certificate
TREE_ROOT = Path(__file__).resolve().parents[1] / 'artifacts' / 'trees'

TASKS = ("Barcelona", "NP", "Winnipeg", "DE", "Chicago-Sketch", "FR",
         "chicago-regional", "BE")
MARKETS = {"NP", "DE", "FR", "BE"}
KINDS = ("ind", "share50")
POLICIES = ("certificate", "random", "uniform", "disagreement")
TARGETS = (1, 3)
LEVELS = (3, 7, 19)
SOURCES, MIN_COMMON = 12, 32
TOTAL = len(TASKS) * SOURCES * len(KINDS)
POOL_FILES = [f"pool_{i:03d}.npz" for i in range(0, 255, 15)]
NPZ_FILES = {"instances.npz", *POOL_FILES,
             *(f"owner_{j:02d}.npz" for j in range(SOURCES))}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_sha(stream, expected, label):
    actual = hashlib.file_digest(stream, "sha256").hexdigest()
    require(actual == expected, f"SHA256 mismatch: {label}")
    return actual


def sha_file(path, expected=None):
    require(path.is_file() and path.resolve() == path.absolute(),
            f"unexpected file target: {path.name}")
    with path.open("rb") as stream:
        if expected is not None:
            return check_sha(stream, expected, path.name)
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_bound(path, expected):
    data = path.read_bytes()
    check_sha(io.BytesIO(data), expected, path.name)
    return json.loads(data.decode("utf-8-sig"))


def bank_metadata(task, index):
    info = read_bound(TREE_ROOT / task / "bank.json", index[task])
    summary = info["summary"]
    expected = dict(task=task, source=12, reference=24, calibration=99,
                    independent=100, shifted=32, donors=120,
                    seed=20000 + 10000 * TASKS.index(task))
    require(all(summary[k] == v for k, v in expected.items())
            and summary["items"] >= 0, f"{task}: unexpected bank metadata")
    require(set(info["sha256"]) == NPZ_FILES and info["parts"] == POOL_FILES,
            f"{task}: incomplete or unexpected file inventory")
    return info


@contextmanager
def arrays(folder, meta, name):
    # Digest the same open file used for decompression. Ignore tree pool log_scale:
    # the proof quantifies over both complete scale intervals.
    with (folder / name).open("rb") as f:
        check_sha(f, meta["sha256"][name], name)
        f.seek(0)
        with np.load(f, allow_pickle=False) as data:
            yield data


def checked_rows(data, names, indices, seeds, nrows, items):
    kinds, seed, gaps = data["kind"], data["seed"], data["gap"]
    require(kinds.shape == seed.shape == (nrows,) and gaps.shape == (nrows, items),
            "invalid tree pool shape")
    require(kinds[indices].tolist() == names and seed[indices].tolist() == seeds,
            "unexpected model roles or seeds")
    return gaps[indices]


def metadata(task, j, kind):
    i = TASKS.index(task)
    base = 20000 + 10000 * i
    key = f"{task}/owner_{j:02d}_{kind}"
    start = 123 + j if kind == "ind" else 11
    other = base + 100 + start if kind == "ind" else base + 1000 + 10 * j
    return dict(case=key, task=task, family="schedule" if task in MARKETS else "route",
                source=j, kind=kind, source_seed=base + 500 + j, other_seed=other,
                source_row=0, other_table="pool" if kind == "ind" else "owner",
                other_row=start, seed=630000 + 24 * i + 2 * j + KINDS.index(kind))


def evaluate_case(key, source, other, ids):
    require(source.ndim == 1 and source.shape == other.shape and
            ids.shape == (len(source), 3), "misaligned item index")
    finite = np.isfinite(source) & np.isfinite(other)
    valid = finite & (source > 0) & (other > 0)
    count = int(valid.sum())
    if count < MIN_COMMON:
        return dict(protocol="PAIR-1", status="insufficient_common", seed=key["seed"],
                    log_scale=[-.5, .5], input_objects=len(source),
                    common_positive=count, nonfinite_pairs=int((~finite).sum()),
                    nonpositive_finite_pairs=int(finite.sum()) - count,
                    usable_indices=np.flatnonzero(valid).tolist(),
                    continuous_n=None, continuous_k3_n=None, finite_n=None,
                    k3_n=None, menu_size=None, full_distance=None, full_witness=None,
                    menu=None, chain=None, decoding=None,
                    matched={"k1": None, "k3": None}, quantization=[])
    result = evaluate_pair(source, other, key["seed"])
    require(result["common_positive"] == count, "mismatched joint support")
    for obj in result["menu"]["objects"]:
        q = obj["object"]
        require(valid[q], "menu contains unsupported item")
        obj.update(item_id=ids[q].tolist(), source_fee=float(source[q]),
                   other_fee=float(other[q]))
    return result


def flatten(key, result, elapsed):
    status = result["status"]
    common = {**key, "status": status, "common_positive": result["common_positive"]}
    columns = ("input_objects", "nonfinite_pairs", "nonpositive_finite_pairs",
               "menu_size", "delta_min", "delta_max", "continuous_n",
               "continuous_k3_n", "finite_n", "k3_n", "full_distance")
    case = {**common, **{k: result.get(k) for k in columns},
            "adaptive_depth": result["chain"]["depth"] if result["chain"] else None,
            "elapsed_seconds": elapsed}
    matched = []
    for k in TARGETS:
        row = result["matched"][f"k{k}"]
        for policy in POLICIES:
            panel = row["policies"][policy] if row else None
            matched.append(dict(**common, target=k, policy=policy,
                                budget=row["budget"] if row else None,
                                distance=panel["distance"] if panel else None,
                                separable=int(panel["separable"]) if panel else None,
                                guaranteed=int(panel["guaranteed"]) if panel else None))
    by_level = {item["levels"]: item for item in result["quantization"]}
    quant = [{**common, "levels": level,
              **{c: by_level.get(level, {}).get(c)
                 for c in ("menu_size", "full_distance", "finite_n")}}
             for level in LEVELS]
    return case, matched, quant


def mean_of(values):
    return sum(values) / len(values) if values else None


def summarize(cases, matched, quant):
    rows = []
    for task in TASKS:
        for kind in KINDS:
            def group(records):
                return [r for r in records if r["task"] == task and r["kind"] == kind]
            c, m, q = group(cases), group(matched), group(quant)
            if not c:
                continue
            n = len(c)
            require(len(m) == n * 8 and len(q) == n * 3, "nonconserved long table")
            status = [r["status"] for r in c]
            available = n - status.count("insufficient_common")
            row = dict(task=task, family=c[0]["family"], kind=kind, pairs=n,
                       available=available, unavailable=n - available,
                       continuous_impossible=status.count("continuous_infeasible"),
                       menu_only_failure=status.count("menu_infeasible"),
                       only_k3_failure=status.count("k3_infeasible"))
            for col in ("common_positive", "continuous_n", "finite_n", "adaptive_depth",
                        "k3_n", "full_distance", "elapsed_seconds"):
                values = [r[col] for r in c if r[col] is not None]
                row[f"{col}_median"] = median(values) if values else None
            for level in LEVELS:
                row[f"levels_{level}_feasible"] = sum(
                    r["finite_n"] is not None for r in q if r["levels"] == level)
            for k, col in ((1, "finite_n"), (3, "k3_n")):
                feasible = sum(r[col] is not None for r in c)
                prefix = f"k{k}"
                row[prefix + "_feasible"] = feasible
                row[prefix + "_infeasible"] = available - feasible
                row[prefix + "_feasible_of_all"] = feasible / n
                row[prefix + "_infeasible_rate_available"] = (
                    (available - feasible) / available if available else None)
                for policy in POLICIES:
                    v = [r for r in m if r["target"] == k and r["policy"] == policy
                         and r["budget"] is not None]
                    require(len(v) == feasible, "unequal matched denominator")
                    p = f"{prefix}_{policy}"
                    row[p + "_guaranteed"] = sum(r["guaranteed"] for r in v)
                    row[p + "_rate_matched"] = mean_of([r["guaranteed"] for r in v])
                    row[p + "_distance_mean"] = mean_of([r["distance"] for r in v])
            rows.append(row)
    return rows


def write_table(path, rows):
    temp = path.with_suffix(".writing")
    with temp.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def run(out):
    index = load(TREE_ROOT / "index.json")
    start = time.perf_counter()
    cases, matched, quant, files = [], [], [], {}

    def progress(stage, case):
        elapsed = time.perf_counter() - start
        done = len(cases)
        record(out / "progress.json", dict(
            updated=stamp(), stage=stage, case=case, completed=done,
            total=TOTAL, seconds=elapsed,
            eta_seconds=(TOTAL - done) * elapsed / done if done else None))
        if shutil.disk_usage(out).free < 3*2**30:
            raise OSError("PAIR disk reserve exhausted")

    progress("loading", None)
    for task in TASKS:
        folder = TREE_ROOT / task
        manifest = bank_metadata(task, index)
        sha, meta = manifest["sha256"], manifest["summary"]
        items = meta["items"]
        (out / "cases" / task).mkdir(parents=True, exist_ok=False)
        with arrays(folder, manifest, "instances.npz") as data:
            ids = data["ids"]
            require(ids.shape == (items, 3) and ids.dtype.kind in "iu", "invalid IDs")
        # tree pool stores the global pool indices 120..134 in one 15-row archive.
        with arrays(folder, manifest, "pool_120.npz") as data:
            independent = checked_rows(data, ["ind"] * SOURCES, list(range(3, 15)),
                [meta["seed"] + 100 + 123 + j for j in range(SOURCES)], 15, items)
        for j in range(SOURCES):
            name = f"owner_{j:02d}.npz"
            with arrays(folder, manifest, name) as data:
                src, half = checked_rows(data, ["exact", "share50"], [0, 11],
                    [meta["seed"] + 500 + j, meta["seed"] + 1000 + 10 * j], 34, items)
            for kind, other in (("ind", independent[j]), ("share50", half)):
                key = metadata(task, j, kind)
                case_id = key["case"]
                progress("evaluating", case_id)
                t0 = time.perf_counter()
                result = evaluate_case(key, src, other, ids)
                elapsed = time.perf_counter() - t0
                c, m, q = flatten(key, result, elapsed)
                inputs = ["instances.npz", name] + (["pool_120.npz"] if kind == "ind" else [])
                packet = dict(**key, bank_manifest_sha256=index[task],
                              input_sha256={f: sha[f] for f in inputs},
                              elapsed_seconds=elapsed, result=result)
                rel = f"cases/{case_id}.json"
                require(rel not in files and not (out / rel).exists(), "duplicate case")
                json.dumps(packet, allow_nan=False)
                record(out / rel, packet)
                files[rel] = sha_file(out / rel)
                cases.append(c)
                matched.extend(m)
                quant.extend(q)
                progress("case_saved", case_id)
                if len(cases) % 6 == 0:
                    print(stamp(), "PAIR", len(cases), "/", TOTAL, case_id, flush=True)

        # Atomic task-level snapshots. Raw cases survive interruptions independently.
        summary = summarize(cases, matched, quant)
        for name, rows in (("cases.csv", cases), ("matched.csv", matched),
                           ("quantization.csv", quant), ("summary.csv", summary)):
            write_table(out / name, rows)
        record(out / "index.json", dict(tree_index=digest(TREE_ROOT / "index.json"), sha256=files,
                                        pair_count=len(cases), datasets=index))

    expected = {metadata(task, j, k)["case"]
                for task in TASKS for j in range(SOURCES) for k in KINDS}
    require(len(cases) == len(files) == TOTAL and {r["case"] for r in cases} == expected,
            "missing or duplicate case")
    require(len(summary) == 16 and all(r["pairs"] == SOURCES for r in summary),
            "incorrect task/type multiplicities")
    for name, count in (("cases.csv", TOTAL), ("matched.csv", 8 * TOTAL),
                        ("quantization.csv", 3 * TOTAL), ("summary.csv", 16)):
        with (out / name).open(encoding="utf8", newline="") as f:
            require(sum(1 for _ in csv.DictReader(f)) == count, "table readback failed")
    saved = load(out / "index.json")
    require(saved["sha256"] == files, "case index readback failed")
    for rel, expected_sha in files.items():
        sha_file(out / rel, expected_sha)
    progress("complete", None)
    return dict(pairs=TOTAL, datasets=len(TASKS), tasks_by_type=len(summary),
                available=sum(r["available"] for r in summary),
                k1_feasible=sum(r["k1_feasible"] for r in summary),
                k3_feasible=sum(r["k3_feasible"] for r in summary),
                case_manifest=sha_file(out / "index.json"),
                seconds=time.perf_counter() - start)


def self_test():
    """Synthetic controls."""
    theorem = test_certificate()
    check_sha(io.BytesIO(b"abc"),
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
              "known positive")
    try:
        check_sha(io.BytesIO(b"abd"), hashlib.sha256(b"abc").hexdigest(), "control")
    except ValueError as exc:
        require("SHA256 mismatch" in str(exc), "wrong digest failure class")
    else:
        raise AssertionError("tampered input accepted")
    pool = dict(gap=np.arange(15 * 2).reshape(15, 2), seed=np.arange(120, 135),
                kind=np.array(["cal"] * 3 + ["ind"] * 12))
    selected = checked_rows(pool, ["ind", "ind"], [3, 14], [123, 134], 15, 2)
    require(selected.tolist() == [[6, 7], [28, 29]], "pool index error")
    try:
        checked_rows(pool, ["ind"], [2], [122], 15, 2)
    except ValueError:
        pass
    else:
        raise AssertionError("calibration row accepted as independent")
    keys = [metadata(t, j, k) for t in TASKS for j in range(12) for k in KINDS]
    require(len({k["seed"] for k in keys}) == len({k["case"] for k in keys}) == 192,
            "duplicate identifier")
    require(keys[0]["other_row"] == 123 and keys[-2]["other_row"] == 134
            and keys[1]["other_row"] == 11, "incorrect row mapping")
    ids = np.column_stack((np.arange(32), np.zeros((32, 2), int)))
    a = np.ones(32)
    cases, long, quant = [], [], []
    for j, b in enumerate((np.r_[np.ones(31), -1.], a, np.full(32, np.exp(2.)))):
        key = metadata(TASKS[0], j, KINDS[0])
        result = evaluate_case(key, a, b, ids)
        c, m, q = flatten(key, result, 0.)
        cases.append(c)
        long.extend(m)
        quant.extend(q)
        json.dumps(result, allow_nan=False)
    require([c["status"] for c in cases] ==
            ["insufficient_common", "continuous_infeasible", "ok"], "eligibility boundary")
    s = summarize(cases, long, quant)[0]
    require((len(cases), len(long), len(quant)) == (3, 24, 9), "row loss")
    require((s["available"], s["unavailable"], s["k1_feasible"], s["k3_infeasible"],
             s["k3_certificate_rate_matched"]) == (2, 1, 1, 1, 1.), "denominator error")
    require(all(row["budget"] is None for row in long[:16]), "invalid matched budget")
    return dict(certificate=theorem, binding="positive and tamper control",
                alignment="pool/source/seed", support="31/32 and impossible cases",
                accounting="fixed denominator, missing results preserved")
