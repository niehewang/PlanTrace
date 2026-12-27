"""Paired, source-clustered percentile bootstrap of macro AUROC.

Scores are ordered dataset, source, method, target. Positive target slots
are local to a source. Negative slot j denotes the same independently trained
model across all sources of a dataset. All slots are aligned across methods.
Inference conditions on the datasets, training data, and design libraries.
"""

import json
import operator

import numpy as np


METHODS = ("Proposed", "EC2", "GBS", "InfoGain", "IPGuard", "ModelDiff", "SAC")
_FAMILY = tuple(range(1, 6))
_ALPHA = .05


def _counts(indices, width):
    """Row-wise multiplicities, keeping repeated draws of the same slot."""
    b = len(indices)
    slots = indices.reshape(b, -1) + width*np.arange(b)[:, None]
    return np.bincount(slots.ravel(), minlength=b*width).reshape(b, width).astype(
        np.float32)


def _draw_counts(streams, b, s, p, n):
    # Donors are sampled anew for each source occurrence, even if two
    # occurrences have the same original source index. Collapse only after
    # these draws. One negative multiplicity vector serves all sources.
    source = streams[0].integers(s, size=(b, s))
    donor = streams[1].integers(p, size=(b, s, p))
    negative = streams[2].integers(n, size=(b, n))
    return (_counts(source[:, :, None]*p + donor, s*p),
            _counts(negative, n))


def _interval(samples, family=1):
    tail = _ALPHA/(2*family)
    return np.quantile(samples, [tail, 1-tail], axis=0, method="linear").T.tolist()


def bootstrap_auc(positive, negative, *, n_boot=9999, seed=271828, batch_size=512,
                  method_names=None):
    """Return (JSON-ready summary, paired bootstrap macro AUROCs).

    Production inputs have shape (8, 12, 7, 10) and (8, 12, 7, 100).
    Smaller dimensions are supported for controls. The (n_boot, 7) array
    retains the joint resampling distribution in the original method order.
    summary['ci95'][m] gives a marginal interval. The five contrasts compare
    method 0 with methods 1 through 5. Method 6 is supplementary.
    """
    pos, neg = np.asarray(positive), np.asarray(negative)
    if (pos.ndim != 4 or neg.ndim != 4 or pos.shape[:3] != neg.shape[:3]
            or pos.shape[2] != len(METHODS) or not all(pos.shape) or not neg.shape[3]):
        raise ValueError("expected paired (datasets, sources, 7, targets) arrays")
    if any(a.dtype.kind not in "biuf" or not np.isfinite(a).all() for a in (pos, neg)):
        raise ValueError("all scores must be finite real numbers")
    names = list(METHODS if method_names is None else method_names)
    if (len(names) != len(METHODS) or not all(isinstance(x, str) and x for x in names)
            or len(set(names)) != len(names)):
        raise ValueError("supply seven distinct method names in score order")
    n_boot, seed, batch_size = map(operator.index, (n_boot, seed, batch_size))
    if n_boot < 2 or seed < 0 or batch_size < 1:
        raise ValueError("require n_boot >= 2, seed >= 0 and batch_size >= 1")

    g, s, k, p = pos.shape
    n = neg.shape[3]
    # The kernel stores twice the win credit, making all multiplicities and
    # intermediate products nonnegative integers exactly representable in
    # float32. The final denominator includes the number of fixed datasets.
    unit = 2*p*n
    if s*unit > 2**24:
        raise ValueError("per-dataset pair count exceeds the exact kernel capacity")
    total = g*s*unit
    observed = np.empty((g, s, k), dtype=np.int64)
    sums = np.zeros((n_boot, k), dtype=np.int64)
    seeds = np.random.SeedSequence(seed).spawn(3*g)
    for d in range(g):
        # Separate streams keep the draws invariant to batch size.
        streams = [np.random.Generator(np.random.PCG64(child))
                   for child in seeds[3*d:3*d+3]]
        x = pos[d].transpose(0, 2, 1)[:, :, None, :]
        y = neg[d].transpose(0, 2, 1)[:, None, :, :]
        kernel = np.ascontiguousarray(x > y, dtype=np.float32)
        kernel *= 2
        kernel += x == y
        observed[d] = kernel.sum(axis=(1, 2), dtype=np.int64)
        flat = kernel.reshape(s*p, n*k)
        for start in range(0, n_boot, batch_size):
            b = min(batch_size, n_boot-start)
            w_pos, w_neg = _draw_counts(streams, b, s, p, n)
            # Only within-source pairs are represented in the kernel.
            # Temporary shape is (batch, negatives, methods), never the
            # Cartesian product of all resampled positive/negative slots.
            # A direct contraction avoids starting a BLAS thread team for
            # each of these small blocks on shared machines.
            partial = np.einsum("bp,pj->bj", w_pos, flat,
                                optimize=False).reshape(b, n, k)
            weighted = np.einsum("bn,bnk->bk", w_neg, partial, optimize=False)
            sums[start:start+b] += weighted.astype(np.int64)
            del partial

    counts = observed.sum(axis=(0, 1))
    draws = sums / total
    contrasts = []
    for m in _FAMILY:
        paired = (sums[:, 0] - sums[:, m])/total
        contrasts.append({
            "method": m, "name": names[m],
            "delta": float((counts[0]-counts[m])/total),
            "ci95": _interval(paired),
            "ci_bonferroni": _interval(paired, len(_FAMILY)),
        })
    summary = {
        "methods": names,
        "point": (counts/total).tolist(),
        "ci95": _interval(draws),
        "per_dataset": (observed.sum(axis=1)/(s*unit)).tolist(),
        "per_source": (observed/unit).tolist(),
        "contrasts": contrasts,
        "resampling": {
            "n_boot": n_boot, "seed": seed, "batch_size": batch_size,
            "positive_shape": list(pos.shape), "negative_shape": list(neg.shape),
            "generator": "PCG64, SeedSequence.spawn(3*datasets), source/donor/negative",
            "numpy_version": str(np.__version__),
            "estimand": "Equal dataset means of source-specific AUROCs, half credit for ties",
            "conditioning": "Fixed datasets, training data and design libraries",
            "scheme": ("Within dataset, resample sources with replacement, then donors "
                       "with replacement per source occurrence. Resample negative IDs "
                       "with replacement once per dataset and replicate. Pair all methods."),
            "quantiles": "linear percentile",
            "alpha": _ALPHA, "two_sided": True,
            "family": list(_FAMILY), "contrast": "method 0 minus comparator",
            "bonferroni_tail": _ALPHA/(2*len(_FAMILY)),
        },
    }
    return summary, draws


def _literal_control(pos, neg, seed, repetitions):
    """Independent replay by direct, unweighted comparisons of sampled slots."""
    g, s, k, p = pos.shape
    n = neg.shape[-1]
    children = np.random.SeedSequence(seed).spawn(3*g)
    out = np.zeros((repetitions, k), dtype=np.int64)
    different_donors = False
    for d in range(g):
        rs, rp, rn = [np.random.Generator(np.random.PCG64(a))
                      for a in children[3*d:3*d+3]]
        for r in range(repetitions):
            sources = rs.integers(s, size=s)
            donors = rp.integers(p, size=(s, p))
            negative = rn.integers(n, size=n)
            for i, source in enumerate(sources):
                if i and sources[i-1] == source and np.any(donors[i-1] != donors[i]):
                    different_donors = True
                x = pos[d, source][:, donors[i]]
                y = neg[d, source][:, negative]
                for a in x.T:
                    for b in y.T:
                        out[r] += 2*(a > b) + (a == b)
    assert different_donors
    return out/(2*g*s*p*n)


def self_test(full=False):
    """Use synthetic ties, exact symmetries and a direct resampling oracle."""
    rng = np.random.default_rng(9105)
    pos = rng.integers(-2, 3, size=(2, 4, 7, 3))
    neg = rng.integers(-2, 3, size=(2, 4, 7, 5))
    for a in (pos, neg):
        a[:, :, 1] = a[:, :, 0]
        a[:, :, 2] = -a[:, :, 0]
        a[:, :, 3] = 0
        a[:, :, 4] = 1 if a is pos else -1
        a[:, :, 5] = -a[:, :, 4]
        # A cross-source comparison would fail this offset-invariance test.
        a[:, :, 6] = a[:, :, 0] + 20*np.arange(4)[None, :, None]
    rep, seed = 37, 919
    summary, draws = bootstrap_auc(pos, neg, n_boot=rep, seed=seed, batch_size=7)
    oracle = _literal_control(pos, neg, seed, rep)
    assert np.array_equal(draws, oracle)
    for size in (1, 64):
        _, other = bootstrap_auc(pos, neg, n_boot=rep, seed=seed, batch_size=size)
        assert np.array_equal(draws, other)
    assert np.array_equal(draws[:, 0], draws[:, 1])
    assert np.array_equal(draws[:, 0], draws[:, 6])
    assert np.all(draws[:, 0] + draws[:, 2] == 1)
    assert (draws[:, 3:6] == [.5, 1., 0.]).all()
    assert summary["contrasts"][0]["ci_bonferroni"] == [0., 0.]
    assert len(summary["contrasts"]) == 5
    pair = pos[..., :, None] - neg[..., None, :]
    credit = (pair > 0) + .5*(pair == 0)
    assert np.array_equal(summary["point"], credit.mean(axis=(0, 1, 3, 4)))
    assert np.array_equal(summary["per_source"], credit.mean(axis=(3, 4)))
    assert np.array_equal(summary["per_dataset"], credit.mean(axis=(1, 3, 4)))
    for item in summary["contrasts"]:
        m = item["method"]
        ref = oracle[:, 0] - oracle[:, m]
        assert np.allclose(item["ci95"], np.percentile(ref, [2.5, 97.5]))
        assert np.allclose(item["ci_bonferroni"], np.percentile(ref, [.5, 99.5]))
    json.dumps(summary, allow_nan=False)
    for invalid in (pos[:, :, :-1], pos.astype(float)*np.nan):
        try:
            bootstrap_auc(invalid, neg)
        except ValueError:
            continue
        raise AssertionError("invalid scores accepted")
    result = {"literal_control": "passed", "chunk_invariance": "passed"}
    if full:
        import time
        import tracemalloc
        a = rng.integers(-10, 11, size=(8, 12, 7, 10))
        b = rng.integers(-10, 11, size=(8, 12, 7, 100))
        tracing = tracemalloc.is_tracing()
        if not tracing:
            tracemalloc.start()
        try:
            start = time.perf_counter()
            report, macro = bootstrap_auc(a, b)
            result["seconds"] = round(time.perf_counter()-start, 3)
            if not tracing:
                result["tracemalloc_peak_MiB"] = round(
                    tracemalloc.get_traced_memory()[1]/2**20, 2)
        finally:
            if not tracing:
                tracemalloc.stop()
        assert macro.shape == (9999, 7) and ((0 <= macro) & (macro <= 1)).all()
        json.dumps(report, allow_nan=False)
        result["synthetic_draws_shape"] = list(macro.shape)
    return result


if __name__ == "__main__":
    print(json.dumps(self_test(full=True), allow_nan=False))
