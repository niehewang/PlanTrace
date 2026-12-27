"""Rescore paid one-bit queries using the Nikolic et al. (NeurIPS 2025) test.

Single candidate, multiple controls. The published implementation uses
two-sided comparisons, including Fisher for small cells. The Holm score
here ranks transcripts. It is not a calibrated p-value for adaptive queries.
"""
from functools import lru_cache
from math import comb

import numpy as np
from scipy.special import ndtr


@lru_cache(maxsize=3)
def _lookup(n):
    """Both columns have n trials. Condition on the total number of hits."""
    table = np.ones((n + 1, n + 1), dtype=float)
    for total in range(1, 2 * n):
        lo, hi = max(0, total - n), min(n, total)
        mass = {k: comb(n, k) * comb(n, total - k) for k in range(lo, hi + 1)}
        denominator = comb(2 * n, total)
        for a in range(total // 2 + 1, hi + 1):
            c = total - a
            if min(c, n - a) < 5:  # a > c, so these are the two smallest candidates.
                p = sum(w for w in mass.values() if w <= mass[a]) / denominator
            else:
                # Equal denominators simplify the pooled, two-sided statistic.
                z = (a - c) * np.sqrt(2 * n / (total * (2 * n - total)))
                p = 2.0 * ndtr(-z)
            table[a, c] = table[c, a] = p
    table.flags.writeable = False
    return table


def _summarize(matched, n):
    hits, controls = matched[:, 0], matched[:, 1:]
    margin = hits - controls.max(axis=1)
    r = controls.shape[1]
    factors = np.arange(r, 0, -1, dtype=float)
    p = np.sort(_lookup(n)[hits[:, None], controls], axis=1)
    # Preserve all control columns, including equal counts.
    score = np.where(margin > 0, -np.max(p * factors, axis=1), -float(r + 1))
    decision = (margin > 0) & np.all(p <= .05 / factors, axis=1)
    return dict(holm=score, passed=decision, margin=margin, matched=matched)


def compare(design, cases, tolls, bits):
    """Return one score, original decision, raw margin and hit vector per row.

    The three M x B arrays include the paid binary search on the anchor.
    Cases are global IDs. The first column of matched is the source, followed
    by design.reference in row order (M x 25 for the 24-control design).
    """
    ids = np.asarray(cases)
    price = np.asarray(tolls, dtype=float)
    answers = np.asarray(bits)
    if (ids.ndim != 2 or ids.shape != price.shape or ids.shape != answers.shape
            or ids.dtype.kind not in "iu" or ids.shape[1] not in (8, 16, 32)):
        raise ValueError("expected aligned M x B arrays, integer IDs and B=8,16,32")
    if not (np.isfinite(price).all() and (price > 0).all()
            and ((answers == 0) | (answers == 1)).all()):
        raise ValueError("positive finite quotes and binary replies required")
    rows, budget = ids.shape
    m = min(6, budget // 2)
    source = np.asarray(design.d, dtype=float)
    refs = np.asarray(design.reference, dtype=float)
    anchor = int(design.ix[design.anchor])
    if (source.ndim != 1 or refs.ndim != 2 or not len(refs)
            or refs.shape[1] != len(source) or not 0 <= anchor < len(source)
            or np.any(ids < 0) or np.any(ids >= len(source))):
        raise ValueError("source, controls and global task IDs must align")
    if not np.all(ids[:, :m] == anchor):
        raise ValueError("missing paid anchor prefix")
    answers = answers.astype(bool, copy=False)
    tasks, loc = np.unique(ids[:, m:], return_inverse=True)
    loc = loc.reshape(rows, budget - m)
    checked = np.append(tasks.astype(np.intp), anchor)
    costs = source[checked]
    control = refs[:, checked]
    if not (np.isfinite(costs).all() and (costs > 0).all()
            and np.isfinite(control).all() and (control > 0).all()):
        raise ValueError("only positive finite design thresholds are eligible")

    # Replay each binary search using its own observed replies. The anchor
    # quotes are nominal, before any internal service-side rounding.
    theta = np.zeros(rows)
    for k in range(m):
        if not np.allclose(price[:, k], costs[-1] * np.exp(theta), rtol=1e-6, atol=0):
            raise ValueError("anchor quotes do not follow the recorded replies")
        theta += np.where(answers[:, k], 1., -1.) * (2. ** (-k - 2))

    # Scale every control by its own anchor and align to the same paid estimate.
    rel = np.log(control / costs)
    shifts = np.zeros((len(tasks), 1 + len(refs)))
    shifts[:, 1:] = (rel[:, :-1] - rel[:, -1:]).T
    if not np.isfinite(shifts).all():
        raise ArithmeticError("non-finite relative design costs")
    matched = np.empty((rows, shifts.shape[1]), dtype=np.int32)
    for first in range(0, rows, 1024):
        block = slice(first, first + 1024)
        index = loc[block]
        limit = costs[index, None] * np.exp(theta[block, None, None] + shifts[index])
        if not (np.isfinite(limit).all() and (limit > 0).all()):
            raise ArithmeticError("invalid reconstructed quote threshold")
        predictions = limit > price[block, m:, None]
        matched[block] = np.count_nonzero(predictions == answers[block, m:, None], axis=1)
    return _summarize(matched, budget - m)


def self_test():
    """No file reads. Synthetic anchors, replies and counts only."""
    from math import erfc, sqrt
    from types import SimpleNamespace
    from scipy.stats import fisher_exact

    # Compare every cell with an independent scalar calculation.
    for n in (4, 10, 26):
        table = _lookup(n)
        assert np.array_equal(table, table.T)
        for a in range(n + 1):
            for c in range(n + 1):
                cells = [[a, c], [n - a, n - c]]
                if min(map(min, cells)) < 5:
                    expected = fisher_exact(cells, alternative="two-sided")[1]
                else:
                    pooled = (a + c) / (2 * n)
                    se = sqrt(pooled * (1 - pooled) * 2 / n)
                    expected = erfc(abs(a / n - c / n) / (sqrt(2) * se))
                assert abs(table[a, c] - expected) < 5e-14

    # A non-identity local-to-global map catches accidental local indexing.
    d = 2. + np.arange(35) / 8
    ix = np.arange(34, -1, -1)
    origin = 32
    ids = np.arange(26)
    control = d[None, :] * np.linspace(.5, 1.75, 24)[:, None]
    delta = np.where(ids % 2 == 0, -.125, .125)
    control[:, ids] *= np.exp(2 * delta)
    design = SimpleNamespace(ix=ix, d=d, anchor=2, reference=control)
    for B in (8, 16, 32):
        m = min(6, B // 2)
        n = B - m
        tasks = np.tile(np.r_[[origin] * m, ids[:n]], (3, 1))
        quotes = np.zeros((3, B))
        replies = np.zeros((3, B), dtype=bool)
        for row, hidden in enumerate((-.48, .031, .41)):
            left, right = -.5, .5
            for t in range(m):
                mid = (left + right) / 2
                quotes[row, t] = d[origin] * np.exp(mid)
                replies[row, t] = hidden > mid
                if hidden > mid:
                    left = mid
                else:
                    right = mid
            quotes[row, m:] = d[:n] * np.exp((left + right) / 2 + delta[:n])
            replies[row, m:] = delta[:n] < 0
        replies[1, m::2] ^= True
        replies[2, m:] ^= True
        out = compare(design, tasks, quotes, replies)
        assert out["matched"].shape == (3, 25)
        assert out["margin"].tolist() == [n, 0, -n]
        assert out["passed"].tolist() == [n > 4, False, False]
        assert np.isclose(out["holm"][0], -48 / comb(2 * n, n), atol=0, rtol=1e-12)
        assert out["holm"][1:].tolist() == [-25., -25.]
        # A tied control invalidates the claim even when all others disagree.
        control[0] = d
        out = compare(design, tasks, quotes, replies)
        assert out["matched"][0, :3].tolist() == [n, n, 0]
        assert not out["passed"].any()
        control[0] = d * .5
        control[0, ids] *= np.exp(2 * delta)
    assert np.min(_lookup(4)) > .05 / 24
    # Exact source equality on every task uses the strict retention rule.
    mid = sum((1 if v else -1) * 2. ** (-k - 2) for k, v in enumerate(replies[0, :m]))
    quotes[0, m:] = d[:n] * np.exp(mid)
    replies[0, m:] = False
    out = compare(design, tasks, quotes, replies)
    assert out["matched"][0, 0] == n
    tasks[0, 0] = 0
    try:
        compare(design, tasks, quotes, replies)
    except ValueError:
        pass
    else:
        raise AssertionError("wrong anchor accepted")
    return "875 cell pairs, three budgets, anchor replay, ties, strict equality and original cutoff passed"


if __name__ == "__main__":
    print(self_test())
