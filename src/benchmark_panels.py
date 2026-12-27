"""Equal-budget, one-bit adaptations of published acquisition and scoring rules.

The only interface to a target is oracle(case, toll). Each call serves all
targets once. Returned cases are global indices, and tolls are actual prices.
See active_reference for the scalar acquisition rules and soft update.
"""

import math
import operator

import numpy as np

from active_reference import _kl_cell, run_active


_ACTIVE = {"EC2": "ec2", "GBS": "gbs", "InfoGain": "info"}
_STATIC = ("IPGuard", "ModelDiff", "SAC")
_FLIP = .01
_MARGIN = .006


def _menu(design, m):
    """Build one target-independent menu in anchor-relative log coordinates.

    The independent rows use actual reference log deviations. Positive rows
    interpolate those deviations with the source, with reference weights
    0, 1/4, 1/2 and 3/4. Each row has one shared residual scale across all
    questions. Three equally weighted midpoints approximate a uniform residual
    within the last anchor bin. This approximation ignores endpoint clipping.
    """
    random = np.asarray(design.random)
    random = random[random != design.anchor][:32]
    chosen = [int(j) for j in design.chosen if j is not None]
    local = np.union1d(chosen, random)
    local = local[local != design.anchor]
    if len(random) < 26:
        raise ValueError("at least 26 distinct non-anchor tasks are required")
    mu = np.asarray(design.mu)[local]
    half = .5 / (2**m)
    offsets = np.column_stack((.35*mu, .65*mu, mu, np.broadcast_to(
        [-_MARGIN, _MARGIN, -(_MARGIN+half), _MARGIN+half], (len(mu), 4))))
    # A fixed shuffle decouples tie-breaking from the proposed ranking.
    # Deduplicate coincident prices within a task before permuting.
    offsets.sort(axis=1)
    keep = np.column_stack((np.ones(len(mu), bool), np.diff(offsets, axis=1) > 1e-14))
    row, col = np.nonzero(keep)
    perm = np.random.default_rng(90173).permutation(len(row))
    row, col = row[perm], col[perm]
    delta = offsets[row, col]
    tasks = design.ix[local]
    anchor = design.ix[design.anchor]
    refs = np.asarray(design.reference, dtype=float)
    if refs.ndim != 2 or not len(refs) or refs.shape[1] != len(design.d):
        raise ValueError("reference must contain raw thresholds for all tasks")
    z = np.log(refs[:, tasks] / design.d[tasks])
    z -= np.log(refs[:, anchor] / design.d[anchor])[:, None]
    if not (np.isfinite(z).all() and np.isfinite(delta).all()):
        raise ValueError("non-finite log deviation")
    fractions = np.array([1., 0., .25, .5, .75])[:, None, None, None]
    residuals = (half*np.array([-2/3, 0., 2/3]))[None, :, None, None]
    library = (fractions*z[None, None, :, :] + residuals).reshape(-1, len(tasks))
    # Convert once for all three policies, avoiding a repeated boolean
    # conversion inside every weighted contraction at every occupied node.
    table = np.ascontiguousarray(library[:, row] > delta, dtype=np.float64)
    labels = np.arange(len(table)) >= 3*len(refs)
    return tasks[row], delta, table, labels, design.ix[random]


class _Transcript:
    """Log every actual request, including the paid scale search."""

    def __init__(self, design, oracle, B, m):
        self.design = design
        self.oracle = oracle
        self.n = operator.index(oracle.size)
        self.cases = np.empty((self.n, B), dtype=np.intp)
        self.tolls = np.empty((self.n, B), dtype=float)
        self.bits = np.empty((self.n, B), dtype=bool)
        self.step = 0
        left = np.full(self.n, -.5)
        right = np.full(self.n, .5)
        for _ in range(m):
            mid = .5*(left + right)
            answer = self.ask(design.ix[design.anchor], mid)
            left[answer] = mid[answer]
            right[~answer] = mid[~answer]
        self.theta = .5*(left + right)

    def ask(self, case, log_ratio):
        k = self.step
        case = np.broadcast_to(case, (self.n,))
        toll = self.design.d[case]*np.exp(log_ratio)
        if not (np.isfinite(toll).all() and (toll > 0).all()):
            raise ValueError("invalid toll")
        self.cases[:, k], self.tolls[:, k] = case, toll
        ans = np.asarray(self.oracle(case, toll))
        if ans.shape != (self.n,) or (ans.dtype.kind != "b" and
                                      not ((ans == 0) | (ans == 1)).all()):
            raise ValueError("oracle must return one bit for each target")
        self.bits[:, k] = ans
        self.step += 1
        return self.bits[:, k]

    def finish(self, scores):
        if self.step != self.cases.shape[1] or scores.shape != (self.n,):
            raise RuntimeError("incomplete panel")
        return scores, self.cases, self.tolls, self.bits


def _best_columns(table, split, logw, used, policy):
    """Row-wise run_active, with class 0 rows preceding class 1 rows."""
    w = np.exp(logw - logw.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)

    def ones(part):
        # Match the scalar contraction order, even near numerical ties.
        return np.einsum("ni,ij->nj", w[:, part], table[part],
                         dtype=np.float64, optimize=False)

    if policy == "gbs":
        p = ones(slice(None))
        gain = np.minimum(p, 1-p)
    else:
        s0 = w[:, :split].sum(axis=1, keepdims=True)
        s1 = w[:, split:].sum(axis=1, keepdims=True)
        # With at most 26 mismatches and flip=.01 both masses stay positive.
        m0 = np.clip(ones(slice(None, split)), 0, s0)
        m1 = np.clip(ones(slice(split, None)), 0, s1)
        p = m0 + m1
        a, b = m0/s0, m1/s1
        r = s0*(1-a) + s1*(1-b)
        if policy == "ec2":
            gain = 1 - p*a*b - r*(1-a)*(1-b)
        else:
            gain = (s0*(_kl_cell(a, p) + _kl_cell(1-a, r)) +
                    s1*(_kl_cell(b, p) + _kl_cell(1-b, r)))
    gain[used] = -np.inf
    best = gain.max(axis=1, keepdims=True)
    eps = np.finfo(float).eps
    scale = np.maximum(eps, best) if policy == "info" else 1.
    return np.argmax(gain >= best - 32*eps*scale, axis=1)


def _active(panel, menu, b, policy):
    case, delta, table, labels, _ = menu
    split = int((~labels).sum())
    h, q = table.shape

    def probe(j):
        return panel.ask(case[j], panel.theta + delta[j])

    # Until the first answer, all targets have the same policy state.
    # The scalar algorithm requests this column for the entire batch.
    def scalar_probe(j):
        return int(probe(j)[0])

    columns, _, odds = run_active(table, labels, scalar_probe,
                                  b if panel.n == 1 else 1, policy, _FLIP)
    if panel.n == 1:
        return np.array([odds])

    logw = np.where(labels, -math.log(2*(h-split)), -math.log(2*split))[None, :]
    penalty = math.log(_FLIP) - math.log1p(-_FLIP)
    used = np.zeros((1, q), dtype=bool)
    group = np.zeros(panel.n, dtype=np.intp)
    col = np.asarray(columns)
    answer = panel.bits[:, panel.step-1]
    for k in range(b):
        if k:
            # Chunk only scoring temporaries. The current set of occupied
            # prefixes depends exclusively on previously observed bits.
            col = np.empty(len(logw), dtype=np.intp)
            for start in range(0, len(logw), 128):
                s = slice(start, start + 128)
                col[s] = _best_columns(table, split, logw[s], used[s], policy)
            answer = probe(col[group])
        # Assign one state per occupied child, without probing either
        # unobserved continuations or an individual target out of turn.
        child, group = np.unique(2*group + answer, return_inverse=True)
        parent = child // 2
        j = col[parent]
        logw = logw[parent]
        logw[table[:, j].T != (child % 2)[:, None]] += penalty
        if k+1 < b:
            used = used[parent]
            used[np.arange(len(child)), j] = True
    odds = (np.logaddexp.reduce(logw[:, split:], axis=1) -
            np.logaddexp.reduce(logw[:, :split], axis=1))
    return odds[group]


def _static(panel, menu, b, m, method):
    random = menu[-1]
    if method == "ModelDiff":
        # Balanced seed orientations and opposite-side variants. Enlarge
        # the margin by one anchor half-bin for a source crossing.
        signs = (-1.)**np.arange(b//2)
        delta = np.column_stack((signs, -signs)).ravel()*(_MARGIN + .5/(2**m))
        case = np.repeat(random[:b//2], 2)
    else:
        # SAC uses the same inputs as IPGuard to isolate the metric.
        delta = (-1.)**np.arange(b)*_MARGIN
        case = random[:b]
    for i, d in zip(case, delta):
        panel.ask(i, panel.theta + d)
    answer = panel.bits[:, m:]
    if method == "ModelDiff":
        # Cosine of the binary decision-distance vectors. The source
        # vector is all ones. Extend the zero-target-vector score by zero.
        return np.sqrt((answer[:, ::2] ^ answer[:, 1::2]).mean(axis=1))
    match = (answer == (delta < 0)).mean(axis=1)
    if method == "IPGuard":
        return match
    # SAC cosine matrices with epsilon=.1 label smoothing in two classes.
    # This exact reduction is symmetric under a global label reversal.
    rho = (2*.95*.05)/(.95**2 + .05**2)
    return 1 - (1-rho)*2*match*(1-match)


def evaluate_all(design, oracle, B):
    """Return method -> (scores, cases, tolls, bits) at B calls per method.

    design.reference holds raw design thresholds, with one column per task.
    oracle.size gives the number of targets. oracle takes two vectors of that
    length and returns a vector of retain bits. Higher scores favor reuse.
    """
    B = operator.index(B)
    if B not in (8, 16, 32) or operator.index(oracle.size) < 1:
        raise ValueError("expected B in {8,16,32} and at least one target")
    m = min(6, B//2)
    b = B-m
    menu = _menu(design, m)
    results = {}
    for method, policy in _ACTIVE.items():
        panel = _Transcript(design, oracle, B, m)
        results[method] = panel.finish(_active(panel, menu, b, policy))
    for method in _STATIC:
        panel = _Transcript(design, oracle, B, m)
        results[method] = panel.finish(_static(panel, menu, b, m, method))
    return results


def self_test():
    """Tiny constructed thresholds only. Verify paid calls and scalar parity."""
    from contrast import Design

    rng = np.random.default_rng(7202)
    d = np.linspace(1., 3., 41)
    d[[1, 7, 23]] = 0.  # Local and global indices must differ.
    ids = np.tile(np.arange(len(d))[:, None], (1, 3))
    refs = d*np.exp(rng.normal(0., .12, (5, len(d))))
    design = Design(d, refs, ids, 454)
    design.reference = refs
    targets = np.vstack((d, d, refs[0], refs[1], np.sqrt(d*refs[2]),
                         d*np.exp(rng.normal(0., .19, len(d)))))
    targets *= np.exp(np.array([0., -.23, .11, -.33, .27, .19])[:, None])
    rows = np.arange(len(targets))
    calls = []

    def oracle(case, toll):
        assert case.shape == toll.shape == (len(rows),)
        bits = targets[rows, case] > toll
        calls.append((case.copy(), toll.copy(), bits.copy()))
        return bits

    oracle.size = len(rows)
    def singleton(case, toll):
        assert case.shape == toll.shape == (1,)
        return targets[2, case] > toll

    singleton.size = 1
    for B in (8, 16, 32):
        calls.clear()
        results = evaluate_all(design, oracle, B)
        one = evaluate_all(design, singleton, B)
        assert len(calls) == 6*B and len(results) == 6
        m = min(6, B//2)
        case, delta, table, labels, _ = _menu(design, m)
        for i, (method, (scores, cases, tolls, bits)) in enumerate(results.items()):
            assert np.isfinite(scores).all()
            assert abs(scores[2]-one[method][0][0]) < 1e-11
            for field, values in enumerate((cases, tolls, bits)):
                assert values.shape == (len(rows), B)
                assert np.array_equal(values[2], one[method][field+1][0])
                recorded = np.stack([call[field] for call in calls[i*B:i*B+B]], 1)
                assert np.array_equal(values, recorded)
                assert np.array_equal(values[:, :m], results["EC2"][1+field][:, :m])
            for r in rows:
                left, right = -.5, .5
                for k in range(m):
                    mid = .5*(left+right)
                    assert cases[r, k] == design.ix[design.anchor]
                    assert tolls[r, k] == d[cases[r, k]]*np.exp(mid)
                    if bits[r, k]:
                        left = mid
                    else:
                        right = mid
                theta = .5*(left+right)
                assert len(set(zip(cases[r], tolls[r]))) == B
                if method in _ACTIVE:
                    price = d[case]*np.exp(theta + delta)
                    js, answers, odds = run_active(
                        table, labels, lambda j: targets[r, case[j]] > price[j],
                        B-m, _ACTIVE[method], _FLIP)
                    assert np.array_equal(cases[r, m:], case[js])
                    assert np.array_equal(tolls[r, m:], price[js])
                    assert np.array_equal(bits[r, m:], answers)
                    assert abs(scores[r]-odds) < 1e-11
                else:
                    answer = bits[r, m:]
                    source = tolls[r, m:] < d[cases[r, m:]]*np.exp(theta)
                    if method == "IPGuard":
                        expected = np.mean(answer == source)
                    elif method == "ModelDiff":
                        x = (source[::2] ^ source[1::2]).astype(float)
                        y = (answer[::2] ^ answer[1::2]).astype(float)
                        norm = np.linalg.norm(x)*np.linalg.norm(y)
                        expected = (x @ y)/norm if norm else 0.
                    else:
                        def cosine(a):
                            v = .9*np.eye(2)[a.astype(int)] + .05
                            v /= np.linalg.norm(v, axis=1, keepdims=True)
                            return v @ v.T
                        expected = 1 - abs(cosine(answer)-cosine(source)).mean()
                    assert abs(scores[r]-expected) < 1e-12
    return "6 methods, 3 budgets, 6 synthetic targets, paid calls and scalar parity"


if __name__ == "__main__":
    print(self_test())
