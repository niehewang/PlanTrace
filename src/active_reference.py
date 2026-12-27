"""Binary finite-menu active tests for a two-class hypothesis library.

Acquisition uses the noiseless predictions and current hypothesis weights.
Only the posterior update uses a symmetric bit-flip likelihood. This is a
working model for mismatches, not an exact noisy EC2 performance guarantee.
See Golovin, Krause and Ray (NeurIPS 2010), sections 2 and 3.
"""

import math
import operator

import numpy as np


def _binary(values, name):
    a = np.asarray(values)
    if a.dtype.kind == "b" or not a.size:
        return a
    if a.dtype.kind in "ui" and a.min() >= 0 and a.max() <= 1:
        return a
    if a.dtype.kind == "f":
        # Bound temporary storage even for a large floating-point library.
        for part in np.nditer(a, flags=["external_loop", "buffered"],
                              buffersize=65536, order="K"):
            if ((part != 0) & (part != 1)).any():
                break
        else:
            return a
    raise ValueError(name + " must contain only zeros and ones")


def _kl_cell(x, y):
    """x log(x/y) - (x-y), with cancellation removed near x=y."""
    # The linear terms cancel in the sum over both outcomes. Evaluating
    # these nonnegative terms avoids subtracting two nearly equal entropies.
    d = x - y
    t = d / np.maximum(y, np.finfo(float).tiny)
    # At x=0 the log term contributes zero. The lower clip also handles
    # ratios rounded to zero for an extremely concentrated posterior.
    return np.maximum(0, x*np.log1p(np.maximum(t, -1+np.finfo(float).eps)) - d)


def _ones(weights, table, out):
    # Direct reduction over the original array: no H-by-Q cast or transpose.
    np.einsum("i,ij->j", weights, table, out=out, dtype=np.float64,
              optimize=False)


def run_active(predictions, labels, ask, budget, policy, flip=.01):
    """Ask distinct menu columns and return columns, bits and log P(1)/P(0).

    Rows of predictions are hypotheses, columns are legal binary tests.
    labels groups rows into independent (0) and reuse (1). The prior is
    uniform over classes, then uniform over rows of the chosen class.
    Exact deterministic updates (flip=0) permit infinite log odds and raise
    ValueError if no hypothesis explains the observations.
    """
    if policy not in ("ec2", "gbs", "info"):
        raise ValueError("policy must be ec2, gbs or info")
    flip = float(flip)
    if not 0 <= flip < .5:
        raise ValueError("flip must be in [0, 0.5)")
    table = _binary(predictions, "predictions")
    classes = _binary(labels, "labels")
    if table.ndim != 2 or classes.shape != (len(table),):
        raise ValueError("expected a hypothesis-by-test array and a label per row")
    n, q = table.shape
    budget = operator.index(budget)
    if not 0 <= budget <= q:
        raise ValueError("budget must be between zero and the menu size")
    positive = classes.astype(bool, copy=False)
    negative = ~positive
    n1 = int(positive.sum())
    n0 = n - n1
    if not n0 or not n1:
        raise ValueError("both classes are required")
    if budget == 0:
        return [], [], 0.0

    # Keeping unnormalized log masses avoids underflow in the final odds.
    logw = np.where(positive, -math.log(2*n1), -math.log(2*n0))
    penalty = math.log(flip) - math.log1p(-flip) if flip else -np.inf
    grouped = (positive[0] != positive[-1] and
               np.count_nonzero(positive[:-1] != positive[1:]) == 1)
    split = n1 if positive[0] else n0
    used = np.zeros(q, dtype=bool)
    m0, m1 = np.empty(q), np.empty(q)
    chosen, bits = [], []
    for _ in range(budget):
        w = np.exp(logw - logw.max())
        w /= w.sum()
        if policy == "gbs":
            _ones(w, table, m0)
            gain = np.minimum(m0, 1-m0)
        else:
            # mc[j] is the JOINT mass P(class=c, answer=1 | history)
            # for column j. A grouped library needs just one table pass.
            if grouped:
                first, second = (m1, m0) if positive[0] else (m0, m1)
                _ones(w[:split], table[:split], first)
                _ones(w[split:], table[split:], second)
            else:
                _ones(w * negative, table, m0)
                _ones(w * positive, table, m1)
            s0, s1 = w[negative].sum(), w[positive].sum()
            np.clip(m0, 0, s0, out=m0)
            np.clip(m1, 0, s1, out=m1)
            if s0 == 0 or s1 == 0:
                gain = np.zeros(q)
            else:
                p = m0 + m1
                a, b = m0/s0, m1/s1
                r = s0*(1-a) + s1*(1-b)
                if policy == "ec2":
                    # Divide the expected cross-class edge cut by the
                    # positive, query-independent factor s0*s1.
                    gain = 1 - p*a*b - r*(1-a)*(1-b)
                else:
                    # I(class; answer) as a weighted sum of KL divergences.
                    gain = (s0*(_kl_cell(a, p) + _kl_cell(1-a, r)) +
                            s1*(_kl_cell(b, p) + _kl_cell(1-b, r)))
        gain[used] = -np.inf
        best = gain.max()
        # Break floating-point ties by the lowest unasked column index.
        magnitude = max(np.finfo(float).eps, best) if policy == "info" else 1.
        j = int(np.argmax(gain >= best - 32*np.finfo(float).eps*magnitude))
        bit = ask(j)
        if not np.isscalar(bit) or bit not in (0, 1):
            raise ValueError("ask must return a single binary answer")
        bit = int(bit)
        used[j] = True
        chosen.append(j)
        bits.append(bit)
        logw[table[:, j] != bit] += penalty
        if flip == 0 and not np.isfinite(logw).any():
            raise ValueError("no hypothesis supports this noiseless transcript")
    odds = np.logaddexp.reduce(logw[positive]) - np.logaddexp.reduce(logw[negative])
    return chosen, bits, float(odds)


def self_test():
    """Small analytic controls. No training data or model files are needed."""
    # In the three columns, probabilities of 1 given class 0 or 1 are
    # (1/2,1/2), (0,1/2), (1/4,3/4). EC2 gains are 12,10,13 over 64.
    # GBS ties columns 0 and 2. Class information is 0, .216, .131 nats.
    k = np.arange(8)[:, None]
    table = np.vstack((k < [4, 0, 2], k < [4, 4, 6]))
    y = np.repeat([0, 1], 8)
    for order in (np.arange(16), np.arange(15, -1, -1),
                  np.arange(16).reshape(2, 8).T.ravel()):
        for policy, first, ratio in (("ec2", 2, 7/3), ("gbs", 0, 1), ("info", 1, 5)):
            asked = []

            def yes(j):
                assert type(j) is int
                asked.append(j)
                return True

            cols, answers, odds = run_active(table[order], y[order], yes, 1, policy, .1)
            assert cols == asked == [first] and answers == [1]
            assert math.isclose(odds, math.log(ratio), abs_tol=1e-12)
    # After seeing column 2 positive, EC2 gains for columns 0 and 1
    # are .1275 and .16875. A subsequent zero restores equal odds.
    cols, answers, odds = run_active(table.astype(np.uint8), y,
                                    lambda j: int(j == 2), 2, "ec2", .1)
    assert cols == [2, 1] and answers == [1, 0] and abs(odds) < 1e-12
    # Unequal library sizes do not change class priors.
    small = np.array([[0.], [1.], [1.]])
    for policy in ("ec2", "gbs", "info"):
        result = run_active(small, [0, 1, 0], lambda j: 1, 1, policy, .1)
        assert math.isclose(result[2], math.log(1.8), abs_tol=1e-12)
        cols, _, odds = run_active(np.ones((3, 4), bool), [0, 1, 0],
                                   lambda j: 1, 4, policy)
        assert cols == [0, 1, 2, 3] and abs(odds) < 1e-12
        assert run_active(table, y, None, 0, policy) == ([], [], 0.)
    for args in ((table, y, None, 4, "ec2"), (table, y, None, 1, "invalid"),
                 (table, y, lambda j: 2, 1, "gbs"),
                 (np.zeros((2, 1)), [0, 1], lambda j: 1, 1, "info", 0)):
        try:
            run_active(*args)
        except ValueError:
            continue
        raise AssertionError("invalid inputs were accepted")
    # A rare class can have weight below machine epsilon without vanishing.
    # Deterministic opposite votes have class information exactly H(class).
    prior = 1.e-20
    rare = np.array([prior])
    common = np.array([1-prior])
    one, zero = np.ones(1), np.zeros(1)
    ig = prior*(_kl_cell(one, rare) + _kl_cell(zero, common))
    ig += (1-prior)*(_kl_cell(zero, rare) + _kl_cell(one, common))
    assert math.isclose(ig[0], -prior*math.log(prior) -
                        (1-prior)*math.log1p(-prior), rel_tol=1.e-12)
    return "three hand-derived rankings, posterior odds, two-step update, ties and invalid inputs"
