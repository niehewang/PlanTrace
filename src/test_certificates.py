"""Small deterministic engineering controls for certificates.py.

Run with python -B -m unittest discover -s src -p test_certificates.py -v.
All examples are hand specified and use no data files or external models.
"""

import itertools
import math
import unittest

import numpy as np

from certificates import (
    closest_pair, continuous_minimum, continuous_queries, cut_witness,
    decode_adaptive, minimum_distance, minimum_panel, minimum_questions,
    shortest_chain,
)


def words(thresholds, scales):
    """Expand tie choices explicitly at the stated hand-selected scales."""
    out = set()
    for a in scales:
        choices = [(0, 1) if a == t else (int(a > t),) for t in thresholds]
        out.update(itertools.product(*choices))
    return out


def word_distance(left, right, indices):
    return min(sum(u[i] != v[i] for i in indices) for u in left for v in right)


class CertificatesTest(unittest.TestCase):
    def check_pair(self, x, z, scales, expected):
        L, U = scales[0], scales[-1]
        left, right = words(x, scales), words(z, scales)
        indices = range(len(x))
        self.assertEqual(word_distance(left, right, indices), expected)
        self.assertEqual(minimum_distance(x, z, L, U), expected)
        for witness in (closest_pair(x, z, L, U), cut_witness(x, z, L, U)):
            distance, a, b = witness
            self.assertTrue(L <= a <= U and L <= b <= U)
            self.assertEqual(distance, expected)
            # Check attainability rather than requiring a particular minimizing pair.
            self.assertEqual(word_distance(words(x, [a]), words(z, [b]), indices),
                             expected)
        chain = shortest_chain(x, z, L, U)
        if expected == 0:
            self.assertIsNone(chain)
            return
        order = chain.indices
        self.assertEqual(len(order), len(set(order)))
        h = (x, z)
        side = chain.start
        self.assertLess(h[side][order[0]], L)
        for i, j in zip(order, order[1:]):
            side = 1 - side
            self.assertGreater(h[side][i], h[side][j])
        self.assertGreater(h[1 - side][order[-1]], U)
        used = []
        for model, valid in enumerate((left, right)):
            for word in valid:
                decision, trace = decode_adaptive(chain, word.__getitem__)
                self.assertEqual(decision, model)
                self.assertTrue(all(word[i] == bit and i in order for i, bit in trace))
                self.assertEqual(len(trace), len({i for i, _ in trace}))
                used.append(len(trace))
        self.assertEqual(max(used), chain.depth)

    def test_empty_and_identical(self):
        self.check_pair([], [], [0, 1], 0)
        self.check_pair([0, .5, 1], [0, .5, 1], [0, .5, 1], 0)
        self.assertEqual(minimum_panel([], [], 0, 1, 0), ())
        self.assertIsNone(minimum_panel([], [], 0, 1))
        self.assertEqual(minimum_questions([], [], 0, 1), math.inf)

    def test_independent_ties_and_endpoints(self):
        # Both bits must be independently free at the tied threshold.
        self.check_pair([-.5, 1.5], [.5, .5], [0, .5, 1], 0)
        self.check_pair([.5, .5], [1.5, -.5], [0, .5, 1], 0)
        self.check_pair([0, 1], [2, -1], [0, 1], 1)
        self.check_pair([0], [2], [0, 1], 0)
        self.check_pair([-1], [1], [0, 1], 0)
        self.check_pair([0, 1, -1], [0, -1, 1], [0], 2)
        self.check_pair([-math.inf, math.inf], [math.inf, -math.inf], [-1, 1], 2)

    def test_strict_adjacent_floats(self):
        lo, hi = .5, np.nextafter(.5, 1.)
        self.check_pair([-1, 2], [hi, lo], [0., lo, hi, 1.], 1)
        self.check_pair([hi, lo], [-1, 2], [0., lo, hi, 1.], 1)
        self.assertEqual(minimum_questions([-1, 2], [hi, lo], 0, 1), 2)
        self.assertEqual(minimum_questions([-1, 2], [lo, hi], 0, 1), math.inf)

    def test_three_step_chain_both_orientations(self):
        x, z = [-1, 8, 7], [4, 3, 12]
        for side, (a, b) in enumerate(((x, z), (z, x))):
            self.check_pair(a, b, [0, 3, 4, 7, 8, 10], 1)
            chain = shortest_chain(a, b, 0, 10)
            self.assertEqual(chain.start, side)
            self.assertEqual(chain.indices, (0, 1, 2))
            self.assertEqual(chain.depth, 2)
            self.assertEqual(minimum_panel(a, b, 0, 10), (0, 1, 2))
            with self.assertRaises(ValueError):
                decode_adaptive(chain, lambda _: 2)

    def test_distance_and_minimum_cardinality(self):
        # One always-distinct slot and two distinct two-slot chains.
        x = [-1, -1, 2, -1, 2, .5]
        z = [2, .75, .25, .625, .375, .5]
        scales = [0, .25, .375, .5, .625, .75, 1]
        self.check_pair(x, z, scales, 3)
        left, right = words(x, scales), words(z, scales)
        for k, count in ((1, 1), (2, 3), (3, 5)):
            selected = minimum_panel(x, z, 0, 1, k)
            self.assertEqual(len(set(selected)), count)
            self.assertEqual(minimum_questions(x, z, 0, 1, k), count)
            self.assertGreaterEqual(word_distance(left, right, selected), k)
            # Every smaller subset fails by direct word comparisons.
            for subset in itertools.combinations(range(len(x)), count - 1):
                self.assertLess(word_distance(left, right, subset), k)
        self.assertIsNone(minimum_panel(x, z, 0, 1, 4))
        self.assertIsNone(minimum_panel(x, z, 0, 1, 7))
        self.assertIsNone(minimum_panel([0, 0], [0, 0], 0, 1, 2))

    def test_repeated_slots_and_batched_events(self):
        x, z = [-1, 8, 7] * 2, [4, 3, 12] * 2
        self.check_pair(x, z, [0, 3, 4, 7, 8, 10], 2)
        self.assertEqual(minimum_panel(x, z, 0, 10, 2), tuple(range(6)))
        self.check_pair([1, 1, 2, 2], [-2, -1, 4, 5], [0, 1, 2, 3], 0)
        self.check_pair([1, 1, 2, 2], [4, 5, -2, -1], [0, 1, 2, 3], 2)

    def test_continuous_boundaries_and_construction(self):
        self.assertEqual(continuous_minimum([1], 0, 1), math.inf)
        self.assertEqual(continuous_minimum([-1, -1], 0, 1), math.inf)
        self.assertEqual(continuous_minimum([0], 0, 0), math.inf)
        self.assertEqual(continuous_minimum([np.nextafter(1., 2.)], 0, 1), 1)
        self.assertEqual(continuous_minimum([1], 0, 0), 1)
        self.assertEqual(continuous_minimum([-.5, .5], 0, 1), 3)
        self.assertEqual(continuous_minimum([.25, .75], 0, 1), 3)
        self.assertEqual(continuous_minimum([-.25, -.75], 0, 1), 3)
        self.assertEqual(continuous_minimum([-.5, .75], 0, 1), 2)
        for delta, count in (([-.5, .5], 3), ([.25, .75], 3), ([-.75, -.25], 3),
                             ([2.], 1), ([-2.], 1), ([-.5, .75], 2)):
            records = list(continuous_queries(delta, 0, 1))
            self.assertEqual(len(records), count)
            for i, x, z in records:
                self.assertEqual(x - z, delta[i])
            _, a, b = zip(*records)
            self.assertEqual(minimum_questions(a, b, 0, 1), count)
        with self.assertRaises(ValueError):
            list(continuous_queries([.5], 0, 1))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            minimum_distance([0], [], 0, 1)
        with self.assertRaises(ValueError):
            cut_witness([math.nan], [0], 0, 1)
        with self.assertRaises(ValueError):
            shortest_chain([0], [1], 1, 0)
        with self.assertRaises(ValueError):
            minimum_panel([0], [1], 0, 1, -1)
        with self.assertRaises(ValueError):
            continuous_minimum([], 0, 1)


if __name__ == "__main__":
    unittest.main()
