"""Offline checks using generated inputs only."""

import math
import os
import unittest
from pathlib import Path

from benchmark import evaluate, extract, load, score, split
from emg import GESTURES, SAMPLES, classify, describe, fit


def signal(i):
    return [[(-1) ** j * (9 if k == i else 2) for k in range(8)] for j in range(SAMPLES)]


def examples():
    return [(label, describe(signal(i))) for i, label in enumerate(GESTURES)]


class CalibrationTests(unittest.TestCase):
    def test_common_gain_and_shift_cancel(self):
        x = signal(2)
        y = [[v * 2 + 8 for v in row] for row in x]
        for a, b in zip(describe(x), describe(y)):
            self.assertAlmostEqual(a, b)

    def test_bad_signals(self):
        for bad in (math.nan, math.inf, -129, 128):
            x = signal(0)
            x[1][1] = bad
            with self.assertRaises(ValueError):
                describe(x)
        for x in (signal(0)[:-1], [[0] * 8] * SAMPLES, [[1] * 7] * SAMPLES):
            with self.assertRaises(ValueError):
                describe(x)

    def test_fit_requires_three_examples_per_class(self):
        with self.assertRaises(ValueError):
            fit(examples() * 2)
        with self.assertRaises(ValueError):
            fit(examples()[:2] * 3)

    def test_nearest_centroid(self):
        model = fit(examples() * 3)
        for label, vector in examples():
            self.assertEqual(classify(model, vector), label)

    def test_known_metrics(self):
        model = fit(examples() * 3)
        a, b, c = examples()
        accuracy, f1 = score(model, [a, b, c, (a[0], b[1])])
        self.assertAlmostEqual(accuracy, 0.75)
        self.assertAlmostEqual(f1, (2 / 3 + 2 / 3 + 1) / 3)

    def test_center_crop(self):
        header = "index,timestamp,0,1,2,3,4,5,6,7\n"
        rows = [[0] * 8] * 13 + signal(1) + [[0] * 8] * 13
        body = "".join("0,0," + ",".join(map(str, row)) + "\n" for row in rows)
        self.assertEqual(extract((header + body).encode()), describe(signal(1)))

    def test_no_person_or_repetition_leakage(self):
        ids = {(p, b, g, i): (p, b, g, i) for p in (1, 2) for b in range(1, 7)
               for g in GESTURES for i in range(10)}
        for first in (1, 4):
            other, initial, fresh, test = split(ids, 1, first)
            self.assertEqual([len(s) for s in (other, initial, fresh, test)], [9, 9, 9, 60])
            self.assertTrue(all(k[0] == 2 and k[1] == 1 and k[3] < 3 for _, k in other))
            self.assertTrue(all(k[0] == 1 and k[1] == 1 and k[3] < 3 for _, k in initial))
            self.assertTrue(all(k[0] == 1 and k[1] == first and k[3] < 3 for _, k in fresh))
            self.assertTrue(all(k[0] == 1 and k[1] in (first + 1, first + 2) for _, k in test))
            self.assertTrue(set(test).isdisjoint(other + initial + fresh))

    @unittest.skipUnless(os.environ.get("MYO_DATA"), "Set MYO_DATA to check real recordings")
    def test_pinned_benchmark(self):
        data = load(Path(os.environ["MYO_DATA"]))
        self.assertEqual(len(data), 1890)
        refits = sorted({p for p, b, _, _ in data if b == 4})
        counts = []
        for subject in refits:
            _, original, fresh, test = split(data, subject, 4)
            models = [fit(original), fit(fresh)]
            counts.append([sum(classify(m, v) == y for y, v in test) for m in models])
        self.assertEqual(list(map(sum, zip(*counts))), [308, 425])
        self.assertEqual(sum(new > old for old, new in counts), 7)
        self.assertEqual([row[2:] for row in evaluate(data)], [
            (13, 780, "66.15%", "0.5917"),
            (13, 780, "86.67%", "0.8551"),
            (8, 480, "56.46%", "0.5067"),
            (8, 480, "64.17%", "0.6052"),
            (8, 480, "88.54%", "0.8789"),
        ])


if __name__ == "__main__":
    unittest.main()
