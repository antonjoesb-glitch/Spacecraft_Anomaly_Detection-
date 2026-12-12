"""Run: python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from detect import *
from train import batch


class Tests(unittest.TestCase):
    def test_sequences_and_offset(self):
        self.assertEqual(to_sequences(np.array([0, 1, 1, 0, 1], bool), 250), [[251, 252], [254, 254]])
        self.assertEqual(to_sequences(np.zeros(5, bool)), [])

    def test_score(self):
        hits, fp = score([[5, 10], [100, 110]], [(10, 20), (50, 60)])
        self.assertEqual((hits, fp), ([True, False], 1))

    def test_merge_p2(self):
        self.assertEqual(merge_events([(5350, 6575, "point"), (5300, 6420, "point")]), [(5300, 6575, "point")])

    def test_prune(self):
        e = np.array([.1, 1., .1, .95, .9, .1, .9])
        # no drop >13% until the floor, so all stay
        self.assertEqual(len(prune([[1, 1], [3, 4]], e, .5, buffer=0)), 2)
        # second peak barely above floor: dropped
        e = np.array([.48, 1., .4, .5])
        self.assertEqual(prune([[1, 1], [3, 3]], e, .49, buffer=0), [[1, 1]])

    def test_buffer_keeps_smooth_peak(self):
        e = np.r_[np.full(300, .1), np.linspace(.1, 1, 50), np.linspace(1, .1, 50), np.full(300, .1)]
        s = to_sequences(e > .95)
        self.assertEqual(prune(s, e, .95, buffer=0), [])
        self.assertEqual(prune(s, e, .95), s)

    def test_spike_found_at_right_place(self):
        y = np.random.default_rng(0).normal(0, .01, 2000)
        p = np.zeros(2000)
        y[1000:1030] += 2
        seqs, _, _ = detect_lstm(y, p)
        self.assertEqual(len(seqs), 1)
        self.assertTrue(overlaps(seqs[0], (1250, 1279)))

    def test_windows_find_spike_at_right_place(self):
        y = np.random.default_rng(0).normal(0, .01, 6000)
        p = np.zeros(6000)
        y[4000:4030] += 2
        seqs, e, upper, lower = detect_windows(y, p)
        self.assertEqual(len(e), 6000)
        self.assertEqual(len(seqs), 1)
        self.assertTrue(overlaps(seqs[0], (4250, 4279)))

    def test_windows_quiet_on_noise(self):
        y = np.random.default_rng(1).normal(0, .01, 6000)
        self.assertEqual(detect_windows(y, np.zeros(6000))[0], [])

    def test_windows_check_every_step_after_start(self):
        for n in (1500, 2100, 2169, 5000, 5069):   # incl. a long last window
            upper = detect_windows(np.zeros(n) + .5, np.zeros(n))[2]
            first = 0 if n < 1800 else 250 if n < 2500 else 500
            self.assertFalse(np.isnan(upper[first:]).any(), n)

    def test_window_target_is_next_step(self):
        x = torch.arange(600.)[:, None].repeat(1, 3)
        xb, yb = batch(x, torch.tensor([0, 10]))
        self.assertEqual(xb.shape, (2, 250, 3))
        self.assertEqual(xb[:, -1, 0].tolist(), [249, 259])
        self.assertEqual(yb.tolist(), [250, 260])


if __name__ == "__main__":
    unittest.main()
