import unittest
from unittest.mock import patch

import numpy as np

from src.camera.__main__ import pulse_banner, pulse_text
from src.rppg.pulse import PulseTracker, Reading, estimate


def samples(t, rates=(72, 72, 72), shift=0, light=1):
    regions = {}
    for i, bpm in enumerate(rates):
        polygon = np.array([[0, 0], [8, 10], [12, 0]]) + [i * 50 + shift, 20]
        # A tiny pulse on top of a larger common lighting fluctuation.
        wave = np.sin(2 * np.pi * bpm * t / 60)
        rgb = np.array([155, 105, 85]) + wave * np.array([0.2, 1.1, 0.1])
        rgb *= light * (1 + 0.03 * np.sin(2 * np.pi * 0.4 * t))
        regions[str(i)] = (polygon, rgb)
    return regions


def feed(tracker, rates, fps=24):
    for i in range(15 * fps + 1):
        # Vary frame intervals while keeping the full 15 second duration.
        stamp = round(i * 1000 / fps) + (i % 3) * 3
        reading = tracker.update(stamp, samples(stamp / 1000, rates))
    return reading


class PulseTests(unittest.TestCase):
    def test_pulse_at_different_frame_rates(self):
        for bpm, fps in [(48, 15), (72, 30), (105, 24), (165, 20)]:
            with self.subTest(bpm=bpm):
                reading = feed(PulseTracker(), [bpm] * 3, fps)
                self.assertAlmostEqual(reading.bpm, bpm, delta=1)

    def test_region_agreement(self):
        self.assertAlmostEqual(feed(PulseTracker(), [80, 80, 120]).bpm, 80, delta=1)
        self.assertIsNone(feed(PulseTracker(), [60, 90, 130]).bpm)

    def test_no_pulse_or_insufficient_fps(self):
        self.assertIsNone(feed(PulseTracker(), [0] * 3).bpm)
        self.assertEqual(feed(PulseTracker(), [72] * 3, 8).status, "Low FPS")

    def test_lost_face_clears_previous_bpm(self):
        tracker = PulseTracker()
        self.assertIsNotNone(feed(tracker, [72] * 3).bpm)
        self.assertIsNone(tracker.update(15040, {}).bpm)
        self.assertEqual(tracker.update(15080, samples(0)).status, "Collecting 0/15s")

    def test_motion_gaps_and_exposure(self):
        for stamp, frame, status in [
            (40, samples(0, shift=40), "Hold still"),
            (400, samples(0), "Frame gap"),
            (0, samples(0), "Frame gap"),
            (40, samples(0, light=0.05), "Check lighting"),
            (40, samples(0, light=1.3), "Lighting changed"),
        ]:
            tracker = PulseTracker()
            tracker.update(0, samples(0))
            self.assertEqual(tracker.update(stamp, frame), Reading(status))
            self.assertFalse(tracker.history)

    def test_banner_preserves_input(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        for reading in (Reading("Good", 72), Reading("Weak signal")):
            output = pulse_banner(frame, reading)
            self.assertEqual(output.shape, (520, 640, 3))
            np.testing.assert_array_equal(output[:480], frame)

    def test_partial_tracking_loss_preserves_estimates(self):
        for missing in (0, 1, 2):
            tracker = PulseTracker()
            for frame in range(801):
                data = samples(frame / 20)
                if frame in (200, 400, 600):
                    del data[str(missing)]
                result = tracker.update(frame * 50, data)
                if frame >= 300 and frame % 20 == 0:
                    self.assertAlmostEqual(result.bpm, 72, delta=1)
            self.assertLessEqual(len(tracker.history), 302)

    def test_one_bad_region_and_shared_times(self):
        tracker = PulseTracker()
        for i in range(301):
            data = samples(i / 20)
            if i % 20 == 5:
                del data["0"]
            if i % 20 == 10:
                del data["1"]
            data["2"] = (data["2"][0], [255, 255, 255])
            reading = tracker.update(50*i, data)
        self.assertAlmostEqual(reading.bpm, 72, delta=1)

    def test_no_agreement_without_overlap(self):
        times = np.arange(451) / 30
        rgb = np.array([[v[1] for v in samples(t).values()] for t in times])
        rgb[:180, 0] = np.nan
        rgb[180:360, 1] = np.nan
        rgb[:, 2] = np.nan
        self.assertIsNone(estimate(times, rgb).bpm)

    def test_low_confidence_and_random_noise(self):
        times = np.arange(451) / 30
        rgb = np.array([[v[1] for v in samples(t).values()] for t in times])
        noisy = rgb + np.random.default_rng(13).normal(size=rgb.shape) * 4
        reading = estimate(times, noisy)
        self.assertEqual(reading.status, "Weak signal")
        self.assertAlmostEqual(reading.bpm, 72, delta=1)
        self.assertIn("low confidence", pulse_text(reading))
        rng = np.random.default_rng(1203)
        for _ in range(100):
            noise = [155, 105, 85] + rng.normal(size=rgb.shape)
            self.assertIsNone(estimate(times, noise).bpm)

    def test_last_good_is_labelled_and_expires(self):
        tracker = PulseTracker()
        feed(tracker, [72] * 3)
        with patch("src.rppg.pulse.estimate", return_value=Reading("Weak signal")):
            for i in range(1, 81):
                reading = tracker.update(15000 + i*50, samples(15+i/20))
                if i == 25:
                    self.assertIsNone(reading.bpm)
                    self.assertIn("Last:", pulse_text(reading))
                    self.assertAlmostEqual(reading.last_bpm, 72, delta=1)
            self.assertIsNone(reading.last_bpm)
            self.assertIsNone(reading.bpm)

    def test_no_reuse_with_only_one_region(self):
        tracker = PulseTracker()
        feed(tracker, [72] * 3)
        one = samples(15.05)
        del one["1"], one["2"]
        self.assertIsNone(tracker.update(15050, one).bpm)
        self.assertAlmostEqual(tracker.update(15100, samples(15.1)).bpm, 72, delta=1)
