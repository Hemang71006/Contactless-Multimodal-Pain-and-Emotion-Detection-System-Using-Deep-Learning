import unittest
from unittest.mock import Mock

import numpy as np

from src.camera.__main__ import REGIONS, overlay, sample_regions, track


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((180, 320, 3), dtype=np.uint8)
        self.points = np.zeros((478, 2), dtype=np.int32)
        for i, (indices, _) in enumerate(REGIONS.values()):
            x = 40 + i * 80
            self.points[list(indices)] = [
                (x, 80), (x+10, 70), (x+20, 80),
                (x+20, 90), (x+10, 100), (x, 90)]
            self.frame[70:101, x:x+21] = (5, 20, 100+i)
            self.frame[70, x] = 255  # Outside the polygon but inside its bounding box.

    def test_masked_rgb_and_overlay(self):
        original = self.frame.copy()
        samples = sample_regions(self.frame, self.points)
        self.assertEqual(set(samples), set(REGIONS))
        for i, name in enumerate(REGIONS):
            np.testing.assert_allclose(samples[name][1], [100+i, 20, 5])
        view = overlay(self.frame, self.points, samples, 30, 100)
        self.assertFalse(np.array_equal(view, original))
        np.testing.assert_array_equal(self.frame, original)

    def test_invalid_regions_are_skipped(self):
        self.points[109] = (-5, 70)
        self.points[list(REGIONS["Left cheek"][0])] = (10, 10)
        self.assertEqual(set(sample_regions(self.frame, self.points)), {"Right cheek"})

    def test_no_face(self):
        detector = Mock()
        detector.detect_for_video.return_value.face_landmarks = []
        self.assertEqual(track(self.frame, detector, 42), (None, {}))
        self.assertEqual(detector.detect_for_video.call_args.args[1], 42)
