import unittest

import numpy as np
from PIL import Image

from image_quality import assess_quality, grid_mask, grid_aware_stretch, measure_quality, resize_mask


class ImageQualityTests(unittest.TestCase):
    def test_grid_is_excluded_from_all_measurements(self):
        rng = np.random.default_rng(42)
        pixels = rng.integers(80, 180, size=(1024, 1024), dtype=np.uint8)
        mask = np.zeros(pixels.shape, dtype=bool)
        baseline = measure_quality(Image.fromarray(pixels), mask)
        pixels[:, :256] = 0
        mask[:, :256] = True
        grid = measure_quality(Image.fromarray(pixels), mask)
        self.assertLess(grid["valid_fraction"], baseline["valid_fraction"] - 0.2)
        for key in ("contrast", "sharpness", "noise"):
            self.assertAlmostEqual(grid[key], baseline[key], delta=2.0)

    def test_insufficient_area_is_flagged(self):
        metrics, reasons = assess_quality(Image.new("L", (1024, 1024)), np.ones((1024, 1024), dtype=bool),
                                          {"contrast": 1, "sharpness": 1, "noise": 10})
        self.assertIn("insufficient_valid_area", reasons)
        self.assertIsNone(metrics["contrast"])

    def test_low_quality_reasons(self):
        _, reasons = assess_quality(Image.new("L", (1024, 1024), 100), np.zeros((1024, 1024), dtype=bool),
                                    {"contrast": 1, "sharpness": 1, "noise": 10})
        self.assertEqual(reasons, ["low_contrast", "low_sharpness"])

    def test_grid_is_excluded_before_stretch_percentiles(self):
        values = np.tile(np.arange(2000, 6096, 4, dtype=np.uint16), (1024, 1))
        mask = np.zeros(values.shape, dtype=bool)
        mask[:, :256] = True
        original = values.copy()
        values[mask] = 0
        detected = grid_mask(values)
        np.testing.assert_array_equal(detected, mask)
        actual = grid_aware_stretch(values, detected)
        lo, hi = np.percentile(original[~mask], (1, 99))
        np.testing.assert_allclose(actual[~mask], (original[~mask] - lo) / (hi - lo), rtol=1e-6, atol=1e-7)
        self.assertTrue(np.all(actual[mask] == 0))

    def test_mask_reduction_preserves_single_grid_pixels(self):
        mask = np.zeros((16, 16), dtype=bool)
        mask[3, 3] = True
        reduced = resize_mask(mask, (4, 4))
        self.assertTrue(reduced[0, 0])
        self.assertEqual(int(reduced.sum()), 1)

    def test_8_bit_grid_cutoff_does_not_mask_whole_image(self):
        values = np.full((32, 32), 100, dtype=np.uint8)
        values[:, :4] = 0
        mask = grid_mask(values)
        self.assertEqual(int(mask.sum()), 32 * 4)


if __name__ == "__main__":
    unittest.main()
