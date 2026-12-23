"""Synthetic degradation: filters, parameters and reproducibility."""

import sys
import unittest
from pathlib import Path

import numpy as np

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auvsim import dataset_degrade as degrade  # noqa: E402
from auvsim.dataset_common import DatasetError, linear_to_srgb, srgb_to_linear  # noqa: E402


class FilterTest(unittest.TestCase):
    """Every filter does what its name says, in linear light."""

    def setUp(self):
        self.light = np.full((60, 80, 3), 0.2, dtype=np.float32)
        self.light[20:40, 30:50] = 0.6
        self.random = np.random.default_rng(1)

    def test_kernels(self):
        for kernel in (degrade.line_kernel(9.0, 30.0), degrade.disc_kernel(2.5)):
            self.assertAlmostEqual(float(kernel.sum()), 1.0, places=5)
            self.assertTrue((kernel >= 0).all())
        flat = degrade.line_kernel(9.0, 0.0)
        self.assertGreater(flat.sum(0).astype(bool).sum(), 8)
        self.assertLessEqual((flat.sum(1) > 1e-6).sum(), 1)
        for bad in (lambda: degrade.line_kernel(0.0, 0.0), lambda: degrade.disc_kernel(-1.0)):
            with self.assertRaises(DatasetError):
                bad()

    def test_blur_keeps_the_brightness(self):
        for blurred in (degrade.motion_blur(self.light, self.random, 9.0, 20.0),
                        degrade.defocus_blur(self.light, self.random, 2.5)):
            self.assertAlmostEqual(float(blurred.mean()), float(self.light.mean()), places=4)
            self.assertLess(float(np.abs(np.diff(blurred, axis=1)).max()), 0.3)

    def test_motion_blur_has_a_direction(self):
        blurred = degrade.motion_blur(self.light, self.random, 15.0, 0.0)
        self.assertLess(abs(float(blurred[30, 30, 0]) - 0.4), 0.05)       # vertical edge is smeared
        self.assertAlmostEqual(float(blurred[19, 40, 0]), 0.2, places=3)  # horizontal edge is not

    def test_noise_follows_the_light(self):
        flat = np.full((200, 200, 3), 0.5, dtype=np.float32)
        few = degrade.sensor_noise(flat, np.random.default_rng(2), 500.0, 0.0)
        many = degrade.sensor_noise(flat, np.random.default_rng(2), 5000.0, 0.0)
        self.assertAlmostEqual(float(few.std()), np.sqrt(0.5 / 500.0), delta=0.001)
        self.assertAlmostEqual(float(many.std()), np.sqrt(0.5 / 5000.0), delta=0.0005)
        self.assertAlmostEqual(float(few.mean()), 0.5, delta=0.001)

    def test_backscatter_lowers_the_contrast(self):
        out = degrade.backscatter(self.light, self.random, 0.3, [0.3, 0.6, 0.5], [0.5, 0.5])
        before = float(self.light[30, 40, 0] - self.light[5, 40, 0]) / float(self.light.mean())
        after = float(out[30, 40, 0] - out[5, 40, 0]) / float(out[..., 0].mean())
        self.assertLess(after, before)


class ParameterTest(unittest.TestCase):
    """Presets, seeds and records."""

    def test_values_stay_in_their_range(self):
        for preset, ranges in degrade.PRESETS.items():
            for seed in range(20):
                steps = dict(degrade.draw_parameters(degrade.EFFECTS, preset, np.random.default_rng(seed)))
                for name, limits in ranges.items():
                    for key, (low, high) in limits.items():
                        self.assertTrue(low - 1e-5 <= steps[name][key] <= high + 1e-5)

    def test_leaving_out_an_effect_does_not_change_the_others(self):
        everything = dict(degrade.draw_parameters(degrade.EFFECTS, "medium", np.random.default_rng(4)))
        noise, = degrade.draw_parameters(["sensor_noise"], "medium", np.random.default_rng(4))
        self.assertEqual(everything["sensor_noise"], noise[1])

    def test_reproducible(self):
        picture = np.random.default_rng(0).integers(0, 255, (40, 60, 3), dtype=np.uint8)
        steps = degrade.draw_parameters(degrade.EFFECTS, "strong", np.random.default_rng(5))
        first, second = (degrade.apply(picture, steps, 77) for _ in range(2))
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, degrade.apply(picture, steps, 78)))
        self.assertEqual((first.shape, first.dtype), (picture.shape, np.uint8))
        self.assertNotEqual(degrade.sample_seed(1, "000001"), degrade.sample_seed(1, "000002"))

    def test_wrong_names(self):
        generator = np.random.default_rng(0)
        with self.assertRaises(DatasetError):
            degrade.draw_parameters(["fog"], "medium", generator)
        with self.assertRaises(DatasetError):
            degrade.draw_parameters(["sensor_noise"], "huge", generator)

    def test_metadata_is_marked_and_the_original_untouched(self):
        original = {"sample_id": "7", "images": {"degraded": "degraded/7.png"},
                    "degradation": {"native": ["absorption"], "synthetic": []}}
        steps = [("sensor_noise", {"full_well": 1000.0, "read_noise": 0.01})]
        marked = degrade.mark(original, steps, "medium", 3, "pair-7")
        self.assertEqual(original["degradation"]["synthetic"], [])
        self.assertEqual(marked["degradation"]["synthetic"], [{"effect": "sensor_noise", "parameters": steps[0][1]}])
        self.assertIn("not a validated", marked["degradation"]["synthetic_info"]["note"])

    def test_linear_light_round_trip(self):
        codes = np.arange(256, dtype=np.uint8).reshape(16, 16)
        np.testing.assert_array_equal(linear_to_srgb(srgb_to_linear(codes)), codes)


if __name__ == "__main__":
    unittest.main()
