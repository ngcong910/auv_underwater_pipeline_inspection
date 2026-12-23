"""Environment profiles and the water table of the simulator."""

import copy
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auvsim import environment as env  # noqa: E402

# From clear to turbid, in the order the user expects.
WATER_ORDER = ["clear", "coastal_mild", "coastal", "turbid", "very_turbid", "extreme"]


class WaterTest(unittest.TestCase):
    """Water profiles are ordered by what the camera sees, not by the raw number."""

    def test_profiles_are_ordered_by_green_attenuation(self):
        self.assertEqual(sorted(WATER_ORDER), env.profile_names("water"))
        green = [env.attenuation(env.load_profile("water", n)["jerlov"])[1] for n in WATER_ORDER]
        for low, high, name in zip(green, green[1:], WATER_ORDER[1:]):
            self.assertGreater(high, 1.05 * low, name)

    def test_table_is_not_monotonic(self):
        """More jerlov is not always more turbid: this is why a band is forbidden."""
        peak, dip = env.attenuation(0.46)[1], env.attenuation(0.556)[1]
        self.assertLess(dip, 0.5 * peak)
        self.assertGreater(env.attenuation(0.651)[1], peak)
        low, high = env.FORBIDDEN_JERLOV
        below = [env.attenuation(0.02 + k * (low - 0.02) / 200)[1] for k in range(201)]
        above = [env.attenuation(high + k * (1.0 - high) / 200)[1] for k in range(201)]
        for values in (below, above):
            for a, b in zip(values, values[1:]):
                self.assertGreaterEqual(b, a - 1e-3)
        self.assertGreater(min(above), max(below) - 0.01)

    def test_forbidden_band_is_refused(self):
        profile = env.load_profile("water", "coastal")
        for jerlov in (0.47, 0.50, 0.556, 0.60, 0.649):
            with self.assertRaises(env.ProfileError):
                env.check_profile("water", dict(profile, jerlov=jerlov))
        for jerlov in (0.0, 0.46, 0.65, 1.0):
            env.check_profile("water", dict(profile, jerlov=jerlov))

    def test_optical_numbers_in_the_files(self):
        for name in WATER_ORDER:
            profile = env.load_profile("water", name)
            for stored, computed in zip(profile["attenuation_rgb_per_m"],
                                        env.attenuation(profile["jerlov"])):
                self.assertAlmostEqual(stored / computed, 1.0, delta=0.01, msg=name)
            self.assertAlmostEqual(profile["visibility_2pct_m"]
                                   / env.visibility_2pct(profile["jerlov"]), 1.0, delta=0.01)
            self.assertEqual(profile["density_kg_m3"], 1025.0)

    def test_table_values(self):
        """Values decoded independently from jerlov.dat."""
        for jerlov, expected in ((0.0, (0.461, 0.064, 0.022)), (0.34, (0.731, 0.448, 0.589)),
                                 (1.0, (2.793, 3.468, 5.616))):
            for value, wanted in zip(env.attenuation(jerlov), expected):
                self.assertAlmostEqual(value, wanted, delta=0.001)


class ProfileTest(unittest.TestCase):
    """All other profiles."""

    def test_all_profiles_load(self):
        wanted = {
            "lighting": {"daylight", "low_ambient", "very_low_ambient", "uneven_lamps",
                         "harsh_lamp"},
            "current": {"calm", "steady_along", "cross_flow", "time_varying"},
            "deployment": {"offset_near_surface", "offset_mid_water", "strong_disturbance",
                           "over_pipe_aligned"},
            "sensors": {"development_preview", "dataset_capture", "full", "physics_only"},
        }
        for kind, names in wanted.items():
            self.assertLessEqual(names, set(env.profile_names(kind)))
            for name in env.profile_names(kind):
                self.assertTrue(env.load_profile(kind, name)["description"])

    def test_wrong_names_and_values(self):
        with self.assertRaises(env.ProfileError):
            env.load_profile("water", "does_not_exist")
        with self.assertRaises(env.ProfileError):
            env.load_profile("weather", "clear")
        light = env.load_profile("lighting", "daylight")
        no_value = {k: v for k, v in light.items() if k != "exposure_value"}
        env.check_profile("lighting", dict(no_value, exposure_mode="auto"))
        for mode in ("capped", "fixed", "bright"):
            with self.assertRaises(env.ProfileError):
                env.check_profile("lighting", dict(no_value, exposure_mode=mode))
        broken = copy.deepcopy(light)
        broken["sun"]["elevation_deg"] = float("nan")
        with self.assertRaises(env.ProfileError):
            env.check_profile("lighting", broken)
        start = env.load_profile("deployment", "offset_near_surface")
        with self.assertRaises(env.ProfileError):
            env.check_profile("deployment", dict(start, depth={}))

    def test_lighting(self):
        elevation = {n: env.load_profile("lighting", n)["sun"]["elevation_deg"]
                     for n in env.profile_names("lighting")}
        self.assertGreater(elevation["daylight"], elevation["low_ambient"])
        self.assertGreater(elevation["low_ambient"], 0.0)
        self.assertLess(elevation["very_low_ambient"], 0.0)
        uneven = env.load_profile("lighting", "uneven_lamps")["lamps"]["scale"]
        self.assertLess(uneven["right"], 0.5 * uneven["left"])
        harsh = env.load_profile("lighting", "harsh_lamp")["lamps"]
        self.assertLess(harsh["cone_deg"], 50.0)
        self.assertGreater(harsh["scale"]["left"], 1.0)

    def test_physics_only_has_nothing_that_needs_graphics(self):
        profile = env.load_profile("sensors", "physics_only")
        for name in env.VISION_SENSORS + ("lamps",):
            self.assertFalse(profile[name]["enabled"], name)
        for name in ("imu", "pressure", "dvl", "odometry"):
            self.assertTrue(profile[name]["enabled"], name)

    def test_preview_draws_one_picture_only(self):
        profile = env.load_profile("sensors", "development_preview")
        enabled = [n for n in env.VISION_SENSORS if profile[n]["enabled"]]
        self.assertEqual(enabled, ["camera"])

    def test_default_launch_is_not_easy(self):
        start = env.load_profile("deployment", "offset_near_surface")
        self.assertGreater(math.hypot(start["along_m"], start["right_m"]), 5.0)
        self.assertNotEqual(start["roll_deg"], 0.0)
        self.assertNotEqual(start["pitch_deg"], 0.0)
        aligned = env.load_profile("deployment", "over_pipe_aligned")
        self.assertIn("TESTS ONLY", aligned["description"])


class CurrentTest(unittest.TestCase):
    """Constant and time-varying currents."""

    def test_limit(self):
        for name in env.profile_names("current"):
            model = env.CurrentModel(env.load_profile("current", name), 37.0)
            for k in range(3000):
                speed = math.dist((0, 0, 0), model.velocity(0.37 * k))
                self.assertLessEqual(speed, model.max_speed() + 1e-9)
            self.assertLessEqual(model.max_speed(), env.MAX_CURRENT + 1e-9)
        fast = dict(env.load_profile("current", "calm"), velocity_m_s=[0.5, 0.0, 0.0])
        with self.assertRaises(env.ProfileError):
            env.check_profile("current", fast)

    def test_seed_makes_it_reproducible(self):
        profile = env.load_profile("current", "time_varying")
        first, second = env.CurrentModel(profile), env.CurrentModel(profile)
        other = env.CurrentModel(dict(profile, seed=profile["seed"] + 1))
        self.assertEqual(first.velocity(12.3), second.velocity(12.3))
        self.assertNotEqual(first.velocity(12.3), other.velocity(12.3))
        self.assertNotEqual(first.velocity(0.0), first.velocity(20.0))
        self.assertFalse(first.is_constant)
        self.assertTrue(env.CurrentModel(env.load_profile("current", "calm")).is_constant)

    def test_direction_follows_the_pipeline(self):
        along = env.CurrentModel(env.load_profile("current", "steady_along"), 90.0).velocity()
        self.assertAlmostEqual(along[0], 0.0, places=9)
        self.assertAlmostEqual(along[1], 0.2, places=9)          # pipeline towards the east
        cross = env.CurrentModel(env.load_profile("current", "cross_flow"), 90.0).velocity()
        self.assertAlmostEqual(cross[0], -0.2, places=9)         # its right side is the south


if __name__ == "__main__":
    unittest.main()
