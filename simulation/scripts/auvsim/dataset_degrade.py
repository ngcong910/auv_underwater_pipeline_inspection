"""Synthetic image degradation as a separate, clearly marked step.

These filters imitate effects the simulator does not have: motion blur, defocus, sensor noise and
additional backscatter.  They are useful for robustness experiments.  They are NOT a validated
model of underwater image formation, and pictures treated with them must never be described as
native simulator output.
"""

import math

import cv2
import numpy as np

from .dataset_common import DatasetError, linear_to_srgb, srgb_to_linear

DISCLAIMER = ("synthetic post-processing of a rendered picture; not a validated underwater image "
              "formation model")
EFFECTS = ("motion_blur", "defocus_blur", "backscatter", "sensor_noise")

# Ranges from which a preset draws one value per sample (assumptions, not measured on a camera).
PRESETS = {
    "light": {"motion_blur": {"length_px": (2.0, 5.0)}, "defocus_blur": {"radius_px": (0.6, 1.2)},
              "backscatter": {"strength": (0.03, 0.08)},
              "sensor_noise": {"full_well": (6000.0, 12000.0), "read_noise": (0.002, 0.004)}},
    "medium": {"motion_blur": {"length_px": (5.0, 11.0)}, "defocus_blur": {"radius_px": (1.2, 2.4)},
               "backscatter": {"strength": (0.08, 0.18)},
               "sensor_noise": {"full_well": (1500.0, 5000.0), "read_noise": (0.004, 0.010)}},
    "strong": {"motion_blur": {"length_px": (11.0, 22.0)}, "defocus_blur": {"radius_px": (2.4, 4.5)},
               "backscatter": {"strength": (0.18, 0.35)},
               "sensor_noise": {"full_well": (300.0, 1200.0), "read_noise": (0.010, 0.025)}},
}


def line_kernel(length_px, angle_deg):
    """Normalised kernel of a straight blur of the given length, anti-aliased."""
    if length_px <= 0.0:
        raise DatasetError("the length of the motion blur must be positive")
    half = int(math.ceil(0.5 * length_px)) + 1
    grid = np.arange(-half, half + 1, dtype=np.float64)
    x, y = np.meshgrid(grid, grid)
    angle = math.radians(angle_deg)
    along = x * math.cos(angle) + y * math.sin(angle)
    across = -x * math.sin(angle) + y * math.cos(angle)
    inside = np.clip(0.5 * length_px + 0.5 - np.abs(along), 0.0, 1.0)
    kernel = inside * np.clip(1.0 - np.abs(across), 0.0, 1.0)
    return (kernel / kernel.sum()).astype(np.float32)


def disc_kernel(radius_px):
    """Normalised disc, the blur of a lens out of focus, anti-aliased."""
    if radius_px <= 0.0:
        raise DatasetError("the radius of the defocus blur must be positive")
    half = int(math.ceil(radius_px)) + 1
    grid = np.arange(-half, half + 1, dtype=np.float64)
    x, y = np.meshgrid(grid, grid)
    kernel = np.clip(radius_px + 0.5 - np.hypot(x, y), 0.0, 1.0)
    return (kernel / kernel.sum()).astype(np.float32)


def motion_blur(light, generator, length_px, angle_deg):
    """Blur by a movement during the exposure (the same for the whole picture)."""
    return cv2.filter2D(light, -1, line_kernel(length_px, angle_deg), borderType=cv2.BORDER_REFLECT)


def defocus_blur(light, generator, radius_px):
    """Blur of a lens that is not focused on the scene."""
    return cv2.filter2D(light, -1, disc_kernel(radius_px), borderType=cv2.BORDER_REFLECT)


def backscatter(light, generator, strength, colour, centre):
    """Bright veil that is strongest around the lamps, with slow random variation."""
    height, width = light.shape[:2]
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    distance = np.hypot((x / width - centre[0]) * width / height, y / height - centre[1])
    shape = 0.45 + 0.55 * np.exp(-(distance / 0.55) ** 2)
    noise = generator.normal(size=(6, 9)).astype(np.float32)
    noise = cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
    veil = strength * shape * np.clip(1.0 + 0.18 * noise, 0.3, 1.7)
    return light * (1.0 - 0.6 * veil[..., None]) + veil[..., None] * np.asarray(colour, dtype=np.float32)


def sensor_noise(light, generator, full_well, read_noise):
    """Shot noise of `full_well` photo electrons at white plus Gaussian read noise (linear light)."""
    electrons = np.clip(light, 0.0, 1.0) * full_well
    shot = generator.normal(size=light.shape).astype(np.float32) * np.sqrt(electrons + 1e-6) / full_well
    read = generator.normal(size=light.shape).astype(np.float32) * read_noise
    return light + shot + read


FUNCTIONS = {"motion_blur": motion_blur, "defocus_blur": defocus_blur, "backscatter": backscatter,
             "sensor_noise": sensor_noise}


def draw_parameters(effects, preset, generator):
    """Parameters of every effect for one sample; the order is that of a real exposure."""
    if preset not in PRESETS:
        raise DatasetError(f"unknown preset '{preset}', use {', '.join(PRESETS)}")
    unknown = [name for name in effects if name not in EFFECTS]
    if unknown:
        raise DatasetError(f"unknown effect {', '.join(unknown)}, use {', '.join(EFFECTS)}")
    ranges = PRESETS[preset]
    out = []
    for name in EFFECTS:                 # always draw, so that one effect does not shift the others
        values = {key: float(low + (high - low) * generator.random())
                  for key, (low, high) in ranges[name].items()}
        if name == "motion_blur":
            values["angle_deg"] = float(180.0 * generator.random())
        elif name == "backscatter":
            values["colour"] = [round(float(v), 4) for v in np.array([0.30, 0.62, 0.55])
                                + 0.08 * (generator.random(3) - 0.5)]
            values["centre"] = [round(0.3 + 0.4 * float(generator.random()), 4),
                                round(0.45 + 0.4 * float(generator.random()), 4)]
        if name in effects:
            out.append((name, {k: round(v, 5) if isinstance(v, float) else v for k, v in values.items()}))
    return out


def apply(image, steps, seed):
    """Apply effects to an 8-bit sRGB picture; returns a new picture of the same size."""
    light = srgb_to_linear(image)
    for number, (name, values) in enumerate(steps):
        light = FUNCTIONS[name](light, np.random.default_rng([int(seed), number]), **values)
    return linear_to_srgb(light)


def sample_seed(seed, sample):
    """Seed of one sample, independent of the order in which samples are processed."""
    total = int(seed) & 0xFFFFFFFF
    for byte in sample.encode():
        total = (total * 1000003 ^ byte) & 0xFFFFFFFFFFFF
    return total


def mark(metadata, steps, preset, seed, source):
    """Copy of a metadata dictionary that records the synthetic steps."""
    out = dict(metadata)
    entries = [{"effect": name, "parameters": values} for name, values in steps]
    out["degradation"] = {
        "native": list(metadata["degradation"]["native"]),
        "synthetic": list(metadata["degradation"]["synthetic"]) + entries,
        "synthetic_info": {"preset": preset, "seed": int(seed), "source": source, "note": DISCLAIMER}}
    out["images"] = dict(metadata["images"], degraded=f"degraded/{metadata['sample_id']}.png")
    return out
