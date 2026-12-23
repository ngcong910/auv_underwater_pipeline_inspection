"""Procedural textures: noise, colour helpers, normal maps, coating, weld, field joint, sand, rock.

Conventions used by every texture in this package

* Albedo files are 8-bit sRGB, normal maps are 8-bit linear RGB, both without alpha.
* The simulator flips images vertically when it loads them: image row 0 is ``v = 1``.
* A normal map is built from a height field ``h`` (mm, positive = towards the viewer)::

      n = normalize(-dh/dx_right, -dh/dy_down, 1)

  which matches the shader (bitangent = cross(normal, tangent) = image row direction on meshes with
  u along the pipe and v along theta, and on the seabed with u along x and v along y).
* Image widths are multiples of 4, because rows are uploaded with 4-byte alignment.

All noise is spectral (filtered white noise), so it is periodic, isotropic in millimetres and has
no grid artefacts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

RGB = np.ndarray  # float32 image, H x W x 3, sRGB values 0..255


# --- noise and small helpers ---------------------------------------------------------------------
def noise(shape: tuple[int, int], extent_mm: tuple[float, float], rng: np.random.Generator,
          band_mm: tuple[float, float], exponent: float = 1.0,
          stretch: tuple[float, float] = (1.0, 1.0)) -> np.ndarray:
    """Return periodic Gaussian noise (zero mean, unit variance, float32).

    ``extent_mm`` is the physical (height, width) of the image, ``band_mm`` the shortest and the
    longest wavelength, ``exponent`` the decay of the amplitude spectrum and ``stretch`` the
    elongation of the features along (rows, columns).
    """
    h, w = shape
    fy = np.fft.fftfreq(h, d=extent_mm[0] / h)[:, None] * stretch[0]
    fx = np.fft.rfftfreq(w, d=extent_mm[1] / w)[None, :] * stretch[1]
    f = np.sqrt(fy * fy + fx * fx)
    f[0, 0] = 1.0
    f_low, f_high = 1.0 / band_mm[1], 1.0 / band_mm[0]
    gain = f ** -exponent / (1.0 + (f_low / f) ** 6) * np.exp(-((f / f_high) ** 4))
    gain[0, 0] = 0.0
    gain = gain.astype(np.float32)
    out = np.fft.irfft2(np.fft.rfft2(rng.standard_normal(shape, dtype=np.float32)) * gain, s=shape)
    return (out / max(float(out.std()), 1e-12)).astype(np.float32)


def fast_length(n: int) -> int:
    """Return the smallest even 5-smooth number >= ``n`` (quick FFT length)."""
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            candidate = p35 * 2
            while candidate < n:
                candidate *= 2
            best = min(best, candidate)
            p35 *= 3
        p5 *= 5
    return best


def smoothstep(a: float, b: float, x: np.ndarray) -> np.ndarray:
    """Return the cubic ramp 0..1 between ``a`` and ``b`` (``a`` may be larger than ``b``)."""
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def blend(image: RGB, colour, alpha: np.ndarray) -> RGB:
    """Mix a constant colour or an image over ``image`` with ``alpha`` (H x W, 0..1)."""
    return image + (np.asarray(colour, dtype=np.float32) - image) * alpha[..., None]


def ramp(value: np.ndarray, stops: Sequence[tuple[float, Sequence[float]]]) -> RGB:
    """Map ``value`` to a colour ramp given as (position, rgb) stops."""
    x = [s[0] for s in stops]
    return np.stack([np.interp(value, x, [s[1][k] for s in stops]) for k in range(3)],
                    -1).astype(np.float32)


def srgb_to_linear(value: np.ndarray) -> np.ndarray:
    """Convert sRGB 0..255 to linear 0..1."""
    x = np.asarray(value, dtype=np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(value: np.ndarray) -> np.ndarray:
    """Convert linear 0..1 to sRGB 0..255 (float)."""
    x = np.clip(value, 0.0, 1.0)
    return 255.0 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def slopes(height_mm: np.ndarray, pitch_mm: tuple[float, float], wrap: bool = True):
    """Return (dh/dx, dh/dy_down) of a height field with pixel pitch (row, column) in mm."""
    if wrap:
        dx = np.roll(height_mm, -1, 1) - np.roll(height_mm, 1, 1)
        dy = np.roll(height_mm, -1, 0) - np.roll(height_mm, 1, 0)
        return dx / (2 * pitch_mm[1]), dy / (2 * pitch_mm[0])
    return np.gradient(height_mm, pitch_mm[1], axis=1), np.gradient(height_mm, pitch_mm[0], axis=0)


def encode_normal(sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
    """Pack slopes into an 8-bit normal map."""
    inv = 1.0 / np.sqrt(1.0 + sx * sx + sy * sy)
    n = np.stack([-sx * inv, -sy * inv, inv], -1)
    return np.clip(np.round(n * 127.5 + 127.5), 0, 255).astype(np.uint8)


def decode_normal(image: np.ndarray):
    """Return the slopes stored in a normal map (inverse of :func:`encode_normal`)."""
    n = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    z = np.maximum(n[..., 2], 0.05)
    return -n[..., 0] / z, -n[..., 1] / z


def to_uint8(image: RGB, rng: np.random.Generator | None = None) -> np.ndarray:
    """Round to 8 bits; with ``rng`` a triangular dither hides banding in smooth areas."""
    image = np.asarray(image, dtype=np.float32)
    if not np.isfinite(image).all():
        raise ValueError("texture with non-finite values")
    if rng is not None:
        dither = rng.random(image.shape[:2], dtype=np.float32) - rng.random(image.shape[:2],
                                                                            dtype=np.float32)
        image = image + 0.5 * dither[..., None]
    return np.clip(np.round(image), 0, 255).astype(np.uint8)


def save_png(path: Path, image: np.ndarray, level: int = 6) -> int:
    """Write an 8-bit RGB PNG (works with any path); returns the file size in bytes."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("textures must be 8-bit RGB")
    ok, data = cv2.imencode(".png", image[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, level])
    if not ok:
        raise RuntimeError(f"cannot encode {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.tobytes())
    return int(data.size)


def load_png(path: Path) -> np.ndarray:
    """Read an 8-bit RGB PNG."""
    data = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if data is None:
        raise ValueError(f"cannot read {path}")
    return data[..., ::-1].copy()


def shade(albedo: np.ndarray, normal: np.ndarray, light=(-0.45, -0.55, 0.70),
          ambient: float = 0.35) -> np.ndarray:
    """Return a simple lit preview (8-bit RGB) of an albedo + normal pair."""
    sx, sy = decode_normal(normal)
    direction = np.asarray(light, dtype=float) / np.linalg.norm(light)
    dot = (-sx * direction[0] - sy * direction[1] + direction[2]) / np.sqrt(1 + sx * sx + sy * sy)
    lit = srgb_to_linear(albedo) * (ambient + 1.05 * np.clip(dot, 0, None))[..., None]
    return to_uint8(linear_to_srgb(lit))


# --- drawing on a periodic canvas ----------------------------------------------------------------
def _draw_strokes(shape: tuple[int, int], pitch: tuple[float, float], strokes) -> np.ndarray:
    """Draw anti-aliased polylines given in mm (x, y_down, width) on a tileable canvas (0..1)."""
    h, w = shape
    canvas = np.zeros(shape, dtype=np.uint8)
    for points, width_mm, value in strokes:
        px = np.stack([points[:, 0] / pitch[1], points[:, 1] / pitch[0]], 1)
        thickness = max(1, int(round(width_mm / math.sqrt(pitch[0] * pitch[1]))))
        for ox in (-w, 0, w):
            for oy in (-h, 0, h):
                q = np.round((px + (ox, oy)) * 16).astype(np.int32)
                if (q[:, 0].max() < 0 or q[:, 1].max() < 0 or q[:, 0].min() > 16 * w
                        or q[:, 1].min() > 16 * h):
                    continue
                cv2.polylines(canvas, [q.reshape(-1, 1, 2)], False, int(255 * value), thickness,
                              cv2.LINE_AA, 4)
    return canvas.astype(np.float32) / 255.0


# --- pipe coating --------------------------------------------------------------------------------
@dataclass(frozen=True)
class Coating:
    """Look of one coating batch (sRGB colours, strengths 0..1)."""

    name: str
    base: tuple[float, float, float]
    roughness: float
    silt: float = 0.35  # dust on the upper half
    biofilm: float = 0.25  # green-brown film on the flanks
    wear: float = 0.5  # scratches and scuffs
    fouling: float = 0.5  # calcareous spots


# Two batches of a grey-green epoxy, one weathered yellow polyethylene, one dark polypropylene.
COATINGS: dict[str, Coating] = {c.name: c for c in (
    Coating("epoxy_grey_green", (112.0, 124.0, 113.0), 0.62, 0.34, 0.26, 0.55, 0.45),
    Coating("epoxy_grey_blue", (106.0, 116.0, 119.0), 0.57, 0.40, 0.20, 0.45, 0.35),
    Coating("polyethylene_yellow", (163.0, 141.0, 78.0), 0.66, 0.36, 0.34, 0.60, 0.55),
    Coating("polypropylene_dark", (74.0, 77.0, 78.0), 0.52, 0.42, 0.30, 0.70, 0.60),
)}

SILT = np.array([151.0, 139.0, 113.0], dtype=np.float32)
SAND_FILM = np.array([166.0, 151.0, 121.0], dtype=np.float32)
BIOFILM = np.array([72.0, 78.0, 52.0], dtype=np.float32)


@dataclass
class _Fields:
    """Noise fields and angles of a texture that wraps around the pipe."""

    large: np.ndarray
    mid: np.ndarray
    small: np.ndarray
    grain: np.ndarray
    runs: np.ndarray  # streaks that hang down the flanks
    top: np.ndarray  # cos(theta)
    side_deg: np.ndarray  # |theta|


def _fields(shape: tuple[int, int], extent: tuple[float, float], pitch: tuple[float, float],
            rng: np.random.Generator) -> _Fields:
    row = np.arange(shape[0], dtype=np.float32)[:, None] + 0.5
    theta = math.pi - row * (2 * math.pi / shape[0])
    return _Fields(large=noise(shape, extent, rng, (300, max(0.5 * max(extent), 700)), 1.7),
                   mid=noise(shape, extent, rng, (40, 400), 1.5),
                   small=noise(shape, extent, rng, (9, 60), 1.1),
                   grain=noise(shape, extent, rng, (2.2 * max(pitch), 14), 0.4),
                   runs=noise(shape, extent, rng, (12, 90), 1.0, stretch=(7.0, 1.0)),
                   top=np.cos(theta), side_deg=np.abs(np.degrees(theta)))


def _weathering(image: RGB, f: _Fields, silt: float, biofilm: float) -> tuple[RGB, np.ndarray]:
    """Add what the sea leaves on any coating; returns the image and the sand film (0..1)."""
    film = smoothstep(-0.2, 2.0, 0.75 * f.runs + 0.55 * f.mid) * smoothstep(1.0, 0.35, f.top)
    image = blend(image, BIOFILM * (1 + 0.10 * f.small[..., None]), biofilm * film)
    # silt settles on the upper half
    dust = smoothstep(0.05, 1.0, f.top + 0.12 * f.mid + 0.05 * f.small)
    dust = dust * np.clip(0.95 + 0.20 * f.large + 0.16 * f.mid + 0.13 * f.small + 0.10 * f.grain,
                          0.2, 1.6)
    image = blend(image, SILT * (1 + 0.04 * f.grain[..., None]), np.clip(silt * dust, 0, 0.75))
    # belt just above the sand: darker growth, then a sand film that hides the hard contact line
    belt = f.side_deg + 7.0 * f.mid + 4.0 * f.small + 3.0 * f.runs
    growth = smoothstep(98, 116, belt) * smoothstep(140, 120, belt)
    image = blend(image, BIOFILM * 0.85, 0.30 * growth)
    sand = smoothstep(112, 146, belt) * np.clip(0.80 + 0.12 * f.small + 0.10 * f.grain, 0, 1)
    image = blend(image, SAND_FILM * (1 + 0.06 * f.grain + 0.05 * f.small)[..., None], sand)
    return image, sand


def coating_texture(coating: Coating, seed: int, size_px: tuple[int, int], length_mm: float,
                    circumference_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (albedo, normal) of a coating, tileable along the pipe (columns) and around it.

    ``size_px`` = (width, height).  Rows run from theta = +180 deg (row 0) to -180 deg.
    """
    w, h = size_px
    shape, extent = (h, w), (circumference_mm, length_mm)
    pitch = (circumference_mm / h, length_mm / w)
    rng = np.random.default_rng(seed)
    f = _fields(shape, extent, pitch, rng)
    along = noise(shape, extent, rng, (6, 60), 0.9, stretch=(1.0, 14.0))  # extrusion/drag lines
    base = np.asarray(coating.base, dtype=np.float32)

    tone = 1.0 + 0.045 * f.large + 0.032 * f.mid + 0.018 * f.small + 0.014 * f.grain + 0.007 * along
    image = base * tone[..., None]
    warm = 0.55 * f.large + 0.45 * noise(shape, extent, rng, (80, 700), 1.5)
    image = image * (1.0 + warm[..., None] * np.array([0.016, 0.002, -0.022], dtype=np.float32))
    # chalky, lighter weathering in soft clouds
    image = blend(image, image.mean((0, 1)) * 1.20 + 5.0,
                  0.22 * smoothstep(0.0, 2.4, f.mid + 0.5 * f.small))
    image, sand = _weathering(image, f, coating.silt, coating.biofilm)

    # scratches: mostly along the pipe, thin, slightly lighter or darker than the coating
    light, dark = [], []
    for k in range(int(34 * coating.wear)):
        length = float(np.exp(rng.normal(math.log(130), 0.8)))
        along_pipe = rng.random() < 0.75
        angle = float(rng.normal(0.0, 0.22) if along_pipe else rng.uniform(-1.5, 1.5))
        t = np.linspace(0, 1, 14)
        bow = rng.normal(0, 0.03) * length * np.sin(math.pi * t)
        x0, y0 = rng.uniform(0, length_mm), rng.uniform(0.2, 0.8) * circumference_mm
        points = np.stack([x0 + length * t * math.cos(angle) - bow * math.sin(angle),
                           y0 + length * t * math.sin(angle) + bow * math.cos(angle)], 1)
        (light if k % 3 else dark).append((points, rng.uniform(0.8, 2.6), rng.uniform(0.35, 0.9)))
    scratch = _draw_strokes(shape, pitch, light) * np.clip(0.75 + 0.45 * f.small, 0, 1)
    rubbed = _draw_strokes(shape, pitch, dark) * np.clip(0.65 + 0.45 * f.small, 0, 1)
    image = blend(image, base * 1.30 + 14.0, 0.42 * scratch)
    image = blend(image, base * 0.66, 0.30 * rubbed)

    # calcareous spots (small, light, raised): normal fouling, never dark
    spots = np.zeros(shape, dtype=np.uint8)
    for _ in range(int(210 * coating.fouling)):
        x, y = rng.uniform(0, length_mm), rng.uniform(0.17, 0.83) * circumference_mm
        for _ in range(int(rng.integers(1, 5))):
            r = float(np.clip(np.exp(rng.normal(math.log(2.6), 0.45)), 1.2, 8.0))
            c = ((x + rng.normal(0, 16)) % length_mm, (y + rng.normal(0, 16)) % circumference_mm)
            axes = (max(8, int(16 * r / pitch[1])), max(8, int(16 * r / pitch[0])))
            cv2.ellipse(spots, (int(16 * c[0] / pitch[1]), int(16 * c[1] / pitch[0])), axes, 0, 0,
                        360, int(rng.integers(90, 215)), -1, cv2.LINE_AA, 4)
    spot = cv2.GaussianBlur(spots, (0, 0), 0.7, borderType=cv2.BORDER_REPLICATE) / np.float32(255)
    image = blend(image, (176.0, 171.0, 153.0), 0.62 * spot)

    height = (0.20 * f.large + 0.12 * f.mid + 0.040 * f.small + 0.006 * f.grain + 0.008 * along
              - 0.14 * scratch + 0.70 * spot + sand * (0.10 * f.small + 0.05 * f.grain))
    sx, sy = slopes(height, pitch)
    return to_uint8(image, rng), encode_normal(sx, sy)


def sleeve_texture(seed: int, kind: str, length_mm: float, circumference_mm: float
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Return (albedo, normal) of a field-joint coating; u = 0..1 over the band, v around the pipe.

    ``kind`` "sleeve" = dark heat-shrink sleeve with wrinkles and a closure flap, "band" = brushed
    two-component coating next to an elbow weld.
    """
    rng = np.random.default_rng(seed)
    sleeve = kind == "sleeve"
    w, h = (512, 1024) if sleeve else (256, 1024)
    shape, extent = (h, w), (circumference_mm, length_mm)
    pitch = (circumference_mm / h, length_mm / w)
    f = _fields(shape, extent, pitch, rng)
    x = (np.arange(w, dtype=np.float32) + 0.5)[None, :] * pitch[1]
    end = np.minimum(x, length_mm - x)
    if sleeve:
        base = np.array([69.0, 67.0, 65.0], np.float32)
        wrinkle = noise(shape, extent, rng, (14, 80), 1.2, stretch=(6.0, 1.0))
        height = 0.45 * wrinkle + 0.20 * f.mid
        tone = 1 + 0.05 * f.large + 0.05 * f.mid + 0.05 * wrinkle + 0.02 * f.grain
        image = base * tone[..., None]
        mastic = smoothstep(9.0, 2.5, end + 1.8 * f.small)  # adhesive squeezed out at both ends
        image = blend(image, (38.0, 35.0, 32.0), 0.7 * mastic)
        flap = int(h * rng.uniform(0.27, 0.36))  # closure patch, about 100 mm wide
        band = np.zeros(shape, np.float32)
        band[flap:flap + int(100 / pitch[0]), int(14 / pitch[1]):-int(14 / pitch[1])] = 1.0
        band = cv2.GaussianBlur(band, (0, 0), 1.0)
        image = blend(image, base * 1.22, 0.55 * band)
        height = height + 0.9 * band
    else:
        base = np.array([118.0, 110.0, 97.0], np.float32)
        brush = noise(shape, extent, rng, (2.4 * pitch[1], 16), 0.7, stretch=(16.0, 1.0))
        tone = 1 + 0.04 * f.large + 0.05 * f.mid + 0.035 * brush + 0.02 * f.grain
        image = base * tone[..., None]
        height = 0.10 * brush + 0.12 * f.mid
    image, sand = _weathering(image, f, 0.36, 0.22)
    height = height + sand * (0.10 * f.small + 0.05 * f.grain)
    sx, sy = slopes(height.astype(np.float32), pitch)
    return to_uint8(image, rng), encode_normal(sx, sy)


def weld_texture(seed: int, width_mm: float, circumference_mm: float
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Return (albedo, normal) of a painted weld cap with ripples; u across, v along the bead."""
    rng = np.random.default_rng(seed)
    w, h = 64, 2048
    shape, extent = (h, w), (circumference_mm, width_mm)
    pitch = (circumference_mm / h, width_mm / w)
    f = _fields(shape, extent, pitch, rng)
    y, x = np.meshgrid(np.arange(h) * pitch[0], (np.arange(w) + 0.5) / w * 2 - 1, indexing="ij")
    count = int(round(circumference_mm / 4.1))
    wobble = noise(shape, extent, rng, (30, 400), 1.0)
    phase = 2 * math.pi * count * (y / circumference_mm) + 2.6 * x * x + 0.9 * wobble
    ripple = (0.5 + 0.5 * np.sin(phase)) ** 0.7
    tone = 0.86 + 0.20 * ripple + 0.05 * f.mid + 0.04 * f.grain
    image = np.array([96.0, 92.0, 84.0], np.float32) * tone[..., None].astype(np.float32)
    image, sand = _weathering(image, f, 0.30, 0.18)
    height = 0.38 * ripple + 0.10 * f.mid + 0.05 * sand * f.small
    sx, sy = slopes(height.astype(np.float32), pitch)
    return to_uint8(image, rng), encode_normal(sx, sy)


class SectionTexture:
    """A section texture in memory, sampled the way the GPU samples it (bilinear, repeating).

    Patches use this crop as background, therefore their borders match the pipe around them.
    """

    def __init__(self, albedo: np.ndarray, normal: np.ndarray, length_mm: float,
                 circumference_mm: float) -> None:
        self.albedo, self.normal = np.asarray(albedo), np.asarray(normal)
        self.length_mm, self.circumference_mm = float(length_mm), float(circumference_mm)

    @staticmethod
    def _axis(position: np.ndarray, count: int):
        low = np.floor(position).astype(int)
        weight = (position - low).astype(np.float32)
        return low % count, (low + 1) % count, weight

    def sample(self, along_mm: np.ndarray, arc_mm: np.ndarray):
        """Return (sRGB float image, slope x, slope y_down) on the grid arc_mm x along_mm.

        ``along_mm`` is measured in texture space (u * length), ``arc_mm`` = R * theta from the top.
        """
        h, w = self.albedo.shape[:2]
        c0, c1, fc = self._axis(np.asarray(along_mm) / self.length_mm * w - 0.5, w)
        v = np.asarray(arc_mm) / self.circumference_mm + 0.5
        r0, r1, fr = self._axis((1.0 - v) * h - 0.5, h)
        rows, position = np.unique(np.concatenate([r0, r1]), return_inverse=True)
        a, b = position[:len(r0)], position[len(r0):]

        def resample(image: np.ndarray) -> np.ndarray:
            part = image[:, c0] + (image[:, c1] - image[:, c0]) * fc[None, :, None]
            return part[a] + (part[b] - part[a]) * fr[:, None, None]

        # colours are filtered in linear light, like an sRGB texture on the GPU
        colour = resample(srgb_to_linear(self.albedo[rows]).astype(np.float32))
        normal = resample(self.normal[rows].astype(np.float32) / 127.5 - 1.0)
        z = np.maximum(normal[..., 2], 0.05)
        rgb = linear_to_srgb(colour).astype(np.float32)
        return rgb, -normal[..., 0] / z, -normal[..., 1] / z
