"""
Synthetic Bloom Data Augmentation

Two complementary strategies:
1. SpectralAugmenter — physics-respecting transforms on real SimSat images
2. SyntheticBloomGenerator — Perlin-noise bloom maps with realistic morphology

Both produce NDCI float32 arrays + BGR colormaps ready for VLM training.
"""

from __future__ import annotations

import random
from typing import Literal

import cv2
import numpy as np

# Perlin noise — install: pip install noise
try:
    import noise
    HAS_NOISE = True
except ImportError:
    HAS_NOISE = False

from algaeguard.spectral import ndci_to_colormap, classify_bloom

SeverityLevel = Literal["CLEAR", "LOW", "MEDIUM", "HIGH", "CRITICAL"]

# NDCI range per severity class (min, max, typical bloom patch density)
SEVERITY_PARAMS: dict[SeverityLevel, tuple[float, float, float]] = {
    "CLEAR":    (-0.15,  0.04, 0.00),
    "LOW":      ( 0.05,  0.12, 0.05),
    "MEDIUM":   ( 0.10,  0.20, 0.15),
    "HIGH":     ( 0.18,  0.30, 0.28),
    "CRITICAL": ( 0.25,  0.48, 0.40),
}

# Number of bloom patches per severity
SEVERITY_PATCHES: dict[SeverityLevel, tuple[int, int]] = {
    "CLEAR":    (0, 0),
    "LOW":      (1, 2),
    "MEDIUM":   (2, 4),
    "HIGH":     (3, 6),
    "CRITICAL": (5, 10),
}


class SyntheticBloomGenerator:
    """
    Generates synthetic NDCI maps with realistic Harmful Algal Bloom morphology
    using Perlin noise for texture and circular patches for bloom cores.
    """

    def __init__(self, size: int = 256, colormap_size: int = 256):
        self.size = size
        self.colormap_size = colormap_size
        if not HAS_NOISE:
            print("⚠  'noise' package not found. Install: pip install noise")
            print("   Falling back to Gaussian-noise backgrounds.")

    def _perlin_background(self, seed: int = 0) -> np.ndarray:
        """Generate a Perlin-noise water NDCI background (slightly negative)."""
        arr = np.zeros((self.size, self.size), dtype=np.float32)
        if HAS_NOISE:
            scale = random.uniform(30, 80)
            offset = random.uniform(0, 1000)
            for i in range(self.size):
                for j in range(self.size):
                    arr[i, j] = noise.pnoise2(
                        (i + offset) / scale,
                        (j + offset) / scale,
                        octaves=4,
                        persistence=0.5,
                        lacunarity=2.0,
                    )
            arr = arr * 0.06 - 0.08  # centre around -0.08
        else:
            rng = np.random.default_rng(seed)
            arr = rng.normal(-0.08, 0.04, (self.size, self.size)).astype(np.float32)
        return arr

    def _add_bloom_patches(
        self,
        base: np.ndarray,
        severity: SeverityLevel,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Add realistic elliptical bloom patches to a background NDCI array."""
        ndci_min, ndci_max, _ = SEVERITY_PARAMS[severity]
        n_min, n_max = SEVERITY_PATCHES[severity]
        n_patches = rng.integers(n_min, n_max + 1)

        arr = base.copy()
        for _ in range(n_patches):
            # Random centre, semi-axes, rotation
            cy = rng.integers(20, self.size - 20)
            cx = rng.integers(20, self.size - 20)
            ry = rng.integers(8, 45)
            rx = rng.integers(8, 45)
            angle = rng.uniform(0, np.pi)

            Y, X = np.ogrid[:self.size, :self.size]
            Xr = (X - cx) * np.cos(angle) + (Y - cy) * np.sin(angle)
            Yr = -(X - cx) * np.sin(angle) + (Y - cy) * np.cos(angle)
            mask = (Xr / rx) ** 2 + (Yr / ry) ** 2 <= 1.0

            # Soft gradient within patch (cosine falloff)
            dist = np.sqrt((Xr / rx) ** 2 + (Yr / ry) ** 2)
            falloff = np.where(mask, np.cos(dist * np.pi / 2) ** 2, 0.0)
            peak = rng.uniform(ndci_min, ndci_max)
            arr += (falloff * peak).astype(np.float32)

        # Add fine-scale texture (Gaussian noise)
        texture = rng.normal(0, 0.015, arr.shape).astype(np.float32)
        arr += texture
        return np.clip(arr, -1.0, 1.0)

    def generate(
        self,
        severity: SeverityLevel,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """
        Generate one synthetic sample.

        Returns:
          ndci_map   : (H, W) float32 NDCI array
          colormap   : (size, size, 3) BGR uint8 for VLM input
          stats      : classification dict from spectral.classify_bloom
        """
        rng = np.random.default_rng(seed)
        background = self._perlin_background(seed=seed)
        ndci_map   = self._add_bloom_patches(background, severity, rng)
        colormap   = ndci_to_colormap(ndci_map, size=self.colormap_size)
        stats      = classify_bloom(ndci_map)
        return ndci_map, colormap, stats


class SpectralAugmenter:
    """
    Physics-respecting augmentations on real SimSat NDCI arrays.
    Produces new training variants without distorting spectral semantics.
    """

    @staticmethod
    def intensity_scale(
        ndci: np.ndarray,
        factor: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Scale bloom intensity (simulates different bloom densities)."""
        if rng is None:
            rng = np.random.default_rng()
        f = factor if factor is not None else rng.uniform(0.6, 1.8)
        bloom_mask = ndci > 0.05
        out = ndci.copy()
        out[bloom_mask] = np.clip(out[bloom_mask] * f, -1, 1)
        return out

    @staticmethod
    def bloom_drift(
        ndci: np.ndarray,
        dx: int | None = None,
        dy: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Simulate wind-driven bloom drift (pixel translation)."""
        if rng is None:
            rng = np.random.default_rng()
        dx = dx if dx is not None else int(rng.integers(-30, 30))
        dy = dy if dy is not None else int(rng.integers(-30, 30))
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        h, w = ndci.shape[:2]
        return cv2.warpAffine(ndci, M, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)

    @staticmethod
    def partial_cloud_mask(
        ndci: np.ndarray,
        coverage: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Add random cloud patches (NaN mask) over part of the scene."""
        if rng is None:
            rng = np.random.default_rng()
        cov = coverage if coverage is not None else rng.uniform(0.05, 0.18)
        out = ndci.copy()
        n_patches = rng.integers(1, 4)
        h, w = ndci.shape[:2]
        for _ in range(n_patches):
            cy, cx = rng.integers(0, h), rng.integers(0, w)
            ry_max = max(12, int(h * cov * 2))
            rx_max = max(12, int(w * cov * 2))
            ry = rng.integers(10, ry_max)
            rx = rng.integers(10, rx_max)
            Y, X = np.ogrid[:h, :w]
            mask = ((X - cx) / max(rx, 1)) ** 2 + ((Y - cy) / max(ry, 1)) ** 2 <= 1.0
            out[mask] = np.nan
        return out

    @staticmethod
    def temporal_growth(
        ndci: np.ndarray,
        growth_factor: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Simulate bloom growth (dilate bloom region + increase intensity)."""
        if rng is None:
            rng = np.random.default_rng()
        gf = growth_factor if growth_factor is not None else rng.uniform(1.1, 1.5)
        bloom_mask = (ndci > 0.10).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        grown_mask = cv2.dilate(bloom_mask, kernel, iterations=2)
        out = ndci.copy()
        out[grown_mask.astype(bool)] = np.clip(
            ndci[grown_mask.astype(bool)] * gf, -1, 1
        )
        return out

    @classmethod
    def random_augment(
        cls,
        ndci: np.ndarray,
        seed: int = 0,
    ) -> np.ndarray:
        """Apply a random combination of augmentations."""
        rng = np.random.default_rng(seed)
        ops = rng.choice(
            ["intensity", "drift", "cloud", "growth"],
            size=rng.integers(1, 3),
            replace=False,
        )
        out = ndci.copy()
        for op in ops:
            if op == "intensity":
                out = cls.intensity_scale(out, rng=rng)
            elif op == "drift":
                out = cls.bloom_drift(out, rng=rng)
            elif op == "cloud":
                out = cls.partial_cloud_mask(out, rng=rng)
            elif op == "growth":
                out = cls.temporal_growth(out, rng=rng)
        return out
