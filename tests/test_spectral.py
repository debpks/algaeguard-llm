"""Tests for spectral index functions."""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from algaeguard.spectral import (
    classify_bloom,
    fai,
    ndci,
    ndwi,
    ndci_to_colormap,
)


class TestNDCI:
    def test_positive_bloom(self):
        """When B05 > B04, NDCI should be positive (bloom signal)."""
        B04 = np.full((10, 10), 0.05)
        B05 = np.full((10, 10), 0.15)
        result = ndci(B05, B04)
        assert result.mean() > 0

    def test_no_bloom(self):
        """Equal bands → NDCI ≈ 0."""
        B = np.full((10, 10), 0.10)
        result = ndci(B, B)
        assert abs(result.mean()) < 1e-4

    def test_range(self):
        """NDCI should stay within [-1, 1] for valid reflectance inputs."""
        rng = np.random.default_rng(42)
        B04 = rng.uniform(0.01, 0.5, (50, 50)).astype(np.float32)
        B05 = rng.uniform(0.01, 0.5, (50, 50)).astype(np.float32)
        result = ndci(B05, B04)
        assert result.min() >= -1.0
        assert result.max() <= 1.0

    def test_zero_denominator(self):
        """Zero denominator should not cause NaN (eps guard)."""
        B = np.zeros((10, 10), dtype=np.float32)
        result = ndci(B, B)
        assert not np.any(np.isnan(result))


class TestClassifyBloom:
    def _make_ndci(self, val: float) -> np.ndarray:
        return np.full((50, 50), val, dtype=np.float32)

    def test_clear(self):
        stats = classify_bloom(self._make_ndci(-0.1))
        assert stats["severity"] == "CLEAR"

    def test_medium(self):
        ndci_map = np.where(
            np.random.rand(100, 100) < 0.15,
            0.15,
            -0.05,
        ).astype(np.float32)
        stats = classify_bloom(ndci_map)
        assert stats["severity"] in {"LOW", "MEDIUM"}

    def test_critical(self):
        ndci_map = np.full((50, 50), 0.35, dtype=np.float32)
        stats = classify_bloom(ndci_map)
        assert stats["severity"] == "CRITICAL"

    def test_stats_keys(self):
        stats = classify_bloom(self._make_ndci(0.05))
        for key in ["severity", "ndci_mean", "ndci_max", "bloom_pct", "severe_pct"]:
            assert key in stats

    def test_nan_handling(self):
        """Array with NaN (land mask) should not crash."""
        ndci_map = np.full((50, 50), 0.05, dtype=np.float32)
        ndci_map[10:20, 10:20] = np.nan
        stats = classify_bloom(ndci_map)
        assert "severity" in stats


class TestColormap:
    def test_output_shape(self):
        ndci_map = np.random.uniform(-1, 1, (100, 100)).astype(np.float32)
        cmap = ndci_to_colormap(ndci_map, size=256)
        assert cmap.shape == (256, 256, 3)

    def test_dtype(self):
        ndci_map = np.zeros((50, 50), dtype=np.float32)
        cmap = ndci_to_colormap(ndci_map, size=64)
        assert cmap.dtype == np.uint8

    def test_nan_pixels_black(self):
        ndci_map = np.full((50, 50), 0.2, dtype=np.float32)
        ndci_map[0, 0] = np.nan
        cmap = ndci_to_colormap(ndci_map, size=50)
        assert tuple(cmap[0, 0]) == (0, 0, 0)
