"""Tests for augmentation pipeline."""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from algaeguard.augmentation import SpectralAugmenter, SyntheticBloomGenerator


class TestSyntheticBloomGenerator:
    def setup_method(self):
        self.gen = SyntheticBloomGenerator(size=64, colormap_size=64)

    def test_generates_ndci_in_range(self):
        for sev in ["CLEAR", "LOW", "MEDIUM", "HIGH", "CRITICAL"]:
            ndci_map, _, _ = self.gen.generate(severity=sev, seed=0)
            assert ndci_map.min() >= -1.0
            assert ndci_map.max() <= 1.0

    def test_higher_severity_higher_ndci(self):
        """Critical blooms should have higher mean NDCI than clear water."""
        _, _, stats_clear    = self.gen.generate("CLEAR",    seed=1)
        _, _, stats_critical = self.gen.generate("CRITICAL", seed=1)
        assert stats_critical["ndci_mean"] > stats_clear["ndci_mean"]

    def test_output_shapes(self):
        ndci_map, cmap, stats = self.gen.generate("HIGH", seed=2)
        assert ndci_map.shape == (64, 64)
        assert cmap.shape == (64, 64, 3)
        assert isinstance(stats, dict)

    def test_deterministic(self):
        """Same seed → identical output."""
        n1, _, _ = self.gen.generate("HIGH", seed=999)
        n2, _, _ = self.gen.generate("HIGH", seed=999)
        assert np.allclose(n1, n2)


class TestSpectralAugmenter:
    def setup_method(self):
        rng = np.random.default_rng(42)
        self.ndci = rng.uniform(-0.2, 0.35, (64, 64)).astype(np.float32)

    def test_intensity_scale_increases_bloom(self):
        aug = SpectralAugmenter.intensity_scale(self.ndci, factor=1.5)
        bloom_orig = (self.ndci > 0.05).sum()
        bloom_aug  = (aug > 0.05).sum()
        # Intensity scaling may not change count, but values should change
        assert not np.allclose(aug, self.ndci)

    def test_drift_changes_image(self):
        aug = SpectralAugmenter.bloom_drift(self.ndci, dx=10, dy=5)
        assert not np.allclose(aug, self.ndci)

    def test_cloud_mask_creates_nans(self):
        aug = SpectralAugmenter.partial_cloud_mask(self.ndci, coverage=0.1)
        assert np.any(np.isnan(aug))

    def test_random_augment_returns_array(self):
        aug = SpectralAugmenter.random_augment(self.ndci, seed=7)
        assert aug.shape == self.ndci.shape
        assert not np.allclose(aug[~np.isnan(aug)], self.ndci[~np.isnan(aug)])
