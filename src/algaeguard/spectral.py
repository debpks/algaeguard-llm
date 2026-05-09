"""
Sentinel-2 spectral index library for Harmful Algal Bloom detection.

Bands assumed (in order, from SimSat 'spectral_bands' parameter):
  Index 0 → B04  Red       665 nm
  Index 1 → B05  RedEdge   705 nm
  Index 2 → B08  NIR       842 nm
  Index 3 → B03  Green     560 nm
  Index 4 → B02  Blue      490 nm
"""

from __future__ import annotations

import cv2
import numpy as np


# ── Spectral indices ───────────────────────────────────────────────────────────

def ndci(B05: np.ndarray, B04: np.ndarray) -> np.ndarray:
    """
    Normalised Difference Chlorophyll Index.
    NDCI = (B05_RedEdge705 - B04_Red665) / (B05 + B04)

    Reference: Mishra & Mishra 2012 (doi:10.1016/j.rse.2011.10.016)
    Range: [-1, 1].  HAB signal: > 0.10
    """
    return (B05 - B04) / (B05 + B04 + 1e-8)


def fai(B04: np.ndarray, B08: np.ndarray, B05: np.ndarray) -> np.ndarray:
    """
    Floating Algae Index.
    FAI = B08_NIR - B04_Red - (B05_RedEdge - B04_Red) × (842-665)/(705-665)

    Reference: Hu 2009 (doi:10.1029/2009GL040314)
    Robust to sunglint and atmospheric effects. Surface bloom signal: > 0.02
    """
    ratio = (842 - 665) / (705 - 665)  # ≈ 4.425
    baseline = B04 + (B05 - B04) * ratio
    return B08 - baseline


def ndwi(B03: np.ndarray, B08: np.ndarray) -> np.ndarray:
    """
    Normalised Difference Water Index (McFeeters 1996).
    NDWI = (B03_Green - B08_NIR) / (B03 + B08)
    Water pixels: > 0.1  |  Land/vegetation: < 0
    """
    return (B03 - B08) / (B03 + B08 + 1e-8)


def cyano_index(B04: np.ndarray, B05: np.ndarray, B06: np.ndarray) -> np.ndarray:
    """
    Cyanobacteria index (2-band ratio, Wynne et al. 2008).
    CI = B06_RedEdge740 / B05_RedEdge705
    Cyanobacteria dominant: > 1.1
    Note: B06 must be requested separately from SimSat.
    """
    return B06 / (B05 + 1e-8)


def eutrophication_index(
    ndci_map: np.ndarray,
    fai_map: np.ndarray,
    water_mask: np.ndarray,
) -> np.ndarray:
    """
    Combined eutrophication index (0–1 scale).
    Blends NDCI and FAI signals over water pixels only.
    """
    ndci_norm = np.clip((ndci_map + 1) / 2, 0, 1)
    fai_norm  = np.clip((fai_map + 0.04) / 0.14, 0, 1)
    ei = 0.6 * ndci_norm + 0.4 * fai_norm
    return np.where(water_mask, ei, 0.0)


# ── Classification ─────────────────────────────────────────────────────────────

def classify_bloom(
    ndci_map: np.ndarray,
    fai_map: np.ndarray | None = None,
    water_mask: np.ndarray | None = None,
) -> dict:
    """
    Multi-index bloom severity classification.

    Returns dict with:
      severity    : CLEAR | LOW | MEDIUM | HIGH | CRITICAL
      ndci_mean   : float
      ndci_max    : float
      bloom_pct   : float  (% pixels with NDCI > 0.10)
      severe_pct  : float  (% pixels with NDCI > 0.25)
      fai_pct     : float  (% pixels with FAI > 0.02, if fai_map given)
    """
    # Apply water mask if provided
    arr = np.where(water_mask, ndci_map, np.nan) if water_mask is not None else ndci_map
    valid = arr[~np.isnan(arr)]

    if len(valid) == 0:
        return {
            "severity": "CLEAR", "ndci_mean": 0.0, "ndci_max": 0.0,
            "bloom_pct": 0.0, "severe_pct": 0.0, "fai_pct": 0.0,
        }

    bloom_pct  = float((valid > 0.10).mean() * 100)
    severe_pct = float((valid > 0.25).mean() * 100)
    fai_pct    = 0.0

    if fai_map is not None:
        fai_valid = fai_map[~np.isnan(arr)] if water_mask is not None else fai_map.ravel()
        fai_pct = float((fai_valid > 0.02).mean() * 100)

    # Severity ladder
    if severe_pct > 15 or fai_pct > 20:
        severity = "CRITICAL"
    elif bloom_pct > 25:
        severity = "HIGH"
    elif bloom_pct > 8:
        severity = "MEDIUM"
    elif bloom_pct > 1:
        severity = "LOW"
    else:
        severity = "CLEAR"

    return {
        "severity":  severity,
        "ndci_mean": float(np.nanmean(arr)),
        "ndci_max":  float(np.nanmax(arr)),
        "bloom_pct": bloom_pct,
        "severe_pct": severe_pct,
        "fai_pct":   fai_pct,
    }


# ── Visualisation ──────────────────────────────────────────────────────────────

# Severity → color map (BGR for OpenCV)
SEVERITY_COLORS: dict[str, tuple[int, int, int]] = {
    "CLEAR":    (180, 120, 0),    # muted blue
    "LOW":      (100, 200, 50),   # teal-green
    "MEDIUM":   (0, 200, 200),    # yellow-green
    "HIGH":     (0, 140, 255),    # orange
    "CRITICAL": (0, 0, 230),      # red
}


def ndci_to_colormap(ndci_map: np.ndarray, size: int = 256) -> np.ndarray:
    """
    Convert NDCI float32 array to a JET colormap PNG (BGR uint8).
    NaN pixels (land) are rendered black.
    Output is resized to (size, size).
    """
    clipped = np.clip(np.nan_to_num(ndci_map, nan=0.0), -1.0, 1.0)
    # Normalise [-1, 1] → [0, 255]
    norm = ((clipped + 1) / 2 * 255).astype(np.uint8)
    # Replace NaN-sourced zeros with a distinct value (0 = deep blue in JET)
    nan_mask = np.isnan(ndci_map)
    norm[nan_mask] = 0
    colormap = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    # Blacken land pixels so VLM sees only water
    colormap[nan_mask] = (0, 0, 0)
    if size != ndci_map.shape[0] or size != ndci_map.shape[1]:
        colormap = cv2.resize(colormap, (size, size), interpolation=cv2.INTER_LINEAR)
    return colormap  # BGR uint8 (H, W, 3)


def overlay_bloom_contours(
    rgb: np.ndarray,
    ndci_map: np.ndarray,
    threshold: float = 0.10,
) -> np.ndarray:
    """Draw bloom boundary contours on an RGB image for visualisation."""
    bloom_binary = (ndci_map > threshold).astype(np.uint8) * 255
    bloom_resized = cv2.resize(bloom_binary, (rgb.shape[1], rgb.shape[0]))
    contours, _ = cv2.findContours(bloom_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = rgb.copy()
    cv2.drawContours(out, contours, -1, (0, 255, 80), 2)
    return out
