"""
SimSat API Client
Wraps the DPhi-Space SimSat REST API (github.com/DPhi-Space/SimSat).

API runs at localhost:9005 by default.
Key endpoints:
  GET /data/image/sentinel         — historical Sentinel-2 by lat/lon/timestamp
  GET /data/current/image/sentinel — imagery at current simulated position
  GET /data/current/position       — current satellite lat/lon + timestamp
"""

from __future__ import annotations

import base64
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from algaeguard.config import cfg


def _make_session(retries: int = 3, backoff: float = 1.0) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=retries,
        backoff_factor=backoff,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


class SimSatClient:
    """
    Thread-safe SimSat API client with automatic retry and health-check.

    Usage:
        client = SimSatClient()
        if client.is_healthy():
            data = client.fetch_bands(41.66, -83.55, "2022-07-14T00:00:00")
    """

    SPECTRAL_BANDS = ["red", "rededge", "nir", "green", "blue"]  # order: B04,B05,B08,B03,B02
    BAND_NAMES     = ["red", "rededge", "nir", "green", "blue"]
    BAND_WAVELENGTHS = {
        "B02": 490, "B03": 560, "B04": 665,
        "B05": 705, "B08": 842,
    }

    def __init__(self, base_url: str | None = None, timeout: int = 30):
        self.base_url = (base_url or cfg.SIMSAT_API_URL).rstrip("/")
        self.timeout  = timeout
        self._session = _make_session()

    # ── Health ─────────────────────────────────────────────────────────

    def is_healthy(self, verbose: bool = True) -> bool:
        """Return True if SimSat API is reachable and responding."""
        try:
            r = self._session.get(f"{self.base_url}/data/current/position", timeout=5)
            r.raise_for_status()
            if verbose:
                print(f"✅ SimSat API healthy at {self.base_url}")
            return True
        except Exception as e:
            if verbose:
                print(f"⚠  SimSat not reachable at {self.base_url}: {e}")
            return False

    def wait_until_healthy(self, max_wait: int = 60, interval: int = 5) -> bool:
        """Block until SimSat is healthy or max_wait seconds elapse."""
        deadline = time.time() + max_wait
        while time.time() < deadline:
            if self.is_healthy(verbose=False):
                print(f"✅ SimSat ready ({self.base_url})")
                return True
            print(f"⏳ Waiting for SimSat... ({int(deadline - time.time())}s left)")
            time.sleep(interval)
        return False

    # ── Position ───────────────────────────────────────────────────────

    def get_position(self) -> dict:
        """
        Return current satellite position from running simulation.
        Returns: {lat, lon, altitude_km, timestamp}

        The API returns {"lon-lat-alt": [lon, lat, alt], "timestamp": ...}
        which is normalized here so callers can use pos["lat"] / pos["lon"].
        """
        r = self._session.get(
            f"{self.base_url}/data/current/position", timeout=self.timeout
        )
        r.raise_for_status()
        raw = r.json()
        lon, lat, alt = raw.get("lon-lat-alt", [0.0, 0.0, 0.0])
        return {
            "lat":         lat,
            "lon":         lon,
            "altitude_km": alt,
            "timestamp":   raw.get("timestamp", ""),
        }

    # ── Imagery ────────────────────────────────────────────────────────

    def fetch_bands(
        self,
        lat: float,
        lon: float,
        timestamp: str,
        size_km: float | None = None,
        cloud_max_pct: float | None = None,
        window_seconds: int | None = None,
    ) -> dict | None:
        """
        Fetch Sentinel-2 multispectral band arrays for a given location/time.

        Returns dict:
          bands       : np.ndarray (H, W, 5) float32 — [B04, B05, B08, B03, B02]
          datetime    : str  ISO timestamp of actual Sentinel capture
          cloud_pct   : float
          lat, lon    : float (requested)
        Returns None on cloud rejection or API error.
        """
        params = {
            "lat":            lat,
            "lon":            lon,
            "timestamp":      timestamp,
            "spectral_bands": self.SPECTRAL_BANDS,
            "size_km":        size_km or cfg.SIMSAT_SIZE_KM,
            "return_type":    "array",
            "window_seconds": window_seconds if window_seconds is not None else cfg.SIMSAT_WINDOW_SECONDS,
        }
        try:
            r = self._session.get(
                f"{self.base_url}/data/image/sentinel",
                params=params,
                timeout=self.timeout,
            )
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            print(f"  SimSat fetch error ({lat:.2f},{lon:.2f} {timestamp[:10]}): {e}")
            return None

        meta = data["sentinel_metadata"]
        if not meta.get("image_available"):
            return None

        cloud_pct = meta.get("cloud_cover") or 0.0
        threshold = cloud_max_pct or cfg.SIMSAT_CLOUD_THRESHOLD_PCT
        if cloud_pct > threshold:
            return None  # skip cloudy

        img_block = data["image"]
        raw = base64.b64decode(img_block["image"])
        shape = img_block["metadata"]["shape"]   # [bands, H, W]
        dtype = np.dtype(img_block["metadata"]["dtype"])
        bands = np.frombuffer(raw, dtype=dtype).reshape(shape).astype(np.float32)
        bands = np.moveaxis(bands, 0, -1)        # → (H, W, bands)

        return {
            "bands":     bands,        # (H, W, 5)
            "datetime":  meta.get("datetime") or timestamp,
            "cloud_pct": cloud_pct,
            "lat":       lat,
            "lon":       lon,
        }

    # 3-year window so the simulated clock (which may be ahead of the dataset)
    # can still resolve the nearest real Sentinel-2 capture.
    LARGE_WINDOW_SECONDS = 3 * 365 * 24 * 3600  # ~94.6 M seconds

    def fetch_current_bands(self, size_km: float | None = None,
                            window_seconds: int | None = None) -> dict | None:
        """Fetch multispectral imagery at the current simulated satellite position.

        Defaults to LARGE_WINDOW_SECONDS so the simulated clock (which may be
        ahead of the Sentinel-2 dataset) can always resolve a real capture.
        The /data/current/image/sentinel endpoint handles this window fast (~1s).
        """
        params = {
            "spectral_bands":  self.SPECTRAL_BANDS,
            "size_km":         size_km or cfg.SIMSAT_SIZE_KM,
            "return_type":     "array",
            "window_seconds":  window_seconds if window_seconds is not None else self.LARGE_WINDOW_SECONDS,
        }
        try:
            r = self._session.get(
                f"{self.base_url}/data/current/image/sentinel",
                params=params,
                timeout=self.timeout,
            )
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            print(f"  fetch_current_bands error: {e}")
            return None

        meta = data["sentinel_metadata"]
        if not meta.get("image_available"):
            return None

        img_block = data["image"]
        raw = base64.b64decode(img_block["image"])
        shape = img_block["metadata"]["shape"]   # [bands, H, W]
        dtype = np.dtype(img_block["metadata"]["dtype"])
        bands = np.frombuffer(raw, dtype=dtype).reshape(shape).astype(np.float32)
        bands = np.moveaxis(bands, 0, -1)        # → (H, W, bands)

        return {
            "bands":              bands,
            "datetime":           meta.get("datetime") or "",
            "cloud_pct":          meta.get("cloud_cover") or 0.0,
            "satellite_position": meta.get("satellite_position"),
        }

    # ── Timestamp iteration ────────────────────────────────────────────

    @staticmethod
    def weekly_timestamps(
        start: str = "2022-01-01",
        years: int = 2,
    ) -> Iterator[str]:
        """
        Yield ISO timestamp strings, one per week, for `years` years.
        Covers summer + winter seasons across 2022–2023.
        """
        dt = datetime.fromisoformat(start)
        end = dt + timedelta(days=years * 365)
        while dt < end:
            yield dt.isoformat()
            dt += timedelta(days=7)

    # ── Convenience ────────────────────────────────────────────────────

    def iter_location_samples(
        self,
        lat: float,
        lon: float,
        location_name: str,
        years: int = 2,
        cloud_max_pct: float = 20.0,
    ) -> Iterator[dict]:
        """
        Iterate over all weekly Sentinel-2 samples for a location,
        yielding only cloud-free results.
        """
        for ts in self.weekly_timestamps(years=years):
            result = self.fetch_bands(lat, lon, ts, cloud_max_pct=cloud_max_pct)
            if result is not None:
                result["location"] = location_name
                result["timestamp"] = ts
                yield result
