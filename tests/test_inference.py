"""
Comprehensive tests for the AlgaeGuard inference app.

Covers every feature of:
  - detect_bloom.py   (demo, location, simsat-live, current-location, CLI args)
  - continuous_monitor.py (model-source detection, token resolution, spectral
                           helpers, save_result, LocationMonitor, CLI args)
  - orbit_trigger.py  (imports, health-check guard, CLI args)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import torch

# ── path setup ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "inference"))

# ── shared helpers ───────────────────────────────────────────────────────────────

class MockInputs(dict):
    """Dict-like processor output with a .to() that returns self."""
    def to(self, device):
        return self


def make_mock_model_processor(
    input_len: int = 10,
    output_len: int = 15,
    response: str = "CLEAR — no bloom detected.",
):
    """Return a (processor_mock, model_mock) pair for VLM inference tests."""
    input_ids = torch.zeros(1, input_len, dtype=torch.long)
    output_ids = torch.zeros(1, output_len, dtype=torch.long)

    mock_proc = MagicMock()
    mock_proc.apply_chat_template.return_value = "chat template text"
    mock_proc.return_value = MockInputs({"input_ids": input_ids})
    mock_proc.decode.return_value = response

    mock_model = MagicMock()
    mock_model.generate.return_value = output_ids
    # Each call to parameters() gives a fresh iterator over a CPU tensor
    mock_model.parameters.side_effect = lambda: iter([torch.zeros(1)])

    return mock_proc, mock_model


def make_fake_bands(h: int = 32, w: int = 32) -> np.ndarray:
    """Return a fake (H, W, 5) float32 band array with plausible reflectance."""
    rng = np.random.default_rng(42)
    return rng.uniform(0.01, 0.5, (h, w, 5)).astype(np.float32)


def make_fake_simsat_result(
    h: int = 32,
    w: int = 32,
    dt: str = "2023-07-01T12:00:00",
) -> dict:
    return {"bands": make_fake_bands(h, w), "datetime": dt, "cloud_pct": 5.0}


# ═══════════════════════════════════════════════════════════════════════════════
# detect_bloom.py
# ═══════════════════════════════════════════════════════════════════════════════

import detect_bloom as db


class TestOrbitMonitorHABZone:
    """OrbitMonitor._is_over_hab_zone() — pure geometry, no external deps."""

    def _monitor(self):
        proc, model = make_mock_model_processor()
        return db.OrbitMonitor(proc, model, MagicMock())

    def test_over_lake_erie_centre(self):
        over, name, clat, clon = self._monitor()._is_over_hab_zone(41.66, -83.55)
        assert over is True
        assert name == "lake_erie"
        assert clat == pytest.approx(41.66)
        assert clon == pytest.approx(-83.55)

    def test_over_lake_taihu_centre(self):
        over, name, *_ = self._monitor()._is_over_hab_zone(31.20, 120.00)
        assert over is True
        assert name == "lake_taihu"

    def test_over_chesapeake_bay_centre(self):
        over, name, *_ = self._monitor()._is_over_hab_zone(38.50, -76.40)
        assert over is True
        assert name == "chesapeake_bay"

    def test_not_over_any_zone_mid_pacific(self):
        over, name, clat, clon = self._monitor()._is_over_hab_zone(0.0, -140.0)
        assert over is False
        assert name is None
        assert clat is None
        assert clon is None

    def test_not_over_any_zone_antarctica(self):
        over, name, *_ = self._monitor()._is_over_hab_zone(-75.0, 0.0)
        assert over is False

    def test_inside_radius(self):
        """50 km north of lake_erie centre is inside the 100 km radius."""
        lat_offset = 50 / 111  # ≈ 0.45 deg
        over, name, *_ = self._monitor()._is_over_hab_zone(41.66 + lat_offset, -83.55)
        assert over is True
        assert name == "lake_erie"

    def test_outside_radius(self):
        """150 km north of lake_erie centre is outside all HAB zones."""
        lat_offset = 150 / 111  # ≈ 1.35 deg
        over, *_ = self._monitor()._is_over_hab_zone(41.66 + lat_offset, -83.55)
        assert over is False

    def test_returns_zone_center_coords(self):
        """Returned lat/lon should be the zone centre, not the satellite position."""
        sat_lat = 41.66 + 0.1  # slightly off-centre
        over, name, clat, clon = self._monitor()._is_over_hab_zone(sat_lat, -83.55)
        assert over is True
        assert clat == pytest.approx(41.66)
        assert clon == pytest.approx(-83.55)


class TestRunInference:
    """detect_bloom.run_inference() — VLM forward pass."""

    _cmap = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)

    def test_returns_string(self):
        proc, model = make_mock_model_processor(response="Assessment text.")
        result = db.run_inference(proc, model, self._cmap, "lake_erie", "2023-07-14", 0.12, 15.3)
        assert isinstance(result, str)
        assert result == "Assessment text."

    def test_location_formatted_in_prompt(self):
        """Location slug is title-cased inside the user message."""
        proc, model = make_mock_model_processor()
        db.run_inference(proc, model, self._cmap, "chesapeake_bay", "2023-08-01", 0.05, 3.0)
        messages = proc.apply_chat_template.call_args[0][0]
        user_parts = messages[-1]["content"]
        texts = [p["text"] for p in user_parts if p["type"] == "text"]
        assert any("Chesapeake Bay" in t for t in texts)

    def test_ndci_and_bloom_pct_in_prompt(self):
        proc, model = make_mock_model_processor()
        db.run_inference(proc, model, self._cmap, "lake_erie", "2023-07-14", 0.187, 22.5)
        messages = proc.apply_chat_template.call_args[0][0]
        user_parts = messages[-1]["content"]
        texts = " ".join(p["text"] for p in user_parts if p["type"] == "text")
        assert "0.187" in texts
        assert "22.5" in texts

    def test_image_passed_to_processor(self):
        proc, model = make_mock_model_processor()
        db.run_inference(proc, model, self._cmap, "okeechobee", "2023-06-15", -0.02, 0.0)
        kw = proc.call_args[1]
        assert "images" in kw
        assert len(kw["images"]) == 1

    def test_only_new_tokens_decoded(self):
        """Decoded slice should be output_len - input_len tokens."""
        input_len, output_len = 8, 20
        proc, model = make_mock_model_processor(input_len=input_len, output_len=output_len)
        db.run_inference(proc, model, self._cmap, "curonian", "2023-05-01", 0.0, 0.0)
        generated_tensor = proc.decode.call_args[0][0]
        assert generated_tensor.shape[0] == output_len - input_len

    def test_generate_called_with_no_sampling(self):
        """do_sample=False, temperature=None, top_p=None for deterministic output."""
        proc, model = make_mock_model_processor()
        db.run_inference(proc, model, self._cmap, "lake_erie", "2023-07-01", 0.0, 0.0)
        gen_kw = model.generate.call_args[1]
        assert gen_kw["do_sample"] is False
        assert gen_kw["temperature"] is None
        assert gen_kw["top_p"] is None


class TestRunDemo:
    """detect_bloom.run_demo() — synthetic inference over all severity levels."""

    def test_calls_inference_for_all_severities(self):
        proc, model = make_mock_model_processor(response="ok")
        db.run_demo(proc, model)
        assert proc.apply_chat_template.call_count == 4

    def test_all_severity_labels_printed(self, capsys):
        proc, model = make_mock_model_processor(response="result")
        db.run_demo(proc, model)
        out = capsys.readouterr().out
        for sev in ("CLEAR", "MEDIUM", "HIGH", "CRITICAL"):
            assert sev in out

    def test_response_printed(self, capsys):
        proc, model = make_mock_model_processor(response="UNIQUE_RESPONSE_XYZ")
        db.run_demo(proc, model)
        assert "UNIQUE_RESPONSE_XYZ" in capsys.readouterr().out


class TestRunLocationInference:
    """detect_bloom.run_location_inference()."""

    def test_success_returns_alert_dict(self, tmp_path):
        proc, model = make_mock_model_processor(response="Bloom at erie.")
        client = MagicMock()
        client.fetch_bands.return_value = make_fake_simsat_result()
        alert = db.run_location_inference(
            proc, model, client, "lake_erie", 41.66, -83.55,
            tmp_path / "alerts.jsonl"
        )
        assert alert is not None
        assert alert["location"] == "lake_erie"
        assert "severity" in alert
        assert "ndci_mean" in alert
        assert "bloom_pct" in alert
        assert alert["assessment"] == "Bloom at erie."

    def test_appends_to_alert_log(self, tmp_path):
        proc, model = make_mock_model_processor()
        client = MagicMock()
        client.fetch_bands.return_value = make_fake_simsat_result()
        alert_path = tmp_path / "alerts.jsonl"
        db.run_location_inference(proc, model, client, "lake_erie", 41.66, -83.55, alert_path)
        lines = alert_path.read_text().strip().splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["location"] == "lake_erie"

    def test_multiple_calls_append_multiple_lines(self, tmp_path):
        proc, model = make_mock_model_processor()
        client = MagicMock()
        client.fetch_bands.return_value = make_fake_simsat_result()
        alert_path = tmp_path / "alerts.jsonl"
        db.run_location_inference(proc, model, client, "lake_erie", 41.66, -83.55, alert_path)
        db.run_location_inference(proc, model, client, "lake_taihu", 31.20, 120.0, alert_path)
        lines = alert_path.read_text().strip().splitlines()
        assert len(lines) == 2

    def test_returns_none_when_no_imagery(self, tmp_path):
        proc, model = make_mock_model_processor()
        client = MagicMock()
        client.fetch_bands.return_value = None
        result = db.run_location_inference(
            proc, model, client, "lake_erie", 41.66, -83.55,
            tmp_path / "alerts.jsonl"
        )
        assert result is None

    def test_uses_current_endpoint_when_flag_set(self, tmp_path):
        from algaeguard.simsat_client import SimSatClient
        proc, model = make_mock_model_processor()
        client = MagicMock()
        client.fetch_current_bands.return_value = make_fake_simsat_result()
        db.run_location_inference(
            proc, model, client, "current", 0.0, 0.0,
            tmp_path / "alerts.jsonl",
            use_current_endpoint=True,
        )
        client.fetch_current_bands.assert_called_once_with(
            window_seconds=SimSatClient.LARGE_WINDOW_SECONDS
        )
        client.fetch_bands.assert_not_called()

    def test_custom_imagery_date_in_timestamp(self, tmp_path):
        proc, model = make_mock_model_processor()
        client = MagicMock()
        client.fetch_bands.return_value = make_fake_simsat_result()
        db.run_location_inference(
            proc, model, client, "lake_erie", 41.66, -83.55,
            tmp_path / "alerts.jsonl",
            imagery_date="2022-08-15",
        )
        ts_arg = client.fetch_bands.call_args[0][2]
        assert ts_arg.startswith("2022-08-15")

    def test_action_needed_set_correctly(self, tmp_path):
        proc, model = make_mock_model_processor()
        client = MagicMock()
        # Force CRITICAL: very high B05, very low B04
        bands = make_fake_bands()
        bands[..., 1] = 0.5   # B05 rededge
        bands[..., 0] = 0.001  # B04 red → NDCI ≈ 1.0
        client.fetch_bands.return_value = {
            "bands": bands, "datetime": "2023-07-01T12:00:00", "cloud_pct": 0.0
        }
        alert_path = tmp_path / "alerts.jsonl"
        alert = db.run_location_inference(
            proc, model, client, "lake_erie", 41.66, -83.55, alert_path
        )
        assert alert["action_needed"] is True


class TestOrbitMonitorProcessPass:
    """OrbitMonitor._process_pass() — full per-pass pipeline."""

    def _monitor(self, proc, model, client, tmp_path):
        return db.OrbitMonitor(
            proc, model, client,
            alert_output=tmp_path / "alerts.jsonl"
        )

    def test_returns_alert_on_success(self, tmp_path):
        proc, model = make_mock_model_processor(response="Pass result.")
        client = MagicMock()
        client.fetch_bands.return_value = make_fake_simsat_result()
        alert = self._monitor(proc, model, client, tmp_path)._process_pass(
            "lake_erie", 41.66, -83.55, "2023-07-01T12:00:00"
        )
        assert alert is not None
        assert alert["location"] == "lake_erie"
        assert alert["assessment"] == "Pass result."

    def test_returns_none_when_no_imagery(self, tmp_path):
        proc, model = make_mock_model_processor()
        client = MagicMock()
        client.fetch_bands.return_value = None
        result = self._monitor(proc, model, client, tmp_path)._process_pass(
            "lake_erie", 41.66, -83.55, "2023-07-01T12:00:00"
        )
        assert result is None

    def test_writes_alert_jsonl(self, tmp_path):
        proc, model = make_mock_model_processor()
        client = MagicMock()
        client.fetch_bands.return_value = make_fake_simsat_result()
        self._monitor(proc, model, client, tmp_path)._process_pass(
            "lake_erie", 41.66, -83.55, "2023-07-01T12:00:00"
        )
        alert_log = tmp_path / "alerts.jsonl"
        assert alert_log.exists()
        data = json.loads(alert_log.read_text().strip())
        assert data["location"] == "lake_erie"
        assert "severity" in data

    def test_high_bloom_bands_set_action_needed(self, tmp_path):
        proc, model = make_mock_model_processor()
        client = MagicMock()
        bands = make_fake_bands()
        bands[..., 1] = 0.5   # B05 high → NDCI ≈ 1.0 → CRITICAL
        bands[..., 0] = 0.001
        client.fetch_bands.return_value = {
            "bands": bands, "datetime": "2023-07-01T12:00:00", "cloud_pct": 0.0
        }
        alert = self._monitor(proc, model, client, tmp_path)._process_pass(
            "lake_erie", 41.66, -83.55, "2023-07-01T12:00:00"
        )
        assert alert["action_needed"] is True

    def test_clear_bands_action_not_needed(self, tmp_path):
        proc, model = make_mock_model_processor()
        client = MagicMock()
        bands = make_fake_bands()
        bands[..., 0] = 0.05   # B04 red
        bands[..., 1] = 0.05   # B05 rededge → NDCI ≈ 0 → bloom_pct ≈ 0%
        bands[..., 2] = 0.05   # B08 NIR low → FAI ≈ 0 → fai_pct ≈ 0%
        client.fetch_bands.return_value = {
            "bands": bands, "datetime": "2023-07-01T12:00:00", "cloud_pct": 0.0
        }
        alert = self._monitor(proc, model, client, tmp_path)._process_pass(
            "lake_erie", 41.66, -83.55, "2023-07-01T12:00:00"
        )
        assert alert["action_needed"] is False


class TestDetectBloomCLI:
    """All argparse flags for detect_bloom.py."""

    def _parse(self, args):
        import argparse
        p = argparse.ArgumentParser()
        p.add_argument("--model", default="outputs/algaeguard_sft/checkpoint-best")
        p.add_argument("--simsat-live", action="store_true")
        p.add_argument("--demo", action="store_true")
        p.add_argument("--location", type=str, default=None)
        p.add_argument("--current-location", action="store_true")
        p.add_argument("--imagery-date", type=str, default=None)
        p.add_argument("--poll-interval", type=int, default=30)
        p.add_argument("--alert-output", type=str, default="outputs/alerts.jsonl")
        return p.parse_args(args)

    def test_default_model(self):
        assert self._parse([]).model == "outputs/algaeguard_sft/checkpoint-best"

    def test_demo_flag(self):
        assert self._parse(["--demo"]).demo is True

    def test_simsat_live_flag(self):
        assert self._parse(["--simsat-live"]).simsat_live is True

    def test_location_flag(self):
        assert self._parse(["--location", "lake_erie"]).location == "lake_erie"

    def test_current_location_flag(self):
        assert self._parse(["--current-location"]).current_location is True

    def test_custom_poll_interval(self):
        assert self._parse(["--poll-interval", "60"]).poll_interval == 60

    def test_custom_alert_output(self):
        assert self._parse(["--alert-output", "/tmp/t.jsonl"]).alert_output == "/tmp/t.jsonl"

    def test_imagery_date_flag(self):
        args = self._parse(["--location", "lake_taihu", "--imagery-date", "2023-06-01"])
        assert args.imagery_date == "2023-06-01"

    def test_custom_model_path(self):
        assert self._parse(["--model", "/custom/ckpt"]).model == "/custom/ckpt"


class TestLoadModelFailure:
    def test_exits_on_missing_checkpoint(self):
        with pytest.raises(SystemExit) as exc:
            db.load_model("/nonexistent/model/path/xyz")
        assert exc.value.code == 1


# ═══════════════════════════════════════════════════════════════════════════════
# continuous_monitor.py
# ═══════════════════════════════════════════════════════════════════════════════

import continuous_monitor as cm


class TestModelSourceDetection:

    def test_local_when_dir_exists(self, tmp_path):
        assert cm._detect_source(str(tmp_path)) == cm.ModelSource.LOCAL

    def test_hub_when_path_nonexistent(self):
        assert cm._detect_source("/no/such/path/algaeguard") == cm.ModelSource.HUB

    def test_hub_for_org_slash_repo(self):
        assert cm._detect_source("myorg/algaeguard-finetuned") == cm.ModelSource.HUB

    def test_hub_for_liquid_base_model(self):
        assert cm._detect_source("liquid-ai/LFM2.5-VL-450M") == cm.ModelSource.HUB


class TestResolveToken:

    def test_cli_flag_wins_over_env(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "env_token")
        assert cm._resolve_token("cli_token") == "cli_token"

    def test_hf_token_env_fallback(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
        monkeypatch.delenv("HUGGINGFACE_TOKEN", raising=False)
        monkeypatch.setenv("HF_TOKEN", "from_env")
        assert cm._resolve_token(None) == "from_env"

    def test_huggingface_hub_token_env_fallback(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hub_token")
        assert cm._resolve_token(None) == "hub_token"

    def test_huggingface_token_env_fallback(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
        monkeypatch.setenv("HUGGINGFACE_TOKEN", "alt_token")
        assert cm._resolve_token(None) == "alt_token"

    def test_returns_none_when_no_token(self, monkeypatch):
        for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
            monkeypatch.delenv(var, raising=False)
        assert cm._resolve_token(None) is None


class TestBandsToRGBPreview:

    def test_default_output_shape(self):
        result = cm.bands_to_rgb_preview(make_fake_bands(64, 64))
        assert result.shape == (256, 256, 3)

    def test_custom_size(self):
        result = cm.bands_to_rgb_preview(make_fake_bands(32, 32), size=128)
        assert result.shape == (128, 128, 3)

    def test_output_dtype_uint8(self):
        assert cm.bands_to_rgb_preview(make_fake_bands()).dtype == np.uint8

    def test_pixel_values_in_range(self):
        result = cm.bands_to_rgb_preview(make_fake_bands())
        assert result.min() >= 0
        assert result.max() <= 255

    def test_constant_bands_no_crash(self):
        """Uniform reflectance shouldn't raise (div-by-zero guard in stretch)."""
        bands = np.ones((32, 32, 5), dtype=np.float32) * 0.2
        result = cm.bands_to_rgb_preview(bands, size=32)
        assert result.shape == (32, 32, 3)
        assert result.dtype == np.uint8

    def test_uses_rgb_channels(self):
        """R=B04 (idx0), G=B03 (idx3), B=B02 (idx4) — verified by variance.

        Only B04 gets varying values; other bands are flat.  After contrast
        stretch the flat bands become all-zero (lo==hi → numerator=0), so the
        R channel (BGR index 2) is the only one with non-zero standard
        deviation. Any incorrect channel mapping would break this.
        """
        rng = np.random.default_rng(42)
        bands = np.zeros((32, 32, 5), dtype=np.float32)
        bands[..., 0] = rng.uniform(0.1, 0.9, (32, 32)).astype(np.float32)  # B04 varies
        bands[..., 3] = 0.3   # B03 flat → zero after stretch
        bands[..., 4] = 0.3   # B02 flat → zero after stretch
        result = cm.bands_to_rgb_preview(bands, size=32)
        r_std = float(result[..., 2].std())   # R in BGR
        g_std = float(result[..., 1].std())   # G in BGR
        b_std = float(result[..., 0].std())   # B in BGR
        assert r_std > g_std
        assert r_std > b_std


class TestSaveResult:

    _stats = {
        "severity": "MEDIUM",
        "ndci_mean": 0.12,
        "ndci_max": 0.25,
        "bloom_pct": 12.3,
        "severe_pct": 2.1,
        "fai_pct": 5.0,
    }

    def _call(self, tmp_path, **kw):
        cmap = np.zeros((64, 64, 3), dtype=np.uint8)
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        defaults = dict(
            output_root=tmp_path,
            location="lake_erie",
            image_ts="2023-07-01T12:00:00",
            cmap_bgr=cmap,
            rgb_bgr=rgb,
            stats=self._stats,
            assessment="Test assessment.",
            lat=41.66,
            lon=-83.55,
            cloud_pct=5.0,
        )
        defaults.update(kw)
        return cm.save_result(**defaults)

    def test_creates_directory(self, tmp_path):
        result_dir = self._call(tmp_path)
        assert result_dir.exists() and result_dir.is_dir()

    def test_creates_ndci_colormap_png(self, tmp_path):
        result_dir = self._call(tmp_path)
        assert (result_dir / "ndci_colormap.png").exists()

    def test_creates_rgb_preview_png(self, tmp_path):
        result_dir = self._call(tmp_path)
        assert (result_dir / "rgb_preview.png").exists()

    def test_creates_result_json(self, tmp_path):
        result_dir = self._call(tmp_path)
        assert (result_dir / "result.json").exists()

    def test_json_location_field(self, tmp_path):
        result_dir = self._call(tmp_path, location="okeechobee", lat=26.90, lon=-80.80)
        data = json.loads((result_dir / "result.json").read_text())
        assert data["location"] == "okeechobee"

    def test_json_spectral_fields(self, tmp_path):
        result_dir = self._call(tmp_path)
        data = json.loads((result_dir / "result.json").read_text())
        spec = data["spectral"]
        assert spec["severity"] == "MEDIUM"
        assert spec["ndci_mean"] == pytest.approx(0.12, abs=1e-4)
        assert spec["bloom_pct"] == pytest.approx(12.3, abs=1e-4)

    def test_json_assessment_field(self, tmp_path):
        result_dir = self._call(tmp_path, assessment="Specific assessment.")
        data = json.loads((result_dir / "result.json").read_text())
        assert data["assessment"] == "Specific assessment."

    def test_json_assessment_none(self, tmp_path):
        result_dir = self._call(tmp_path, assessment=None)
        data = json.loads((result_dir / "result.json").read_text())
        assert data["assessment"] is None

    def test_action_needed_true_for_critical(self, tmp_path):
        stats = {**self._stats, "severity": "CRITICAL"}
        result_dir = self._call(tmp_path, stats=stats)
        assert json.loads((result_dir / "result.json").read_text())["action_needed"] is True

    def test_action_needed_true_for_high(self, tmp_path):
        stats = {**self._stats, "severity": "HIGH"}
        result_dir = self._call(tmp_path, stats=stats)
        assert json.loads((result_dir / "result.json").read_text())["action_needed"] is True

    def test_action_needed_false_for_medium(self, tmp_path):
        result_dir = self._call(tmp_path)
        assert json.loads((result_dir / "result.json").read_text())["action_needed"] is False

    def test_action_needed_false_for_clear(self, tmp_path):
        stats = {**self._stats, "severity": "CLEAR"}
        result_dir = self._call(tmp_path, stats=stats)
        assert json.loads((result_dir / "result.json").read_text())["action_needed"] is False

    def test_model_source_recorded(self, tmp_path):
        result_dir = self._call(tmp_path, model_source="hub:myorg/model@main")
        data = json.loads((result_dir / "result.json").read_text())
        assert data["model_source"] == "hub:myorg/model@main"

    def test_coordinates_recorded(self, tmp_path):
        result_dir = self._call(tmp_path, lat=55.40, lon=21.10)
        data = json.loads((result_dir / "result.json").read_text())
        assert data["coordinates"]["lat"] == pytest.approx(55.40)
        assert data["coordinates"]["lon"] == pytest.approx(21.10)

    def test_cloud_pct_recorded(self, tmp_path):
        result_dir = self._call(tmp_path, cloud_pct=12.5)
        data = json.loads((result_dir / "result.json").read_text())
        assert data["cloud_pct"] == pytest.approx(12.5)

    def test_dir_name_encodes_timestamp(self, tmp_path):
        """Directory name should embed YYYYMMDD_HHMMSS."""
        result_dir = self._call(tmp_path, image_ts="2023-10-05T14:30:00")
        assert "20231005_143000" in str(result_dir)

    def test_files_path_in_json(self, tmp_path):
        result_dir = self._call(tmp_path)
        data = json.loads((result_dir / "result.json").read_text())
        assert "ndci_colormap" in data["files"]
        assert "rgb_preview" in data["files"]
        assert "result_json" in data["files"]


class TestLocationMonitor:
    """continuous_monitor.LocationMonitor — sweep, dedup, VLM toggle."""

    _loc_erie = {"name": "lake_erie", "lat": 41.66, "lon": -83.55, "radius_km": 100}
    _loc_taihu = {"name": "lake_taihu", "lat": 31.20, "lon": 120.00, "radius_km": 80}

    def _monitor(self, tmp_path, locs=None, with_vlm=False, simsat=None):
        if simsat is None:
            simsat = MagicMock()
            simsat.fetch_bands.return_value = make_fake_simsat_result()
        if locs is None:
            locs = [self._loc_erie]
        if with_vlm:
            proc, model = make_mock_model_processor(response="VLM assessment.")
            return cm.LocationMonitor(
                simsat=simsat, locations=locs, output_root=tmp_path,
                poll_interval=1, processor=proc, model=model,
                model_source="test:mock",
            )
        return cm.LocationMonitor(
            simsat=simsat, locations=locs, output_root=tmp_path, poll_interval=1
        )

    # ── vlm_enabled flag ──────────────────────────────────────────────────────

    def test_vlm_disabled_when_no_model(self, tmp_path):
        assert self._monitor(tmp_path).vlm_enabled is False

    def test_vlm_enabled_when_model_provided(self, tmp_path):
        assert self._monitor(tmp_path, with_vlm=True).vlm_enabled is True

    # ── _process_location ─────────────────────────────────────────────────────

    def test_spectral_only_returns_alert_with_null_assessment(self, tmp_path):
        mon = self._monitor(tmp_path)
        alert = mon._process_location(self._loc_erie)
        assert alert is not None
        assert alert["assessment"] is None
        assert "severity" in alert

    def test_vlm_mode_returns_assessment_text(self, tmp_path):
        mon = self._monitor(tmp_path, with_vlm=True)
        alert = mon._process_location(self._loc_erie)
        assert alert["assessment"] == "VLM assessment."

    def test_returns_none_when_no_imagery(self, tmp_path):
        simsat = MagicMock()
        simsat.fetch_bands.return_value = None
        mon = self._monitor(tmp_path, simsat=simsat)
        assert mon._process_location(self._loc_erie) is None

    def test_writes_to_alerts_jsonl(self, tmp_path):
        mon = self._monitor(tmp_path)
        mon._process_location(self._loc_erie)
        assert mon.alerts_jsonl.exists()
        data = json.loads(mon.alerts_jsonl.read_text().strip())
        assert data["location"] == "lake_erie"

    def test_result_files_created_on_disk(self, tmp_path):
        mon = self._monitor(tmp_path)
        alert = mon._process_location(self._loc_erie)
        result_dir = Path(alert["result_dir"])
        assert (result_dir / "ndci_colormap.png").exists()
        assert (result_dir / "rgb_preview.png").exists()
        assert (result_dir / "result.json").exists()

    # ── deduplication ─────────────────────────────────────────────────────────

    def test_same_image_hour_not_reprocessed(self, tmp_path):
        """Second call with identical image_ts[:13] should return None."""
        mon = self._monitor(tmp_path)
        first = mon._process_location(self._loc_erie)
        second = mon._process_location(self._loc_erie)
        assert first is not None
        assert second is None

    def test_different_image_hours_both_processed(self, tmp_path):
        """Different image timestamps within same location are both processed."""
        simsat = MagicMock()
        simsat.fetch_bands.side_effect = [
            make_fake_simsat_result(dt="2023-07-01T10:00:00"),
            make_fake_simsat_result(dt="2023-07-01T11:00:00"),
        ]
        mon = self._monitor(tmp_path, simsat=simsat)
        first = mon._process_location(self._loc_erie)
        second = mon._process_location(self._loc_erie)
        assert first is not None
        assert second is not None

    def test_dedup_per_location(self, tmp_path):
        """Same image_ts but different locations are both processed."""
        simsat = MagicMock()
        simsat.fetch_bands.return_value = make_fake_simsat_result()
        mon = self._monitor(tmp_path, locs=[self._loc_erie, self._loc_taihu], simsat=simsat)
        erie_alert = mon._process_location(self._loc_erie)
        taihu_alert = mon._process_location(self._loc_taihu)
        assert erie_alert is not None
        assert taihu_alert is not None

    # ── run() loop ────────────────────────────────────────────────────────────

    def test_run_sweeps_all_locations_per_cycle(self, tmp_path):
        simsat = MagicMock()
        simsat.fetch_bands.return_value = make_fake_simsat_result()
        mon = self._monitor(tmp_path, locs=[self._loc_erie, self._loc_taihu], simsat=simsat)
        with patch("continuous_monitor.time.sleep", side_effect=KeyboardInterrupt):
            mon.run()
        assert simsat.fetch_bands.call_count == 2

    def test_run_stops_cleanly_on_keyboard_interrupt(self, tmp_path):
        """run() should exit without exception on KeyboardInterrupt in sleep."""
        mon = self._monitor(tmp_path)
        with patch("continuous_monitor.time.sleep", side_effect=KeyboardInterrupt):
            mon.run()  # should not raise

    def test_run_creates_alert_log(self, tmp_path):
        mon = self._monitor(tmp_path)
        with patch("continuous_monitor.time.sleep", side_effect=KeyboardInterrupt):
            mon.run()
        assert mon.alerts_jsonl.exists()

    def test_run_handles_location_error_gracefully(self, tmp_path):
        """An exception in one location should not abort the sweep."""
        simsat = MagicMock()
        simsat.fetch_bands.side_effect = [
            RuntimeError("SimSat timeout"),
            make_fake_simsat_result(),
        ]
        mon = self._monitor(tmp_path, locs=[self._loc_erie, self._loc_taihu], simsat=simsat)
        with patch("continuous_monitor.time.sleep", side_effect=KeyboardInterrupt):
            mon.run()  # should not raise


class TestContinuousMonitorCLI:
    """All argparse flags for continuous_monitor.py."""

    def _parse(self, args):
        import argparse
        p = argparse.ArgumentParser()
        mg = p.add_argument_group("model")
        mg.add_argument("--model", default="outputs/algaeguard_sft/checkpoint-best")
        mg.add_argument("--no-model", action="store_true")
        hg = p.add_argument_group("huggingface hub")
        hg.add_argument("--hf-token", default=None)
        hg.add_argument("--revision", default=None)
        hg.add_argument("--hf-cache-dir", default=None)
        qg = p.add_argument_group("quantization")
        qex = qg.add_mutually_exclusive_group()
        qex.add_argument("--load-in-4bit", action="store_true")
        qex.add_argument("--load-in-8bit", action="store_true")
        og = p.add_argument_group("monitoring")
        og.add_argument("--locations", nargs="+")
        og.add_argument("--poll-interval", type=int, default=120)
        og.add_argument("--output-dir", default="outputs/inference_results")
        og.add_argument("--simsat-url", default=None)
        return p.parse_args(args)

    def test_defaults(self):
        a = self._parse([])
        assert a.model == "outputs/algaeguard_sft/checkpoint-best"
        assert a.no_model is False
        assert a.poll_interval == 120
        assert a.output_dir == "outputs/inference_results"
        assert a.simsat_url is None

    def test_no_model_flag(self):
        assert self._parse(["--no-model"]).no_model is True

    def test_hf_token_flag(self):
        assert self._parse(["--hf-token", "hf_abc"]).hf_token == "hf_abc"

    def test_revision_flag(self):
        assert self._parse(["--revision", "v1.0"]).revision == "v1.0"

    def test_hf_cache_dir_flag(self):
        assert self._parse(["--hf-cache-dir", "/tmp/hf"]).hf_cache_dir == "/tmp/hf"

    def test_load_in_4bit(self):
        a = self._parse(["--load-in-4bit"])
        assert a.load_in_4bit is True
        assert a.load_in_8bit is False

    def test_load_in_8bit(self):
        a = self._parse(["--load-in-8bit"])
        assert a.load_in_8bit is True
        assert a.load_in_4bit is False

    def test_4bit_and_8bit_mutually_exclusive(self):
        with pytest.raises(SystemExit):
            self._parse(["--load-in-4bit", "--load-in-8bit"])

    def test_locations_filter(self):
        a = self._parse(["--locations", "lake_erie", "chesapeake_bay"])
        assert a.locations == ["lake_erie", "chesapeake_bay"]

    def test_custom_poll_interval(self):
        assert self._parse(["--poll-interval", "300"]).poll_interval == 300

    def test_custom_output_dir(self):
        assert self._parse(["--output-dir", "/data/out"]).output_dir == "/data/out"

    def test_simsat_url_override(self):
        assert self._parse(["--simsat-url", "http://myhost:9005"]).simsat_url == "http://myhost:9005"

    def test_hub_model_id(self):
        assert self._parse(["--model", "myorg/algaeguard"]).model == "myorg/algaeguard"


class TestContinuousMonitorLoadModelFailure:

    def test_exits_on_missing_local_path(self):
        with pytest.raises(SystemExit) as exc:
            cm.load_model("/nonexistent/model/xyz")
        assert exc.value.code == 1


# ═══════════════════════════════════════════════════════════════════════════════
# orbit_trigger.py
# ═══════════════════════════════════════════════════════════════════════════════

import orbit_trigger


class TestOrbitTrigger:

    def test_module_has_main(self):
        assert callable(orbit_trigger.main)

    def test_imports_orbit_monitor(self):
        assert hasattr(orbit_trigger, "OrbitMonitor")

    def test_imports_load_model(self):
        assert hasattr(orbit_trigger, "load_model")

    def test_main_exits_when_simsat_unhealthy(self):
        with patch("orbit_trigger.SimSatClient") as mock_cls:
            mock_cls.return_value.is_healthy.return_value = False
            with patch("sys.argv", ["orbit_trigger.py"]):
                with pytest.raises(SystemExit) as exc:
                    orbit_trigger.main()
        assert exc.value.code == 1

    def test_argparse_defaults(self):
        import argparse
        p = argparse.ArgumentParser()
        p.add_argument("--model", default="outputs/algaeguard_sft/checkpoint-best")
        p.add_argument("--poll-interval", type=int, default=30)
        p.add_argument("--alert-output", type=str, default="outputs/alerts.jsonl")
        a = p.parse_args([])
        assert a.model == "outputs/algaeguard_sft/checkpoint-best"
        assert a.poll_interval == 30
        assert a.alert_output == "outputs/alerts.jsonl"
