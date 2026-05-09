"""Tests for dataset builder and stratified splitting."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from algaeguard.dataset_builder import (
    build_chat_record,
    print_split_stats,
    stratified_split,
)


def make_dummy_records(n: int = 100) -> list[dict]:
    """Generate n dummy records evenly distributed across severity classes."""
    severities = ["CLEAR", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
    records = []
    for i in range(n):
        sev = severities[i % len(severities)]
        records.append({
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                    {"type": "text", "text": "analyze"},
                ]},
                {"role": "assistant", "content": f"Assessment for {sev}"},
            ],
            "metadata": {
                "severity":  sev,
                "source":    "simsat_real",
                "ndci_mean": 0.1 * (i % 5),
                "ndci_max":  0.2,
                "bloom_pct": 10.0,
            },
        })
    return records


class TestStratifiedSplit:
    def test_split_ratios(self):
        records = make_dummy_records(100)
        train, eval_, holdout = stratified_split(records, 0.8, 0.1, seed=42)
        total = len(train) + len(eval_) + len(holdout)
        assert total == 100
        # Train should be roughly 80%
        assert 70 <= len(train) <= 90

    def test_no_data_leakage(self):
        """Each record should appear in exactly one split (no overlap)."""
        records = make_dummy_records(50)
        # Add unique ids for deduplication checking
        for i, r in enumerate(records):
            r["_test_id"] = i
        train, eval_, holdout = stratified_split(records, 0.8, 0.1)
        train_ids   = {r["_test_id"] for r in train}
        eval_ids    = {r["_test_id"] for r in eval_}
        holdout_ids = {r["_test_id"] for r in holdout}
        # No overlap between splits
        assert len(train_ids & eval_ids) == 0
        assert len(train_ids & holdout_ids) == 0
        assert len(eval_ids & holdout_ids) == 0

    def test_real_only_eval(self):
        """With real_only_eval=True, eval/holdout contain only simsat_real."""
        records = make_dummy_records(80)
        # Mark half as synthetic
        for i in range(40):
            records[i]["metadata"]["source"] = "synthetic_claude"
        train, eval_, holdout = stratified_split(records, real_only_eval=True)
        for r in eval_ + holdout:
            assert r["metadata"]["source"] == "simsat_real"


class TestBuildChatRecord:
    def test_structure(self):
        rec = build_chat_record(
            image_b64="abc123",
            location="lake_erie",
            timestamp="2023-07-14",
            ndci_mean=0.21,
            ndci_max=0.34,
            bloom_pct=28.4,
            severity="HIGH",
            annotation="Alert: high bloom detected.",
        )
        assert "messages" in rec
        assert "metadata" in rec
        assert len(rec["messages"]) == 3
        assert rec["messages"][0]["role"] == "system"
        assert rec["messages"][1]["role"] == "user"
        assert rec["messages"][2]["role"] == "assistant"

    def test_image_in_user_content(self):
        rec = build_chat_record(
            image_b64="abc",
            location="lake_taihu",
            timestamp="2022-08-01",
            ndci_mean=0.05,
            ndci_max=0.10,
            bloom_pct=2.0,
            severity="LOW",
            annotation="Low bloom. Monitor.",
        )
        user_content = rec["messages"][1]["content"]
        types = {block["type"] for block in user_content}
        assert "image_url" in types
        assert "text" in types

    def test_metadata_fields(self):
        rec = build_chat_record(
            image_b64="img",
            location="chesapeake_bay",
            timestamp="2023-06-20",
            ndci_mean=-0.02,
            ndci_max=0.03,
            bloom_pct=0.2,
            severity="CLEAR",
            annotation="Clear. No action.",
            source="synthetic_claude",
        )
        meta = rec["metadata"]
        assert meta["severity"] == "CLEAR"
        assert meta["source"] == "synthetic_claude"
        assert meta["location"] == "chesapeake_bay"
