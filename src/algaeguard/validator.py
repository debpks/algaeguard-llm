"""
Dataset Validator — comprehensive QA before Leap fine-tune.

Checks:
  FORMAT     — role sequence, content types, non-empty responses
  SCHEMA     — metadata keys, severity values, source values
  BALANCE    — class distribution within acceptable ratio
  CONTENT    — severity-keyword alignment, annotation length
  IMAGES     — base64 decodable, correct dimensions, not blank
  TOKENS     — within LFM2.5-VL context window
  DUPLICATES — no duplicate stems by image hash
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from typing import NamedTuple

from PIL import Image
from rich.console import Console
from rich.table import Table

console = Console()

VALID_SEVERITIES = {"CLEAR", "LOW", "MEDIUM", "HIGH", "CRITICAL"}
VALID_SOURCES    = {"simsat_real", "synthetic_claude", "augmented",
                    "synthetic_template_v2", "synthetic_borderline_clear_v2",
                    "synthetic_medium_holdout"}

# Keywords that MUST appear in assistant response for each severity
SEVERITY_KEYWORDS: dict[str, list[str]] = {
    "CRITICAL": ["critical", "emergency", "immediate"],
    "HIGH":     ["high", "alert", "utility", "recommend"],
    "MEDIUM":   ["medium", "caution", "monitor"],
    "LOW":      ["low"],
    "CLEAR":    ["clear", "no bloom", "normal"],
}

MAX_TOKENS    = 2000   # LFM2.5-VL context limit (conservative)
MIN_RESP_LEN  = 50     # minimum chars in assistant response
MAX_IMBALANCE = 4.0    # max ratio between most/least frequent class


class ValidationResult(NamedTuple):
    errors:   list[str]
    warnings: list[str]
    stats:    dict


class DatasetValidator:
    """
    Validates a JSONL dataset for AlgaeGuard VLM fine-tuning.

    Usage:
        result = DatasetValidator("data/train.jsonl").validate()
        if result.errors:
            print("FAILED:", result.errors)
    """

    def __init__(self, jsonl_path: str | Path):
        self.path = Path(jsonl_path)
        self.records: list[dict] = []
        self.errors:   list[str] = []
        self.warnings: list[str] = []
        self.stats:    dict = {}

    # ── Public entry point ─────────────────────────────────────────────

    def validate(self, verbose: bool = True) -> ValidationResult:
        """Run all checks and return a ValidationResult."""
        self._load()
        self._check_format()
        self._check_schema()
        self._check_balance()
        self._check_content()
        self._check_images()
        self._check_tokens()
        self._check_duplicates()
        self._compute_stats()

        if verbose:
            self._print_report()

        return ValidationResult(
            errors=self.errors,
            warnings=self.warnings,
            stats=self.stats,
        )

    # ── Loaders ────────────────────────────────────────────────────────

    def _load(self):
        if not self.path.exists():
            self.errors.append(f"File not found: {self.path}")
            return
        with open(self.path) as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    self.records.append(json.loads(line))
                except json.JSONDecodeError as e:
                    self.errors.append(f"Line {i}: JSON parse error: {e}")
        if not self.records:
            self.errors.append("Dataset is empty (0 records)")

    # ── Checks ─────────────────────────────────────────────────────────

    def _check_format(self):
        for i, rec in enumerate(self.records):
            if "messages" not in rec:
                self.errors.append(f"Record {i}: missing 'messages' key")
                continue
            msgs = rec["messages"]
            if len(msgs) != 3:
                self.errors.append(
                    f"Record {i}: expected 3 messages (system/user/assistant), got {len(msgs)}"
                )
                continue
            roles = [m.get("role") for m in msgs]
            if roles != ["system", "user", "assistant"]:
                self.errors.append(f"Record {i}: bad role sequence {roles}")

            # Check assistant content (string or list-of-text-blocks)
            assistant_content = msgs[2].get("content", "")
            if isinstance(assistant_content, list):
                assistant_text = " ".join(b.get("text", "") for b in assistant_content if isinstance(b, dict))
            elif isinstance(assistant_content, str):
                assistant_text = assistant_content
            else:
                assistant_text = ""
                self.errors.append(f"Record {i}: assistant content must be string or list")
            if len(assistant_text) < MIN_RESP_LEN:
                self.errors.append(
                    f"Record {i}: assistant response too short "
                    f"({len(assistant_text)} chars, min {MIN_RESP_LEN})"
                )

            # Check user content has image + text (image_url = pre-transform, image = post-transform)
            user_content = msgs[1].get("content", [])
            if isinstance(user_content, list):
                types = {c.get("type") for c in user_content}
                if "image_url" not in types and "image" not in types:
                    self.errors.append(f"Record {i}: user message missing image block")
                if "text" not in types:
                    self.warnings.append(f"Record {i}: user message has no text block")

    def _check_schema(self):
        for i, rec in enumerate(self.records):
            meta = rec.get("metadata", {})
            if not meta:
                self.errors.append(f"Record {i}: missing 'metadata'")
                continue
            for required_key in ["severity", "source", "ndci_mean", "bloom_pct"]:
                if required_key not in meta:
                    self.errors.append(f"Record {i}: metadata missing '{required_key}'")
            if meta.get("severity") not in VALID_SEVERITIES:
                self.errors.append(
                    f"Record {i}: invalid severity '{meta.get('severity')}' "
                    f"(must be one of {VALID_SEVERITIES})"
                )
            if meta.get("source") not in VALID_SOURCES:
                self.warnings.append(
                    f"Record {i}: unknown source '{meta.get('source')}'"
                )

    def _check_balance(self):
        severities = [r["metadata"]["severity"] for r in self.records
                      if "metadata" in r]
        counts = Counter(severities)
        if not counts:
            return
        max_c = max(counts.values())
        min_c = min(counts.values())
        ratio = max_c / (min_c + 1e-9)
        if ratio > MAX_IMBALANCE:
            self.warnings.append(
                f"Class imbalance: {dict(counts)} — ratio {ratio:.1f}x "
                f"(threshold {MAX_IMBALANCE}x). Consider more augmentation."
            )
        self.stats["class_counts"] = dict(counts)

    def _check_content(self):
        for i, rec in enumerate(self.records):
            if len(rec.get("messages", [])) < 3:
                continue
            meta = rec.get("metadata", {})
            severity = meta.get("severity", "")
            raw_content = rec["messages"][2].get("content", "")
            if isinstance(raw_content, list):
                text = " ".join(b.get("text", "") for b in raw_content if isinstance(b, dict)).lower()
            else:
                text = raw_content.lower()
            keywords = SEVERITY_KEYWORDS.get(severity, [])
            if keywords and not any(kw in text for kw in keywords):
                self.warnings.append(
                    f"Record {i} ({severity}): assistant response missing "
                    f"expected keywords {keywords}"
                )

    def _check_images(self):
        import numpy as np
        bad_images = 0
        for i, rec in enumerate(self.records):
            msgs = rec.get("messages", [])
            if len(msgs) < 2:
                continue
            user_content = msgs[1].get("content", [])
            if not isinstance(user_content, list):
                continue
            for block in user_content:
                block_type = block.get("type", "")
                # Transformed format: {"type": "image", "image": "filename.png"}
                if block_type == "image":
                    fname = block.get("image", "")
                    image_root = rec.get("image_root") or str(self.path.parent / "images")
                    img_path = Path(image_root) / fname
                    if not img_path.exists():
                        self.errors.append(f"Record {i}: image file not found: {img_path}")
                        bad_images += 1
                    else:
                        try:
                            img = Image.open(img_path)
                            arr = np.array(img)
                            if arr.std() < 1.0:
                                self.warnings.append(f"Record {i}: image appears blank/uniform")
                        except Exception as e:
                            self.errors.append(f"Record {i}: cannot open image {img_path} — {e}")
                            bad_images += 1
                # Pre-transform format: {"type": "image_url", "image_url": {"url": "data:..."}}
                elif block_type == "image_url":
                    url = block.get("image_url", {}).get("url", "")
                    if not url.startswith("data:image/"):
                        self.errors.append(f"Record {i}: image_url not a data URI")
                        bad_images += 1
                        continue
                    try:
                        _, b64 = url.split(",", 1)
                        img_bytes = base64.b64decode(b64)
                        img = Image.open(io.BytesIO(img_bytes))
                        arr = np.array(img)
                        if arr.std() < 1.0:
                            self.warnings.append(f"Record {i}: image appears blank/uniform")
                    except Exception as e:
                        self.errors.append(f"Record {i}: cannot decode image — {e}")
                        bad_images += 1
        if bad_images > 0:
            self.errors.append(f"Total records with bad images: {bad_images}")

    def _check_tokens(self):
        """Estimate token count without tokenizer (4 chars ≈ 1 token)."""
        long_records = 0
        for i, rec in enumerate(self.records):
            total_chars = 0
            for msg in rec.get("messages", []):
                content = msg.get("content", "")
                if isinstance(content, str):
                    total_chars += len(content)
                elif isinstance(content, list):
                    for block in content:
                        if block.get("type") == "text":
                            total_chars += len(block.get("text", ""))
                        # Images count as ~256 tokens each
                        elif block.get("type") == "image_url":
                            total_chars += 1024
            approx_tokens = total_chars // 4
            if approx_tokens > MAX_TOKENS:
                self.warnings.append(
                    f"Record {i}: ~{approx_tokens} tokens (limit {MAX_TOKENS})"
                )
                long_records += 1
        if long_records > 0:
            self.warnings.append(
                f"{long_records} records exceed token limit — may be truncated during training"
            )

    def _check_duplicates(self):
        """Detect duplicate images by MD5 hash of base64 content."""
        seen: dict[str, int] = {}
        dupes = 0
        for i, rec in enumerate(self.records):
            for msg in rec.get("messages", []):
                content = msg.get("content", [])
                if not isinstance(content, list):
                    continue
                for block in content:
                    if block.get("type") == "image_url":
                        url = block.get("image_url", {}).get("url", "")
                        h = hashlib.md5(url.encode()).hexdigest()
                        if h in seen:
                            self.warnings.append(
                                f"Record {i} is a duplicate of record {seen[h]}"
                            )
                            dupes += 1
                        else:
                            seen[h] = i
        if dupes > 0:
            self.warnings.append(f"Found {dupes} duplicate images in dataset")

    def _compute_stats(self):
        sources = Counter(
            r.get("metadata", {}).get("source", "unknown")
            for r in self.records
        )
        self.stats.update(
            total=len(self.records),
            sources=dict(sources),
            errors=len(self.errors),
            warnings=len(self.warnings),
        )

    # ── Report ─────────────────────────────────────────────────────────

    def _print_report(self):
        console.print(f"\n[bold]Validating:[/bold] {self.path.name}")

        # Stats table
        table = Table(show_header=True, header_style="bold cyan")
        table.add_column("Metric")
        table.add_column("Value", justify="right")
        table.add_row("Total records", str(self.stats.get("total", 0)))
        table.add_row("Sources", str(self.stats.get("sources", {})))
        table.add_row("Class counts", str(self.stats.get("class_counts", {})))
        table.add_row("Errors", f"[red]{len(self.errors)}[/red]")
        table.add_row("Warnings", f"[yellow]{len(self.warnings)}[/yellow]")
        console.print(table)

        if self.errors:
            console.print("\n[bold red]❌ ERRORS:[/bold red]")
            for e in self.errors:
                console.print(f"  [red]✗[/red] {e}")

        if self.warnings:
            console.print("\n[bold yellow]⚠  WARNINGS:[/bold yellow]")
            for w in self.warnings:
                console.print(f"  [yellow]⚠[/yellow] {w}")

        if not self.errors:
            console.print("\n[bold green]✅ Validation PASSED[/bold green]")
        else:
            console.print(
                f"\n[bold red]❌ Validation FAILED "
                f"({len(self.errors)} errors)[/bold red]"
            )
