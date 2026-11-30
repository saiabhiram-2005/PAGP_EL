"""Smoke tests for benchmark datasets, runner, CSV/JSON reports, and adaptive advisor."""

from __future__ import annotations

import json
from pathlib import Path

from aksharascan.benchmark.datasets import DISTRIBUTIONS, generate_dataset_bytes
from aksharascan.benchmark.reports import export_benchmark_reports
from aksharascan.benchmark.runner import run_benchmark_suite
from aksharascan.runtime.adaptive import select_backend
import numpy as np


def test_all_9_dataset_distributions_valid_utf8() -> None:
    for dist in DISTRIBUTIONS:
        raw = generate_dataset_bytes(dist, 4096)
        assert 3900 <= len(raw) <= 4096
        # Must be valid UTF-8 (no truncated trailing multi-byte sequence)
        decoded = raw.decode("utf-8", errors="strict")
        assert len(decoded) > 0


def test_benchmark_runner_and_report_export(tmp_path: Path) -> None:
    suite = run_benchmark_suite(
        sizes=("1KB", "10KB"),
        distributions=("pure_ascii", "pure_kannada"),
        mode="indic_akshara",
        backends=("cpu_reference", "cpu_optimized_serial", "cpu_optimized_parallel"),
        include_external=True,
        warmup=1,
        repeats=3,
    )
    assert len(suite.rows) >= 12
    json_path, csv_path = export_benchmark_reports(suite, tmp_path, prefix="smoke")
    assert json_path.exists() and csv_path.exists()
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert "environment" in parsed and "results" in parsed
    assert len(parsed["results"]) == len(suite.rows)


def test_adaptive_selection_thresholds() -> None:
    small = np.frombuffer(b"hello world", dtype=np.uint8)
    dec_small = select_backend(small, requested="auto")
    assert dec_small.selected_backend == "cpu_optimized_serial"

    # 1 MB exceeds both analytical default and calibrated Apple M5 serial/parallel break-even
    large = np.frombuffer(b"a" * 1_000_000, dtype=np.uint8)
    dec_large = select_backend(large, requested="auto")
    assert dec_large.selected_backend in ("cpu_optimized_parallel", "gpu_prefix")
