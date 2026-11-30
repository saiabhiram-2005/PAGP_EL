"""Reproducible CSV and JSON benchmark report exporters."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from aksharascan.benchmark.metrics import BenchmarkSuiteResult


def suite_to_json(suite: BenchmarkSuiteResult) -> str:
    payload = {
        "timestamp_iso": suite.timestamp_iso,
        "environment": suite.environment,
        "results": [r.to_dict() for r in suite.rows],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def suite_to_csv(suite: BenchmarkSuiteResult) -> str:
    if not suite.rows:
        return ""
    buf = io.StringIO()
    first = suite.rows[0].to_dict()
    fieldnames = list(first.keys())
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in suite.rows:
        writer.writerow(row.to_dict())
    return buf.getvalue()


def export_benchmark_reports(
    suite: BenchmarkSuiteResult,
    output_dir: str | Path,
    *,
    prefix: str = "benchmark_report",
) -> tuple[Path, Path]:
    """Save both `<prefix>.json` and `<prefix>.csv` to `output_dir`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"{prefix}.json"
    csv_path = out / f"{prefix}.csv"
    json_path.write_text(suite_to_json(suite), encoding="utf-8")
    csv_path.write_text(suite_to_csv(suite), encoding="utf-8")
    return json_path, csv_path

