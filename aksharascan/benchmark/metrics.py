"""Hardware metadata collection and statistical benchmark aggregation."""

from __future__ import annotations

import platform
import statistics
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Optional

import numba
import numpy as np
import psutil

from aksharascan.gpu.availability import get_gpu_info
from aksharascan.unicode.icu_bridge import icu_info


def collect_hardware_environment() -> dict[str, Any]:
    """Capture a complete, honest hardware and software environment snapshot."""
    cpu_brand = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL
            ).strip()
            if out:
                cpu_brand = out
        except Exception:
            pass
    elif platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        cpu_brand = line.split(":", 1)[1].strip()
                        break
        except Exception:
            pass

    gpu = get_gpu_info()
    sz_ver: Optional[str] = None
    try:
        import stringzilla as sz  # type: ignore

        sz_ver = getattr(sz, "__version__", "installed")
    except Exception:
        pass

    regex_ver: Optional[str] = None
    try:
        import regex  # type: ignore

        regex_ver = getattr(regex, "__version__", "installed")
    except Exception:
        pass

    return {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu_brand": cpu_brand,
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "numba_version": numba.__version__,
        "stringzilla_version": sz_ver,
        "regex_version": regex_ver,
        "icu": icu_info(),
        "gpu": gpu.to_dict(),
    }


@dataclass
class BenchmarkRow:
    """One aggregated benchmark measurement (median + variability over repeated runs)."""

    distribution: str
    size_label: str
    num_bytes: int
    num_codepoints: int
    num_clusters: int
    mode: str
    script_profile: Optional[str]
    backend: str
    chunk_size: int
    block_size: int
    warmup: int
    repeats: int
    return_clusters: bool
    work_scope: str  # Explicitly states exact work performed for fairness
    median_total_ms: float
    iqr_total_ms: float
    min_total_ms: float
    max_total_ms: float
    throughput_mb_s: float
    median_kernel_ms: Optional[float] = None
    median_h2d_ms: Optional[float] = None
    median_d2h_ms: Optional[float] = None
    median_gpu_processing_ms: Optional[float] = None
    kernel_throughput_mb_s: Optional[float] = None
    speedup_vs_cpu_ref: Optional[float] = None
    speedup_vs_cpu_opt_serial: Optional[float] = None
    kernel_speedup_vs_cpu_opt_serial: Optional[float] = None
    gpu_proc_speedup_vs_cpu_opt_serial: Optional[float] = None
    memory_bytes: int = 0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "distribution": self.distribution,
            "size_label": self.size_label,
            "num_bytes": self.num_bytes,
            "num_codepoints": self.num_codepoints,
            "num_clusters": self.num_clusters,
            "mode": self.mode,
            "script_profile": self.script_profile or "",
            "backend": self.backend,
            "chunk_size": self.chunk_size,
            "block_size": self.block_size,
            "warmup": self.warmup,
            "repeats": self.repeats,
            "return_clusters": self.return_clusters,
            "work_scope": self.work_scope,
            "median_total_ms": round(self.median_total_ms, 4),
            "iqr_total_ms": round(self.iqr_total_ms, 4),
            "min_total_ms": round(self.min_total_ms, 4),
            "max_total_ms": round(self.max_total_ms, 4),
            "throughput_mb_s": round(self.throughput_mb_s, 2),
            "median_kernel_ms": round(self.median_kernel_ms, 4) if self.median_kernel_ms is not None else None,
            "median_h2d_ms": round(self.median_h2d_ms, 4) if self.median_h2d_ms is not None else None,
            "median_d2h_ms": round(self.median_d2h_ms, 4) if self.median_d2h_ms is not None else None,
            "median_gpu_processing_ms": (
                round(self.median_gpu_processing_ms, 4)
                if self.median_gpu_processing_ms is not None
                else None
            ),
            "kernel_throughput_mb_s": (
                round(self.kernel_throughput_mb_s, 2) if self.kernel_throughput_mb_s is not None else None
            ),
            "speedup_vs_cpu_ref": round(self.speedup_vs_cpu_ref, 3) if self.speedup_vs_cpu_ref is not None else None,
            "speedup_vs_cpu_opt_serial": (
                round(self.speedup_vs_cpu_opt_serial, 3)
                if self.speedup_vs_cpu_opt_serial is not None
                else None
            ),
            "kernel_speedup_vs_cpu_opt_serial": (
                round(self.kernel_speedup_vs_cpu_opt_serial, 3)
                if self.kernel_speedup_vs_cpu_opt_serial is not None
                else None
            ),
            "gpu_proc_speedup_vs_cpu_opt_serial": (
                round(self.gpu_proc_speedup_vs_cpu_opt_serial, 3)
                if self.gpu_proc_speedup_vs_cpu_opt_serial is not None
                else None
            ),
            "memory_bytes": self.memory_bytes,
            "notes": self.notes,
        }


@dataclass
class BenchmarkSuiteResult:
    """Complete reproducible benchmark suite output."""

    timestamp_iso: str
    environment: dict[str, Any]
    rows: list[BenchmarkRow] = field(default_factory=list)


def summarize_samples(samples_ms: list[float]) -> tuple[float, float, float, float]:
    """Return `(median, iqr, min, max)` in milliseconds."""
    if not samples_ms:
        return 0.0, 0.0, 0.0, 0.0
    ordered = sorted(samples_ms)
    med = float(statistics.median(ordered))
    if len(ordered) >= 4:
        q = statistics.quantiles(ordered, n=4)
        iqr = float(q[2] - q[0])
    else:
        iqr = float(ordered[-1] - ordered[0])
    return med, iqr, float(ordered[0]), float(ordered[-1])

