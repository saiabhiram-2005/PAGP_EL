"""Workload-aware adaptive CPU/GPU backend selector.

Makes transparent, data-backed decisions based on:
- Actual CUDA availability (never assumes a GPU exists).
- Input byte length and batch size.
- Fast strided script-complexity / non-ASCII density sampling.
- Calibrated throughput/overhead parameters (loaded from `data/calibration.json`
  when available, or conservative analytical defaults otherwise).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from aksharascan.config import BackendDecision, BackendType
from aksharascan.gpu.availability import cuda_available

DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "calibration.json"


@dataclass(frozen=True)
class CalibrationProfile:
    """Performance model parameters (either measured via calibration or analytical defaults)."""

    source: str = "analytical_default"
    cpu_serial_mb_s: float = 220.0
    cpu_parallel_mb_s: float = 950.0
    cpu_parallel_overhead_ms: float = 0.25
    gpu_launch_overhead_ms: float = 0.35
    gpu_pcie_gb_s: float = 10.0  # Effective H2D + D2H combined bandwidth
    gpu_kernel_gb_s: float = 12.0  # Effective end-to-end kernel byte throughput
    cpu_parallel_threshold_bytes: int = 131_072  # 128 KB
    gpu_break_even_bytes: int = 1_048_576  # 1 MB default before calibration


def load_calibration(path: Path = DEFAULT_CALIBRATION_PATH) -> CalibrationProfile:
    """Load persisted calibration profile if present; otherwise return defaults."""
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return CalibrationProfile(
                source=str(data.get("source", str(path))),
                cpu_serial_mb_s=float(data.get("cpu_serial_mb_s", 220.0)),
                cpu_parallel_mb_s=float(data.get("cpu_parallel_mb_s", 950.0)),
                cpu_parallel_overhead_ms=float(data.get("cpu_parallel_overhead_ms", 0.25)),
                gpu_launch_overhead_ms=float(data.get("gpu_launch_overhead_ms", 0.35)),
                gpu_pcie_gb_s=float(data.get("gpu_pcie_gb_s", 10.0)),
                gpu_kernel_gb_s=float(data.get("gpu_kernel_gb_s", 12.0)),
                cpu_parallel_threshold_bytes=int(data.get("cpu_parallel_threshold_bytes", 131_072)),
                gpu_break_even_bytes=int(data.get("gpu_break_even_bytes", 1_048_576)),
            )
        except Exception:
            pass
    return CalibrationProfile()


def estimate_multibyte_ratio(utf8: np.ndarray, max_samples: int = 4096) -> float:
    """O(1) strided estimate of non-ASCII / Indic byte density in [0.0, 1.0]."""
    n = int(utf8.shape[0])
    if n == 0:
        return 0.0
    stride = max(1, n // max_samples)
    sample = utf8[::stride]
    return float(np.mean(sample >= 0x80))


def select_backend(
    utf8: np.ndarray,
    *,
    requested: BackendType | str = BackendType.AUTO,
    batch_size: int = 1,
    allow_fallback: bool = False,
    explain: bool = False,
    calibration: Optional[CalibrationProfile] = None,
) -> BackendDecision:
    """Select an execution backend and return a transparent `BackendDecision`."""
    req = BackendType(requested) if isinstance(requested, str) else requested
    cal = calibration or load_calibration()
    n_bytes = int(utf8.shape[0])
    has_gpu = cuda_available()
    multibyte_ratio = estimate_multibyte_ratio(utf8)

    # Analytical cost estimates (ms)
    # Multi-byte UTF-8 (Kannada = 3 bytes/cp) has fewer code points per MB than ASCII,
    # slightly adjusting per-byte CPU work while GPU transfer scales linearly with bytes.
    complexity_factor = 1.0 + 0.15 * multibyte_ratio
    est_cpu_serial_ms = (n_bytes / 1e6) / max(1e-6, cal.cpu_serial_mb_s / complexity_factor) * 1000.0
    est_cpu_par_ms = (
        cal.cpu_parallel_overhead_ms
        + (n_bytes / 1e6) / max(1e-6, cal.cpu_parallel_mb_s / complexity_factor) * 1000.0
    )
    est_cpu_best_ms = min(est_cpu_serial_ms, est_cpu_par_ms)

    # GPU estimates: raw UTF-8 H2D + compact outputs D2H + kernel + launch
    # Outputs transferred D2H: ~5 bytes/cp (boundary u8 + cluster_id i32) + offsets
    approx_cps = n_bytes / (1.0 + 2.0 * multibyte_ratio)
    d2h_bytes = approx_cps * 9.0
    est_h2d_ms = (n_bytes / 1e9) / max(1e-6, cal.gpu_pcie_gb_s) * 1000.0
    est_d2h_ms = (d2h_bytes / 1e9) / max(1e-6, cal.gpu_pcie_gb_s) * 1000.0
    est_kernel_ms = (n_bytes / 1e9) / max(1e-6, cal.gpu_kernel_gb_s) * 1000.0
    est_gpu_total_ms = cal.gpu_launch_overhead_ms + est_h2d_ms + est_kernel_ms + est_d2h_ms

    # Explain mode requires rule-trace extraction (supported by cpu_reference)
    if explain:
        return BackendDecision(
            requested_backend=req.value,
            selected_backend="cpu_reference",
            gpu_available=has_gpu,
            reason="Explain mode (per-code-point rule provenance) requires cpu_reference trace.",
            num_bytes=n_bytes,
            batch_size=batch_size,
            indic_ratio_estimate=multibyte_ratio,
            break_even_bytes=cal.gpu_break_even_bytes,
            estimated_cpu_ms=est_cpu_best_ms,
            estimated_gpu_total_ms=est_gpu_total_ms if has_gpu else None,
            estimated_h2d_ms=est_h2d_ms if has_gpu else None,
            fallback_occurred=(req not in (BackendType.AUTO, BackendType.CPU, BackendType.CPU_REFERENCE)),
        )

    # Explicit non-auto CPU selections
    if req in (
        BackendType.CPU_REFERENCE,
        BackendType.CPU_OPTIMIZED_SERIAL,
        BackendType.CPU_OPTIMIZED_PARALLEL,
    ):
        return BackendDecision(
            requested_backend=req.value,
            selected_backend=req.value,
            gpu_available=has_gpu,
            reason=f"Explicitly requested backend '{req.value}'.",
            num_bytes=n_bytes,
            batch_size=batch_size,
            indic_ratio_estimate=multibyte_ratio,
            break_even_bytes=cal.gpu_break_even_bytes,
            estimated_cpu_ms=est_cpu_best_ms,
            estimated_gpu_total_ms=est_gpu_total_ms if has_gpu else None,
            estimated_h2d_ms=est_h2d_ms if has_gpu else None,
        )

    if req in (BackendType.CPU, BackendType.CPU_OPTIMIZED):
        if n_bytes >= cal.cpu_parallel_threshold_bytes and est_cpu_par_ms < est_cpu_serial_ms:
            chosen = "cpu_optimized_parallel"
            reason = (
                f"Input ({n_bytes:,} B >= {cal.cpu_parallel_threshold_bytes:,} B threshold) "
                f"favors multi-core parallel-prefix CPU ({est_cpu_par_ms:.2f} ms vs {est_cpu_serial_ms:.2f} ms serial)."
            )
        else:
            chosen = "cpu_optimized_serial"
            reason = (
                f"Input ({n_bytes:,} B < {cal.cpu_parallel_threshold_bytes:,} B parallel threshold) "
                f"avoids thread-pool wake-up overhead using fused JIT serial CPU."
            )
        return BackendDecision(
            requested_backend=req.value,
            selected_backend=chosen,
            gpu_available=has_gpu,
            reason=reason,
            num_bytes=n_bytes,
            batch_size=batch_size,
            indic_ratio_estimate=multibyte_ratio,
            break_even_bytes=cal.gpu_break_even_bytes,
            estimated_cpu_ms=est_cpu_best_ms,
            estimated_gpu_total_ms=est_gpu_total_ms if has_gpu else None,
            estimated_h2d_ms=est_h2d_ms if has_gpu else None,
        )

    # Explicit GPU requests
    if req in (BackendType.GPU, BackendType.GPU_NAIVE, BackendType.GPU_PREFIX):
        target_gpu = "gpu_naive" if req == BackendType.GPU_NAIVE else "gpu_prefix"
        if has_gpu:
            return BackendDecision(
                requested_backend=req.value,
                selected_backend=target_gpu,
                gpu_available=True,
                reason=f"Explicitly requested CUDA backend '{target_gpu}' on active GPU.",
                num_bytes=n_bytes,
                batch_size=batch_size,
                indic_ratio_estimate=multibyte_ratio,
                break_even_bytes=cal.gpu_break_even_bytes,
                estimated_cpu_ms=est_cpu_best_ms,
                estimated_gpu_total_ms=est_gpu_total_ms,
                estimated_h2d_ms=est_h2d_ms,
            )
        if allow_fallback:
            chosen = (
                "cpu_optimized_parallel"
                if n_bytes >= cal.cpu_parallel_threshold_bytes
                else "cpu_optimized_serial"
            )
            return BackendDecision(
                requested_backend=req.value,
                selected_backend=chosen,
                gpu_available=False,
                reason=(
                    f"CUDA GPU unavailable; explicit allow_fallback=True routed execution to '{chosen}'."
                ),
                num_bytes=n_bytes,
                batch_size=batch_size,
                indic_ratio_estimate=multibyte_ratio,
                break_even_bytes=cal.gpu_break_even_bytes,
                estimated_cpu_ms=est_cpu_best_ms,
                estimated_gpu_total_ms=None,
                estimated_h2d_ms=None,
                fallback_occurred=True,
            )
        # Keep requested target so dispatcher raises GPUNotAvailableError transparently
        return BackendDecision(
            requested_backend=req.value,
            selected_backend=target_gpu,
            gpu_available=False,
            reason="CUDA GPU requested without allow_fallback=True and no GPU is available.",
            num_bytes=n_bytes,
            batch_size=batch_size,
            indic_ratio_estimate=multibyte_ratio,
            break_even_bytes=cal.gpu_break_even_bytes,
            estimated_cpu_ms=est_cpu_best_ms,
            estimated_gpu_total_ms=None,
            estimated_h2d_ms=None,
        )

    # AUTO adaptive dispatch
    if has_gpu and n_bytes >= cal.gpu_break_even_bytes and est_gpu_total_ms < est_cpu_best_ms:
        return BackendDecision(
            requested_backend="auto",
            selected_backend="gpu_prefix",
            gpu_available=True,
            reason=(
                f"CUDA GPU available and workload ({n_bytes:,} B, batch={batch_size}) exceeds "
                f"break-even ({cal.gpu_break_even_bytes:,} B); estimated GPU {est_gpu_total_ms:.2f} ms "
                f"< CPU {est_cpu_best_ms:.2f} ms."
            ),
            num_bytes=n_bytes,
            batch_size=batch_size,
            indic_ratio_estimate=multibyte_ratio,
            break_even_bytes=cal.gpu_break_even_bytes,
            estimated_cpu_ms=est_cpu_best_ms,
            estimated_gpu_total_ms=est_gpu_total_ms,
            estimated_h2d_ms=est_h2d_ms,
        )

    if n_bytes >= cal.cpu_parallel_threshold_bytes and est_cpu_par_ms < est_cpu_serial_ms:
        chosen = "cpu_optimized_parallel"
        gpu_note = (
            f"below GPU break-even ({cal.gpu_break_even_bytes:,} B)"
            if has_gpu
            else "no CUDA GPU detected"
        )
        reason = (
            f"Selected multi-core parallel-prefix CPU ({gpu_note}; "
            f"{n_bytes:,} B >= {cal.cpu_parallel_threshold_bytes:,} B parallel threshold)."
        )
    else:
        chosen = "cpu_optimized_serial"
        gpu_note = (
            f"below GPU break-even ({cal.gpu_break_even_bytes:,} B)"
            if has_gpu
            else "no CUDA GPU detected"
        )
        reason = (
            f"Selected fused JIT serial CPU ({gpu_note}; "
            f"small payload {n_bytes:,} B avoids parallel/GPU launch overhead)."
        )

    return BackendDecision(
        requested_backend="auto",
        selected_backend=chosen,
        gpu_available=has_gpu,
        reason=reason,
        num_bytes=n_bytes,
        batch_size=batch_size,
        indic_ratio_estimate=multibyte_ratio,
        break_even_bytes=cal.gpu_break_even_bytes,
        estimated_cpu_ms=est_cpu_best_ms,
        estimated_gpu_total_ms=est_gpu_total_ms if has_gpu else None,
        estimated_h2d_ms=est_h2d_ms if has_gpu else None,
    )

