"""GPU Performance Advisor — transparent diagnostic engine separating measured vs. estimated metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from aksharascan.config import ExecutionMetrics
from aksharascan.gpu.availability import GPUDeviceInfo, get_gpu_info


@dataclass
class AdvisorReport:
    """Structured diagnostic report with strictly separated measured vs. estimated values."""

    backend_analyzed: str
    gpu_info: GPUDeviceInfo
    measured: dict[str, Any] = field(default_factory=dict)
    estimated: dict[str, Any] = field(default_factory=dict)
    bottleneck: str = "unknown"
    recommendations: list[str] = field(default_factory=list)


def analyze_execution(
    metrics: ExecutionMetrics,
    backend_used: str,
    *,
    gpu_info: Optional[GPUDeviceInfo] = None,
    multibyte_ratio: float = 0.0,
) -> AdvisorReport:
    """Analyze a completed run and return actionable GPU/CPU performance diagnostics.

    Strictly distinguishes directly measured timings from analytical estimates.
    """
    info = gpu_info or get_gpu_info()
    measured: dict[str, Any] = {
        "num_bytes": metrics.num_bytes,
        "num_codepoints": metrics.num_codepoints,
        "num_clusters": metrics.num_clusters,
        "total_ms": round(metrics.total_ms, 4),
        "throughput_mb_s": round(metrics.throughput_mb_s, 2),
        "chunk_size": metrics.chunk_size,
        "block_size": metrics.block_size,
    }
    if metrics.h2d_ms is not None:
        measured["h2d_ms"] = round(metrics.h2d_ms, 4)
    if metrics.kernel_ms is not None:
        measured["kernel_ms"] = round(metrics.kernel_ms, 4)
    if metrics.d2h_ms is not None:
        measured["d2h_ms"] = round(metrics.d2h_ms, 4)
    if metrics.kernel_throughput_mb_s is not None:
        measured["kernel_throughput_mb_s"] = round(metrics.kernel_throughput_mb_s, 2)

    estimated: dict[str, Any] = {}
    recs: list[str] = []

    is_gpu_run = backend_used.startswith("gpu_") and metrics.kernel_ms is not None

    if is_gpu_run:
        h2d = metrics.h2d_ms or 0.0
        d2h = metrics.d2h_ms or 0.0
        kern = metrics.kernel_ms or 0.0
        xfer = h2d + d2h
        gpu_active = xfer + kern
        xfer_share = (xfer / gpu_active * 100.0) if gpu_active > 0 else 0.0

        # Analytical shared-memory & grid estimates (clearly labeled as estimates)
        bs = max(1, metrics.block_size)
        cs = max(1, metrics.chunk_size)
        n_chunks = (metrics.num_bytes + cs - 1) // cs if metrics.num_bytes > 0 else 0
        n_blocks = (n_chunks + bs - 1) // bs if n_chunks > 0 else 0
        # 12 bytes/thread shared memory in fused chunk summary (uint64 + int32)
        est_smem_per_block = bs * 12
        est_eff_bw_gb_s = (
            ((metrics.num_bytes + metrics.num_codepoints * 9) / 1e9) / (kern / 1000.0)
            if kern > 0
            else 0.0
        )

        estimated["transfer_share_pct"] = round(xfer_share, 1)
        estimated["estimated_grid_blocks"] = n_blocks
        estimated["estimated_shared_mem_bytes_per_block"] = est_smem_per_block
        estimated["estimated_effective_kernel_bw_gb_s"] = round(est_eff_bw_gb_s, 2)
        estimated["estimated_warp_divergence_risk"] = (
            "Low (uniform ASCII/synchronizing fast-path)"
            if multibyte_ratio < 0.1
            else "Moderate (mixed UTF-8 byte lengths 1–4B per thread)"
        )

        if xfer_share > 60.0:
            bottleneck = "PCIe Host-Device Transfer Overhead"
            recs.append(
                f"Transfer time ({xfer:.2f} ms, {xfer_share:.0f}% of GPU time) dominates kernel time ({kern:.2f} ms). "
                "Batch multiple documents into a single contiguous UTF-8 buffer or route small inputs to CPU via backend='auto'."
            )
            if metrics.extract_ms > kern:
                recs.append(
                    f"Python string materialization took {metrics.extract_ms:.2f} ms. "
                    "Pass return_clusters=False to consume compact byte_offsets / cluster_ids directly."
                )
        elif backend_used == "gpu_naive":
            bottleneck = "Uncoarsened O(N log N) Launch & Global-Memory Bandwidth"
            recs.append(
                "Switch from gpu_naive to gpu_prefix to reduce O(log N) global Hillis-Steele launches "
                "to 5 coarsened shared-memory Blelloch launches."
            )
        elif info.multiprocessor_count and n_blocks < info.multiprocessor_count * 2:
            bottleneck = "GPU Under-Subscription (Insufficient Thread Blocks)"
            recs.append(
                f"Grid launched only {n_blocks} blocks across {info.multiprocessor_count} SMs. "
                f"Reduce chunk_size (currently {cs} B) or increase input/batch size to saturate all SMs."
            )
        else:
            bottleneck = "Memory-Bandwidth Bound (Expected for Linear Streaming Scan)"
            recs.append(
                f"Kernel achieves ~{est_eff_bw_gb_s:.1f} GB/s effective bandwidth. "
                "Sweep chunk_size in {128, 256, 512} and compare custom Blelloch vs. CuPy scan for your GPU architecture."
            )

        if cs < 64 and metrics.num_bytes > 100_000:
            recs.append(
                f"chunk_size={cs} B creates {n_chunks:,} chunks, increasing inter-chunk scan traffic. "
                "Try chunk_size=256 or 512 to increase coarsening and amortize Blelloch scan overhead."
            )
    else:
        # CPU run diagnostics
        extract_share = (
            (metrics.extract_ms / metrics.total_ms * 100.0) if metrics.total_ms > 0 else 0.0
        )
        estimated["python_extract_share_pct"] = round(extract_share, 1)
        estimated["estimated_gpu_ready"] = info.available
        estimated["estimated_recommended_gpu_chunk_bytes"] = 256 if metrics.num_bytes < 10_000_000 else 512

        if extract_share > 50.0:
            bottleneck = "Python Cluster String Materialization"
            recs.append(
                f"Materializing {metrics.num_clusters:,} Python str objects consumed {extract_share:.0f}% "
                f"of total latency ({metrics.extract_ms:.2f} ms). Use return_clusters=False when only "
                "offsets/cluster IDs are needed."
            )
        elif backend_used == "cpu_reference":
            bottleneck = "Python Interpreter Loop Overhead"
            recs.append(
                "Switch from cpu_reference to cpu_optimized_serial / cpu_optimized_parallel (Numba JIT) "
                "or backend='auto' for 20x–100x+ higher CPU throughput."
            )
        elif not info.available:
            bottleneck = "CPU Compute / Memory Bandwidth (No Local CUDA GPU)"
            recs.append(
                "No NVIDIA CUDA GPU detected locally. Use cpu_optimized_parallel for payloads >= 128 KB, "
                "or run notebooks/gpu_benchmark.ipynb on Google Colab / Kaggle for CUDA acceleration."
            )
        else:
            bottleneck = "Below GPU Break-Even (CPU Optimal)"
            recs.append(
                f"Payload ({metrics.num_bytes:,} B) is efficiently handled on CPU without PCIe transfer overhead."
            )

    return AdvisorReport(
        backend_analyzed=backend_used,
        gpu_info=info,
        measured=measured,
        estimated=estimated,
        bottleneck=bottleneck,
        recommendations=recs,
    )

