"""Reproducible benchmark runner comparing AksharaScan backends and external baselines.

Follows strict measurement hygiene:
- Explicit warm-up iterations before timing.
- Repeated trials reporting median and IQR.
- Never compares GPU kernel-only times against CPU end-to-end times; separates
  end-to-end speedup, GPU processing speedup, and kernel-only speedup cleanly.
- Skips CUDA backends honestly when CUDA is unavailable.
"""

from __future__ import annotations

import datetime
import time
from typing import Iterable, Optional

import numpy as np

from aksharascan.benchmark.datasets import SIZE_TIERS, generate_dataset_bytes
from aksharascan.benchmark.metrics import (
    BenchmarkRow,
    BenchmarkSuiteResult,
    collect_hardware_environment,
    summarize_samples,
)
from aksharascan.gpu.availability import cuda_available
from aksharascan.runtime.dispatcher import dispatch_segmentation
from aksharascan.unicode.icu_bridge import icu_available, segment_with_icu


def _benchmark_external_stringzilla(
    raw: bytes,
    *,
    warmup: int,
    repeats: int,
) -> tuple[list[float], int]:
    import stringzilla as sz  # type: ignore

    text_str = sz.Str(raw)
    for _ in range(warmup):
        _ = sum(1 for _ in sz.utf8_graphemes(text_str))

    samples: list[float] = []
    n_clusters = 0
    for _ in range(repeats):
        t0 = time.perf_counter()
        n_clusters = sum(1 for _ in sz.utf8_graphemes(text_str))
        t1 = time.perf_counter()
        samples.append((t1 - t0) * 1000.0)
    return samples, n_clusters


def _benchmark_external_icu(
    raw: bytes,
    *,
    warmup: int,
    repeats: int,
) -> tuple[list[float], int]:
    text = raw.decode("utf-8", errors="replace")
    for _ in range(warmup):
        _ = segment_with_icu(text)

    samples: list[float] = []
    n_clusters = 0
    for _ in range(repeats):
        t0 = time.perf_counter()
        clusters = segment_with_icu(text)
        t1 = time.perf_counter()
        n_clusters = len(clusters)
        samples.append((t1 - t0) * 1000.0)
    return samples, n_clusters


def _benchmark_external_regex(
    raw: bytes,
    *,
    warmup: int,
    repeats: int,
) -> tuple[list[float], int]:
    import regex  # type: ignore

    pat = regex.compile(r"\X")
    text = raw.decode("utf-8", errors="replace")
    for _ in range(warmup):
        _ = pat.findall(text)

    samples: list[float] = []
    n_clusters = 0
    for _ in range(repeats):
        t0 = time.perf_counter()
        n_clusters = len(pat.findall(text))
        t1 = time.perf_counter()
        samples.append((t1 - t0) * 1000.0)
    return samples, n_clusters


def run_benchmark_suite(
    *,
    sizes: Iterable[str] = ("1KB", "10KB", "100KB", "1MB"),
    distributions: Iterable[str] = ("pure_ascii", "pure_kannada", "kannada_conjuncts", "adversarial"),
    mode: str = "indic_akshara",
    script_profile: str = "kannada",
    backends: Optional[Iterable[str]] = None,
    include_external: bool = True,
    chunk_size_cpu: int = 4096,
    chunk_size_gpu: int = 256,
    block_size_gpu: int = 256,
    warmup: int = 2,
    repeats: int = 5,
    return_clusters: bool = False,
    max_cpu_ref_bytes: int = 1_048_576,
) -> BenchmarkSuiteResult:
    """Run controlled benchmarks across datasets, sizes, and available backends."""
    env = collect_hardware_environment()
    has_gpu = cuda_available()

    if backends is None:
        active_backends = [
            "cpu_reference",
            "cpu_optimized_serial",
            "cpu_optimized_parallel",
        ]
        if has_gpu:
            active_backends.extend(["gpu_naive", "gpu_prefix"])
    else:
        active_backends = list(backends)

    rows: list[BenchmarkRow] = []

    for dist in distributions:
        for size_label in sizes:
            target_bytes = SIZE_TIERS[size_label]
            raw = generate_dataset_bytes(dist, target_bytes)
            utf8_arr = np.frombuffer(raw, dtype=np.uint8)
            n_bytes = len(raw)

            cpu_ref_med: Optional[float] = None
            cpu_opt_ser_med: Optional[float] = None
            group_rows: list[BenchmarkRow] = []
            ref_cps = 0
            ref_clusters = 0

            for backend in active_backends:
                if backend.startswith("gpu_") and not has_gpu:
                    continue
                if backend == "cpu_reference" and n_bytes > max_cpu_ref_bytes:
                    continue
                if backend == "gpu_naive" and n_bytes > 10_485_760:
                    continue

                cs = chunk_size_gpu if backend.startswith("gpu_") else chunk_size_cpu
                # Warm-up
                for _ in range(warmup):
                    res_w = dispatch_segmentation(
                        utf8_arr,
                        mode=mode,
                        script_profile=script_profile,
                        backend=backend,
                        chunk_size=cs,
                        block_size=block_size_gpu,
                        return_clusters=return_clusters,
                        return_metrics=True,
                    )
                    ref_cps = res_w.num_codepoints
                    ref_clusters = res_w.num_clusters

                total_samples: list[float] = []
                kernel_samples: list[float] = []
                h2d_samples: list[float] = []
                d2h_samples: list[float] = []
                gpu_proc_samples: list[float] = []
                mem_bytes = 0

                for _ in range(repeats):
                    t0 = time.perf_counter()
                    res = dispatch_segmentation(
                        utf8_arr,
                        mode=mode,
                        script_profile=script_profile,
                        backend=backend,
                        chunk_size=cs,
                        block_size=block_size_gpu,
                        return_clusters=return_clusters,
                        return_metrics=True,
                    )
                    t1 = time.perf_counter()
                    total_samples.append((t1 - t0) * 1000.0)
                    if res.metrics is not None:
                        mem_bytes = res.metrics.memory_bytes_allocated
                        if res.metrics.kernel_ms is not None:
                            kernel_samples.append(res.metrics.kernel_ms)
                        if res.metrics.h2d_ms is not None:
                            h2d_samples.append(res.metrics.h2d_ms)
                        if res.metrics.d2h_ms is not None:
                            d2h_samples.append(res.metrics.d2h_ms)
                        if (
                            res.metrics.h2d_ms is not None
                            and res.metrics.kernel_ms is not None
                            and res.metrics.d2h_ms is not None
                        ):
                            gpu_proc_samples.append(
                                res.metrics.h2d_ms + res.metrics.kernel_ms + res.metrics.d2h_ms
                            )

                med_tot, iqr_tot, min_tot, max_tot = summarize_samples(total_samples)
                tp_mb_s = (n_bytes / 1e6) / (med_tot / 1000.0) if med_tot > 0 else 0.0

                med_k = summarize_samples(kernel_samples)[0] if kernel_samples else None
                med_h2d = summarize_samples(h2d_samples)[0] if h2d_samples else None
                med_d2h = summarize_samples(d2h_samples)[0] if d2h_samples else None
                med_gpu_proc = summarize_samples(gpu_proc_samples)[0] if gpu_proc_samples else None
                k_tp = (n_bytes / 1e6) / (med_k / 1000.0) if (med_k and med_k > 0) else None

                if backend == "cpu_reference":
                    cpu_ref_med = med_tot
                elif backend == "cpu_optimized_serial":
                    cpu_opt_ser_med = med_tot

                scope = (
                    "Full UTF-8 -> boundary_flags + cluster_ids + byte_offsets + Python list[str]"
                    if return_clusters
                    else "Full UTF-8 -> boundary_flags + cluster_ids + cp_ranges + byte_offsets (zero Python str)"
                )

                group_rows.append(
                    BenchmarkRow(
                        distribution=dist,
                        size_label=size_label,
                        num_bytes=n_bytes,
                        num_codepoints=ref_cps,
                        num_clusters=ref_clusters,
                        mode=mode,
                        script_profile=script_profile if mode == "indic_akshara" else None,
                        backend=backend,
                        chunk_size=cs,
                        block_size=block_size_gpu if backend.startswith("gpu_") else 1,
                        warmup=warmup,
                        repeats=repeats,
                        return_clusters=return_clusters,
                        work_scope=scope,
                        median_total_ms=med_tot,
                        iqr_total_ms=iqr_tot,
                        min_total_ms=min_tot,
                        max_total_ms=max_tot,
                        throughput_mb_s=tp_mb_s,
                        median_kernel_ms=med_k,
                        median_h2d_ms=med_h2d,
                        median_d2h_ms=med_d2h,
                        median_gpu_processing_ms=med_gpu_proc,
                        kernel_throughput_mb_s=k_tp,
                        memory_bytes=mem_bytes,
                    )
                )

            # External native baselines (UAX #29 only — note Kannada conjunct difference clearly!)
            if include_external:
                try:
                    sz_samples, sz_cl = _benchmark_external_stringzilla(
                        raw, warmup=warmup, repeats=repeats
                    )
                    med, iqr, mn, mx = summarize_samples(sz_samples)
                    group_rows.append(
                        BenchmarkRow(
                            distribution=dist,
                            size_label=size_label,
                            num_bytes=n_bytes,
                            num_codepoints=ref_cps,
                            num_clusters=sz_cl,
                            mode="unicode_grapheme",
                            script_profile=None,
                            backend="external_stringzilla",
                            chunk_size=0,
                            block_size=0,
                            warmup=warmup,
                            repeats=repeats,
                            return_clusters=False,
                            work_scope="Lazy C++ NEON UAX-29 count iterator (no offset/ID arrays; splits Kannada conjuncts)",
                            median_total_ms=med,
                            iqr_total_ms=iqr,
                            min_total_ms=mn,
                            max_total_ms=mx,
                            throughput_mb_s=(n_bytes / 1e6) / (med / 1000.0) if med > 0 else 0.0,
                            notes="UAX #29 only (no Kannada akshara mode)",
                        )
                    )
                except Exception:
                    pass

                if icu_available() and n_bytes <= 1_048_576:
                    try:
                        icu_samples, icu_cl = _benchmark_external_icu(
                            raw, warmup=1, repeats=max(3, repeats - 2)
                        )
                        med, iqr, mn, mx = summarize_samples(icu_samples)
                        group_rows.append(
                            BenchmarkRow(
                                distribution=dist,
                                size_label=size_label,
                                num_bytes=n_bytes,
                                num_codepoints=ref_cps,
                                num_clusters=icu_cl,
                                mode="unicode_grapheme",
                                script_profile=None,
                                backend="external_icu78",
                                chunk_size=0,
                                block_size=0,
                                warmup=1,
                                repeats=max(3, repeats - 2),
                                return_clusters=True,
                                work_scope="ICU4C 78.3 UTF-16 BreakIterator -> Python list[str] (splits Kannada conjuncts)",
                                median_total_ms=med,
                                iqr_total_ms=iqr,
                                min_total_ms=mn,
                                max_total_ms=mx,
                                throughput_mb_s=(n_bytes / 1e6) / (med / 1000.0) if med > 0 else 0.0,
                                notes="UAX #29 only; includes UTF-16 transcoding & string slicing",
                            )
                        )
                    except Exception:
                        pass

                if n_bytes <= 1_048_576:
                    try:
                        rx_samples, rx_cl = _benchmark_external_regex(
                            raw, warmup=1, repeats=max(3, repeats - 2)
                        )
                        med, iqr, mn, mx = summarize_samples(rx_samples)
                        group_rows.append(
                            BenchmarkRow(
                                distribution=dist,
                                size_label=size_label,
                                num_bytes=n_bytes,
                                num_codepoints=ref_cps,
                                num_clusters=rx_cl,
                                mode="unicode_grapheme",
                                script_profile=None,
                                backend="external_regex",
                                chunk_size=0,
                                block_size=0,
                                warmup=1,
                                repeats=max(3, repeats - 2),
                                return_clusters=True,
                                work_scope="Python regex \\X -> list[str] (splits Kannada conjuncts)",
                                median_total_ms=med,
                                iqr_total_ms=iqr,
                                min_total_ms=mn,
                                max_total_ms=mx,
                                throughput_mb_s=(n_bytes / 1e6) / (med / 1000.0) if med > 0 else 0.0,
                                notes="UAX #29 only",
                            )
                        )
                    except Exception:
                        pass

            # Populate strictly apples-to-apples speedups within each (dist, size) group
            for row in group_rows:
                if cpu_ref_med and row.median_total_ms > 0:
                    row.speedup_vs_cpu_ref = cpu_ref_med / row.median_total_ms
                if cpu_opt_ser_med and row.median_total_ms > 0:
                    row.speedup_vs_cpu_opt_serial = cpu_opt_ser_med / row.median_total_ms
                if cpu_opt_ser_med and row.median_kernel_ms and row.median_kernel_ms > 0:
                    row.kernel_speedup_vs_cpu_opt_serial = cpu_opt_ser_med / row.median_kernel_ms
                if cpu_opt_ser_med and row.median_gpu_processing_ms and row.median_gpu_processing_ms > 0:
                    row.gpu_proc_speedup_vs_cpu_opt_serial = (
                        cpu_opt_ser_med / row.median_gpu_processing_ms
                    )
                rows.append(row)

    return BenchmarkSuiteResult(
        timestamp_iso=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        environment=env,
        rows=rows,
    )

