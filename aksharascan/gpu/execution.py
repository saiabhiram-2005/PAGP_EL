"""GPU execution orchestrator: device table cache, reusable buffer pool, CUDA event timing.

Implements both:
- `segment_gpu_naive`: Uncoarsened O(N log N) Hillis-Steele global-memory baseline.
- `segment_gpu_prefix`: Coarsened 5-launch parallel-prefix monoid engine with buffer reuse.

Strictly separates H2D transfer, kernel-only, D2H transfer, and end-to-end timings
using CUDA events (never misreporting kernel time as end-to-end time).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from aksharascan.config import ExecutionMetrics, SegmentationResult
from aksharascan.exceptions import GPUNotAvailableError
from aksharascan.gpu.availability import cuda_available, get_gpu_info, is_cudasim_enabled
from aksharascan.gpu.chunk_summary import choose_gpu_chunk_and_block
from aksharascan.unicode.automaton import AutomatonSpec
from aksharascan.unicode.decoder import decode_utf8, ensure_utf8_bytes

try:
    from numba import cuda  # type: ignore
    from aksharascan.gpu.kernels import (
        classify_and_init_transitions_kernel,
        decrement_i32_kernel,
        emit_cluster_ids_and_offsets_kernel,
        get_fused_chunk_summary_kernel,
        get_fused_local_segment_kernel,
        hillis_steele_step_i32_kernel,
        hillis_steele_step_u64_kernel,
        naive_emit_boundaries_kernel,
        u8_to_i32_kernel,
    )
    from aksharascan.gpu.scans import (
        gpu_exclusive_scan_int,
        gpu_exclusive_scan_monoid_and_int,
    )

    _HAS_CUDA_IMPORTS = True
except Exception:  # pragma: no cover
    cuda = None  # type: ignore
    _HAS_CUDA_IMPORTS = False


class DeviceAutomatonCache:
    """Caches automaton LUTs and transition tables in GPU global memory across calls."""

    def __init__(self) -> None:
        self._cache: dict[str, dict[str, Any]] = {}

    def get(self, spec: AutomatonSpec) -> dict[str, Any]:
        entry = self._cache.get(spec.name)
        if entry is None:
            entry = {
                "stage1": cuda.to_device(spec.stage1),
                "stage2": cuda.to_device(spec.stage2),
                "next_state": cuda.to_device(spec.next_state),
                "break_flag": cuda.to_device(spec.break_flag),
                "sym_u64": cuda.to_device(spec.symbol_transition_u64),
                "is_const": cuda.to_device(spec.is_constant_symbol),
                "const_target": cuda.to_device(spec.constant_target),
            }
            self._cache[spec.name] = entry
        return entry

    def clear(self) -> None:
        self._cache.clear()


class DeviceBufferPool:
    """Reusable GPU buffer pool avoiding repeated `cudaMalloc`/`cudaFree` overhead."""

    def __init__(self) -> None:
        self._buffers: dict[tuple[str, str], Any] = {}

    def acquire(self, name: str, size: int, dtype: Any) -> Any:
        key = (name, np.dtype(dtype).str)
        buf = self._buffers.get(key)
        if buf is None or buf.shape[0] < size:
            alloc_size = max(size, 1024)
            buf = cuda.device_array(alloc_size, dtype=dtype)
            self._buffers[key] = buf
        return buf[:size]

    def clear(self) -> None:
        self._buffers.clear()


_TABLE_CACHE = DeviceAutomatonCache()
_BUFFER_POOL = DeviceBufferPool()


def _require_cuda(*, allow_simulator: bool = False) -> None:
    if not _HAS_CUDA_IMPORTS or not cuda_available(allow_simulator=allow_simulator):
        info = get_gpu_info(allow_simulator=allow_simulator)
        raise GPUNotAvailableError(
            f"CUDA GPU backend requested but unavailable: {info.reason} "
            "Use backend='cpu' or backend='auto', or run on a CUDA-capable GPU "
            "(e.g., Google Colab / Kaggle using notebooks/gpu_benchmark.ipynb)."
        )


def _elapsed_ms(ev_start: Any, ev_end: Any, fallback_t0: float, fallback_t1: float) -> float:
    if is_cudasim_enabled():
        return (fallback_t1 - fallback_t0) * 1000.0
    try:
        return float(cuda.event_elapsed_time(ev_start, ev_end))
    except Exception:
        return (fallback_t1 - fallback_t0) * 1000.0


def _empty_gpu_result(spec: AutomatonSpec, backend_name: str, return_clusters: bool, return_metrics: bool) -> SegmentationResult:
    metrics = (
        ExecutionMetrics(h2d_ms=0.0, kernel_ms=0.0, d2h_ms=0.0, total_ms=0.0)
        if return_metrics
        else None
    )
    return SegmentationResult(
        mode=spec.mode,
        script_profile=spec.script_profile,
        backend_used=backend_name,
        clusters=[] if return_clusters else None,
        codepoint_ranges=np.empty((0, 2), dtype=np.int32),
        byte_offsets=np.zeros(1, dtype=np.int32),
        boundary_flags=np.empty(0, dtype=np.uint8),
        cluster_ids=np.empty(0, dtype=np.int32),
        codepoints=np.empty(0, dtype=np.int32),
        cp_byte_offsets=np.zeros(1, dtype=np.int32),
        metrics=metrics,
    )


def segment_gpu_naive(
    text: str | bytes | bytearray | np.ndarray,
    spec: AutomatonSpec,
    *,
    block_size: int = 256,
    return_clusters: bool = True,
    return_metrics: bool = True,
    allow_simulator: bool = False,
) -> SegmentationResult:
    """Naive GPU baseline: host UTF-8 decode + uncoarsened O(N log N) Hillis-Steele scan.

    Produces bit-for-bit identical output to all other backends while serving as an
    honest baseline demonstrating launch overhead and O(N log N) global-memory bandwidth.
    """
    _require_cuda(allow_simulator=allow_simulator)
    t_total0 = time.perf_counter()

    utf8, cps, cp_offsets = decode_utf8(text, strict=False)
    t_dec = time.perf_counter()
    n = int(cps.shape[0])
    n_bytes = int(utf8.shape[0])
    if n == 0:
        return _empty_gpu_result(spec, "gpu_naive", return_clusters, return_metrics)

    tbls = _TABLE_CACHE.get(spec)
    grid = (n + block_size - 1) // block_size

    ev_h2d_0, ev_h2d_1 = cuda.event(), cuda.event()
    ev_k0, ev_k1 = cuda.event(), cuda.event()
    ev_d2h_0, ev_d2h_1 = cuda.event(), cuda.event()

    th0 = time.perf_counter()
    ev_h2d_0.record()
    d_cps = cuda.to_device(cps)
    ev_h2d_1.record()
    cuda.synchronize()
    th1 = time.perf_counter()

    d_syms = cuda.device_array(n, dtype=np.uint8)
    d_t_a = cuda.device_array(n, dtype=np.uint64)
    d_t_b = cuda.device_array(n, dtype=np.uint64)
    d_flags = cuda.device_array(n, dtype=np.uint8)
    d_c_a = cuda.device_array(n, dtype=np.int32)
    d_c_b = cuda.device_array(n, dtype=np.int32)

    tk0 = time.perf_counter()
    ev_k0.record()
    classify_and_init_transitions_kernel[grid, block_size](
        d_cps, tbls["stage1"], tbls["stage2"], tbls["sym_u64"], d_syms, d_t_a
    )
    # O(log N) Hillis-Steele passes for monoid scan
    src_t, dst_t = d_t_a, d_t_b
    stride = 1
    while stride < n:
        hillis_steele_step_u64_kernel[grid, block_size](src_t, dst_t, stride, n)
        src_t, dst_t = dst_t, src_t
        stride <<= 1

    naive_emit_boundaries_kernel[grid, block_size](
        d_syms, src_t, tbls["break_flag"], spec.initial_state, d_flags
    )

    # O(log N) Hillis-Steele passes for integer cluster IDs
    u8_to_i32_kernel[grid, block_size](d_flags, d_c_a)
    src_c, dst_c = d_c_a, d_c_b
    stride = 1
    while stride < n:
        hillis_steele_step_i32_kernel[grid, block_size](src_c, dst_c, stride, n)
        src_c, dst_c = dst_c, src_c
        stride <<= 1
    decrement_i32_kernel[grid, block_size](src_c)

    ev_k1.record()
    cuda.synchronize()
    tk1 = time.perf_counter()

    td0 = time.perf_counter()
    ev_d2h_0.record()
    boundary_flags = d_flags.copy_to_host()
    cluster_ids = src_c.copy_to_host()
    ev_d2h_1.record()
    cuda.synchronize()
    td1 = time.perf_counter()

    starts_cp = np.flatnonzero(boundary_flags).astype(np.int32)
    num_clusters = int(starts_cp.shape[0])
    cp_ranges = np.empty((num_clusters, 2), dtype=np.int32)
    if num_clusters > 0:
        cp_ranges[:, 0] = starts_cp
        cp_ranges[:-1, 1] = starts_cp[1:]
        cp_ranges[-1, 1] = n
    byte_offsets = np.empty(num_clusters + 1, dtype=np.int32)
    if num_clusters > 0:
        byte_offsets[:-1] = cp_offsets[starts_cp]
    byte_offsets[-1] = n_bytes

    clusters: list[str] | None = None
    if return_clusters:
        raw_bytes = utf8.tobytes()
        offs = byte_offsets.tolist()
        clusters = [raw_bytes[offs[c] : offs[c + 1]].decode("utf-8", errors="replace") for c in range(num_clusters)]
    t_total1 = time.perf_counter()

    metrics: ExecutionMetrics | None = None
    if return_metrics:
        h2d_ms = _elapsed_ms(ev_h2d_0, ev_h2d_1, th0, th1)
        kernel_ms = _elapsed_ms(ev_k0, ev_k1, tk0, tk1)
        d2h_ms = _elapsed_ms(ev_d2h_0, ev_d2h_1, td0, td1)
        total_ms = (t_total1 - t_total0) * 1000.0
        metrics = ExecutionMetrics(
            total_ms=total_ms,
            decode_ms=(t_dec - t_total0) * 1000.0,
            h2d_ms=h2d_ms,
            kernel_ms=kernel_ms,
            d2h_ms=d2h_ms,
            extract_ms=(t_total1 - td1) * 1000.0,
            num_bytes=n_bytes,
            num_codepoints=n,
            num_clusters=num_clusters,
            chunk_size=1,
            block_size=block_size,
            throughput_mb_s=(n_bytes / 1e6) / (total_ms / 1000.0) if total_ms > 0 else 0.0,
            kernel_throughput_mb_s=(n_bytes / 1e6) / (kernel_ms / 1000.0) if kernel_ms > 0 else 0.0,
            memory_bytes_allocated=int(n * (4 + 1 + 16 + 1 + 8)),
        )

    return SegmentationResult(
        mode=spec.mode,
        script_profile=spec.script_profile,
        backend_used="gpu_naive",
        clusters=clusters,
        codepoint_ranges=cp_ranges,
        byte_offsets=byte_offsets,
        boundary_flags=boundary_flags,
        cluster_ids=cluster_ids,
        codepoints=cps,
        cp_byte_offsets=cp_offsets,
        metrics=metrics,
    )


def segment_gpu_prefix(
    text: str | bytes | bytearray | np.ndarray,
    spec: AutomatonSpec,
    *,
    chunk_size: int = 256,
    block_size: int = 256,
    use_cupy_scan: bool = False,
    return_clusters: bool = True,
    return_metrics: bool = True,
    allow_simulator: bool = False,
) -> SegmentationResult:
    """Optimized parallel-prefix CUDA GPU engine.

    Transfers raw UTF-8 bytes directly H2D (zero host UTF-8 decode!), executes
    5 fused kernels with shared-memory Blelloch scans and reusable device buffers,
    and returns exact boundaries, cluster IDs, and byte offsets.
    """
    _require_cuda(allow_simulator=allow_simulator)
    t_total0 = time.perf_counter()

    utf8 = ensure_utf8_bytes(text)
    n_bytes = int(utf8.shape[0])
    if n_bytes == 0:
        return _empty_gpu_result(spec, "gpu_prefix", return_clusters, return_metrics)

    chunk_bytes, bs = choose_gpu_chunk_and_block(
        n_bytes, requested_chunk_size=chunk_size, requested_block_size=block_size
    )
    n_chunks = (n_bytes + chunk_bytes - 1) // chunk_bytes
    n_blocks = (n_chunks + bs - 1) // bs

    tbls = _TABLE_CACHE.get(spec)
    summary_kernel = get_fused_chunk_summary_kernel(bs)
    local_kernel = get_fused_local_segment_kernel(bs)

    ev_h2d_0, ev_h2d_1 = cuda.event(), cuda.event()
    ev_k0, ev_k1 = cuda.event(), cuda.event()
    ev_d2h_0, ev_d2h_1 = cuda.event(), cuda.event()

    # Reusable device allocations
    d_utf8 = _BUFFER_POOL.acquire("utf8", n_bytes, np.uint8)
    d_local_pref_T = _BUFFER_POOL.acquire("local_pref_T", n_chunks, np.uint64)
    d_local_pref_cp = _BUFFER_POOL.acquire("local_pref_cp", n_chunks, np.int32)
    d_block_T = _BUFFER_POOL.acquire("block_T", n_blocks, np.uint64)
    d_block_cp = _BUFFER_POOL.acquire("block_cp", n_blocks, np.int32)
    d_local_cl_pref = _BUFFER_POOL.acquire("local_cl_pref", n_chunks, np.int32)
    d_block_cl_cnt = _BUFFER_POOL.acquire("block_cl_cnt", n_blocks, np.int32)

    # Stage H2D: raw UTF-8 bytes only!
    th0 = time.perf_counter()
    ev_h2d_0.record()
    d_utf8.copy_to_device(utf8)
    ev_h2d_1.record()
    cuda.synchronize()
    th1 = time.perf_counter()

    # Stage Kernels
    tk0 = time.perf_counter()
    ev_k0.record()

    # Launch 1: Fused UTF-8 aligned chunk summary + intra-block Blelloch scan
    summary_kernel[n_blocks, bs](
        d_utf8,
        n_bytes,
        chunk_bytes,
        n_chunks,
        tbls["stage1"],
        tbls["stage2"],
        tbls["next_state"],
        tbls["sym_u64"],
        tbls["is_const"],
        tbls["const_target"],
        d_local_pref_T,
        d_local_pref_cp,
        d_block_T,
        d_block_cp,
    )

    # Launch 2: Inter-block hierarchical Blelloch scan over (block_T, block_cp)
    d_block_pref_T, d_block_pref_cp, _, d_total_cps = gpu_exclusive_scan_monoid_and_int(
        d_block_T, d_block_cp, block_size=bs
    )
    total_cps = int(d_total_cps.copy_to_host()[0])

    # Acquire code-point output buffers
    d_boundary = _BUFFER_POOL.acquire("boundary", max(1, total_cps), np.uint8)[:total_cps]
    d_cps = _BUFFER_POOL.acquire("cps", max(1, total_cps), np.int32)[:total_cps]
    d_cp_offs = _BUFFER_POOL.acquire("cp_offs", total_cps + 1, np.int32)[: total_cps + 1]

    # Launch 3: Fused local segmentation + intra-block cluster-count Blelloch scan
    local_kernel[n_blocks, bs](
        d_utf8,
        n_bytes,
        chunk_bytes,
        n_chunks,
        spec.initial_state,
        tbls["stage1"],
        tbls["stage2"],
        tbls["next_state"],
        tbls["break_flag"],
        d_local_pref_T,
        d_local_pref_cp,
        d_block_pref_T,
        d_block_pref_cp,
        d_boundary,
        d_cps,
        d_cp_offs,
        d_local_cl_pref,
        d_block_cl_cnt,
    )

    # Launch 4: Inter-block cluster count scan (custom Blelloch or CuPy cumsum)
    d_block_cl_pref, total_clusters = gpu_exclusive_scan_int(
        d_block_cl_cnt, block_size=bs, use_cupy=use_cupy_scan
    )

    d_cluster_ids = _BUFFER_POOL.acquire("cluster_ids", max(1, total_cps), np.int32)[:total_cps]
    d_cluster_cp_starts = _BUFFER_POOL.acquire("cluster_cp_starts", total_clusters + 1, np.int32)[
        : total_clusters + 1
    ]
    d_cluster_byte_offs = _BUFFER_POOL.acquire("cluster_byte_offs", total_clusters + 1, np.int32)[
        : total_clusters + 1
    ]

    # Launch 5: Parallel cluster-ID & byte-offset scatter
    emit_cluster_ids_and_offsets_kernel[n_blocks, bs](
        n_chunks,
        total_cps,
        total_clusters,
        n_bytes,
        bs,
        d_local_pref_cp,
        d_block_pref_cp,
        d_local_cl_pref,
        d_block_cl_pref,
        d_boundary,
        d_cp_offs,
        d_cluster_ids,
        d_cluster_cp_starts,
        d_cluster_byte_offs,
    )

    ev_k1.record()
    cuda.synchronize()
    tk1 = time.perf_counter()

    # Stage D2H
    td0 = time.perf_counter()
    ev_d2h_0.record()
    boundary_flags = d_boundary.copy_to_host()
    cluster_ids = d_cluster_ids.copy_to_host()
    cluster_cp_starts = d_cluster_cp_starts.copy_to_host()
    byte_offsets = d_cluster_byte_offs.copy_to_host()
    codepoints = d_cps.copy_to_host()
    cp_byte_offsets = d_cp_offs.copy_to_host()
    ev_d2h_1.record()
    cuda.synchronize()
    td1 = time.perf_counter()

    cp_ranges = np.empty((total_clusters, 2), dtype=np.int32)
    if total_clusters > 0:
        cp_ranges[:, 0] = cluster_cp_starts[:-1]
        cp_ranges[:, 1] = cluster_cp_starts[1:]

    clusters: list[str] | None = None
    if return_clusters:
        raw_bytes = utf8.tobytes()
        offs = byte_offsets.tolist()
        clusters = [raw_bytes[offs[c] : offs[c + 1]].decode("utf-8", errors="replace") for c in range(total_clusters)]
    t_total1 = time.perf_counter()

    metrics: ExecutionMetrics | None = None
    if return_metrics:
        h2d_ms = _elapsed_ms(ev_h2d_0, ev_h2d_1, th0, th1)
        kernel_ms = _elapsed_ms(ev_k0, ev_k1, tk0, tk1)
        d2h_ms = _elapsed_ms(ev_d2h_0, ev_d2h_1, td0, td1)
        total_ms = (t_total1 - t_total0) * 1000.0
        metrics = ExecutionMetrics(
            total_ms=total_ms,
            decode_ms=0.0,
            h2d_ms=h2d_ms,
            kernel_ms=kernel_ms,
            d2h_ms=d2h_ms,
            extract_ms=(t_total1 - td1) * 1000.0,
            num_bytes=n_bytes,
            num_codepoints=total_cps,
            num_clusters=total_clusters,
            chunk_size=chunk_bytes,
            block_size=bs,
            throughput_mb_s=(n_bytes / 1e6) / (total_ms / 1000.0) if total_ms > 0 else 0.0,
            kernel_throughput_mb_s=(n_bytes / 1e6) / (kernel_ms / 1000.0) if kernel_ms > 0 else 0.0,
            memory_bytes_allocated=int(
                n_bytes + n_chunks * 16 + total_cps * 13 + (total_clusters + 1) * 8
            ),
        )

    return SegmentationResult(
        mode=spec.mode,
        script_profile=spec.script_profile,
        backend_used="gpu_prefix",
        clusters=clusters,
        codepoint_ranges=cp_ranges,
        byte_offsets=byte_offsets,
        boundary_flags=boundary_flags,
        cluster_ids=cluster_ids,
        codepoints=codepoints,
        cp_byte_offsets=cp_byte_offsets,
        metrics=metrics,
        extra={"use_cupy_scan": use_cupy_scan, "num_chunks": n_chunks, "num_blocks": n_blocks},
    )

