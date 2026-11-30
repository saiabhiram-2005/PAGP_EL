"""Optimized CPU segmentation engines using Numba JIT.

Implements two strong, fair native-speed CPU baselines:
1. `cpu_optimized_serial`:
   Fused single-pass Numba `@njit` UTF-8 decode + branchless two-stage LUT +
   flat DFA transition directly on raw UTF-8 `uint8` byte buffers (zero Python
   loops, zero intermediate symbol arrays, L1-cache-resident hot path).
2. `cpu_optimized_parallel`:
   Multi-core Numba `@njit(parallel=True)` implementation of AksharaScan's exact
   self-synchronizing UTF-8 chunking + 64-bit transformation-monoid chunk summary
   (with synchronizing constant-function fast-path) + associative prefix scan +
   parallel local segmentation.
"""

from __future__ import annotations

import time

import numpy as np
from numba import njit, prange

from aksharascan.config import ExecutionMetrics, SegmentationResult
from aksharascan.exceptions import InvalidUTF8Error
from aksharascan.unicode.automaton import (
    IDENTITY_U64,
    AutomatonSpec,
    apply_u64_jit,
    broadcast_u64_jit,
    compose_u64_jit,
)
from aksharascan.unicode.decoder import REPLACEMENT_CHAR, ensure_utf8_bytes


@njit(inline="always")
def _decode_one_utf8(data: np.ndarray, pos: int, end: int, strict: bool) -> tuple[int, int, int]:
    """Decode one UTF-8 scalar at `data[pos:end]`. Returns `(cp, next_pos, err_flag)`."""
    b0 = int(data[pos])
    if b0 < 0x80:
        return b0, pos + 1, 0
    if (b0 & 0xE0) == 0xC0:
        if pos + 1 < end:
            b1 = int(data[pos + 1])
            if (b1 & 0xC0) == 0x80:
                cp = ((b0 & 0x1F) << 6) | (b1 & 0x3F)
                if cp >= 0x80:
                    return cp, pos + 2, 0
        if strict:
            return -1, pos, 1
        return REPLACEMENT_CHAR, pos + 1, 0
    if (b0 & 0xF0) == 0xE0:
        if pos + 2 < end:
            b1 = int(data[pos + 1])
            b2 = int(data[pos + 2])
            if (b1 & 0xC0) == 0x80 and (b2 & 0xC0) == 0x80:
                cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)
                if cp >= 0x800 and not (0xD800 <= cp <= 0xDFFF):
                    return cp, pos + 3, 0
        if strict:
            return -1, pos, 1
        return REPLACEMENT_CHAR, pos + 1, 0
    if (b0 & 0xF8) == 0xF0:
        if pos + 3 < end:
            b1 = int(data[pos + 1])
            b2 = int(data[pos + 2])
            b3 = int(data[pos + 3])
            if (b1 & 0xC0) == 0x80 and (b2 & 0xC0) == 0x80 and (b3 & 0xC0) == 0x80:
                cp = (
                    ((b0 & 0x07) << 18)
                    | ((b1 & 0x3F) << 12)
                    | ((b2 & 0x3F) << 6)
                    | (b3 & 0x3F)
                )
                if 0x10000 <= cp <= 0x10FFFF:
                    return cp, pos + 4, 0
        if strict:
            return -1, pos, 1
        return REPLACEMENT_CHAR, pos + 1, 0
    if strict:
        return -1, pos, 1
    return REPLACEMENT_CHAR, pos + 1, 0


@njit(cache=True)
def _fused_serial_kernel(
    utf8: np.ndarray,
    stage1: np.ndarray,
    stage2: np.ndarray,
    next_state: np.ndarray,
    break_flag: np.ndarray,
    initial_state: int,
    strict: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Fused single-pass UTF-8 decode + classify + DFA segmentation on raw UTF-8 bytes."""
    n_bytes = utf8.shape[0]
    boundary_flags = np.zeros(n_bytes, dtype=np.uint8)
    cluster_ids = np.empty(n_bytes, dtype=np.int32)
    cp_byte_offsets = np.empty(n_bytes + 1, dtype=np.int32)
    cluster_cp_starts = np.empty(n_bytes + 1, dtype=np.int32)
    cluster_byte_offsets = np.empty(n_bytes + 1, dtype=np.int32)
    codepoints = np.empty(n_bytes, dtype=np.int32)

    state = initial_state
    cp_idx = 0
    num_clusters = 0
    pos = 0

    while pos < n_bytes:
        cp, nxt_pos, err = _decode_one_utf8(utf8, pos, n_bytes, strict)
        if err != 0:
            return (
                boundary_flags[:0],
                cluster_ids[:0],
                cp_byte_offsets[:1],
                cluster_cp_starts[:0],
                cluster_byte_offsets[:1],
                codepoints[:0],
                pos,
            )
        cp_byte_offsets[cp_idx] = pos
        codepoints[cp_idx] = cp
        sym = int(stage2[(int(stage1[cp >> 8]) << 8) | (cp & 0xFF)])
        brk = break_flag[state, sym]
        if brk != 0:
            boundary_flags[cp_idx] = 1
            cluster_cp_starts[num_clusters] = cp_idx
            cluster_byte_offsets[num_clusters] = pos
            num_clusters += 1
        cluster_ids[cp_idx] = num_clusters - 1
        state = int(next_state[state, sym])
        cp_idx += 1
        pos = nxt_pos

    cp_byte_offsets[cp_idx] = n_bytes
    cluster_cp_starts[num_clusters] = cp_idx
    cluster_byte_offsets[num_clusters] = n_bytes

    return (
        boundary_flags[:cp_idx],
        cluster_ids[:cp_idx],
        cp_byte_offsets[: cp_idx + 1],
        cluster_cp_starts[: num_clusters + 1],
        cluster_byte_offsets[: num_clusters + 1],
        codepoints[:cp_idx],
        -1,
    )


@njit(inline="always")
def _align_utf8_lead(utf8: np.ndarray, pos: int) -> int:
    """Advance `pos` to the nearest UTF-8 non-continuation byte (or end of buffer)."""
    n = utf8.shape[0]
    p = pos
    while p < n and (utf8[p] & 0xC0) == 0x80:
        p += 1
    return p


@njit(parallel=True, cache=True)
def _parallel_utf8_summarize_chunks(
    utf8: np.ndarray,
    chunk_byte_starts: np.ndarray,
    chunk_byte_ends: np.ndarray,
    stage1: np.ndarray,
    stage2: np.ndarray,
    next_state: np.ndarray,
    sym_u64: np.ndarray,
    is_const: np.ndarray,
    const_target: np.ndarray,
    strict: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pass 1 (Parallel): Decode aligned UTF-8 chunks, count code points, and summarize
    each chunk into a 64-bit transition function using the synchronizing fast-path.
    """
    n_chunks = chunk_byte_starts.shape[0]
    chunk_cp_counts = np.zeros(n_chunks, dtype=np.int32)
    chunk_T = np.empty(n_chunks, dtype=np.uint64)
    chunk_errors = np.full(n_chunks, -1, dtype=np.int32)

    for c in prange(n_chunks):
        pos = int(chunk_byte_starts[c])
        end = int(chunk_byte_ends[c])
        cnt = 0
        collapsed = False
        scalar_state = 0
        acc_T = IDENTITY_U64

        while pos < end:
            cp, nxt_pos, err = _decode_one_utf8(utf8, pos, end, strict)
            if err != 0:
                chunk_errors[c] = pos
                break
            sym = int(stage2[(int(stage1[cp >> 8]) << 8) | (cp & 0xFF)])
            if collapsed:
                scalar_state = int(next_state[scalar_state, sym])
            else:
                if is_const[sym] != 0:
                    collapsed = True
                    scalar_state = int(const_target[sym])
                else:
                    acc_T = compose_u64_jit(acc_T, sym_u64[sym])
            cnt += 1
            pos = nxt_pos

        chunk_cp_counts[c] = cnt
        if collapsed:
            chunk_T[c] = broadcast_u64_jit(scalar_state)
        else:
            chunk_T[c] = acc_T

    return chunk_cp_counts, chunk_T, chunk_errors


@njit(cache=True)
def _prefix_scan_chunks(
    chunk_cp_counts: np.ndarray,
    chunk_T: np.ndarray,
    initial_state: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Exclusive associative prefix scan over chunk counts & uint64 transformations."""
    n_chunks = chunk_T.shape[0]
    cp_offsets = np.empty(n_chunks + 1, dtype=np.int32)
    chunk_in_states = np.empty(n_chunks, dtype=np.uint8)

    acc_cp = 0
    acc_T = IDENTITY_U64
    for c in range(n_chunks):
        cp_offsets[c] = acc_cp
        chunk_in_states[c] = np.uint8(apply_u64_jit(acc_T, initial_state))
        acc_cp += int(chunk_cp_counts[c])
        acc_T = compose_u64_jit(acc_T, chunk_T[c])
    cp_offsets[n_chunks] = acc_cp
    return cp_offsets, chunk_in_states, acc_cp


@njit(parallel=True, cache=True)
def _parallel_utf8_local_segment(
    utf8: np.ndarray,
    chunk_byte_starts: np.ndarray,
    chunk_byte_ends: np.ndarray,
    cp_offsets: np.ndarray,
    chunk_in_states: np.ndarray,
    stage1: np.ndarray,
    stage2: np.ndarray,
    next_state: np.ndarray,
    break_flag: np.ndarray,
    total_cps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pass 2 (Parallel): Local DFA pass per chunk using exact incoming context."""
    n_chunks = chunk_byte_starts.shape[0]
    boundary_flags = np.zeros(total_cps, dtype=np.uint8)
    codepoints = np.empty(total_cps, dtype=np.int32)
    cp_byte_offsets = np.empty(total_cps + 1, dtype=np.int32)
    chunk_cluster_counts = np.zeros(n_chunks, dtype=np.int32)

    for c in prange(n_chunks):
        pos = int(chunk_byte_starts[c])
        end = int(chunk_byte_ends[c])
        cp_idx = int(cp_offsets[c])
        state = int(chunk_in_states[c])
        local_clusters = 0

        while pos < end:
            cp, nxt_pos, _ = _decode_one_utf8(utf8, pos, end, False)
            codepoints[cp_idx] = cp
            cp_byte_offsets[cp_idx] = pos
            sym = int(stage2[(int(stage1[cp >> 8]) << 8) | (cp & 0xFF)])
            brk = break_flag[state, sym]
            if brk != 0:
                boundary_flags[cp_idx] = 1
                local_clusters += 1
            state = int(next_state[state, sym])
            cp_idx += 1
            pos = nxt_pos

        chunk_cluster_counts[c] = local_clusters

    cp_byte_offsets[total_cps] = utf8.shape[0]
    return boundary_flags, codepoints, cp_byte_offsets, chunk_cluster_counts


@njit(parallel=True, cache=True)
def _parallel_emit_clusters(
    boundary_flags: np.ndarray,
    cp_byte_offsets: np.ndarray,
    cp_offsets: np.ndarray,
    cluster_offsets: np.ndarray,
    total_cps: int,
    total_clusters: int,
    n_bytes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pass 3 (Parallel): Compute exact cluster_ids, cluster_cp_starts, and cluster_byte_offsets."""
    n_chunks = cp_offsets.shape[0] - 1
    cluster_ids = np.empty(total_cps, dtype=np.int32)
    cluster_cp_starts = np.empty(total_clusters + 1, dtype=np.int32)
    cluster_byte_offsets = np.empty(total_clusters + 1, dtype=np.int32)

    for c in prange(n_chunks):
        start_cp = int(cp_offsets[c])
        end_cp = int(cp_offsets[c + 1])
        cid = int(cluster_offsets[c]) - 1
        for i in range(start_cp, end_cp):
            if boundary_flags[i] != 0:
                cid += 1
                cluster_cp_starts[cid] = i
                cluster_byte_offsets[cid] = cp_byte_offsets[i]
            cluster_ids[i] = cid

    cluster_cp_starts[total_clusters] = total_cps
    cluster_byte_offsets[total_clusters] = n_bytes
    return cluster_ids, cluster_cp_starts, cluster_byte_offsets


@njit(cache=True)
def _build_ranges_from_starts(cluster_cp_starts: np.ndarray) -> np.ndarray:
    num_clusters = cluster_cp_starts.shape[0] - 1
    ranges = np.empty((num_clusters, 2), dtype=np.int32)
    for c in range(num_clusters):
        ranges[c, 0] = cluster_cp_starts[c]
        ranges[c, 1] = cluster_cp_starts[c + 1]
    return ranges


@njit(cache=True)
def _build_aligned_chunks(utf8: np.ndarray, chunk_bytes: int) -> tuple[np.ndarray, np.ndarray]:
    n_bytes = utf8.shape[0]
    if n_bytes == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    n_chunks = (n_bytes + chunk_bytes - 1) // chunk_bytes
    starts = np.empty(n_chunks, dtype=np.int32)
    ends = np.empty(n_chunks, dtype=np.int32)
    for c in range(n_chunks):
        s = 0 if c == 0 else _align_utf8_lead(utf8, c * chunk_bytes)
        e = n_bytes if c == n_chunks - 1 else _align_utf8_lead(utf8, (c + 1) * chunk_bytes)
        starts[c] = s
        ends[c] = e
    return starts, ends


def _extract_cluster_strings(
    raw_bytes: bytes,
    byte_offsets: np.ndarray,
    num_clusters: int,
) -> list[str]:
    if num_clusters == 0:
        return []
    offs = byte_offsets.tolist()
    return [raw_bytes[offs[c] : offs[c + 1]].decode("utf-8", errors="replace") for c in range(num_clusters)]


def segment_cpu_optimized_serial(
    text: str | bytes | bytearray | np.ndarray,
    spec: AutomatonSpec,
    *,
    return_clusters: bool = True,
    return_metrics: bool = True,
    strict_utf8: bool = False,
) -> SegmentationResult:
    """Execute fused single-pass Numba JIT CPU segmentation directly on UTF-8 bytes."""
    t0 = time.perf_counter()
    utf8 = ensure_utf8_bytes(text)
    t_buf = time.perf_counter()

    n_bytes = int(utf8.shape[0])
    if n_bytes == 0:
        empty_ranges = np.empty((0, 2), dtype=np.int32)
        zero_off = np.zeros(1, dtype=np.int32)
        empty_u8 = np.empty(0, dtype=np.uint8)
        empty_i32 = np.empty(0, dtype=np.int32)
        metrics = ExecutionMetrics(num_bytes=0) if return_metrics else None
        return SegmentationResult(
            mode=spec.mode,
            script_profile=spec.script_profile,
            backend_used="cpu_optimized_serial",
            clusters=[] if return_clusters else None,
            codepoint_ranges=empty_ranges,
            byte_offsets=zero_off,
            boundary_flags=empty_u8,
            cluster_ids=empty_i32,
            codepoints=empty_i32,
            cp_byte_offsets=zero_off,
            metrics=metrics,
        )

    (
        boundary_flags,
        cluster_ids,
        cp_byte_offsets,
        cluster_cp_starts,
        cluster_byte_offsets,
        codepoints,
        err_pos,
    ) = _fused_serial_kernel(
        utf8,
        spec.stage1,
        spec.stage2,
        spec.next_state,
        spec.break_flag,
        spec.initial_state,
        strict_utf8,
    )
    if err_pos >= 0:
        raise InvalidUTF8Error(f"Invalid UTF-8 byte sequence at offset {err_pos}.")

    cp_ranges = _build_ranges_from_starts(cluster_cp_starts)
    t_scan = time.perf_counter()

    num_clusters = int(cp_ranges.shape[0])
    clusters: list[str] | None = None
    if return_clusters:
        raw_bytes = utf8.tobytes()
        clusters = _extract_cluster_strings(raw_bytes, cluster_byte_offsets, num_clusters)

    t_end = time.perf_counter()

    metrics: ExecutionMetrics | None = None
    if return_metrics:
        total_ms = (t_end - t0) * 1000.0
        scan_ms = (t_scan - t_buf) * 1000.0
        mb_s = (n_bytes / 1e6) / (total_ms / 1000.0) if total_ms > 0 else 0.0
        metrics = ExecutionMetrics(
            total_ms=total_ms,
            decode_ms=(t_buf - t0) * 1000.0,
            scan_ms=scan_ms,
            extract_ms=(t_end - t_scan) * 1000.0,
            num_bytes=n_bytes,
            num_codepoints=int(codepoints.shape[0]),
            num_clusters=num_clusters,
            chunk_size=n_bytes,
            block_size=1,
            throughput_mb_s=mb_s,
            memory_bytes_allocated=int(
                boundary_flags.nbytes
                + cluster_ids.nbytes
                + cp_byte_offsets.nbytes
                + cp_ranges.nbytes
                + cluster_byte_offsets.nbytes
                + codepoints.nbytes
            ),
        )

    return SegmentationResult(
        mode=spec.mode,
        script_profile=spec.script_profile,
        backend_used="cpu_optimized_serial",
        clusters=clusters,
        codepoint_ranges=cp_ranges,
        byte_offsets=cluster_byte_offsets,
        boundary_flags=boundary_flags,
        cluster_ids=cluster_ids,
        codepoints=codepoints,
        cp_byte_offsets=cp_byte_offsets,
        metrics=metrics,
    )


def segment_cpu_optimized_parallel(
    text: str | bytes | bytearray | np.ndarray,
    spec: AutomatonSpec,
    *,
    chunk_size: int = 4096,
    return_clusters: bool = True,
    return_metrics: bool = True,
    strict_utf8: bool = False,
) -> SegmentationResult:
    """Multi-core CPU parallel-prefix monoid segmentation (exact CPU twin of GPU algorithm).

    `chunk_size` controls nominal chunk size in bytes (aligned to UTF-8 lead bytes);
    even tiny values such as `chunk_size=1` are supported for rigorous chunk-boundary testing.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1.")

    t0 = time.perf_counter()
    utf8 = ensure_utf8_bytes(text)
    t_buf = time.perf_counter()

    n_bytes = int(utf8.shape[0])
    if n_bytes == 0:
        empty_ranges = np.empty((0, 2), dtype=np.int32)
        zero_off = np.zeros(1, dtype=np.int32)
        empty_u8 = np.empty(0, dtype=np.uint8)
        empty_i32 = np.empty(0, dtype=np.int32)
        metrics = ExecutionMetrics(num_bytes=0, chunk_size=chunk_size) if return_metrics else None
        return SegmentationResult(
            mode=spec.mode,
            script_profile=spec.script_profile,
            backend_used="cpu_optimized_parallel",
            clusters=[] if return_clusters else None,
            codepoint_ranges=empty_ranges,
            byte_offsets=zero_off,
            boundary_flags=empty_u8,
            cluster_ids=empty_i32,
            codepoints=empty_i32,
            cp_byte_offsets=zero_off,
            metrics=metrics,
        )

    starts, ends = _build_aligned_chunks(utf8, int(chunk_size))
    chunk_cp_counts, chunk_T, chunk_errors = _parallel_utf8_summarize_chunks(
        utf8,
        starts,
        ends,
        spec.stage1,
        spec.stage2,
        spec.next_state,
        spec.symbol_transition_u64,
        spec.is_constant_symbol,
        spec.constant_target,
        strict_utf8,
    )
    if strict_utf8:
        err_indices = np.flatnonzero(chunk_errors >= 0)
        if err_indices.size > 0:
            raise InvalidUTF8Error(
                f"Invalid UTF-8 byte sequence at offset {int(chunk_errors[err_indices[0]])}."
            )

    cp_offsets, chunk_in_states, total_cps = _prefix_scan_chunks(
        chunk_cp_counts, chunk_T, spec.initial_state
    )

    boundary_flags, codepoints, cp_byte_offsets, chunk_cluster_counts = _parallel_utf8_local_segment(
        utf8,
        starts,
        ends,
        cp_offsets,
        chunk_in_states,
        spec.stage1,
        spec.stage2,
        spec.next_state,
        spec.break_flag,
        total_cps,
    )

    cluster_offsets = np.empty(chunk_cluster_counts.shape[0] + 1, dtype=np.int32)
    cluster_offsets[0] = 0
    np.cumsum(chunk_cluster_counts, out=cluster_offsets[1:])
    total_clusters = int(cluster_offsets[-1])

    cluster_ids, cluster_cp_starts, cluster_byte_offsets = _parallel_emit_clusters(
        boundary_flags,
        cp_byte_offsets,
        cp_offsets,
        cluster_offsets,
        total_cps,
        total_clusters,
        n_bytes,
    )
    cp_ranges = _build_ranges_from_starts(cluster_cp_starts)
    t_scan = time.perf_counter()

    clusters: list[str] | None = None
    if return_clusters:
        raw_bytes = utf8.tobytes()
        clusters = _extract_cluster_strings(raw_bytes, cluster_byte_offsets, total_clusters)

    t_end = time.perf_counter()

    metrics: ExecutionMetrics | None = None
    if return_metrics:
        total_ms = (t_end - t0) * 1000.0
        scan_ms = (t_scan - t_buf) * 1000.0
        mb_s = (n_bytes / 1e6) / (total_ms / 1000.0) if total_ms > 0 else 0.0
        metrics = ExecutionMetrics(
            total_ms=total_ms,
            decode_ms=(t_buf - t0) * 1000.0,
            scan_ms=scan_ms,
            extract_ms=(t_end - t_scan) * 1000.0,
            num_bytes=n_bytes,
            num_codepoints=total_cps,
            num_clusters=total_clusters,
            chunk_size=chunk_size,
            block_size=int(starts.shape[0]),
            throughput_mb_s=mb_s,
            memory_bytes_allocated=int(
                boundary_flags.nbytes
                + cluster_ids.nbytes
                + cp_byte_offsets.nbytes
                + cp_ranges.nbytes
                + cluster_byte_offsets.nbytes
                + codepoints.nbytes
                + chunk_T.nbytes
            ),
        )

    return SegmentationResult(
        mode=spec.mode,
        script_profile=spec.script_profile,
        backend_used="cpu_optimized_parallel",
        clusters=clusters,
        codepoint_ranges=cp_ranges,
        byte_offsets=cluster_byte_offsets,
        boundary_flags=boundary_flags,
        cluster_ids=cluster_ids,
        codepoints=codepoints,
        cp_byte_offsets=cp_byte_offsets,
        metrics=metrics,
    )

