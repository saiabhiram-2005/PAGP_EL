"""Chunk-summary configuration and pure-Python algorithmic reference mirror.

Provides:
- Adaptive chunk-size heuristics for CUDA occupancy and memory coalescing.
- Reference chunk-summary + Blelloch scan verifier matching the GPU pipeline bit-for-bit.
"""

from __future__ import annotations

import numpy as np

from aksharascan.gpu.scans import blelloch_exclusive_scan_u64_reference
from aksharascan.unicode.automaton import (
    IDENTITY_U64,
    AutomatonSpec,
    apply_u64_py,
    broadcast_u64_py,
    compose_u64_py,
)
from aksharascan.unicode.decoder import decode_utf8_reference


def choose_gpu_chunk_and_block(
    n_bytes: int,
    *,
    requested_chunk_size: int = 256,
    requested_block_size: int = 256,
) -> tuple[int, int]:
    """Validate/normalize `(chunk_bytes, block_size)` for GPU kernel launches."""
    block_size = int(requested_block_size)
    if block_size not in (32, 64, 128, 256, 512):
        # Round to nearest supported power-of-2 block size
        for candidate in (64, 128, 256, 512):
            if block_size <= candidate:
                block_size = candidate
                break
        else:
            block_size = 256
    chunk_bytes = max(1, int(requested_chunk_size))
    return chunk_bytes, block_size


def verify_gpu_pipeline_algorithmic(
    text: str | bytes | bytearray,
    spec: AutomatonSpec,
    *,
    chunk_bytes: int = 16,
    block_size: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact algorithmic twin of our 5-launch CUDA parallel-prefix pipeline.

    Executes the identical UTF-8 self-synchronizing partition, synchronizing
    fast-path chunk summarization, hierarchical Blelloch scan over `(uint64, compose)`,
    and local boundary/cluster emission in Python for deterministic verification
    even on non-CUDA machines (never used for GPU performance claims).
    """
    raw = text.encode("utf-8", errors="surrogatepass") if isinstance(text, str) else bytes(text)
    n_bytes = len(raw)
    if n_bytes == 0:
        return (
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.int32),
            np.empty((0, 2), dtype=np.int32),
            np.zeros(1, dtype=np.int32),
        )

    def align(pos: int) -> int:
        p = pos
        while p < n_bytes and (raw[p] & 0xC0) == 0x80:
            p += 1
        return p

    n_chunks = (n_bytes + chunk_bytes - 1) // chunk_bytes
    starts = [0 if g == 0 else align(g * chunk_bytes) for g in range(n_chunks)]
    ends = [n_bytes if g == n_chunks - 1 else align((g + 1) * chunk_bytes) for g in range(n_chunks)]

    chunk_T = np.empty(n_chunks, dtype=np.uint64)
    chunk_cp_counts = np.zeros(n_chunks, dtype=np.int32)
    chunk_decoded: list[tuple[list[int], list[int]]] = []

    for g in range(n_chunks):
        sub = raw[starts[g] : ends[g]]
        _, cps, rel_offs = decode_utf8_reference(sub, strict=False)
        abs_offs = [starts[g] + o for o in rel_offs[:-1]]
        chunk_decoded.append((cps, abs_offs))
        chunk_cp_counts[g] = len(cps)

        collapsed = False
        scalar_state = 0
        acc_T = int(IDENTITY_U64)
        for cp in cps:
            sym = spec.classify_codepoint(cp)
            if collapsed:
                scalar_state = int(spec.next_state[scalar_state, sym])
            elif spec.is_constant_symbol[sym]:
                collapsed = True
                scalar_state = int(spec.constant_target[sym])
            else:
                acc_T = compose_u64_py(acc_T, int(spec.symbol_transition_u64[sym]))
        chunk_T[g] = np.uint64(broadcast_u64_py(scalar_state) if collapsed else acc_T)

    # Hierarchical Blelloch exclusive scan over uint64 chunk_T
    prefix_T, _ = blelloch_exclusive_scan_u64_reference(chunk_T, block_size=block_size)
    cp_offsets = np.zeros(n_chunks + 1, dtype=np.int32)
    np.cumsum(chunk_cp_counts, out=cp_offsets[1:])
    total_cps = int(cp_offsets[-1])

    boundary_flags = np.zeros(total_cps, dtype=np.uint8)
    cp_byte_offsets = np.empty(total_cps + 1, dtype=np.int32)
    chunk_cluster_counts = np.zeros(n_chunks, dtype=np.int32)

    for g in range(n_chunks):
        state = apply_u64_py(int(prefix_T[g]), spec.initial_state)
        cps, abs_offs = chunk_decoded[g]
        base = int(cp_offsets[g])
        cnt = 0
        for j, cp in enumerate(cps):
            sym = spec.classify_codepoint(cp)
            brk = int(spec.break_flag[state, sym])
            boundary_flags[base + j] = brk
            cp_byte_offsets[base + j] = abs_offs[j]
            if brk:
                cnt += 1
            state = int(spec.next_state[state, sym])
        chunk_cluster_counts[g] = cnt
    cp_byte_offsets[total_cps] = n_bytes

    cluster_offsets = np.zeros(n_chunks + 1, dtype=np.int32)
    np.cumsum(chunk_cluster_counts, out=cluster_offsets[1:])
    total_clusters = int(cluster_offsets[-1])

    cluster_ids = np.empty(total_cps, dtype=np.int32)
    cp_ranges = np.empty((total_clusters, 2), dtype=np.int32)
    byte_offsets = np.empty(total_clusters + 1, dtype=np.int32)

    for g in range(n_chunks):
        cid = int(cluster_offsets[g]) - 1
        for i in range(int(cp_offsets[g]), int(cp_offsets[g + 1])):
            if boundary_flags[i]:
                cid += 1
                cp_ranges[cid, 0] = i
                byte_offsets[cid] = cp_byte_offsets[i]
            cluster_ids[i] = cid
    for c in range(total_clusters):
        cp_ranges[c, 1] = cp_ranges[c + 1, 0] if c + 1 < total_clusters else total_cps
    byte_offsets[total_clusters] = n_bytes

    return boundary_flags, cluster_ids, cp_ranges, byte_offsets

