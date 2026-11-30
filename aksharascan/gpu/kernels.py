"""CUDA device functions and kernels for AksharaScan (Numba CUDA).

Provides:
- Register-resident 64-bit transformation-monoid device primitives (`compose_u64_dev`,
  `apply_u64_dev`, `broadcast_u64_dev`).
- Self-synchronizing UTF-8 alignment & decoding device helpers.
- Naive GPU baseline kernels (uncoarsened element-wise classification + O(N log N)
  global-memory Hillis-Steele prefix scan).
- Optimized parallel-prefix kernels:
  - Fused UTF-8 aligned chunk summary (synchronizing fast-path) + intra-block Blelloch scan.
  - Fused local segmentation + boundary emission + intra-block cluster-count Blelloch scan.
  - Parallel cluster-ID and cluster byte-offset scatter.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from aksharascan.unicode.automaton import BROADCAST_MUL_U64, IDENTITY_U64
from aksharascan.unicode.decoder import REPLACEMENT_CHAR

_ZERO_U64 = np.uint64(0)
_MASK_4_U64 = np.uint64(0xF)
_TWO_U64 = np.uint64(2)
_FOUR_U64 = np.uint64(4)
_REPL_I32 = np.int32(REPLACEMENT_CHAR)

try:
    from numba import cuda, int32, uint8, uint64  # type: ignore

    _HAS_NUMBA_CUDA = True
except Exception:  # pragma: no cover - graceful import on environments without numba.cuda
    cuda = None  # type: ignore
    int32 = uint8 = uint64 = None  # type: ignore
    _HAS_NUMBA_CUDA = False


if _HAS_NUMBA_CUDA:

    @cuda.jit(device=True, inline=True)
    def compose_u64_dev(a: uint64, b: uint64) -> uint64:
        """Associative composition (a (+) b)(s) = b(a(s)) in GPU registers."""
        res = _ZERO_U64
        mask = _MASK_4_U64
        for s in range(16):
            shift = uint64(s) << _TWO_U64
            mid = (a >> shift) & mask
            out = (b >> (mid << _TWO_U64)) & mask
            res |= out << shift
        return res

    @cuda.jit(device=True, inline=True)
    def apply_u64_dev(t: uint64, state: int32) -> int32:
        """Evaluate packed uint64 transition function `t` at `state`."""
        shift = uint64(state) << _TWO_U64
        return int32((t >> shift) & _MASK_4_U64)

    @cuda.jit(device=True, inline=True)
    def broadcast_u64_dev(state: int32) -> uint64:
        """Construct constant uint64 transition function T(s) = state for all s."""
        return (uint64(state) & _MASK_4_U64) * BROADCAST_MUL_U64

    @cuda.jit(device=True, inline=True)
    def align_utf8_lead_dev(utf8, pos: int32, n_bytes: int32) -> int32:
        """Advance `pos` to the nearest UTF-8 non-continuation byte (or n_bytes)."""
        p = int32(pos)
        while p < n_bytes and (utf8[p] & 0xC0) == 0x80:
            p = int32(p + 1)
        return p

    @cuda.jit(device=True, inline=True)
    def decode_one_utf8_dev(utf8, pos: int32, end: int32):
        """Decode one UTF-8 scalar at `utf8[pos:end]`. Returns `(int32(cp), int32(next_pos))`."""
        b0 = int32(utf8[pos])
        if b0 < 0x80:
            return b0, int32(pos + 1)
        if (b0 & 0xE0) == 0xC0:
            if pos + 1 < end:
                b1 = int32(utf8[pos + 1])
                if (b1 & 0xC0) == 0x80:
                    cp = int32(((b0 & 0x1F) << 6) | (b1 & 0x3F))
                    if cp >= 0x80:
                        return cp, int32(pos + 2)
            return _REPL_I32, int32(pos + 1)
        if (b0 & 0xF0) == 0xE0:
            if pos + 2 < end:
                b1 = int32(utf8[pos + 1])
                b2 = int32(utf8[pos + 2])
                if (b1 & 0xC0) == 0x80 and (b2 & 0xC0) == 0x80:
                    cp = int32(((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F))
                    if cp >= 0x800 and not (0xD800 <= cp <= 0xDFFF):
                        return cp, int32(pos + 3)
            return _REPL_I32, int32(pos + 1)
        if (b0 & 0xF8) == 0xF0:
            if pos + 3 < end:
                b1 = int32(utf8[pos + 1])
                b2 = int32(utf8[pos + 2])
                b3 = int32(utf8[pos + 3])
                if (b1 & 0xC0) == 0x80 and (b2 & 0xC0) == 0x80 and (b3 & 0xC0) == 0x80:
                    cp = int32(
                        ((b0 & 0x07) << 18)
                        | ((b1 & 0x3F) << 12)
                        | ((b2 & 0x3F) << 6)
                        | (b3 & 0x3F)
                    )
                    if 0x10000 <= cp <= 0x10FFFF:
                        return cp, int32(pos + 4)
            return _REPL_I32, int32(pos + 1)
        return _REPL_I32, int32(pos + 1)

    # =========================================================================
    # NAIVE GPU BASELINE KERNELS (Uncoarsened O(N log N) Global Hillis-Steele)
    # =========================================================================

    @cuda.jit
    def classify_and_init_transitions_kernel(
        codepoints,
        stage1,
        stage2,
        sym_u64,
        symbols_out,
        trans_out,
    ):
        """Naive Stage 1: 1 thread per code point classifies & emits per-element uint64 T."""
        i = cuda.grid(1)
        n = codepoints.shape[0]
        if i < n:
            cp = codepoints[i]
            sym = stage2[(int32(stage1[cp >> 8]) << 8) | (cp & 0xFF)]
            symbols_out[i] = sym
            trans_out[i] = sym_u64[sym]

    @cuda.jit
    def hillis_steele_step_u64_kernel(src, dst, stride: int32, n: int32):
        """Naive Stage 2: One global-memory Hillis-Steele inclusive scan step on uint64 monoid."""
        i = cuda.grid(1)
        if i < n:
            if i >= stride:
                dst[i] = compose_u64_dev(src[i - stride], src[i])
            else:
                dst[i] = src[i]

    @cuda.jit
    def naive_emit_boundaries_kernel(
        symbols,
        inclusive_T,
        break_flag,
        initial_state: int32,
        boundary_flags_out,
    ):
        """Naive Stage 3: Emit boundary flag using exclusive prefix (inclusive_T[i-1])."""
        i = cuda.grid(1)
        n = symbols.shape[0]
        if i < n:
            if i == 0:
                state = initial_state
            else:
                state = apply_u64_dev(inclusive_T[i - 1], initial_state)
            sym = symbols[i]
            boundary_flags_out[i] = break_flag[state, sym]

    @cuda.jit
    def hillis_steele_step_i32_kernel(src, dst, stride: int32, n: int32):
        """Naive Stage 4: Global-memory Hillis-Steele inclusive integer sum for cluster IDs."""
        i = cuda.grid(1)
        if i < n:
            if i >= stride:
                dst[i] = src[i - stride] + src[i]
            else:
                dst[i] = src[i]

    @cuda.jit
    def u8_to_i32_kernel(src_u8, dst_i32):
        i = cuda.grid(1)
        if i < src_u8.shape[0]:
            dst_i32[i] = int32(src_u8[i])

    @cuda.jit
    def decrement_i32_kernel(arr):
        i = cuda.grid(1)
        if i < arr.shape[0]:
            arr[i] = arr[i] - 1

    # =========================================================================
    # OPTIMIZED PARALLEL-PREFIX GPU KERNELS (Coarsened Shared-Memory Blelloch)
    # =========================================================================

    @lru_cache(maxsize=8)
    def get_fused_chunk_summary_kernel(block_size: int) -> Any:
        """Factory returning a fused chunk-summary + intra-block Blelloch scan kernel
        specialized for power-of-2 `block_size` (enabling static CUDA shared memory).
        """
        if block_size <= 0 or (block_size & (block_size - 1)) != 0:
            raise ValueError(f"block_size must be a power of 2, got {block_size}.")
        BS = int(block_size)

        @cuda.jit
        def _kernel(
            utf8,
            n_bytes: int32,
            chunk_bytes: int32,
            n_chunks: int32,
            stage1,
            stage2,
            next_state,
            sym_u64,
            is_const,
            const_target,
            local_prefix_T,
            local_prefix_cp,
            block_T,
            block_cp,
        ):
            tid = cuda.threadIdx.x
            bid = cuda.blockIdx.x
            gid = bid * BS + tid

            s_T = cuda.shared.array(BS, dtype=uint64)
            s_cp = cuda.shared.array(BS, dtype=int32)

            if gid < n_chunks:
                start = int32(0) if gid == 0 else align_utf8_lead_dev(utf8, gid * chunk_bytes, n_bytes)
                end = (
                    n_bytes
                    if gid == n_chunks - 1
                    else align_utf8_lead_dev(utf8, (gid + 1) * chunk_bytes, n_bytes)
                )

                pos = start
                cnt = int32(0)
                collapsed = False
                scalar_state = int32(0)
                acc_T = IDENTITY_U64

                while pos < end:
                    cp, nxt_pos = decode_one_utf8_dev(utf8, pos, end)
                    sym = int32(stage2[(int32(stage1[cp >> 8]) << 8) | (cp & 0xFF)])
                    if collapsed:
                        scalar_state = int32(next_state[scalar_state, sym])
                    else:
                        if is_const[sym] != 0:
                            collapsed = True
                            scalar_state = int32(const_target[sym])
                        else:
                            acc_T = compose_u64_dev(acc_T, sym_u64[sym])
                    cnt += 1
                    pos = nxt_pos

                s_T[tid] = broadcast_u64_dev(scalar_state) if collapsed else acc_T
                s_cp[tid] = cnt
            else:
                s_T[tid] = IDENTITY_U64
                s_cp[tid] = int32(0)

            cuda.syncthreads()

            # Blelloch Up-Sweep (monoid + int sum fused)
            offset = int32(1)
            while offset < BS:
                step = offset << 1
                if ((tid + 1) & (step - 1)) == 0:
                    left = tid - offset
                    s_T[tid] = compose_u64_dev(s_T[left], s_T[tid])
                    s_cp[tid] = s_cp[left] + s_cp[tid]
                cuda.syncthreads()
                offset = step

            # Save block totals and clear root to identity
            if tid == BS - 1:
                block_T[bid] = s_T[tid]
                block_cp[bid] = s_cp[tid]
                s_T[tid] = IDENTITY_U64
                s_cp[tid] = int32(0)
            cuda.syncthreads()

            # Blelloch Down-Sweep (preserving exact left-to-right non-commutative order)
            offset = BS >> 1
            while offset >= 1:
                step = offset << 1
                if ((tid + 1) & (step - 1)) == 0:
                    left = tid - offset
                    t_left = s_T[left]
                    s_T[left] = s_T[tid]
                    s_T[tid] = compose_u64_dev(s_T[tid], t_left)

                    c_left = s_cp[left]
                    s_cp[left] = s_cp[tid]
                    s_cp[tid] = s_cp[tid] + c_left
                cuda.syncthreads()
                offset >>= 1

            if gid < n_chunks:
                local_prefix_T[gid] = s_T[tid]
                local_prefix_cp[gid] = s_cp[tid]

        return _kernel

    @lru_cache(maxsize=8)
    def get_fused_local_segment_kernel(block_size: int) -> Any:
        """Factory returning fused local segmentation + intra-block Blelloch cluster-count scan."""
        if block_size <= 0 or (block_size & (block_size - 1)) != 0:
            raise ValueError(f"block_size must be a power of 2, got {block_size}.")
        BS = int(block_size)

        @cuda.jit
        def _kernel(
            utf8,
            n_bytes: int32,
            chunk_bytes: int32,
            n_chunks: int32,
            initial_state: int32,
            stage1,
            stage2,
            next_state,
            break_flag,
            local_prefix_T,
            local_prefix_cp,
            block_prefix_T,
            block_prefix_cp,
            boundary_flags,
            codepoints,
            cp_byte_offsets,
            local_cluster_prefix,
            block_cluster_counts,
        ):
            tid = cuda.threadIdx.x
            bid = cuda.blockIdx.x
            gid = bid * BS + tid

            s_cl = cuda.shared.array(BS, dtype=int32)

            if gid < n_chunks:
                start = int32(0) if gid == 0 else align_utf8_lead_dev(utf8, gid * chunk_bytes, n_bytes)
                end = (
                    n_bytes
                    if gid == n_chunks - 1
                    else align_utf8_lead_dev(utf8, (gid + 1) * chunk_bytes, n_bytes)
                )

                in_T = compose_u64_dev(block_prefix_T[bid], local_prefix_T[gid])
                state = apply_u64_dev(in_T, initial_state)
                cp_idx = block_prefix_cp[bid] + local_prefix_cp[gid]

                pos = start
                local_clusters = int32(0)

                while pos < end:
                    cp, nxt_pos = decode_one_utf8_dev(utf8, pos, end)
                    codepoints[cp_idx] = cp
                    cp_byte_offsets[cp_idx] = pos
                    sym = int32(stage2[(int32(stage1[cp >> 8]) << 8) | (cp & 0xFF)])
                    brk = break_flag[state, sym]
                    boundary_flags[cp_idx] = brk
                    if brk != 0:
                        local_clusters += 1
                    state = int32(next_state[state, sym])
                    cp_idx += 1
                    pos = nxt_pos

                s_cl[tid] = local_clusters
            else:
                s_cl[tid] = int32(0)

            cuda.syncthreads()

            # Intra-block Blelloch exclusive sum over local_clusters
            offset = int32(1)
            while offset < BS:
                step = offset << 1
                if ((tid + 1) & (step - 1)) == 0:
                    s_cl[tid] = s_cl[tid - offset] + s_cl[tid]
                cuda.syncthreads()
                offset = step

            if tid == BS - 1:
                block_cluster_counts[bid] = s_cl[tid]
                s_cl[tid] = int32(0)
            cuda.syncthreads()

            offset = BS >> 1
            while offset >= 1:
                step = offset << 1
                if ((tid + 1) & (step - 1)) == 0:
                    left = tid - offset
                    c_left = s_cl[left]
                    s_cl[left] = s_cl[tid]
                    s_cl[tid] = s_cl[tid] + c_left
                cuda.syncthreads()
                offset >>= 1

            if gid < n_chunks:
                local_cluster_prefix[gid] = s_cl[tid]

        return _kernel

    @cuda.jit
    def emit_cluster_ids_and_offsets_kernel(
        n_chunks: int32,
        total_cps: int32,
        total_clusters: int32,
        n_bytes: int32,
        block_size: int32,
        local_prefix_cp,
        block_prefix_cp,
        local_cluster_prefix,
        block_cluster_prefix,
        boundary_flags,
        cp_byte_offsets,
        cluster_ids,
        cluster_cp_starts,
        cluster_byte_offsets,
    ):
        """Parallel Pass 3: Scatter exact cluster_ids, cluster_cp_starts, and cluster_byte_offsets."""
        gid = cuda.grid(1)
        if gid < n_chunks:
            bid = gid // block_size
            start_cp = block_prefix_cp[bid] + local_prefix_cp[gid]
            if gid + 1 < n_chunks:
                nxt_bid = (gid + 1) // block_size
                end_cp = block_prefix_cp[nxt_bid] + local_prefix_cp[gid + 1]
            else:
                end_cp = total_cps

            cid = block_cluster_prefix[bid] + local_cluster_prefix[gid] - 1
            for i in range(start_cp, end_cp):
                if boundary_flags[i] != 0:
                    cid += 1
                    cluster_cp_starts[cid] = i
                    cluster_byte_offsets[cid] = cp_byte_offsets[i]
                cluster_ids[i] = cid

        if gid == 0:
            cp_byte_offsets[total_cps] = n_bytes
            cluster_cp_starts[total_clusters] = total_cps
            cluster_byte_offsets[total_clusters] = n_bytes

