"""Hierarchical CUDA Blelloch parallel-prefix scan primitives & CuPy comparison.

Implements:
1. Custom shared-memory Blelloch exclusive scan for the non-commutative associative
   `(uint64, compose)` monoid paired with `int32` sum (arbitrary length via recursion).
2. Custom shared-memory Blelloch exclusive scan for `int32` sums.
3. Optional CuPy `cupy.cumsum` backend for fair comparison of custom CUDA scans vs.
   established GPU library scan primitives.
4. Pure-NumPy algorithmic twin (`blelloch_exclusive_scan_u64_reference`) for
   unit-testing the exact up-sweep / down-sweep indexing math without a GPU.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from aksharascan.unicode.automaton import IDENTITY_U64, compose_u64_py

try:
    from numba import cuda, int32, uint64  # type: ignore
    from aksharascan.gpu.kernels import compose_u64_dev

    _HAS_NUMBA_CUDA = True
except Exception:  # pragma: no cover
    cuda = None  # type: ignore
    int32 = uint64 = None  # type: ignore
    _HAS_NUMBA_CUDA = False


def blelloch_exclusive_scan_u64_reference(
    values: np.ndarray,
    *,
    block_size: int = 8,
) -> tuple[np.ndarray, int]:
    """Exact pure-Python simulation of our hierarchical CUDA Blelloch scan over `(uint64, compose)`.

    Mirrors the exact up-sweep / down-sweep index math and multi-level block recursion
    used on the GPU, allowing deterministic verification across arbitrary lengths & block sizes.
    """
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError("block_size must be a power of 2.")
    n = int(values.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.uint64), int(IDENTITY_U64)

    n_blocks = (n + block_size - 1) // block_size
    local_prefix = np.empty(n, dtype=np.uint64)
    block_totals = np.empty(n_blocks, dtype=np.uint64)
    id_val = int(IDENTITY_U64)

    for b in range(n_blocks):
        s = [
            int(values[b * block_size + t]) if (b * block_size + t) < n else id_val
            for t in range(block_size)
        ]
        # Up-sweep
        offset = 1
        while offset < block_size:
            step = offset << 1
            for tid in range(step - 1, block_size, step):
                s[tid] = compose_u64_py(s[tid - offset], s[tid])
            offset = step
        block_totals[b] = np.uint64(s[block_size - 1])
        s[block_size - 1] = id_val
        # Down-sweep
        offset = block_size >> 1
        while offset >= 1:
            step = offset << 1
            for tid in range(step - 1, block_size, step):
                left = tid - offset
                t_left = s[left]
                s[left] = s[tid]
                s[tid] = compose_u64_py(s[tid], t_left)
            offset >>= 1
        for t in range(block_size):
            idx = b * block_size + t
            if idx < n:
                local_prefix[idx] = np.uint64(s[t])

    if n_blocks == 1:
        return local_prefix, int(block_totals[0])

    block_prefix, grand_total = blelloch_exclusive_scan_u64_reference(
        block_totals, block_size=block_size
    )
    out = np.empty(n, dtype=np.uint64)
    for i in range(n):
        b = i // block_size
        out[i] = np.uint64(compose_u64_py(int(block_prefix[b]), int(local_prefix[i])))
    return out, grand_total


if _HAS_NUMBA_CUDA:

    @lru_cache(maxsize=8)
    def _get_blelloch_monoid_int_block_kernel(block_size: int) -> Any:
        BS = int(block_size)

        @cuda.jit
        def _kernel(in_T, in_i, out_T, out_i, blk_T, blk_i, n: int32):
            tid = cuda.threadIdx.x
            bid = cuda.blockIdx.x
            gid = bid * BS + tid

            s_T = cuda.shared.array(BS, dtype=uint64)
            s_i = cuda.shared.array(BS, dtype=int32)

            if gid < n:
                s_T[tid] = in_T[gid]
                s_i[tid] = in_i[gid]
            else:
                s_T[tid] = IDENTITY_U64
                s_i[tid] = int32(0)
            cuda.syncthreads()

            offset = int32(1)
            while offset < BS:
                step = offset << 1
                if ((tid + 1) & (step - 1)) == 0:
                    left = tid - offset
                    s_T[tid] = compose_u64_dev(s_T[left], s_T[tid])
                    s_i[tid] = s_i[left] + s_i[tid]
                cuda.syncthreads()
                offset = step

            if tid == BS - 1:
                blk_T[bid] = s_T[tid]
                blk_i[bid] = s_i[tid]
                s_T[tid] = IDENTITY_U64
                s_i[tid] = int32(0)
            cuda.syncthreads()

            offset = BS >> 1
            while offset >= 1:
                step = offset << 1
                if ((tid + 1) & (step - 1)) == 0:
                    left = tid - offset
                    t_left = s_T[left]
                    s_T[left] = s_T[tid]
                    s_T[tid] = compose_u64_dev(s_T[tid], t_left)

                    c_left = s_i[left]
                    s_i[left] = s_i[tid]
                    s_i[tid] = s_i[tid] + c_left
                cuda.syncthreads()
                offset >>= 1

            if gid < n:
                out_T[gid] = s_T[tid]
                out_i[gid] = s_i[tid]

        return _kernel

    @cuda.jit
    def _add_block_prefix_monoid_int_kernel(out_T, out_i, blk_prefix_T, blk_prefix_i, block_size: int32, n: int32):
        gid = cuda.grid(1)
        if gid < n:
            bid = gid // block_size
            out_T[gid] = compose_u64_dev(blk_prefix_T[bid], out_T[gid])
            out_i[gid] = blk_prefix_i[bid] + out_i[gid]

    @lru_cache(maxsize=8)
    def _get_blelloch_int_block_kernel(block_size: int) -> Any:
        BS = int(block_size)

        @cuda.jit
        def _kernel(in_i, out_i, blk_i, n: int32):
            tid = cuda.threadIdx.x
            bid = cuda.blockIdx.x
            gid = bid * BS + tid

            s_i = cuda.shared.array(BS, dtype=int32)
            s_i[tid] = in_i[gid] if gid < n else int32(0)
            cuda.syncthreads()

            offset = int32(1)
            while offset < BS:
                step = offset << 1
                if ((tid + 1) & (step - 1)) == 0:
                    s_i[tid] = s_i[tid - offset] + s_i[tid]
                cuda.syncthreads()
                offset = step

            if tid == BS - 1:
                blk_i[bid] = s_i[tid]
                s_i[tid] = int32(0)
            cuda.syncthreads()

            offset = BS >> 1
            while offset >= 1:
                step = offset << 1
                if ((tid + 1) & (step - 1)) == 0:
                    left = tid - offset
                    c_left = s_i[left]
                    s_i[left] = s_i[tid]
                    s_i[tid] = s_i[tid] + c_left
                cuda.syncthreads()
                offset >>= 1

            if gid < n:
                out_i[gid] = s_i[tid]

        return _kernel

    @cuda.jit
    def _add_block_prefix_int_kernel(out_i, blk_prefix_i, block_size: int32, n: int32):
        gid = cuda.grid(1)
        if gid < n:
            out_i[gid] = blk_prefix_i[gid // block_size] + out_i[gid]


def gpu_exclusive_scan_monoid_and_int(
    d_in_T: Any,
    d_in_i: Any,
    *,
    block_size: int = 256,
) -> tuple[Any, Any, Any, Any]:
    """Hierarchical CUDA exclusive scan over `(uint64 monoid, int32 sum)`.

    Returns `(d_prefix_T, d_prefix_i, d_total_T_1elem, d_total_i_1elem)`.
    """
    n = int(d_in_T.shape[0])
    n_blocks = max(1, (n + block_size - 1) // block_size)
    d_out_T = cuda.device_array(n, dtype=np.uint64)
    d_out_i = cuda.device_array(n, dtype=np.int32)
    d_blk_T = cuda.device_array(n_blocks, dtype=np.uint64)
    d_blk_i = cuda.device_array(n_blocks, dtype=np.int32)

    kernel = _get_blelloch_monoid_int_block_kernel(block_size)
    kernel[n_blocks, block_size](d_in_T, d_in_i, d_out_T, d_out_i, d_blk_T, d_blk_i, n)

    if n_blocks == 1:
        return d_out_T, d_out_i, d_blk_T, d_blk_i

    d_blk_pref_T, d_blk_pref_i, d_grand_T, d_grand_i = gpu_exclusive_scan_monoid_and_int(
        d_blk_T, d_blk_i, block_size=block_size
    )
    _add_block_prefix_monoid_int_kernel[n_blocks, block_size](
        d_out_T, d_out_i, d_blk_pref_T, d_blk_pref_i, block_size, n
    )
    return d_out_T, d_out_i, d_grand_T, d_grand_i


def gpu_exclusive_scan_int(
    d_in_i: Any,
    *,
    block_size: int = 256,
    use_cupy: bool = False,
) -> tuple[Any, int]:
    """Hierarchical CUDA exclusive integer sum (custom Blelloch or optional CuPy cumsum)."""
    n = int(d_in_i.shape[0])
    if use_cupy:
        import cupy as cp  # type: ignore

        cp_in = cp.asarray(d_in_i)
        cp_inc = cp.cumsum(cp_in, dtype=cp.int32)
        total = int(cp_inc[-1].get()) if n > 0 else 0
        cp_exc = cp.empty_like(cp_inc)
        if n > 0:
            cp_exc[0] = 0
            if n > 1:
                cp_exc[1:] = cp_inc[:-1]
        return cuda.as_cuda_array(cp_exc), total

    n_blocks = max(1, (n + block_size - 1) // block_size)
    d_out_i = cuda.device_array(n, dtype=np.int32)
    d_blk_i = cuda.device_array(n_blocks, dtype=np.int32)
    kernel = _get_blelloch_int_block_kernel(block_size)
    kernel[n_blocks, block_size](d_in_i, d_out_i, d_blk_i, n)

    if n_blocks == 1:
        total = int(d_blk_i.copy_to_host()[0]) if n > 0 else 0
        return d_out_i, total

    d_blk_pref, grand_total = gpu_exclusive_scan_int(d_blk_i, block_size=block_size, use_cupy=False)
    _add_block_prefix_int_kernel[n_blocks, block_size](d_out_i, d_blk_pref, block_size, n)
    return d_out_i, grand_total

