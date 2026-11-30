"""Honest CUDA and CuPy hardware availability detection and device diagnostics.

Never misrepresents simulator mode (`NUMBA_ENABLE_CUDASIM=1`) as a real GPU.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Optional


@dataclass(frozen=True)
class GPUDeviceInfo:
    """Snapshot of CUDA GPU hardware and runtime availability."""

    available: bool
    is_simulator: bool = False
    name: str = "Unavailable"
    compute_capability: Optional[tuple[int, int]] = None
    multiprocessor_count: Optional[int] = None
    total_memory_bytes: Optional[int] = None
    free_memory_bytes: Optional[int] = None
    cuda_runtime_version: Optional[str] = None
    numba_cuda_version: Optional[str] = None
    cupy_available: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "is_simulator": self.is_simulator,
            "name": self.name,
            "compute_capability": list(self.compute_capability) if self.compute_capability else None,
            "multiprocessor_count": self.multiprocessor_count,
            "total_memory_bytes": self.total_memory_bytes,
            "free_memory_bytes": self.free_memory_bytes,
            "cuda_runtime_version": self.cuda_runtime_version,
            "numba_cuda_version": self.numba_cuda_version,
            "cupy_available": self.cupy_available,
            "reason": self.reason,
        }


def cupy_available() -> bool:
    """Return True if CuPy is importable and detects at least one CUDA device."""
    try:
        import cupy as cp  # type: ignore

        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def is_cudasim_enabled() -> bool:
    """Return True if Numba's CPU-side CUDA simulator is active via environment variable."""
    return os.environ.get("NUMBA_ENABLE_CUDASIM", "0") == "1"


@lru_cache(maxsize=1)
def get_gpu_info(*, allow_simulator: bool = False) -> GPUDeviceInfo:
    """Detect CUDA GPU device properties without raising on CPU-only machines."""
    sim_mode = is_cudasim_enabled()
    has_cupy = cupy_available()

    if sim_mode and not allow_simulator:
        return GPUDeviceInfo(
            available=False,
            is_simulator=True,
            name="Numba CUDASIM (CPU Simulator — not a real GPU)",
            cupy_available=False,
            reason="NUMBA_ENABLE_CUDASIM=1 is set; simulator is for functional testing only.",
        )

    numba_cuda_ver: Optional[str] = None
    try:
        import numba_cuda  # type: ignore

        numba_cuda_ver = getattr(numba_cuda, "__version__", "installed")
    except Exception:
        pass

    try:
        from numba import cuda  # type: ignore
    except Exception as exc:
        return GPUDeviceInfo(
            available=False,
            is_simulator=sim_mode,
            cupy_available=has_cupy,
            numba_cuda_version=numba_cuda_ver,
            reason=f"numba.cuda unavailable: {exc}",
        )

    try:
        if not cuda.is_available():
            return GPUDeviceInfo(
                available=False,
                is_simulator=sim_mode,
                cupy_available=has_cupy,
                numba_cuda_version=numba_cuda_ver,
                reason="No NVIDIA CUDA driver / GPU device detected on this machine.",
            )
        if sim_mode:
            return GPUDeviceInfo(
                available=True,
                is_simulator=True,
                name="Numba CUDASIM (Functional Verification)",
                compute_capability=(0, 0),
                multiprocessor_count=1,
                cupy_available=False,
                numba_cuda_version=numba_cuda_ver,
                reason="Running under NUMBA_ENABLE_CUDASIM=1 for functional verification.",
            )

        dev = cuda.get_current_device()
        raw_name = getattr(dev, "name", b"NVIDIA CUDA GPU")
        dev_name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        cc = tuple(getattr(dev, "compute_capability", (0, 0)))
        sm_count = getattr(dev, "MULTIPROCESSOR_COUNT", None)

        free_mem = None
        total_mem = None
        try:
            ctx = cuda.current_context()
            free_mem, total_mem = ctx.get_memory_info()
        except Exception:
            pass

        runtime_ver: Optional[str] = None
        try:
            rv = cuda.runtime.get_version()
            runtime_ver = f"{rv[0]}.{rv[1]}" if isinstance(rv, tuple) else str(rv)
        except Exception:
            pass

        return GPUDeviceInfo(
            available=True,
            is_simulator=False,
            name=dev_name,
            compute_capability=cc,  # type: ignore[arg-type]
            multiprocessor_count=int(sm_count) if sm_count is not None else None,
            total_memory_bytes=int(total_mem) if total_mem is not None else None,
            free_memory_bytes=int(free_mem) if free_mem is not None else None,
            cuda_runtime_version=runtime_ver,
            numba_cuda_version=numba_cuda_ver,
            cupy_available=has_cupy,
            reason="CUDA GPU detected and initialized successfully.",
        )
    except Exception as exc:
        return GPUDeviceInfo(
            available=False,
            is_simulator=sim_mode,
            cupy_available=has_cupy,
            numba_cuda_version=numba_cuda_ver,
            reason=f"CUDA probe failed: {exc}",
        )


def cuda_available(*, allow_simulator: bool = False) -> bool:
    """Return True if a usable CUDA GPU is available."""
    return get_gpu_info(allow_simulator=allow_simulator).available


def clear_gpu_info_cache() -> None:
    """Clear cached GPU probe results (useful in tests)."""
    get_gpu_info.cache_clear()

