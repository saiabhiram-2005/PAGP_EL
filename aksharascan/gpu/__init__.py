"""CUDA GPU backend for AksharaScan (fails gracefully when CUDA is unavailable)."""

from aksharascan.gpu.availability import GPUDeviceInfo, cuda_available, cupy_available, get_gpu_info

__all__ = ["GPUDeviceInfo", "cuda_available", "cupy_available", "get_gpu_info"]

