"""AksharaScan — GPU-Accelerated Indic Text Processing & Parallel-Prefix Unicode Segmentation."""

from aksharascan.api import (
    AdvisorReport,
    GPUDeviceInfo,
    ModeComparison,
    StreamCluster,
    StreamSegmenter,
    compare_modes,
    cuda_available,
    diagnose,
    explain,
    get_gpu_info,
    list_script_profiles,
    segment,
    segment_batch,
)
from aksharascan.config import (
    BackendDecision,
    BackendType,
    ExecutionMetrics,
    ExplainStep,
    SegmentationConfig,
    SegmentationMode,
    SegmentationResult,
)
from aksharascan.exceptions import (
    AksharaScanError,
    GPUNotAvailableError,
    InvalidUTF8Error,
    UnsupportedModeError,
)

__version__ = "0.1.0"

__all__ = [
    "AdvisorReport",
    "AksharaScanError",
    "BackendDecision",
    "BackendType",
    "ExecutionMetrics",
    "ExplainStep",
    "GPUDeviceInfo",
    "GPUNotAvailableError",
    "InvalidUTF8Error",
    "ModeComparison",
    "SegmentationConfig",
    "SegmentationMode",
    "SegmentationResult",
    "StreamCluster",
    "StreamSegmenter",
    "UnsupportedModeError",
    "__version__",
    "compare_modes",
    "cuda_available",
    "diagnose",
    "explain",
    "get_gpu_info",
    "list_script_profiles",
    "segment",
    "segment_batch",
]

