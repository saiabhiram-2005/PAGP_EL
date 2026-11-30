"""Configuration types, enums, and structured result dataclasses for AksharaScan."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import numpy as np


class SegmentationMode(str, Enum):
    """Supported segmentation modes."""

    UNICODE_GRAPHEME = "unicode_grapheme"
    INDIC_AKSHARA = "indic_akshara"


class BackendType(str, Enum):
    """Supported execution backends."""

    AUTO = "auto"
    CPU = "cpu"
    CPU_REFERENCE = "cpu_reference"
    CPU_OPTIMIZED = "cpu_optimized"
    CPU_OPTIMIZED_SERIAL = "cpu_optimized_serial"
    CPU_OPTIMIZED_PARALLEL = "cpu_optimized_parallel"
    GPU = "gpu"
    GPU_NAIVE = "gpu_naive"
    GPU_PREFIX = "gpu_prefix"


@dataclass(frozen=True)
class SegmentationConfig:
    """Configuration options controlling segmentation and execution."""

    mode: SegmentationMode = SegmentationMode.UNICODE_GRAPHEME
    script_profile: str = "kannada"
    backend: BackendType = BackendType.AUTO
    chunk_size: int = 256
    block_size: int = 256
    allow_fallback: bool = False
    return_clusters: bool = True
    return_metrics: bool = True
    explain: bool = False
    strict_utf8: bool = False


@dataclass
class ExecutionMetrics:
    """Timing and memory metrics for a segmentation execution.

    Strictly separates transfer time, kernel-only time, and end-to-end time.
    """

    total_ms: float = 0.0
    decode_ms: float = 0.0
    classify_ms: float = 0.0
    scan_ms: float = 0.0
    h2d_ms: Optional[float] = None
    kernel_ms: Optional[float] = None
    d2h_ms: Optional[float] = None
    extract_ms: float = 0.0
    num_bytes: int = 0
    num_codepoints: int = 0
    num_clusters: int = 0
    chunk_size: int = 0
    block_size: int = 0
    throughput_mb_s: float = 0.0
    kernel_throughput_mb_s: Optional[float] = None
    memory_bytes_allocated: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_ms": self.total_ms,
            "decode_ms": self.decode_ms,
            "classify_ms": self.classify_ms,
            "scan_ms": self.scan_ms,
            "h2d_ms": self.h2d_ms,
            "kernel_ms": self.kernel_ms,
            "d2h_ms": self.d2h_ms,
            "extract_ms": self.extract_ms,
            "num_bytes": self.num_bytes,
            "num_codepoints": self.num_codepoints,
            "num_clusters": self.num_clusters,
            "chunk_size": self.chunk_size,
            "block_size": self.block_size,
            "throughput_mb_s": self.throughput_mb_s,
            "kernel_throughput_mb_s": self.kernel_throughput_mb_s,
            "memory_bytes_allocated": self.memory_bytes_allocated,
        }


@dataclass(frozen=True)
class ExplainStep:
    """Per-code-point explanation of a boundary decision."""

    index: int
    codepoint: int
    char: str
    utf8_offset: int
    utf8_length: int
    unicode_name: str
    symbol_class: str
    gcb_property: str
    incb_property: str
    prev_state: str
    next_state: str
    is_boundary: bool
    rule_id: str
    reason: str
    cluster_id: int


@dataclass
class BackendDecision:
    """Transparent record explaining why the adaptive runtime chose a backend."""

    requested_backend: str
    selected_backend: str
    gpu_available: bool
    reason: str
    num_bytes: int
    batch_size: int = 1
    indic_ratio_estimate: float = 0.0
    break_even_bytes: int = 0
    estimated_cpu_ms: Optional[float] = None
    estimated_gpu_total_ms: Optional[float] = None
    estimated_h2d_ms: Optional[float] = None
    fallback_occurred: bool = False


@dataclass
class SegmentationResult:
    """Structured output returned by `aksharascan.segment()`."""

    mode: str
    script_profile: Optional[str]
    backend_used: str
    clusters: Optional[list[str]]
    codepoint_ranges: np.ndarray  # shape (num_clusters, 2) int32 [start_cp, end_cp)
    byte_offsets: np.ndarray  # shape (num_clusters + 1,) int32 UTF-8 byte boundaries
    boundary_flags: np.ndarray  # shape (num_codepoints,) uint8 (1 at cluster start, 0 otherwise)
    cluster_ids: np.ndarray  # shape (num_codepoints,) int32 (0-based cluster index per code point)
    codepoints: Optional[np.ndarray] = None  # shape (num_codepoints,) int32
    cp_byte_offsets: Optional[np.ndarray] = None  # shape (num_codepoints + 1,) int32
    metrics: Optional[ExecutionMetrics] = None
    decision: Optional[BackendDecision] = None
    explanations: Optional[list[ExplainStep]] = None
    fallback_reason: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def num_clusters(self) -> int:
        return int(self.codepoint_ranges.shape[0])

    @property
    def num_codepoints(self) -> int:
        return int(self.boundary_flags.shape[0])

