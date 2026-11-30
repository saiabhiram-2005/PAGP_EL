"""Execution dispatcher resolving mode, script profile, and backend transparently."""

from __future__ import annotations

import numpy as np

from aksharascan.config import (
    BackendType,
    SegmentationMode,
    SegmentationResult,
)
from aksharascan.cpu.optimized import (
    segment_cpu_optimized_parallel,
    segment_cpu_optimized_serial,
)
from aksharascan.cpu.reference import segment_cpu_reference
from aksharascan.exceptions import UnsupportedModeError
from aksharascan.gpu.execution import segment_gpu_naive, segment_gpu_prefix
from aksharascan.indic import get_indic_automaton
from aksharascan.runtime.adaptive import select_backend
from aksharascan.unicode.automaton import AutomatonSpec
from aksharascan.unicode.decoder import ensure_utf8_bytes
from aksharascan.unicode.grapheme import get_uax29_automaton


def resolve_automaton(
    mode: SegmentationMode | str,
    script_profile: str = "kannada",
) -> AutomatonSpec:
    """Resolve `(mode, script_profile)` to its compiled 16-state `AutomatonSpec`."""
    try:
        m = SegmentationMode(mode) if isinstance(mode, str) else mode
    except ValueError as exc:
        valid = ", ".join(x.value for x in SegmentationMode)
        raise UnsupportedModeError(f"Unknown mode {mode!r}. Valid modes: {valid}") from exc

    if m == SegmentationMode.UNICODE_GRAPHEME:
        return get_uax29_automaton()
    if m == SegmentationMode.INDIC_AKSHARA:
        return get_indic_automaton(script_profile)
    raise UnsupportedModeError(f"Unsupported segmentation mode: {m!r}")


def dispatch_segmentation(
    text: str | bytes | bytearray | np.ndarray,
    *,
    mode: SegmentationMode | str = SegmentationMode.UNICODE_GRAPHEME,
    script_profile: str = "kannada",
    backend: BackendType | str = BackendType.AUTO,
    chunk_size: int = 256,
    block_size: int = 256,
    allow_fallback: bool = False,
    return_clusters: bool = True,
    return_metrics: bool = True,
    explain: bool = False,
    strict_utf8: bool = False,
    batch_size: int = 1,
    use_cupy_scan: bool = False,
) -> SegmentationResult:
    """Resolve automaton and execute segmentation on the selected backend."""
    spec = resolve_automaton(mode, script_profile)
    utf8 = ensure_utf8_bytes(text)
    decision = select_backend(
        utf8,
        requested=backend,
        batch_size=batch_size,
        allow_fallback=allow_fallback,
        explain=explain,
    )

    chosen = decision.selected_backend
    if chosen == "cpu_reference":
        res = segment_cpu_reference(
            utf8.tobytes(),
            spec,
            return_clusters=return_clusters,
            return_metrics=return_metrics,
            explain=explain,
            strict_utf8=strict_utf8,
        )
    elif chosen == "cpu_optimized_serial":
        res = segment_cpu_optimized_serial(
            utf8,
            spec,
            return_clusters=return_clusters,
            return_metrics=return_metrics,
            strict_utf8=strict_utf8,
        )
    elif chosen == "cpu_optimized_parallel":
        # Use measured Apple Silicon / multi-core sweet-spot chunk size unless explicitly overridden
        cpu_chunk = chunk_size if chunk_size != 256 else 16384
        res = segment_cpu_optimized_parallel(
            utf8,
            spec,
            chunk_size=cpu_chunk,
            return_clusters=return_clusters,
            return_metrics=return_metrics,
            strict_utf8=strict_utf8,
        )
    elif chosen == "gpu_naive":
        res = segment_gpu_naive(
            utf8,
            spec,
            block_size=block_size,
            return_clusters=return_clusters,
            return_metrics=return_metrics,
        )
    elif chosen == "gpu_prefix":
        res = segment_gpu_prefix(
            utf8,
            spec,
            chunk_size=chunk_size,
            block_size=block_size,
            use_cupy_scan=use_cupy_scan,
            return_clusters=return_clusters,
            return_metrics=return_metrics,
        )
    else:
        raise UnsupportedModeError(f"Unknown backend selected: {chosen!r}")

    res.decision = decision
    if decision.fallback_occurred:
        res.fallback_reason = decision.reason
    return res
