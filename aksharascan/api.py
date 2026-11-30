"""Public high-level Python API for AksharaScan."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from aksharascan.config import (
    BackendType,
    ExplainStep,
    SegmentationMode,
    SegmentationResult,
)
from aksharascan.gpu.availability import GPUDeviceInfo, cuda_available, get_gpu_info
from aksharascan.indic import list_script_profiles
from aksharascan.runtime.advisor import AdvisorReport, analyze_execution
from aksharascan.runtime.dispatcher import dispatch_segmentation
from aksharascan.runtime.streaming import StreamCluster, StreamSegmenter
from aksharascan.unicode.icu_bridge import icu_available, segment_with_icu


def segment(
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
    use_cupy_scan: bool = False,
) -> SegmentationResult:
    """Segment `text` into Unicode extended grapheme clusters or Indic orthographic aksharas.

    Args:
        text: Input string or raw UTF-8 buffer (`bytes`, `bytearray`, `np.ndarray[uint8]`).
        mode: `"unicode_grapheme"` (Unicode 17.0.0 UAX #29) or `"indic_akshara"`.
        script_profile: Indic script profile name when `mode="indic_akshara"` (default `"kannada"`).
        backend: `"auto"`, `"cpu"`, `"cpu_reference"`, `"cpu_optimized_serial"`,
            `"cpu_optimized_parallel"`, `"gpu"`, `"gpu_naive"`, or `"gpu_prefix"`.
        chunk_size: Nominal chunk size in bytes for parallel-prefix backends.
        block_size: CUDA thread-block size (power of 2: 64, 128, 256, 512).
        allow_fallback: If True and `"gpu"` is requested without CUDA, transparently fall back
            to CPU while recording `backend_used` and `fallback_reason`.
        return_clusters: Whether to materialize Python `list[str]` clusters.
        return_metrics: Whether to record detailed timing/memory metrics.
        explain: If True, collect per-code-point rule provenance (`result.explanations`).
        strict_utf8: If True, raise `InvalidUTF8Error` on malformed UTF-8 instead of U+FFFD.
        use_cupy_scan: When on CUDA GPU, use CuPy `cumsum` for the integer cluster-ID scan.

    Returns:
        `SegmentationResult` with clusters, code-point ranges, UTF-8 byte offsets,
        boundary flags, cluster IDs, selected backend, and optional execution metrics.
    """
    return dispatch_segmentation(
        text,
        mode=mode,
        script_profile=script_profile,
        backend=backend,
        chunk_size=chunk_size,
        block_size=block_size,
        allow_fallback=allow_fallback,
        return_clusters=return_clusters,
        return_metrics=return_metrics,
        explain=explain,
        strict_utf8=strict_utf8,
        batch_size=1,
        use_cupy_scan=use_cupy_scan,
    )


def segment_batch(
    texts: Sequence[str | bytes],
    *,
    mode: SegmentationMode | str = SegmentationMode.UNICODE_GRAPHEME,
    script_profile: str = "kannada",
    backend: BackendType | str = BackendType.AUTO,
    chunk_size: int = 256,
    block_size: int = 256,
    allow_fallback: bool = False,
    return_clusters: bool = True,
) -> list[SegmentationResult]:
    """Segment a batch of documents by packing into a single contiguous buffer separated by
    `U+001E` (Control — guarantees `GB4`/`GB5` state reset between documents) to amortize
    GPU/parallel launch overhead, then slicing exact per-document results.
    """
    if not texts:
        return []
    if len(texts) == 1:
        return [
            segment(
                texts[0],
                mode=mode,
                script_profile=script_profile,
                backend=backend,
                chunk_size=chunk_size,
                block_size=block_size,
                allow_fallback=allow_fallback,
                return_clusters=return_clusters,
            )
        ]

    # Record Separator U+001E (Control, 1 byte 0x1E) resets automaton state via GB4/GB5
    sep = b"\x1e"
    raw_docs = [
        t.encode("utf-8", errors="surrogatepass") if isinstance(t, str) else bytes(t) for t in texts
    ]
    packed = sep.join(raw_docs)
    combined = dispatch_segmentation(
        packed,
        mode=mode,
        script_profile=script_profile,
        backend=backend,
        chunk_size=chunk_size,
        block_size=block_size,
        allow_fallback=allow_fallback,
        return_clusters=False,
        return_metrics=True,
        batch_size=len(texts),
    )

    # Slice per-document views from combined byte_offsets / boundary_flags / codepoints
    assert combined.cp_byte_offsets is not None and combined.codepoints is not None
    cp_offs = combined.cp_byte_offsets
    b_flags = combined.boundary_flags
    cps = combined.codepoints

    results: list[SegmentationResult] = []
    byte_cursor = 0
    cp_cursor = 0
    total_cps = int(cps.shape[0])

    for doc_idx, raw_doc in enumerate(raw_docs):
        doc_end_byte = byte_cursor + len(raw_doc)
        # Find code-point range matching [byte_cursor, doc_end_byte)
        start_cp = cp_cursor
        while cp_cursor < total_cps and int(cp_offs[cp_cursor]) < doc_end_byte:
            cp_cursor += 1
        end_cp = cp_cursor

        doc_flags = b_flags[start_cp:end_cp].copy()
        if doc_flags.size > 0:
            doc_flags[0] = 1
        doc_cps = cps[start_cp:end_cp].copy()
        doc_cp_offs = (cp_offs[start_cp : end_cp + 1] - byte_cursor).astype(np.int32)
        if doc_cp_offs.size > 0:
            doc_cp_offs[-1] = len(raw_doc)

        starts_local = np.flatnonzero(doc_flags).astype(np.int32)
        n_cl = int(starts_local.shape[0])
        cp_ranges = np.empty((n_cl, 2), dtype=np.int32)
        if n_cl > 0:
            cp_ranges[:, 0] = starts_local
            cp_ranges[:-1, 1] = starts_local[1:]
            cp_ranges[-1, 1] = end_cp - start_cp
        doc_byte_offs = np.empty(n_cl + 1, dtype=np.int32)
        if n_cl > 0:
            doc_byte_offs[:-1] = doc_cp_offs[starts_local]
        doc_byte_offs[-1] = len(raw_doc)
        doc_cluster_ids = (np.cumsum(doc_flags, dtype=np.int32) - 1) if doc_flags.size > 0 else np.empty(0, dtype=np.int32)

        clusters = (
            [
                raw_doc[int(doc_byte_offs[c]) : int(doc_byte_offs[c + 1])].decode("utf-8", errors="replace")
                for c in range(n_cl)
            ]
            if return_clusters
            else None
        )

        results.append(
            SegmentationResult(
                mode=combined.mode,
                script_profile=combined.script_profile,
                backend_used=combined.backend_used,
                clusters=clusters,
                codepoint_ranges=cp_ranges,
                byte_offsets=doc_byte_offs,
                boundary_flags=doc_flags,
                cluster_ids=doc_cluster_ids,
                codepoints=doc_cps,
                cp_byte_offsets=doc_cp_offs,
                metrics=combined.metrics if doc_idx == 0 else None,
                decision=combined.decision,
                fallback_reason=combined.fallback_reason,
                extra={"batch_size": len(texts), "batch_index": doc_idx},
            )
        )

        # Advance past separator byte/cp
        if doc_idx + 1 < len(raw_docs):
            byte_cursor = doc_end_byte + 1
            if cp_cursor < total_cps and int(cps[cp_cursor]) == 0x1E:
                cp_cursor += 1

    return results


def explain(
    text: str,
    *,
    mode: SegmentationMode | str = SegmentationMode.UNICODE_GRAPHEME,
    script_profile: str = "kannada",
) -> list[ExplainStep]:
    """Return detailed per-code-point rule provenance for every boundary decision."""
    res = segment(
        text,
        mode=mode,
        script_profile=script_profile,
        backend="cpu_reference",
        explain=True,
        return_clusters=False,
        return_metrics=False,
    )
    return res.explanations or []


@dataclass(frozen=True)
class ModeComparison:
    """Side-by-side comparison across UAX #29, Indic Akshara, and ICU (when available)."""

    text: str
    unicode_grapheme_clusters: list[str]
    indic_akshara_clusters: list[str]
    icu_clusters: list[str] | None
    unicode_boundaries: list[int]
    indic_boundaries: list[int]
    icu_boundaries: list[int] | None
    disagreement_indices: list[int]
    icu_disagreement_indices: list[int]
    unicode_steps: list[ExplainStep]
    indic_steps: list[ExplainStep]


def _clusters_to_cp_boundaries(clusters: list[str]) -> list[int]:
    flags: list[int] = []
    for cl in clusters:
        for i in range(len(cl)):
            flags.append(1 if i == 0 else 0)
    return flags


def compare_modes(text: str, *, script_profile: str = "kannada") -> ModeComparison:
    """Compare Unicode UAX #29, Indic Akshara, and ICU BreakIterator at every code point."""
    uax_res = segment(text, mode="unicode_grapheme", backend="cpu_reference", explain=True)
    ind_res = segment(
        text,
        mode="indic_akshara",
        script_profile=script_profile,
        backend="cpu_reference",
        explain=True,
    )
    uax_flags = uax_res.boundary_flags.tolist()
    ind_flags = ind_res.boundary_flags.tolist()
    disagreements = [i for i, (a, b) in enumerate(zip(uax_flags, ind_flags)) if a != b]

    icu_clusters: list[str] | None = None
    icu_flags: list[int] | None = None
    icu_disagreements: list[int] = []
    if icu_available():
        icu_clusters = segment_with_icu(text)
        icu_flags = _clusters_to_cp_boundaries(icu_clusters)
        icu_disagreements = [i for i, (a, b) in enumerate(zip(uax_flags, icu_flags)) if a != b]

    return ModeComparison(
        text=text,
        unicode_grapheme_clusters=uax_res.clusters or [],
        indic_akshara_clusters=ind_res.clusters or [],
        icu_clusters=icu_clusters,
        unicode_boundaries=uax_flags,
        indic_boundaries=ind_flags,
        icu_boundaries=icu_flags,
        disagreement_indices=disagreements,
        icu_disagreement_indices=icu_disagreements,
        unicode_steps=uax_res.explanations or [],
        indic_steps=ind_res.explanations or [],
    )


def diagnose(result: SegmentationResult) -> AdvisorReport:
    """Run the GPU Performance Advisor on a `SegmentationResult`."""
    if result.metrics is None:
        raise ValueError("SegmentationResult has no metrics; call segment(..., return_metrics=True).")
    ratio = result.decision.indic_ratio_estimate if result.decision else 0.0
    return analyze_execution(result.metrics, result.backend_used, multibyte_ratio=ratio)


__all__ = [
    "AdvisorReport",
    "GPUDeviceInfo",
    "ModeComparison",
    "StreamCluster",
    "StreamSegmenter",
    "compare_modes",
    "cuda_available",
    "diagnose",
    "explain",
    "get_gpu_info",
    "list_script_profiles",
    "segment",
    "segment_batch",
]

