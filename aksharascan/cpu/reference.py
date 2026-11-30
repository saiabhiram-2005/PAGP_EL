"""Pure-Python CPU reference implementation with optional rule-level explainability.

Serves as the transparent, readable gold standard for verifying all optimized CPU
and GPU parallel-prefix implementations.
"""

from __future__ import annotations

import time
import unicodedata

import numpy as np

from aksharascan.config import ExecutionMetrics, ExplainStep, SegmentationResult
from aksharascan.unicode.automaton import AutomatonSpec
from aksharascan.unicode.decoder import decode_utf8_reference
from aksharascan.unicode.properties import SYMBOL_ID_TO_PROPERTIES


def _unicode_name_safe(cp: int) -> str:
    try:
        return unicodedata.name(chr(cp))
    except ValueError:
        if cp == 0x000A:
            return "LINE FEED (LF)"
        if cp == 0x000D:
            return "CARRIAGE RETURN (CR)"
        if cp < 0x20 or (0x7F <= cp <= 0x9F):
            return f"CONTROL U+{cp:04X}"
        return f"U+{cp:04X}"


def _property_labels(sym_id: int, spec: AutomatonSpec) -> tuple[str, str]:
    if sym_id in SYMBOL_ID_TO_PROPERTIES:
        gcb, ext_pict, incb = SYMBOL_ID_TO_PROPERTIES[sym_id]
        gcb_label = f"{gcb} (ExtPict)" if ext_pict else gcb
        return gcb_label, incb
    return spec.symbol_names[sym_id], "Script-Specific"


def segment_cpu_reference(
    text: str | bytes | bytearray,
    spec: AutomatonSpec,
    *,
    return_clusters: bool = True,
    return_metrics: bool = True,
    explain: bool = False,
    strict_utf8: bool = False,
) -> SegmentationResult:
    """Execute pure-Python sequential reference segmentation for `spec`."""
    t0 = time.perf_counter()
    raw_bytes, cps, offsets = decode_utf8_reference(text, strict=strict_utf8)
    t_dec = time.perf_counter()

    n = len(cps)
    boundary_flags = np.zeros(n, dtype=np.uint8)
    cluster_ids = np.zeros(n, dtype=np.int32)
    cluster_cp_starts: list[int] = []
    cluster_byte_starts: list[int] = []
    explanations: list[ExplainStep] | None = [] if explain else None

    stage1 = spec.stage1
    stage2 = spec.stage2
    next_state_tbl = spec.next_state
    break_tbl = spec.break_flag
    rule_tbl = spec.rule_id

    state = spec.initial_state
    current_cluster = -1

    for i in range(n):
        cp = cps[i]
        sym = int(stage2[(int(stage1[cp >> 8]) << 8) | (cp & 0xFF)])
        brk = int(break_tbl[state, sym])
        nxt = int(next_state_tbl[state, sym])
        rid = int(rule_tbl[state, sym])

        if brk:
            current_cluster += 1
            cluster_cp_starts.append(i)
            cluster_byte_starts.append(offsets[i])
            boundary_flags[i] = 1
        cluster_ids[i] = current_cluster

        if explanations is not None:
            gcb_lbl, incb_lbl = _property_labels(sym, spec)
            explanations.append(
                ExplainStep(
                    index=i,
                    codepoint=cp,
                    char=chr(cp),
                    utf8_offset=offsets[i],
                    utf8_length=offsets[i + 1] - offsets[i],
                    unicode_name=_unicode_name_safe(cp),
                    symbol_class=spec.symbol_names[sym],
                    gcb_property=gcb_lbl,
                    incb_property=incb_lbl,
                    prev_state=spec.state_names[state],
                    next_state=spec.state_names[nxt],
                    is_boundary=bool(brk),
                    rule_id=spec.rule_names[rid],
                    reason=spec.rule_descriptions[rid],
                    cluster_id=current_cluster,
                )
            )
        state = nxt

    t_scan = time.perf_counter()

    num_clusters = len(cluster_cp_starts)
    cp_ranges = np.empty((num_clusters, 2), dtype=np.int32)
    for c in range(num_clusters):
        cp_ranges[c, 0] = cluster_cp_starts[c]
        cp_ranges[c, 1] = cluster_cp_starts[c + 1] if c + 1 < num_clusters else n

    cluster_byte_starts.append(len(raw_bytes))
    byte_offsets = np.asarray(cluster_byte_starts, dtype=np.int32)

    clusters: list[str] | None = None
    if return_clusters:
        clusters = [
            raw_bytes[byte_offsets[c] : byte_offsets[c + 1]].decode("utf-8", errors="replace")
            for c in range(num_clusters)
        ]

    t_end = time.perf_counter()

    metrics: ExecutionMetrics | None = None
    if return_metrics:
        total_ms = (t_end - t0) * 1000.0
        n_bytes = len(raw_bytes)
        mb_s = (n_bytes / 1e6) / (total_ms / 1000.0) if total_ms > 0 else 0.0
        metrics = ExecutionMetrics(
            total_ms=total_ms,
            decode_ms=(t_dec - t0) * 1000.0,
            classify_ms=0.0,
            scan_ms=(t_scan - t_dec) * 1000.0,
            extract_ms=(t_end - t_scan) * 1000.0,
            num_bytes=n_bytes,
            num_codepoints=n,
            num_clusters=num_clusters,
            chunk_size=n,
            block_size=1,
            throughput_mb_s=mb_s,
            memory_bytes_allocated=int(
                boundary_flags.nbytes + cluster_ids.nbytes + cp_ranges.nbytes + byte_offsets.nbytes
            ),
        )

    return SegmentationResult(
        mode=spec.mode,
        script_profile=spec.script_profile,
        backend_used="cpu_reference",
        clusters=clusters,
        codepoint_ranges=cp_ranges,
        byte_offsets=byte_offsets,
        boundary_flags=boundary_flags,
        cluster_ids=cluster_ids,
        codepoints=np.asarray(cps, dtype=np.int32),
        cp_byte_offsets=np.asarray(offsets, dtype=np.int32),
        metrics=metrics,
        explanations=explanations,
    )

