"""Differential testing engine with automatic delta-debugging failure minimization."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from aksharascan.cpu.optimized import (
    segment_cpu_optimized_parallel,
    segment_cpu_optimized_serial,
)
from aksharascan.cpu.reference import segment_cpu_reference
from aksharascan.gpu.chunk_summary import verify_gpu_pipeline_algorithmic
from aksharascan.runtime.dispatcher import resolve_automaton
from aksharascan.runtime.streaming import StreamSegmenter
from aksharascan.testing.generators import (
    generate_adversarial_cases,
    generate_random_kannada_strings,
    generate_random_uax29_strings,
)
from aksharascan.unicode.icu_bridge import icu_available, segment_with_icu


@dataclass
class DifferentialFailure:
    """Recorded discrepancy between engines, including minimized counterexample."""

    mode: str
    engine_a: str
    engine_b: str
    original_input: str
    minimized_input: str
    codepoints_hex: list[str]
    output_a: list[str]
    output_b: list[str]


@dataclass
class DifferentialReport:
    """Summary of a differential testing run."""

    mode: str
    script_profile: Optional[str]
    cases_tested: int
    engines_compared: list[str]
    failures: list[DifferentialFailure] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.failures) == 0


def minimize_failing_string(text: str, fails_predicate: Callable[[str], bool]) -> str:
    """Delta-debugging (ddmin) minimizer reducing a failing Unicode string to a minimal reproducer."""
    if not fails_predicate(text):
        return text
    cur = text
    granularity = 2
    while len(cur) >= 2:
        n = len(cur)
        step = max(1, n // granularity)
        reduced = False
        # Try single chunks first
        for start in range(0, n, step):
            sub = cur[start : start + step]
            if sub and len(sub) < n and fails_predicate(sub):
                cur = sub
                granularity = 2
                reduced = True
                break
        if reduced:
            continue
        # Try complements (removing one slice)
        for start in range(0, n, step):
            comp = cur[:start] + cur[start + step :]
            if comp and len(comp) < n and fails_predicate(comp):
                cur = comp
                granularity = max(2, granularity - 1)
                reduced = True
                break
        if reduced:
            continue
        if granularity >= n:
            break
        granularity = min(n, granularity * 2)
    return cur


def run_differential_suite(
    *,
    mode: str = "unicode_grapheme",
    script_profile: str = "kannada",
    random_cases: int = 150,
    seed: int = 42,
    chunk_sizes: tuple[int, ...] = (1, 2, 3, 7, 16),
    include_icu: bool = True,
    save_failures_path: Optional[Path] = None,
) -> DifferentialReport:
    """Compare CPU reference, JIT serial, parallel-prefix CPU, algorithmic GPU pipeline,
    streaming segmenter, and ICU 78.3 (for `unicode_grapheme`) across adversarial and random inputs.
    """
    spec = resolve_automaton(mode, script_profile)
    cases: list[str] = [txt for _, txt in generate_adversarial_cases()]
    if mode == "unicode_grapheme":
        cases.extend(generate_random_uax29_strings(random_cases, seed=seed))
    else:
        cases.extend(generate_random_kannada_strings(random_cases, seed=seed))

    compare_icu = include_icu and mode == "unicode_grapheme" and icu_available()
    engines = [
        "cpu_reference",
        "cpu_optimized_serial",
        *[f"cpu_optimized_parallel(chunk={cs})" for cs in chunk_sizes],
        "gpu_prefix_algorithmic(chunk=3,block=4)",
        "streaming(chunk=3B)",
    ]
    if compare_icu:
        engines.insert(0, "icu_break_iterator")

    failures: list[DifferentialFailure] = []

    def check_case(s: str) -> Optional[tuple[str, str, list[str], list[str]]]:
        ref = segment_cpu_reference(s, spec, return_clusters=True, return_metrics=False)
        ref_cl = ref.clusters or []
        ref_flags = ref.boundary_flags.tolist()

        if compare_icu:
            icu_cl = segment_with_icu(s)
            if icu_cl != ref_cl:
                return ("icu_break_iterator", "cpu_reference", icu_cl, ref_cl)

        ser = segment_cpu_optimized_serial(s, spec, return_clusters=True, return_metrics=False)
        if ser.boundary_flags.tolist() != ref_flags or (ser.clusters or []) != ref_cl:
            return ("cpu_reference", "cpu_optimized_serial", ref_cl, ser.clusters or [])

        for cs in chunk_sizes:
            par = segment_cpu_optimized_parallel(
                s, spec, chunk_size=cs, return_clusters=True, return_metrics=False
            )
            if par.boundary_flags.tolist() != ref_flags or (par.clusters or []) != ref_cl:
                return ("cpu_reference", f"cpu_optimized_parallel(chunk={cs})", ref_cl, par.clusters or [])

        g_flags, g_cids, g_ranges, g_boffs = verify_gpu_pipeline_algorithmic(
            s, spec, chunk_bytes=3, block_size=4
        )
        if g_flags.tolist() != ref_flags or g_cids.tolist() != ref.cluster_ids.tolist() or g_boffs.tolist() != ref.byte_offsets.tolist():
            return (
                "cpu_reference",
                "gpu_prefix_algorithmic(chunk=3,block=4)",
                [str(ref_flags)],
                [str(g_flags.tolist())],
            )

        # Streaming invariance with 3-byte slices (splits multi-byte UTF-8 and clusters!)
        raw = s.encode("utf-8")
        stream = StreamSegmenter(mode=mode, script_profile=script_profile)
        emitted = []
        for pos in range(0, len(raw), 3):
            emitted.extend(stream.feed(raw[pos : pos + 3]))
        emitted.extend(stream.finish())
        stream_cl = [c.text for c in emitted]
        if stream_cl != ref_cl:
            return ("cpu_reference", "streaming(chunk=3B)", ref_cl, stream_cl)

        return None

    for text in cases:
        res = check_case(text)
        if res is not None:
            eng_a, eng_b, out_a, out_b = res
            minimized = minimize_failing_string(text, lambda cand: check_case(cand) is not None)
            min_res = check_case(minimized)
            if min_res is not None:
                eng_a, eng_b, out_a, out_b = min_res
            failures.append(
                DifferentialFailure(
                    mode=mode,
                    engine_a=eng_a,
                    engine_b=eng_b,
                    original_input=text,
                    minimized_input=minimized,
                    codepoints_hex=[f"U+{ord(ch):04X}" for ch in minimized],
                    output_a=out_a,
                    output_b=out_b,
                )
            )

    if failures and save_failures_path is not None:
        save_failures_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "mode": f.mode,
                "engine_a": f.engine_a,
                "engine_b": f.engine_b,
                "minimized_codepoints": f.codepoints_hex,
                "output_a": f.output_a,
                "output_b": f.output_b,
            }
            for f in failures
        ]
        save_failures_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return DifferentialReport(
        mode=mode,
        script_profile=script_profile if mode == "indic_akshara" else None,
        cases_tested=len(cases),
        engines_compared=engines,
        failures=failures,
    )

