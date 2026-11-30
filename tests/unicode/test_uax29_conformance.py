"""Official Unicode 17.0.0 UAX #29 conformance tests (all 766 GraphemeBreakTest.txt cases)."""

from __future__ import annotations

from pathlib import Path

import pytest

from aksharascan.cpu.optimized import (
    segment_cpu_optimized_parallel,
    segment_cpu_optimized_serial,
)
from aksharascan.cpu.reference import segment_cpu_reference
from aksharascan.unicode.grapheme import get_uax29_automaton
from aksharascan.unicode.icu_bridge import icu_available, segment_with_icu

TEST_FILE = Path(__file__).resolve().parent.parent.parent / "data" / "ucd" / "17.0.0" / "GraphemeBreakTest.txt"


def _load_official_uax29_cases() -> list[tuple[int, str, list[int], str]]:
    cases: list[tuple[int, str, list[int], str]] = []
    with open(TEST_FILE, encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            tokens = line.split()
            cps: list[int] = []
            breaks: list[int] = []
            for idx in range(0, len(tokens) - 1, 2):
                breaks.append(1 if tokens[idx] == "÷" else 0)
                cps.append(int(tokens[idx + 1], 16))
            cases.append((lineno, "".join(chr(c) for c in cps), breaks, line))
    return cases


def test_all_766_official_unicode_17_0_grapheme_break_tests() -> None:
    assert TEST_FILE.exists(), f"Missing official UCD test file: {TEST_FILE}"
    cases = _load_official_uax29_cases()
    assert len(cases) >= 700

    uax = get_uax29_automaton()
    for lineno, text, expected_breaks, raw_line in cases:
        r_ref = segment_cpu_reference(text, uax, return_clusters=False, return_metrics=False)
        assert r_ref.boundary_flags.tolist() == expected_breaks, (
            f"Line {lineno} (cpu_reference) failed: {raw_line}"
        )

        r_ser = segment_cpu_optimized_serial(text, uax, return_clusters=False, return_metrics=False)
        assert r_ser.boundary_flags.tolist() == expected_breaks, (
            f"Line {lineno} (cpu_optimized_serial) failed: {raw_line}"
        )

        for cs in (1, 3):
            r_par = segment_cpu_optimized_parallel(
                text, uax, chunk_size=cs, return_clusters=False, return_metrics=False
            )
            assert r_par.boundary_flags.tolist() == expected_breaks, (
                f"Line {lineno} (cpu_optimized_parallel chunk={cs}) failed: {raw_line}"
            )


@pytest.mark.skipif(not icu_available(), reason="ICU library not installed")
def test_icu_equivalence_on_official_uax29_suite() -> None:
    cases = _load_official_uax29_cases()
    uax = get_uax29_automaton()
    for lineno, text, _, raw_line in cases:
        # Skip lone surrogates if any ever existed (UTF-16 cannot represent lone surrogates)
        if any(0xD800 <= ord(c) <= 0xDFFF for c in text):
            continue
        r_ref = segment_cpu_reference(text, uax, return_clusters=True, return_metrics=False)
        icu_out = segment_with_icu(text)
        assert r_ref.clusters == icu_out, (
            f"Line {lineno} disagreed with ICU: aksharascan={r_ref.clusters}, icu={icu_out} ({raw_line})"
        )

