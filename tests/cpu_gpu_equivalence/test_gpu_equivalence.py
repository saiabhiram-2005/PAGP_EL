"""CPU/GPU algorithmic equivalence, Numba CUDASIM kernel verification, and differential fuzzing."""

from __future__ import annotations

import os
import random
import subprocess
import sys

import numpy as np
import pytest

from aksharascan.cpu.reference import segment_cpu_reference
from aksharascan.gpu.availability import cuda_available
from aksharascan.gpu.chunk_summary import verify_gpu_pipeline_algorithmic
from aksharascan.gpu.execution import segment_gpu_naive, segment_gpu_prefix
from aksharascan.gpu.scans import blelloch_exclusive_scan_u64_reference
from aksharascan.runtime.dispatcher import resolve_automaton
from aksharascan.testing.differential import minimize_failing_string, run_differential_suite
from aksharascan.testing.generators import generate_adversarial_cases
from aksharascan.unicode.automaton import IDENTITY_U64, compose_u64_py, pack_transition_u64


@pytest.mark.parametrize("block_size", (2, 4, 8, 16))
@pytest.mark.parametrize("length", (0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 33, 65))
def test_hierarchical_blelloch_scan_non_commutative_exactness(block_size: int, length: int) -> None:
    rng = random.Random(block_size * 1000 + length)
    arr = np.array(
        [pack_transition_u64([rng.randrange(16) for _ in range(16)]) for _ in range(length)],
        dtype=np.uint64,
    )
    prefix, total = blelloch_exclusive_scan_u64_reference(arr, block_size=block_size)

    # Sequential reference exclusive scan
    acc = int(IDENTITY_U64)
    expected = []
    for val in arr:
        expected.append(acc)
        acc = compose_u64_py(acc, int(val))
    assert prefix.tolist() == expected
    assert total == acc


@pytest.mark.parametrize("mode", ("unicode_grapheme", "indic_akshara"))
def test_gpu_algorithmic_pipeline_matches_cpu_reference(mode: str) -> None:
    spec = resolve_automaton(mode, "kannada")
    for name, text in generate_adversarial_cases():
        ref = segment_cpu_reference(text, spec, return_clusters=False, return_metrics=False)
        for chunk_bytes, block_size in ((2, 4), (5, 4), (16, 8)):
            g_flags, g_cids, g_ranges, g_boffs = verify_gpu_pipeline_algorithmic(
                text, spec, chunk_bytes=chunk_bytes, block_size=block_size
            )
            assert g_flags.tolist() == ref.boundary_flags.tolist(), f"{name} ({mode}) flags"
            assert g_cids.tolist() == ref.cluster_ids.tolist(), f"{name} ({mode}) cluster_ids"
            assert g_ranges.tolist() == ref.codepoint_ranges.tolist(), f"{name} ({mode}) ranges"
            assert g_boffs.tolist() == ref.byte_offsets.tolist(), f"{name} ({mode}) byte_offsets"


def test_real_cuda_kernels_via_numba_cudasim_subprocess() -> None:
    """Execute actual `@cuda.jit` naive and parallel-prefix kernels under NUMBA_ENABLE_CUDASIM=1.

    Verifies CUDA kernel indexing, shared-memory Blelloch scan, multi-block recursion,
    and byte-exact output against CPU reference without needing local NVIDIA hardware.
    """
    script = r"""
from aksharascan.cpu.reference import segment_cpu_reference
from aksharascan.gpu.execution import segment_gpu_naive, segment_gpu_prefix
from aksharascan.runtime.dispatcher import resolve_automaton

samples = [
    ("unicode_grapheme", "A\r\n🇮🇳🇮🇳🇮🇳👨‍👩‍👧‍👦क्षत्रिय ಕನ್ನಡ"),
    ("indic_akshara", "ಕನ್ನಡ ಸ್ತ್ರೀ ಕರ್ನಾಟಕ ಕ್ಷತ್ರಿ ಕ್\u200cಕ ರ್\u200dಕ ರ\u200d್ಕ ೱಕ 🇮🇳🇮🇳🇮🇳"),
    ("indic_akshara", "ಸ" + ("್ತ" * 10) + "್ರೀಂ " + "\U0001F1EE" * 9),
]

for mode, text in samples:
    spec = resolve_automaton(mode, "kannada")
    ref = segment_cpu_reference(text, spec, return_clusters=True, return_metrics=False)

    # Naive GPU kernel (O(N log N) Hillis-Steele)
    naive = segment_gpu_naive(text, spec, block_size=8, return_clusters=True, allow_simulator=True)
    assert naive.boundary_flags.tolist() == ref.boundary_flags.tolist(), f"naive flags {mode}"
    assert naive.cluster_ids.tolist() == ref.cluster_ids.tolist(), f"naive cids {mode}"
    assert naive.byte_offsets.tolist() == ref.byte_offsets.tolist(), f"naive boffs {mode}"
    assert naive.clusters == ref.clusters, f"naive clusters {mode}"

    # Parallel-prefix GPU kernel with tiny chunk_size & block_size=4 to force multi-block Blelloch recursion!
    pref = segment_gpu_prefix(
        text, spec, chunk_size=4, block_size=4, return_clusters=True, allow_simulator=True
    )
    assert pref.boundary_flags.tolist() == ref.boundary_flags.tolist(), f"prefix flags {mode}"
    assert pref.cluster_ids.tolist() == ref.cluster_ids.tolist(), f"prefix cids {mode}"
    assert pref.byte_offsets.tolist() == ref.byte_offsets.tolist(), f"prefix boffs {mode}"
    assert pref.codepoint_ranges.tolist() == ref.codepoint_ranges.tolist(), f"prefix ranges {mode}"
    assert pref.clusters == ref.clusters, f"prefix clusters {mode}"

print("CUDASIM_OK")
"""
    env = os.environ.copy()
    env["NUMBA_ENABLE_CUDASIM"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"CUDASIM failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "CUDASIM_OK" in proc.stdout


@pytest.mark.skipif(not cuda_available(), reason="No real CUDA GPU attached locally")
@pytest.mark.parametrize("mode", ("unicode_grapheme", "indic_akshara"))
def test_real_cuda_hardware_equivalence(mode: str) -> None:
    spec = resolve_automaton(mode, "kannada")
    for name, text in generate_adversarial_cases():
        ref = segment_cpu_reference(text, spec, return_clusters=True, return_metrics=False)
        naive = segment_gpu_naive(text, spec, block_size=256, return_clusters=True)
        pref = segment_gpu_prefix(text, spec, chunk_size=32, block_size=64, return_clusters=True)
        assert naive.boundary_flags.tolist() == ref.boundary_flags.tolist(), name
        assert pref.boundary_flags.tolist() == ref.boundary_flags.tolist(), name
        assert pref.byte_offsets.tolist() == ref.byte_offsets.tolist(), name
        assert pref.clusters == ref.clusters, name


def test_differential_fuzzing_both_modes() -> None:
    rep_uax = run_differential_suite(
        mode="unicode_grapheme", random_cases=100, seed=42, chunk_sizes=(1, 3, 7)
    )
    assert rep_uax.passed, f"UAX29 differential failures: {rep_uax.failures[:2]}"

    rep_kn = run_differential_suite(
        mode="indic_akshara", script_profile="kannada", random_cases=100, seed=1337, chunk_sizes=(1, 3, 7)
    )
    assert rep_kn.passed, f"Kannada differential failures: {rep_kn.failures[:2]}"


def test_delta_debugging_minimizer() -> None:
    # Synthetic bug predicate: fails whenever substring "್ನ" appears
    haystack = "abcdefಕನ್ನಡxyz12345"
    minimized = minimize_failing_string(haystack, lambda s: "್ನ" in s)
    assert minimized == "್ನ"

