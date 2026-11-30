"""Extensive chunk-boundary and streaming invariance tests across adversarial inputs."""

from __future__ import annotations

import pytest

from aksharascan.cpu.optimized import segment_cpu_optimized_parallel
from aksharascan.cpu.reference import segment_cpu_reference
from aksharascan.runtime.dispatcher import resolve_automaton
from aksharascan.runtime.streaming import StreamSegmenter
from aksharascan.testing.generators import generate_adversarial_cases

CHUNK_SIZES = (1, 2, 3, 4, 5, 7, 8, 13, 16, 31, 32, 64, 128)


@pytest.mark.parametrize("mode", ("unicode_grapheme", "indic_akshara"))
def test_parallel_prefix_chunk_size_invariance(mode: str) -> None:
    spec = resolve_automaton(mode, "kannada")
    for name, text in generate_adversarial_cases():
        ref = segment_cpu_reference(text, spec, return_clusters=True, return_metrics=False)
        for cs in CHUNK_SIZES:
            par = segment_cpu_optimized_parallel(
                text, spec, chunk_size=cs, return_clusters=True, return_metrics=False
            )
            assert par.boundary_flags.tolist() == ref.boundary_flags.tolist(), (
                f"Boundary mismatch on {name} mode={mode} chunk_size={cs}"
            )
            assert par.cluster_ids.tolist() == ref.cluster_ids.tolist(), (
                f"Cluster ID mismatch on {name} mode={mode} chunk_size={cs}"
            )
            assert par.byte_offsets.tolist() == ref.byte_offsets.tolist(), (
                f"Byte offset mismatch on {name} mode={mode} chunk_size={cs}"
            )
            assert par.clusters == ref.clusters


def test_malformed_utf8_chunk_boundary_invariance() -> None:
    # Raw bytes containing valid Kannada, stray 0x80 runs, truncated 3-byte sequences, and ASCII
    raw = (
        "ಕನ್ನಡ".encode("utf-8")
        + b"\x80\x80\x80\xe0\xb2"
        + "ಸ್ತ್ರೀ".encode("utf-8")
        + b"\xff\xfe\x80"
        + "ಕರ್ನಾಟಕ".encode("utf-8")
    )
    spec = resolve_automaton("indic_akshara", "kannada")
    ref = segment_cpu_reference(raw, spec, return_clusters=False, return_metrics=False)
    for cs in (1, 2, 3, 4, 5, 7, 11):
        par = segment_cpu_optimized_parallel(raw, spec, chunk_size=cs, return_clusters=False, return_metrics=False)
        assert par.boundary_flags.tolist() == ref.boundary_flags.tolist()
        assert par.byte_offsets.tolist() == ref.byte_offsets.tolist()
        assert par.codepoints is not None and ref.codepoints is not None
        assert par.codepoints.tolist() == ref.codepoints.tolist()


@pytest.mark.parametrize("mode", ("unicode_grapheme", "indic_akshara"))
@pytest.mark.parametrize("slice_bytes", (1, 2, 3, 5, 7, 17))
def test_boundary_aware_streaming_invariance(mode: str, slice_bytes: int) -> None:
    spec = resolve_automaton(mode, "kannada")
    for name, text in generate_adversarial_cases():
        ref = segment_cpu_reference(text, spec, return_clusters=True, return_metrics=False)
        raw = text.encode("utf-8")
        streamer = StreamSegmenter(mode=mode, script_profile="kannada")
        chunks = [raw[i : i + slice_bytes] for i in range(0, len(raw), slice_bytes)]
        emitted = list(streamer.stream_chunks(iter(chunks)))

        assert [c.text for c in emitted] == (ref.clusters or []), (
            f"Stream text mismatch on {name} mode={mode} slice={slice_bytes}"
        )
        assert [c.byte_start for c in emitted] == ref.byte_offsets[:-1].tolist()
        assert [c.byte_end for c in emitted] == ref.byte_offsets[1:].tolist()
        assert [c.cluster_id for c in emitted] == list(range(len(emitted)))

