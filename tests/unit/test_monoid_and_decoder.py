"""Unit tests for the 64-bit transformation monoid, LUT compression, UTF-8 decoder, and public API."""

from __future__ import annotations

import random

import numpy as np
import pytest

import aksharascan
from aksharascan.exceptions import GPUNotAvailableError, InvalidUTF8Error, UnsupportedModeError
from aksharascan.gpu.availability import cuda_available
from aksharascan.unicode.automaton import (
    IDENTITY_U64,
    apply_u64_py,
    broadcast_u64_py,
    compose_u64_jit,
    compose_u64_py,
    pack_transition_u64,
    unpack_transition_u64,
)
from aksharascan.unicode.decoder import REPLACEMENT_CHAR, decode_utf8, decode_utf8_reference
from aksharascan.unicode.grapheme import get_uax29_automaton
from aksharascan.unicode.tables import load_uax29_tables, unpack_two_stage_table


def test_monoid_associativity_and_identity() -> None:
    rng = random.Random(12345)
    id_int = int(IDENTITY_U64)
    for _ in range(300):
        a = int(pack_transition_u64([rng.randrange(16) for _ in range(16)]))
        b = int(pack_transition_u64([rng.randrange(16) for _ in range(16)]))
        c = int(pack_transition_u64([rng.randrange(16) for _ in range(16)]))

        lhs = compose_u64_py(compose_u64_py(a, b), c)
        rhs = compose_u64_py(a, compose_u64_py(b, c))
        assert lhs == rhs

        assert compose_u64_py(id_int, a) == a
        assert compose_u64_py(a, id_int) == a

        # JIT composition matches Python bit-for-bit
        assert int(compose_u64_jit(np.uint64(a), np.uint64(b))) == compose_u64_py(a, b)


def test_monoid_pack_unpack_and_broadcast() -> None:
    vec = [15 - i for i in range(16)]
    packed = pack_transition_u64(vec)
    assert unpack_transition_u64(packed, 16) == vec
    for target in range(16):
        b = broadcast_u64_py(target)
        for s in range(16):
            assert apply_u64_py(b, s) == target


def test_two_stage_lut_compactness_and_validity() -> None:
    s1, s2 = load_uax29_tables()
    assert s1.shape == (4352,)
    assert s1.nbytes + s2.nbytes < 64 * 1024  # Fits comfortably inside L1/L2 cache
    flat = unpack_two_stage_table(s1, s2)
    assert flat.shape == (0x110000,)
    uax = get_uax29_automaton()
    for cp in (0x000D, 0x000A, 0x094D, 0x0C95, 0x0CCD, 0x200C, 0x200D, 0x1F1EE, 0x1F468):
        assert uax.classify_codepoint(cp) == int(flat[cp])


def test_utf8_decoder_valid_and_malformed() -> None:
    sample = "Aéಕ😀\r\n"
    utf8, cps, offs = decode_utf8(sample, strict=True)
    _, ref_cps, ref_offs = decode_utf8_reference(sample, strict=True)
    assert cps.tolist() == ref_cps == [ord(c) for c in sample]
    assert offs.tolist() == ref_offs == [0, 1, 3, 6, 10, 11, 12]
    assert utf8.shape[0] == 12

    # Malformed sequences: stray continuation, overlong 2-byte, truncated 3-byte, surrogate
    malformed = b"A\x80\xc0\xaf\xe0\xa0\xed\xa0\x80B"
    _, m_cps, m_offs = decode_utf8(malformed, strict=False)
    _, r_cps, r_offs = decode_utf8_reference(malformed, strict=False)
    assert m_cps.tolist() == r_cps
    assert m_offs.tolist() == r_offs
    assert m_cps[0] == ord("A")
    assert m_cps[-1] == ord("B")
    assert all(cp == REPLACEMENT_CHAR for cp in m_cps[1:-1])

    with pytest.raises(InvalidUTF8Error):
        decode_utf8(malformed, strict=True)


def test_public_api_contract_and_honest_gpu_error() -> None:
    res = aksharascan.segment("ಕನ್ನಡ ಭಾಷೆ", mode="indic_akshara", backend="auto")
    assert res.clusters == ["ಕ", "ನ್ನ", "ಡ", " ", "ಭಾ", "ಷೆ"]
    assert res.mode == "indic_akshara"
    assert res.script_profile == "kannada"
    assert res.num_clusters == 6
    assert res.byte_offsets[-1] == len("ಕನ್ನಡ ಭಾಷೆ".encode("utf-8"))
    assert res.decision is not None
    assert res.metrics is not None and res.metrics.num_clusters == 6

    # Batch API matches individual segmentation
    docs = ["ಕನ್ನಡ", "ಸ್ತ್ರೀ", "ಕರ್ನಾಟಕ", "", "Hello 😀🇮🇳"]
    batch = aksharascan.segment_batch(docs, mode="indic_akshara", backend="cpu")
    for doc, bres in zip(docs, batch):
        indiv = aksharascan.segment(doc, mode="indic_akshara", backend="cpu")
        assert bres.clusters == indiv.clusters
        assert bres.byte_offsets.tolist() == indiv.byte_offsets.tolist()

    # Explain & compare_modes
    steps = aksharascan.explain("ಕನ್ನಡ", mode="indic_akshara")
    assert len(steps) == 5
    assert steps[2].rule_id == "IND_VIRAMA"
    assert steps[3].rule_id == "IND_CONJUNCT"
    assert steps[3].is_boundary is False

    cmp = aksharascan.compare_modes("ಕನ್ನಡ")
    assert cmp.unicode_grapheme_clusters == ["ಕ", "ನ್", "ನ", "ಡ"]
    assert cmp.indic_akshara_clusters == ["ಕ", "ನ್ನ", "ಡ"]
    assert 3 in cmp.disagreement_indices

    # Advisor diagnostics
    adv = aksharascan.diagnose(res)
    assert "total_ms" in adv.measured
    assert adv.recommendations

    # Invalid mode raises UnsupportedModeError
    with pytest.raises(UnsupportedModeError):
        aksharascan.segment("abc", mode="nonexistent")

    # Honest GPU error when CUDA is unavailable (no silent misrepresentation)
    if not cuda_available():
        with pytest.raises(GPUNotAvailableError):
            aksharascan.segment("ಕನ್ನಡ", mode="indic_akshara", backend="gpu")
        fb = aksharascan.segment("ಕನ್ನಡ", mode="indic_akshara", backend="gpu", allow_fallback=True)
        assert fb.backend_used.startswith("cpu_")
        assert fb.fallback_reason is not None

