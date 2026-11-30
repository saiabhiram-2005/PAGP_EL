"""Kannada orthographic akshara validation suite & multi-script extensibility tests."""

from __future__ import annotations

import pytest

import aksharascan
from aksharascan.indic import ScriptProfile, list_script_profiles, register_script_profile

KANNADA_CASES: list[tuple[str, str, list[str], list[str]]] = [
    # (name, input, expected_kannada_aksharas, expected_uax29_graphemes)
    ("simple_word", "ಭಾಷೆ", ["ಭಾ", "ಷೆ"], ["ಭಾ", "ಷೆ"]),
    ("double_consonant_conjunct", "ಕನ್ನಡ", ["ಕ", "ನ್ನ", "ಡ"], ["ಕ", "ನ್", "ನ", "ಡ"]),
    ("triple_conjunct_with_vowel", "ಸ್ತ್ರೀ", ["ಸ್ತ್ರೀ"], ["ಸ್", "ತ್", "ರೀ"]),
    ("arkavattu_repha", "ಕರ್ನಾಟಕ", ["ಕ", "ರ್ನಾ", "ಟ", "ಕ"], ["ಕ", "ರ್", "ನಾ", "ಟ", "ಕ"]),
    ("multiple_conjuncts", "ಕ್ಷತ್ರಿ", ["ಕ್ಷ", "ತ್ರಿ"], ["ಕ್", "ಷ", "ತ್", "ರಿ"]),
    ("complex_sanskrit_loan", "ಸ್ವಾತಂತ್ರ್ಯ", ["ಸ್ವಾ", "ತಂ", "ತ್ರ್ಯ"], ["ಸ್", "ವಾ", "ತಂ", "ತ್", "ರ್", "ಯ"]),
    ("zwnj_suppresses_conjunct", "ಕ\u0CCD\u200Cಕ", ["ಕ್\u200c", "ಕ"], ["ಕ್\u200c", "ಕ"]),
    ("zwj_after_virama_repha", "ರ\u0CCD\u200Dಕ", ["ರ್\u200dಕ"], ["ರ್\u200d", "ಕ"]),
    ("zwj_before_virama_eyelash", "ರ\u200D\u0CCDಕ", ["ರ\u200d್ಕ"], ["ರ\u200d್", "ಕ"]),
    ("nukta_before_virama", "ಫ\u0CBC\u0CCDಕ", ["ಫ಼್ಕ"], ["ಫ಼್", "ಕ"]),
    ("decomposed_split_vowel_modifier", "ಕ\u0CC6\u0CC2\u0CD5\u0C82", ["ಕ\u0cc6\u0cc2\u0cd5\u0c82"], ["ಕ\u0cc6\u0cc2\u0cd5\u0c82"]),
    ("independent_vowels_and_modifiers", "ಅಂ ಅಃ ಋ", ["ಅಂ", " ", "ಅಃ", " ", "ಋ"], ["ಅಂ", " ", "ಅಃ", " ", "ಋ"]),
    ("nakaara_pollu_dead_consonant", "ಕ\u0CDDಕ", ["ಕ", "ೝ", "ಕ"], ["ಕ", "ೝ", "ಕ"]),
    ("stackers_jihvamuliya_upadhmaniya", "ೱಕ ೲಪ ೱ ", ["ೱಕ", " ", "ೲಪ", " ", "ೱ", " "], ["ೱ", "ಕ", " ", "ೲ", "ಪ", " ", "ೱ", " "]),
    ("word_final_halant", "ಜಗತ್", ["ಜ", "ಗ", "ತ್"], ["ಜ", "ಗ", "ತ್"]),
    ("malformed_leading_virama", "್ಕ", ["್", "ಕ"], ["್", "ಕ"]),
    ("malformed_matra_then_virama", "ಕ\u0CBF\u0CCDನ", ["ಕಿ್", "ನ"], ["ಕಿ್", "ನ"]),
    ("malformed_double_virama", "ಕ\u0CCD\u0CCDನ", ["ಕ್್", "ನ"], ["ಕ್್", "ನ"]),
    ("mixed_kannada_english_emoji", "ಕನ್ನಡ👨‍👩‍👧‍👦🇮🇳!", ["ಕ", "ನ್ನ", "ಡ", "👨‍👩‍👧‍👦", "🇮🇳", "!"], ["ಕ", "ನ್", "ನ", "ಡ", "👨‍👩‍👧‍👦", "🇮🇳", "!"]),
    ("devanagari_preserved_inside_kannada_mode", "ಕನ್ನಡ क्षत्रिय", ["ಕ", "ನ್ನ", "ಡ", " ", "क्ष", "त्रि", "य"], ["ಕ", "ನ್", "ನ", "ಡ", " ", "क्ष", "त्रि", "य"]),
]


@pytest.mark.parametrize("name,text,exp_akshara,exp_uax29", KANNADA_CASES)
def test_kannada_akshara_vs_uax29(
    name: str, text: str, exp_akshara: list[str], exp_uax29: list[str]
) -> None:
    for backend in ("cpu_reference", "cpu_optimized_serial", "cpu_optimized_parallel"):
        r_ind = aksharascan.segment(
            text, mode="indic_akshara", script_profile="kannada", backend=backend, chunk_size=2
        )
        assert r_ind.clusters == exp_akshara, f"{name} ({backend} indic_akshara) mismatch"

        r_uax = aksharascan.segment(text, mode="unicode_grapheme", backend=backend, chunk_size=2)
        assert r_uax.clusters == exp_uax29, f"{name} ({backend} unicode_grapheme) mismatch"


def test_tamil_extensibility_profile() -> None:
    assert "kannada" in list_script_profiles()
    assert "tamil" in list_script_profiles()
    # Tamil Grantha conjuncts க்ஷ (ka + pulli + ssa) and ஸ்ரீ (sa + pulli + ra + ii)
    r_ta = aksharascan.segment("க்ஷ ஸ்ரீ", mode="indic_akshara", script_profile="tamil", backend="cpu")
    r_uax = aksharascan.segment("க்ஷ ஸ்ரீ", mode="unicode_grapheme", backend="cpu")
    assert r_ta.clusters == ["க்ஷ", " ", "ஸ்ரீ"]
    assert r_uax.clusters == ["க்", "ஷ", " ", "ஸ்", "ரீ"]


def test_custom_script_profile_registration_without_engine_rewrite() -> None:
    # Demonstrate declarative extensibility by registering a toy Gurmukhi profile dynamically
    custom = ScriptProfile(
        name="gurmukhi_demo",
        display_name="Gurmukhi Demo Profile",
        unicode_block="U+0A00–U+0A7F",
        description="Test custom script profile.",
        consonants=frozenset({0x0A15, 0x0A39}),  # ਕ, ਹ
        viramas=frozenset({0x0A4D}),  # ੍
        nuktas=frozenset({0x0A3C}),
        matras=frozenset({0x0A3E}),
        modifiers=frozenset({0x0A02}),
    )
    register_script_profile(custom)
    res = aksharascan.segment("ਕ\u0A4Dਹ", mode="indic_akshara", script_profile="gurmukhi_demo", backend="cpu_optimized_parallel", chunk_size=1)
    assert res.clusters == ["ਕ\u0a4dਹ"]

