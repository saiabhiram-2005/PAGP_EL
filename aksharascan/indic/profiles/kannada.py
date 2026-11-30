"""Kannada orthographic akshara profile (Unicode block U+0C80–U+0CFF).

Linguistic & Standards Reference:
- Unicode Standard Chapter 12 (South and Central Asia-I: Kannada, U+0C80–U+0CFF)
- Unicode 17.0.0 IndicSyllabicCategory.txt & IndicPositionalCategory.txt
- Unicode Technical Committee L2/16-161 (Indic Text Segmentation)

Why this profile is distinct from Unicode UAX #29 (`unicode_grapheme`):
In Unicode 17.0.0 UCD `DerivedCoreProperties.txt`, Kannada Virama (U+0CCD) is
classified as `InCB=Extend` rather than `InCB=Linker`, and Kannada consonants
have `InCB=None`. Standard UAX #29 (including ICU 78.3 `kn_IN` and StringZilla)
therefore splits Kannada conjuncts (`ಕನ್ನಡ` -> `['ಕ', 'ನ್', 'ನ', 'ಡ']`).

This profile models Kannada orthographic syllables (aksharas):
    [Stacker (ೱ/ೲ)]
    (C [Nukta] (Virama [ZWJ] | ZWJ Virama))*
    C [Nukta]
    (Virama [ZWJ | ZWNJ]? | Matra* [LengthMark]*)
    [Modifier (ಁ/ಂ/ಃ/ೳ)]*

Key behaviors:
- Conjuncts (`ಕನ್ನಡ`, `ಸ್ತ್ರೀ`, `ಕ್ಷತ್ರಿ`): kept intact as single aksharas.
- Arkavattu / Repha (`ಕರ್ನಾಟಕ`, `ರ+್+ZWJ+ಕ`, `ರ+ZWJ+್+ಕ`): kept intact.
- ZWNJ conjunct suppression (`ಕ+್+ZWNJ+ಕ`): attaches ZWNJ to `ಕ್‌` and breaks before `ಕ`.
- Decomposed two-part vowels (`ೆ+ೂ`, `ೆ+ೕ`, `ೊ+ೕ`, `ೆ+ೖ`): stay attached to the akshara.
- Independent vowels (`ಅ`–`ಔ`, `ೠ`, `ೡ`) and dead consonant Nakaara Pollu (`ೝ` U+0CDD):
  start standalone syllables and accept trailing modifiers (`ಅಂ`, `ಅಃ`), without conjunct chaining.
- Malformed sequences (`C+Matra+Virama+C`, `C+Virama+Virama+C`): attach combining marks safely
  without falsely merging the following consonant.
"""

from __future__ import annotations

from aksharascan.indic.rules import ScriptProfile, register_script_profile

# Kannada consonants (UCD 17.0.0 IndicSyllabicCategory=Consonant in U+0C80..U+0CFF)
# U+0C95..U+0CA8 (KA..NA), U+0CAA..U+0CB3 (PA..LLA), U+0CB5..U+0CB9 (VA..HA), U+0CDE (FA/LLLA)
KANNADA_CONSONANTS: frozenset[int] = frozenset(
    list(range(0x0C95, 0x0CA9))
    + list(range(0x0CAA, 0x0CB4))
    + list(range(0x0CB5, 0x0CBA))
    + [0x0CDE]
)

# Kannada Virama / Halant (U+0CCD)
KANNADA_VIRAMAS: frozenset[int] = frozenset({0x0CCD})

# Kannada Nukta (U+0CBC)
KANNADA_NUKTAS: frozenset[int] = frozenset({0x0CBC})

# Kannada dependent vowel signs (Matras) and vowel length marks (UCD 17.0.0 Vowel_Dependent)
KANNADA_MATRAS: frozenset[int] = frozenset(
    {
        0x0CBE,  # ಾ AA
        0x0CBF,  # ಿ I
        0x0CC0,  # ೀ II
        0x0CC1,  # ು U
        0x0CC2,  # ೂ UU
        0x0CC3,  # ೃ VOCALIC R
        0x0CC4,  # ೄ VOCALIC RR
        0x0CC6,  # ೆ E
        0x0CC7,  # ೇ EE
        0x0CC8,  # ೈ AI
        0x0CCA,  # ೊ O
        0x0CCB,  # ೋ OO
        0x0CCC,  # ೌ AU
        0x0CD5,  # ೕ LENGTH MARK
        0x0CD6,  # ೖ AI LENGTH MARK
        0x0CE2,  # ೢ VOCALIC L
        0x0CE3,  # ೣ VOCALIC LL
    }
)

# Kannada syllable-final combining/spacing modifiers (Bindu, Visarga, Combining Anusvara)
# Note: U+0C80 (SPACING CANDRABINDU, General_Category=Lo) is intentionally left as OTHER.
KANNADA_MODIFIERS: frozenset[int] = frozenset(
    {
        0x0C81,  # ಁ CANDRABINDU
        0x0C82,  # ಂ ANUSVARA
        0x0C83,  # ಃ VISARGA
        0x0CF3,  # ೳ COMBINING ANUSVARA ABOVE RIGHT
    }
)

# Kannada consonant stackers (UCD 17.0.0 Consonant_With_Stacker)
KANNADA_STACKERS: frozenset[int] = frozenset(
    {
        0x0CF1,  # ೱ SIGN JIHVAMULIYA
        0x0CF2,  # ೲ SIGN UPADHMANIYA
    }
)

KANNADA_PROFILE = ScriptProfile(
    name="kannada",
    display_name="Kannada Orthographic Akshara (U+0C80–U+0CFF)",
    unicode_block="U+0C80–U+0CFF",
    description=(
        "Kannada orthographic syllable (akshara) profile supporting virama conjuncts, "
        "Arkavattu/Repha, nukta, ZWJ conjunct preservation, ZWNJ conjunct suppression, "
        "decomposed vowel signs, modifiers, and Jihvamuliya/Upadhmaniya stackers."
    ),
    consonants=KANNADA_CONSONANTS,
    viramas=KANNADA_VIRAMAS,
    nuktas=KANNADA_NUKTAS,
    matras=KANNADA_MATRAS,
    modifiers=KANNADA_MODIFIERS,
    stackers=KANNADA_STACKERS,
    allow_zwj_before_virama=True,
    allow_zwj_after_virama=True,
    zwnj_breaks_conjunct=True,
    double_virama_breaks_conjunct=True,
)

register_script_profile(KANNADA_PROFILE)

