"""Deterministic & randomized generators covering Unicode UAX #29 and Kannada edge cases."""

from __future__ import annotations

import random

# Curated alphabet of boundary-critical Unicode code points
CRITICAL_UAX29_CHARS: tuple[str, ...] = (
    "a",
    " ",
    "\r",
    "\n",
    "\x00",  # Control
    "\u0300",  # Extend (InCB=Extend)
    "\u0308",  # Combining Diaeresis
    "\u200C",  # ZWNJ (Extend, InCB=None)
    "\u200D",  # ZWJ (ZWJ, InCB=Extend)
    "\u0903",  # SpacingMark
    "\u0600",  # Prepend
    "\u1100",  # Hangul L
    "\u1161",  # Hangul V
    "\u11A8",  # Hangul T
    "\uAC00",  # Hangul LV
    "\uAC01",  # Hangul LVT
    "\U0001F1EE",  # Regional Indicator I
    "\U0001F1F3",  # Regional Indicator N
    "\U0001F468",  # Extended_Pictographic (Man)
    "\U0001F469",  # Extended_Pictographic (Woman)
    "\U0001F3FB",  # Emoji Modifier (Extend)
    "\u0915",  # Devanagari KA (InCB=Consonant)
    "\u0937",  # Devanagari SSA (InCB=Consonant)
    "\u094D",  # Devanagari Virama (InCB=Linker)
    "\u093C",  # Devanagari Nukta (InCB=Extend)
)

CRITICAL_KANNADA_CHARS: tuple[str, ...] = (
    "ಕ",  # KA
    "ನ",  # NA
    "ರ",  # RA (Repha/Arkavattu)
    "ಸ",  # SA
    "ತ",  # TA
    "ಷ",  # SSA
    "ಫ",  # PHA
    "ಳ",  # LLA
    "ಅ",  # Independent A
    "ಆ",  # Independent AA
    "ೝ",  # Nakaara Pollu (Consonant_Dead)
    "್",  # Virama U+0CCD
    "಼",  # Nukta U+0CBC
    "ಾ",  # Matra AA (SpacingMark)
    "ಿ",  # Matra I (Extend)
    "ೀ",  # Matra II (Extend)
    "ು",  # Matra U (SpacingMark)
    "ೂ",  # Matra UU (Extend)
    "ೆ",  # Matra E (Extend)
    "ೕ",  # Length Mark
    "ೖ",  # AI Length Mark
    "ಂ",  # Anusvara
    "ಃ",  # Visarga
    "ಁ",  # Candrabindu
    "ೱ",  # Jihvamuliya stacker
    "ೲ",  # Upadhmaniya stacker
    "\u200C",  # ZWNJ
    "\u200D",  # ZWJ
    "\r",
    "\n",
    " ",
    "A",
    "\U0001F1EE",
    "\U0001F1F3",
    "\U0001F468",
)


def generate_adversarial_cases() -> list[tuple[str, str]]:
    """Return named deterministic adversarial test cases stressing long-range context."""
    return [
        ("empty", ""),
        ("single_ascii", "A"),
        ("single_kannada", "ಕ"),
        ("crlf_chain", "\r\n\r\r\n\n\r\u0300\n\u0300"),
        ("ri_parity_odd_51", "\U0001F1EE" * 51),
        ("ri_parity_even_52", "\U0001F1EE" * 52),
        ("ri_prefix_prepend", "\u0600" + "\U0001F1EE" * 17 + "x" + "\U0001F1F3" * 16),
        (
            "emoji_zwj_long_chain",
            "\U0001F468" + ("\u0300\u200D\U0001F469\U0001F3FB" * 30),
        ),
        (
            "devanagari_gb9c_long_chain",
            "\u0915" + ("\u093C\u094D\u200D\u0937" * 25) + "\u094D\u200C\u0915",
        ),
        (
            "kannada_deep_conjunct",
            "ಸ" + ("್ತ" * 40) + "್ರೀಂ",
        ),
        (
            "kannada_arkavattu_zwj_zwnj",
            "ಕರ್ನಾಟಕ ರ್\u200Dಕ ರ\u200D್ಕ ಕ್\u200Cಕ ಫ಼್ಕ ೱಕ ೲಪ ೱ ",
        ),
        (
            "kannada_malformed_marks",
            "್ಕ ಕಿ್ನ ಕ್್ನ ಾಿೀ ಂಃ ಕ\u0CC6\u0CC2\u0CD5\u0C82",
        ),
        (
            "hangul_jamo_complex",
            "\u1100\u1100\u1161\u1161\u11A8\u11A8\uAC00\u11A8\uAC01\u11A8",
        ),
        (
            "long_extend_run_512",
            "ಕ" + ("\u0301" * 512) + "ನ",
        ),
    ]


def generate_random_uax29_strings(count: int = 100, *, min_len: int = 1, max_len: int = 80, seed: int = 42) -> list[str]:
    """Generate deterministic pseudo-random strings over boundary-critical UAX #29 alphabet."""
    rng = random.Random(seed)
    return [
        "".join(rng.choices(CRITICAL_UAX29_CHARS, k=rng.randint(min_len, max_len)))
        for _ in range(count)
    ]


def generate_random_kannada_strings(count: int = 100, *, min_len: int = 1, max_len: int = 80, seed: int = 1337) -> list[str]:
    """Generate deterministic pseudo-random strings stressing Kannada + mixed boundary rules."""
    rng = random.Random(seed)
    return [
        "".join(rng.choices(CRITICAL_KANNADA_CHARS, k=rng.randint(min_len, max_len)))
        for _ in range(count)
    ]

