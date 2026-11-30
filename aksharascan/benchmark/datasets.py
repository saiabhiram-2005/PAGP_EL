"""Reproducible benchmark dataset generators across 9 distributions and 6 size tiers.

All synthetic generators are deterministically seeded for exact reproducibility across
CPU and remote GPU (Colab / Kaggle) runs. Also supports loading openly licensed
real Kannada prose samples from `data/samples/` when present.
"""

from __future__ import annotations

import random
from pathlib import Path

SIZE_TIERS: dict[str, int] = {
    "1KB": 1_024,
    "10KB": 10_240,
    "100KB": 102_400,
    "1MB": 1_048_576,
    "10MB": 10_485_760,
    "100MB": 104_857_600,
}

DISTRIBUTIONS: tuple[str, ...] = (
    "pure_ascii",
    "pure_kannada",
    "kannada_conjuncts",
    "kannada_marks",
    "kannada_english_mixed",
    "mixed_indic",
    "repeated_chars",
    "random_unicode",
    "adversarial",
)

_ASCII_SEED = (
    "Parallel prefix scans transform context-dependent finite-state text segmentation "
    "into an associative monoid composition amenable to SIMD and GPU execution. "
)

_KANNADA_PROSE_SEED = (
    "ಕನ್ನಡ ಭಾಷೆಯು ಭಾರತದ ಅತ್ಯಂತ ಪ್ರಾಚೀನ ಮತ್ತು ಶ್ರೀಮಂತ ದ್ರಾವಿಡ ಭಾಷೆಗಳಲ್ಲಿ ಒಂದಾಗಿದೆ. "
    "ಕರ್ನಾಟಕ ರಾಜ್ಯದ ಆಡಳಿತ ಭಾಷೆಯಾಗಿರುವ ಕನ್ನಡವು ಸುಮಾರು ಎರಡು ಸಾವಿರ ವರ್ಷಗಳಿಗೂ ಅಧಿಕ ಇತಿಹಾಸವನ್ನು ಹೊಂದಿದೆ. "
    "ಸಾಹಿತ್ಯ, ಸಂಗೀತ, ವಿಜ್ಞಾನ ಮತ್ತು ತಂತ್ರಜ್ಞಾನ ಕ್ಷೇತ್ರಗಳಲ್ಲಿ ಕನ್ನಡದ ಕೊಡುಗೆ ಅಪಾರವಾಗಿದೆ. "
    "ಬೆಂಗಳೂರು ನಗರವು ಭಾರತದ ತಂತ್ರಜ್ಞಾನ ರಾಜಧಾನಿಯಾಗಿ ಪ್ರಸಿದ್ಧವಾಗಿದೆ. "
)

_KANNADA_CONJUNCTS_SEED = (
    "ಸ್ತ್ರೀ ಕ್ಷತ್ರಿಯ ಕರ್ನಾಟಕ ರಾಷ್ಟ್ರ ವಿದ್ಯಾರ್ಥಿ ಸಂಸ್ಕೃತ ಬ್ರಹ್ಮ ಪ್ರಜ್ಞೆ ಸ್ವಾತಂತ್ರ್ಯ ಉತ್ಕೃಷ್ಟ "
    "ಕನ್ನಡ ವಿಶ್ವವಿದ್ಯಾಲಯ ತಂತ್ರಜ್ಞಾನ ವಿಜ್ಞಾನಿ ಅಧ್ಯಯನ ವ್ಯವಸ್ಥೆ ಪೃಥ್ವಿ ದೃಷ್ಟಿಕೋನ ಸೃಷ್ಟಿ ಕ್ರಾಂತಿ "
    "ರ್\u200Dಕ ರ\u200D್ಕ ಕ್\u200Cಕ ಫ಼್ಕ ೱಕ ೲಪ "
)

_KANNADA_MARKS_SEED = (
    "ಕಂ ಕಃ ಕಾ ಕಿ ಕೀ ಕು ಕೂ ಕೃ ಕೄ ಕೆ ಕೇ ಕೈ ಕೊ ಕೋ ಕೌ "
    "ಕ\u0CC6\u0CC2\u0CD5\u0C82 ಗ\u0CC6\u0CD6\u0C83 ಚ\u0CBF\u0CD5\u0C81 "
    "ಅಂ ಅಃ ಇಂ ಈಂ ಉಂ ಊಂ ಋಂ ಎಂ ಏಂ ಐಂ ಒಂ ಓಂ ಔಂ "
)

_KANNADA_ENGLISH_SEED = (
    "AksharaScan processes ಕನ್ನಡ text (ಕರ್ನಾಟಕ, ಸ್ತ್ರೀ, ತಂತ್ರಜ್ಞಾನ) alongside ASCII/UTF-8 logs, "
    "URLs https://example.org/kn_IN?mode=indic_akshara, and Unicode 17.0.0 metrics (99.9%). "
)

_MIXED_INDIC_SEED = (
    "ಕನ್ನಡ ಕರ್ನಾಟಕ ಸ್ತ್ರೀ | हिन्दी क्षत्रिय स्त्री | తెలుగు తెలుగుభాష క్షత్రియ | "
    "മലയാളം കേരളം ക്ഷത്രിയ | தமிழ் க்ஷ ஸ்ரீ | বাংলা ক্ষত্রিয় | "
)

_ADVERSARIAL_BLOCK = (
    "\U0001F1EE" * 63
    + "\U0001F1F3" * 64
    + "\U0001F468"
    + ("\u0300\u200D\U0001F469\U0001F3FB" * 16)
    + "ಸ"
    + ("್ತ" * 24)
    + "್ರೀಂ "
    + "\u0915"
    + ("\u094D\u200D\u0937" * 20)
    + " "
    + "ಕ"
    + ("\u0301" * 48)
    + "\r\n"
)


def _repeat_to_bytes(seed_text: str, target_bytes: int) -> bytes:
    chunk = seed_text.encode("utf-8")
    if not chunk:
        return b""
    reps = (target_bytes // len(chunk)) + 2
    buf = (chunk * reps)[:target_bytes]
    # Trim trailing incomplete UTF-8 sequence cleanly so output is valid UTF-8
    while buf and (buf[-1] & 0xC0) == 0x80:
        buf = buf[:-1]
    if buf:
        last = buf[-1]
        if (last & 0xE0) == 0xC0 or (last & 0xF0) == 0xE0 or (last & 0xF8) == 0xF0:
            buf = buf[:-1]
    return buf


def generate_dataset_bytes(
    distribution: str,
    target_bytes: int,
    *,
    seed: int = 2026,
) -> bytes:
    """Generate a deterministic UTF-8 byte buffer for `(distribution, target_bytes)`."""
    if distribution not in DISTRIBUTIONS:
        raise ValueError(f"Unknown distribution {distribution!r}. Choose from {DISTRIBUTIONS}.")
    if target_bytes <= 0:
        return b""

    if distribution == "pure_ascii":
        return _repeat_to_bytes(_ASCII_SEED, target_bytes)
    if distribution == "pure_kannada":
        return _repeat_to_bytes(_KANNADA_PROSE_SEED, target_bytes)
    if distribution == "kannada_conjuncts":
        return _repeat_to_bytes(_KANNADA_CONJUNCTS_SEED, target_bytes)
    if distribution == "kannada_marks":
        return _repeat_to_bytes(_KANNADA_MARKS_SEED, target_bytes)
    if distribution == "kannada_english_mixed":
        return _repeat_to_bytes(_KANNADA_ENGLISH_SEED, target_bytes)
    if distribution == "mixed_indic":
        return _repeat_to_bytes(_MIXED_INDIC_SEED, target_bytes)
    if distribution == "repeated_chars":
        # Mix repeated Kannada consonant, ASCII, and Regional Indicator runs
        block = ("ಕ" * 128) + ("a" * 128) + ("\U0001F1EE" * 64) + ("್" * 32)
        return _repeat_to_bytes(block, target_bytes)
    if distribution == "adversarial":
        return _repeat_to_bytes(_ADVERSARIAL_BLOCK, target_bytes)
    if distribution == "random_unicode":
        rng = random.Random(seed)
        # Build a rich deterministic 16 KB random Unicode block and tile cleanly for huge sizes
        pool = (
            list(range(0x0020, 0x007F))
            + list(range(0x0C85, 0x0CD0))
            + list(range(0x0905, 0x0950))
            + list(range(0x0300, 0x0340))
            + list(range(0x1F1E6, 0x1F200))
            + list(range(0x1F600, 0x1F640))
            + [0x200C, 0x200D, 0x000A, 0x000D]
        )
        block_chars = [chr(rng.choice(pool)) for _ in range(min(target_bytes, 6000))]
        return _repeat_to_bytes("".join(block_chars), target_bytes)

    raise AssertionError("Unreachable")


def load_sample_corpus(path: str | Path) -> bytes:
    """Load an external UTF-8 sample text file as raw bytes."""
    return Path(path).read_bytes()

