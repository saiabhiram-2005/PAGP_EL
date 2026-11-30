"""Unicode 17.0.0 UAX #29 property definitions, symbol classes, and UCD parsers."""

from __future__ import annotations

from enum import IntEnum
from pathlib import Path


UNICODE_VERSION = "17.0.0"
MAX_CODEPOINT = 0x10FFFF
NUM_CODEPOINTS = MAX_CODEPOINT + 1


class Uax29Symbol(IntEnum):
    """Exact 18 distinct (GCB, Extended_Pictographic, InCB) tuples in Unicode 17.0.0."""

    OTHER = 0
    CR = 1
    LF = 2
    CONTROL = 3
    EXTEND_INCB_EXT = 4
    EXTEND_INCB_LNK = 5
    EXTEND_ONLY = 6  # U+200C ZWNJ: GCB=Extend, InCB=None
    ZWJ = 7  # U+200D ZWJ: GCB=ZWJ, InCB=Extend
    SPACING_MARK = 8
    PREPEND = 9
    L = 10
    V = 11
    T = 12
    LV = 13
    LVT = 14
    RI = 15
    EXT_PICT = 16
    INCB_CONS = 17


NUM_UAX29_SYMBOLS = len(Uax29Symbol)


class Uax29State(IntEnum):
    """Exact 13-state DFA for Unicode 17.0.0 UAX #29 (states 0..12)."""

    SOT = 0
    OTHER = 1
    CR = 2
    CTRL_LF = 3
    PREPEND = 4
    L = 5
    LV_V = 6
    LVT_T = 7
    RI_ODD = 8
    EP_EXT = 9
    EP_ZWJ = 10
    INCB_C = 11
    INCB_CL = 12


NUM_UAX29_STATES = len(Uax29State)


SYMBOL_TUPLE_TO_ID: dict[tuple[str, bool, str], int] = {
    ("Other", False, "None"): int(Uax29Symbol.OTHER),
    ("CR", False, "None"): int(Uax29Symbol.CR),
    ("LF", False, "None"): int(Uax29Symbol.LF),
    ("Control", False, "None"): int(Uax29Symbol.CONTROL),
    ("Extend", False, "Extend"): int(Uax29Symbol.EXTEND_INCB_EXT),
    ("Extend", False, "Linker"): int(Uax29Symbol.EXTEND_INCB_LNK),
    ("Extend", False, "None"): int(Uax29Symbol.EXTEND_ONLY),
    ("ZWJ", False, "Extend"): int(Uax29Symbol.ZWJ),
    ("SpacingMark", False, "None"): int(Uax29Symbol.SPACING_MARK),
    ("Prepend", False, "None"): int(Uax29Symbol.PREPEND),
    ("L", False, "None"): int(Uax29Symbol.L),
    ("V", False, "None"): int(Uax29Symbol.V),
    ("T", False, "None"): int(Uax29Symbol.T),
    ("LV", False, "None"): int(Uax29Symbol.LV),
    ("LVT", False, "None"): int(Uax29Symbol.LVT),
    ("Regional_Indicator", False, "None"): int(Uax29Symbol.RI),
    ("Other", True, "None"): int(Uax29Symbol.EXT_PICT),
    ("Other", False, "Consonant"): int(Uax29Symbol.INCB_CONS),
}

SYMBOL_ID_TO_PROPERTIES: dict[int, tuple[str, bool, str]] = {
    v: k for k, v in SYMBOL_TUPLE_TO_ID.items()
}


def parse_ucd_property_file(
    path: str | Path,
    *,
    property_filter: str | None = None,
) -> dict[int, str]:
    """Parse a standard semicolon-delimited UCD property file into `{cp: value}`."""
    mapping: dict[int, str] = {}
    with open(path, encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(";")]
            if property_filter is not None:
                if len(parts) < 2 or parts[1] != property_filter:
                    continue
                val = parts[-1] if len(parts) >= 3 else parts[1]
            else:
                val = parts[1]
            rng = parts[0]
            if ".." in rng:
                a_hex, b_hex = rng.split("..")
                start, end = int(a_hex, 16), int(b_hex, 16)
            else:
                start = end = int(rng, 16)
            for cp in range(start, end + 1):
                mapping[cp] = val
    return mapping

