"""Two-stage paged Unicode 17.0.0 lookup table builder and cache loader.

Compresses all 1,114,112 code points into a deduplicated two-stage table:
    stage1: uint16[4352]          (8.5 KB)
    stage2: uint8[num_pages*256]  (~45 KB)

Lookup is branchless O(1):
    sym = stage2[(stage1[cp >> 8] << 8) | (cp & 0xFF)]
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from aksharascan.unicode.properties import (
    NUM_CODEPOINTS,
    SYMBOL_TUPLE_TO_ID,
    Uax29Symbol,
    parse_ucd_property_file,
)

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent
DEFAULT_UCD_DIR = PROJECT_ROOT / "data" / "ucd" / "17.0.0"
COMPILED_TABLE_PATH = PACKAGE_DIR / "ucd_17_0_tables.npz"


def pack_two_stage_table(flat_symbols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate 256-entry pages of a 1,114,112-element uint8 array."""
    if flat_symbols.shape != (NUM_CODEPOINTS,) or flat_symbols.dtype != np.uint8:
        raise ValueError(f"Expected uint8 array of shape ({NUM_CODEPOINTS},).")
    num_blocks = NUM_CODEPOINTS // 256  # 4352
    stage1 = np.empty(num_blocks, dtype=np.uint16)
    page_map: dict[bytes, int] = {}
    pages: list[np.ndarray] = []

    for blk in range(num_blocks):
        chunk = flat_symbols[blk * 256 : (blk + 1) * 256]
        key = chunk.tobytes()
        idx = page_map.get(key)
        if idx is None:
            idx = len(pages)
            page_map[key] = idx
            pages.append(chunk)
        stage1[blk] = idx

    stage2 = np.concatenate(pages).astype(np.uint8, copy=False)
    return stage1, stage2


def build_flat_uax29_array(ucd_dir: Path = DEFAULT_UCD_DIR) -> np.ndarray:
    """Parse official Unicode 17.0.0 UCD files into a flat uint8 symbol table."""
    gcb_path = ucd_dir / "GraphemeBreakProperty.txt"
    dcp_path = ucd_dir / "DerivedCoreProperties.txt"
    emoji_path = ucd_dir / "emoji-data.txt"

    gcb = parse_ucd_property_file(gcb_path)
    incb = parse_ucd_property_file(dcp_path, property_filter="InCB")
    ext_pict = parse_ucd_property_file(emoji_path, property_filter="Extended_Pictographic")

    flat = np.zeros(NUM_CODEPOINTS, dtype=np.uint8)
    all_special_cps = set(gcb.keys()) | set(incb.keys()) | set(ext_pict.keys())
    for cp in all_special_cps:
        tup = (gcb.get(cp, "Other"), cp in ext_pict, incb.get(cp, "None"))
        sym_id = SYMBOL_TUPLE_TO_ID.get(tup)
        if sym_id is None:
            raise ValueError(
                f"Unexpected Unicode property combination {tup!r} at U+{cp:04X}. "
                "Update Uax29Symbol mapping before compiling tables."
            )
        flat[cp] = sym_id
    return flat


def compile_and_save_tables(
    ucd_dir: Path = DEFAULT_UCD_DIR,
    output_path: Path = COMPILED_TABLE_PATH,
) -> tuple[np.ndarray, np.ndarray]:
    """Build two-stage UAX #29 tables from UCD 17.0.0 files and save `.npz` cache."""
    flat = build_flat_uax29_array(ucd_dir)
    stage1, stage2 = pack_two_stage_table(flat)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        stage1=stage1,
        stage2=stage2,
        unicode_version=np.array("17.0.0"),
    )
    load_uax29_tables.cache_clear()
    return stage1, stage2


@lru_cache(maxsize=1)
def load_uax29_tables() -> tuple[np.ndarray, np.ndarray]:
    """Load precompiled Unicode 17.0.0 UAX #29 two-stage lookup tables.

    Automatically compiles from `data/ucd/17.0.0/` if the `.npz` cache is missing.
    """
    if COMPILED_TABLE_PATH.exists():
        data = np.load(COMPILED_TABLE_PATH)
        stage1 = np.ascontiguousarray(data["stage1"], dtype=np.uint16)
        stage2 = np.ascontiguousarray(data["stage2"], dtype=np.uint8)
        return stage1, stage2
    if (DEFAULT_UCD_DIR / "GraphemeBreakProperty.txt").exists():
        return compile_and_save_tables(DEFAULT_UCD_DIR, COMPILED_TABLE_PATH)
    raise FileNotFoundError(
        f"Neither compiled LUT ({COMPILED_TABLE_PATH}) nor UCD 17.0.0 directory "
        f"({DEFAULT_UCD_DIR}) was found."
    )


def unpack_two_stage_table(stage1: np.ndarray, stage2: np.ndarray) -> np.ndarray:
    """Expand a two-stage table back to a flat 1,114,112-element uint8 array."""
    num_blocks = stage1.shape[0]
    flat = np.empty(num_blocks * 256, dtype=np.uint8)
    for blk in range(num_blocks):
        page = int(stage1[blk])
        flat[blk * 256 : (blk + 1) * 256] = stage2[page * 256 : (page + 1) * 256]
    return flat


def table_memory_bytes(stage1: np.ndarray, stage2: np.ndarray) -> int:
    """Return total byte footprint of the two-stage lookup table."""
    return int(stage1.nbytes + stage2.nbytes)


def get_symbol_name(sym_id: int) -> str:
    return Uax29Symbol(sym_id).name

