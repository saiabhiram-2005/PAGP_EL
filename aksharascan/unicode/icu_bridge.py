"""Live ICU BreakIterator oracle bridge (PyICU or direct ctypes `libicuuc`).

Used for conformance validation, differential testing, and baseline benchmarking.
Never fails on import when ICU is absent; `icu_available()` reports status honestly.
"""

from __future__ import annotations

import ctypes
import ctypes.util
from functools import lru_cache
from pathlib import Path
from typing import Optional

# Candidate shared-library paths on macOS (Homebrew) and Linux (Debian/Ubuntu/Colab)
_LIB_CANDIDATES = (
    "/opt/homebrew/opt/icu4c@78/lib/libicuuc.dylib",
    "/opt/homebrew/opt/icu4c/lib/libicuuc.dylib",
    "/usr/local/opt/icu4c/lib/libicuuc.dylib",
    "libicuuc.so.78",
    "libicuuc.so.76",
    "libicuuc.so.74",
    "libicuuc.so.72",
    "libicuuc.so.70",
    "libicuuc.so",
)

_KNOWN_VERSIONS = (78, 77, 76, 75, 74, 73, 72, 71, 70, 69, 68, 67, 66)


class _CtypesICUHandle:
    """Lightweight ctypes wrapper around ICU4C's `ubrk_*` C API."""

    def __init__(self, lib: ctypes.CDLL, suffix: str, version: str):
        self.lib = lib
        self.suffix = suffix
        self.version = version

        self._open = getattr(lib, f"ubrk_open{suffix}")
        self._open.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._open.restype = ctypes.c_void_p

        self._first = getattr(lib, f"ubrk_first{suffix}")
        self._first.argtypes = [ctypes.c_void_p]
        self._first.restype = ctypes.c_int32

        self._next = getattr(lib, f"ubrk_next{suffix}")
        self._next.argtypes = [ctypes.c_void_p]
        self._next.restype = ctypes.c_int32

        self._close = getattr(lib, f"ubrk_close{suffix}")
        self._close.argtypes = [ctypes.c_void_p]
        self._close.restype = None

    def segment(self, text: str, locale: str = "") -> list[str]:
        if not text:
            return []
        u16 = text.encode("utf-16-le")
        n_units = len(u16) // 2
        err = ctypes.c_int32(0)
        bi = self._open(0, locale.encode("ascii"), u16, n_units, ctypes.byref(err))
        if err.value > 0 or not bi:
            raise RuntimeError(f"ICU ubrk_open failed with UErrorCode={err.value}")
        try:
            clusters: list[str] = []
            pos = self._first(bi)
            while True:
                nxt = self._next(bi)
                if nxt == -1:
                    break
                clusters.append(u16[pos * 2 : nxt * 2].decode("utf-16-le"))
                pos = nxt
            return clusters
        finally:
            self._close(bi)


@lru_cache(maxsize=1)
def _load_icu_handle() -> Optional[tuple[str, object]]:
    # 1. Try PyICU if installed
    try:
        import icu  # type: ignore

        return ("pyicu", icu)
    except Exception:
        pass

    # 2. Try direct ctypes against system/Homebrew libicuuc
    candidates = list(_LIB_CANDIDATES)
    found = ctypes.util.find_library("icuuc")
    if found:
        candidates.append(found)

    for path in candidates:
        if path.startswith("/") and not Path(path).exists():
            continue
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        if hasattr(lib, "ubrk_open"):
            return ("ctypes", _CtypesICUHandle(lib, "", "unversioned"))
        for ver in _KNOWN_VERSIONS:
            suf = f"_{ver}"
            if hasattr(lib, f"ubrk_open{suf}"):
                return ("ctypes", _CtypesICUHandle(lib, suf, f"{ver}.x"))
    return None


def icu_available() -> bool:
    """Return True if ICU BreakIterator is usable in this environment."""
    return _load_icu_handle() is not None


def icu_info() -> dict[str, str | bool]:
    """Return metadata describing the active ICU installation."""
    loaded = _load_icu_handle()
    if loaded is None:
        return {"available": False, "binding": "none", "version": "unavailable"}
    kind, obj = loaded
    if kind == "pyicu":
        return {
            "available": True,
            "binding": "pyicu",
            "version": getattr(obj, "ICU_VERSION", "unknown"),
            "unicode_version": getattr(obj, "UNICODE_VERSION", "unknown"),
        }
    assert isinstance(obj, _CtypesICUHandle)
    return {
        "available": True,
        "binding": "ctypes (libicuuc)",
        "version": obj.version,
    }


def segment_with_icu(text: str, locale: str = "") -> list[str]:
    """Segment `text` into extended grapheme clusters using ICU BreakIterator."""
    loaded = _load_icu_handle()
    if loaded is None:
        raise RuntimeError("ICU library (PyICU or libicuuc) is not available.")
    kind, obj = loaded
    if kind == "pyicu":
        bi = obj.BreakIterator.createCharacterInstance(obj.Locale(locale))
        bi.setText(text)
        out: list[str] = []
        start = bi.first()
        for end in bi:
            out.append(text[start:end])
            start = end
        return out
    assert isinstance(obj, _CtypesICUHandle)
    return obj.segment(text, locale=locale)

