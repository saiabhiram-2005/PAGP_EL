"""UTF-8 decoding and byte-offset extraction (pure Python and Numba JIT).

Supports both raw UTF-8 `bytes` / `np.ndarray[uint8]` and Python `str`.
Invalid UTF-8 byte sequences are either replaced with U+FFFD (default, matching
WHATWG/Unicode replacement semantics) or rejected when `strict=True`.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from aksharascan.exceptions import InvalidUTF8Error

REPLACEMENT_CHAR = 0xFFFD


def ensure_utf8_bytes(text: str | bytes | bytearray | np.ndarray) -> np.ndarray:
    """Convert text or raw UTF-8 buffer to a contiguous 1D `uint8` NumPy array."""
    if isinstance(text, np.ndarray):
        if text.dtype != np.uint8 or text.ndim != 1:
            raise TypeError("Expected 1D uint8 NumPy array for UTF-8 bytes.")
        return np.ascontiguousarray(text)
    if isinstance(text, str):
        raw = text.encode("utf-8", errors="surrogatepass")
        return np.frombuffer(raw, dtype=np.uint8)
    if isinstance(text, (bytes, bytearray, memoryview)):
        return np.frombuffer(text, dtype=np.uint8)
    raise TypeError(f"Unsupported input type: {type(text)!r}")


@njit(cache=True)
def _decode_utf8_numba(data: np.ndarray, strict: bool) -> tuple[np.ndarray, np.ndarray, int]:
    """Decode UTF-8 bytes into (codepoints int32[N], byte_offsets int32[N+1], error_pos).

    Returns error_pos >= 0 if `strict` is True and malformed UTF-8 is encountered.
    """
    n_bytes = data.shape[0]
    codepoints = np.empty(n_bytes, dtype=np.int32)
    offsets = np.empty(n_bytes + 1, dtype=np.int32)

    i = 0
    out_idx = 0
    while i < n_bytes:
        b0 = int(data[i])
        offsets[out_idx] = i
        if b0 < 0x80:
            codepoints[out_idx] = b0
            i += 1
            out_idx += 1
        elif (b0 & 0xE0) == 0xC0:
            if i + 1 < n_bytes:
                b1 = int(data[i + 1])
                if (b1 & 0xC0) == 0x80:
                    cp = ((b0 & 0x1F) << 6) | (b1 & 0x3F)
                    if cp >= 0x80:
                        codepoints[out_idx] = cp
                        i += 2
                        out_idx += 1
                        continue
            if strict:
                return codepoints[:0], offsets[:1], i
            codepoints[out_idx] = REPLACEMENT_CHAR
            i += 1
            out_idx += 1
        elif (b0 & 0xF0) == 0xE0:
            if i + 2 < n_bytes:
                b1 = int(data[i + 1])
                b2 = int(data[i + 2])
                if (b1 & 0xC0) == 0x80 and (b2 & 0xC0) == 0x80:
                    cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)
                    if cp >= 0x800 and not (0xD800 <= cp <= 0xDFFF):
                        codepoints[out_idx] = cp
                        i += 3
                        out_idx += 1
                        continue
            if strict:
                return codepoints[:0], offsets[:1], i
            codepoints[out_idx] = REPLACEMENT_CHAR
            i += 1
            out_idx += 1
        elif (b0 & 0xF8) == 0xF0:
            if i + 3 < n_bytes:
                b1 = int(data[i + 1])
                b2 = int(data[i + 2])
                b3 = int(data[i + 3])
                if (b1 & 0xC0) == 0x80 and (b2 & 0xC0) == 0x80 and (b3 & 0xC0) == 0x80:
                    cp = (
                        ((b0 & 0x07) << 18)
                        | ((b1 & 0x3F) << 12)
                        | ((b2 & 0x3F) << 6)
                        | (b3 & 0x3F)
                    )
                    if 0x10000 <= cp <= 0x10FFFF:
                        codepoints[out_idx] = cp
                        i += 4
                        out_idx += 1
                        continue
            if strict:
                return codepoints[:0], offsets[:1], i
            codepoints[out_idx] = REPLACEMENT_CHAR
            i += 1
            out_idx += 1
        else:
            if strict:
                return codepoints[:0], offsets[:1], i
            codepoints[out_idx] = REPLACEMENT_CHAR
            i += 1
            out_idx += 1

    offsets[out_idx] = n_bytes
    return codepoints[:out_idx], offsets[: out_idx + 1], -1


def decode_utf8(
    text: str | bytes | bytearray | np.ndarray,
    *,
    strict: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode input into `(utf8_bytes, codepoints, cp_byte_offsets)`.

    Returns:
        utf8_bytes: 1D `uint8` array of UTF-8 bytes.
        codepoints: 1D `int32` array of length `N` containing Unicode scalar values.
        cp_byte_offsets: 1D `int32` array of length `N + 1` mapping code point `i`
            to its byte span `[cp_byte_offsets[i], cp_byte_offsets[i + 1])`.
    """
    utf8 = ensure_utf8_bytes(text)
    if utf8.shape[0] == 0:
        return utf8, np.empty(0, dtype=np.int32), np.zeros(1, dtype=np.int32)
    cps, offsets, err_pos = _decode_utf8_numba(utf8, strict)
    if err_pos >= 0:
        raise InvalidUTF8Error(f"Invalid UTF-8 byte sequence at byte offset {err_pos}.")
    return utf8, cps, offsets


def decode_utf8_reference(
    text: str | bytes | bytearray,
    *,
    strict: bool = False,
) -> tuple[bytes, list[int], list[int]]:
    """Pure-Python reference UTF-8 decoder for differential verification."""
    raw = text.encode("utf-8", errors="surrogatepass") if isinstance(text, str) else bytes(text)
    n = len(raw)
    cps: list[int] = []
    offsets: list[int] = []
    i = 0
    while i < n:
        b0 = raw[i]
        offsets.append(i)
        if b0 < 0x80:
            cps.append(b0)
            i += 1
        elif (b0 & 0xE0) == 0xC0 and i + 1 < n and (raw[i + 1] & 0xC0) == 0x80:
            cp = ((b0 & 0x1F) << 6) | (raw[i + 1] & 0x3F)
            if cp >= 0x80:
                cps.append(cp)
                i += 2
            elif strict:
                raise InvalidUTF8Error(f"Overlong 2-byte UTF-8 at offset {i}")
            else:
                cps.append(REPLACEMENT_CHAR)
                i += 1
        elif (
            (b0 & 0xF0) == 0xE0
            and i + 2 < n
            and (raw[i + 1] & 0xC0) == 0x80
            and (raw[i + 2] & 0xC0) == 0x80
        ):
            cp = ((b0 & 0x0F) << 12) | ((raw[i + 1] & 0x3F) << 6) | (raw[i + 2] & 0x3F)
            if cp >= 0x800 and not (0xD800 <= cp <= 0xDFFF):
                cps.append(cp)
                i += 3
            elif strict:
                raise InvalidUTF8Error(f"Invalid/surrogate 3-byte UTF-8 at offset {i}")
            else:
                cps.append(REPLACEMENT_CHAR)
                i += 1
        elif (
            (b0 & 0xF8) == 0xF0
            and i + 3 < n
            and (raw[i + 1] & 0xC0) == 0x80
            and (raw[i + 2] & 0xC0) == 0x80
            and (raw[i + 3] & 0xC0) == 0x80
        ):
            cp = (
                ((b0 & 0x07) << 18)
                | ((raw[i + 1] & 0x3F) << 12)
                | ((raw[i + 2] & 0x3F) << 6)
                | (raw[i + 3] & 0x3F)
            )
            if 0x10000 <= cp <= 0x10FFFF:
                cps.append(cp)
                i += 4
            elif strict:
                raise InvalidUTF8Error(f"Invalid 4-byte UTF-8 at offset {i}")
            else:
                cps.append(REPLACEMENT_CHAR)
                i += 1
        else:
            if strict:
                raise InvalidUTF8Error(f"Invalid UTF-8 lead/continuation byte at offset {i}")
            cps.append(REPLACEMENT_CHAR)
            i += 1
    offsets.append(n)
    return raw, cps, offsets

