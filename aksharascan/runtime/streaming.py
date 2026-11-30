"""Boundary-aware streaming segmenter for large documents and incremental streams.

Guarantees exact equivalence with single-buffer full-document segmentation regardless
of where input byte chunks are split — even mid-UTF-8 multi-byte code point,
mid-Kannada conjunct, mid-Emoji ZWJ chain, or mid-Regional-Indicator pair.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from aksharascan.config import SegmentationMode
from aksharascan.runtime.dispatcher import resolve_automaton
from aksharascan.unicode.automaton import AutomatonSpec
from aksharascan.unicode.decoder import REPLACEMENT_CHAR


@dataclass(frozen=True)
class StreamCluster:
    """A finalized cluster emitted by `StreamSegmenter` with global byte & CP coordinates."""

    text: str
    cluster_id: int
    byte_start: int
    byte_end: int
    cp_start: int
    cp_end: int


def _utf8_expected_len(lead_byte: int) -> int:
    if lead_byte < 0x80:
        return 1
    if (lead_byte & 0xE0) == 0xC0:
        return 2
    if (lead_byte & 0xF0) == 0xE0:
        return 3
    if (lead_byte & 0xF8) == 0xF0:
        return 4
    return 1


class StreamSegmenter:
    """Incremental boundary-aware segmenter carrying exact UTF-8 & DFA state across chunks.

    Only finalized clusters (those strictly followed by a confirmed boundary) are
    emitted during `feed()`; the trailing active cluster is flushed on `finish()`.
    """

    def __init__(
        self,
        mode: SegmentationMode | str = SegmentationMode.UNICODE_GRAPHEME,
        script_profile: str = "kannada",
    ) -> None:
        self.spec: AutomatonSpec = resolve_automaton(mode, script_profile)
        self._state: int = self.spec.initial_state
        self._pending_utf8: bytearray = bytearray()
        self._cur_cluster_bytes: bytearray = bytearray()
        self._cur_byte_start: int = 0
        self._cur_cp_start: int = 0
        self._has_active_cluster: bool = False
        self._total_bytes_consumed: int = 0
        self._total_cps: int = 0
        self._next_cluster_id: int = 0

    def _consume_codepoint(self, cp: int, raw_slice: bytes) -> list[StreamCluster]:
        out: list[StreamCluster] = []
        sym = self.spec.classify_codepoint(cp)
        brk = int(self.spec.break_flag[self._state, sym])
        nxt = int(self.spec.next_state[self._state, sym])

        if brk and self._has_active_cluster:
            out.append(
                StreamCluster(
                    text=self._cur_cluster_bytes.decode("utf-8", errors="replace"),
                    cluster_id=self._next_cluster_id,
                    byte_start=self._cur_byte_start,
                    byte_end=self._total_bytes_consumed,
                    cp_start=self._cur_cp_start,
                    cp_end=self._total_cps,
                )
            )
            self._next_cluster_id += 1
            self._cur_cluster_bytes.clear()
            self._cur_byte_start = self._total_bytes_consumed
            self._cur_cp_start = self._total_cps

        if not self._has_active_cluster:
            self._has_active_cluster = True
            self._cur_byte_start = self._total_bytes_consumed
            self._cur_cp_start = self._total_cps

        self._cur_cluster_bytes.extend(raw_slice)
        self._total_bytes_consumed += len(raw_slice)
        self._total_cps += 1
        self._state = nxt
        return out

    def _drain_buffer(self, *, eof: bool) -> list[StreamCluster]:
        buf = self._pending_utf8
        n = len(buf)
        i = 0
        emitted: list[StreamCluster] = []

        while i < n:
            b0 = buf[i]
            expected = _utf8_expected_len(b0)
            if not eof and i + expected > n:
                # Incomplete multi-byte UTF-8 sequence at chunk tail: wait for next chunk
                break

            if b0 < 0x80:
                emitted.extend(self._consume_codepoint(b0, bytes(buf[i : i + 1])))
                i += 1
            elif expected == 2 and i + 1 < n and (buf[i + 1] & 0xC0) == 0x80:
                cp = ((b0 & 0x1F) << 6) | (buf[i + 1] & 0x3F)
                if cp >= 0x80:
                    emitted.extend(self._consume_codepoint(cp, bytes(buf[i : i + 2])))
                    i += 2
                else:
                    emitted.extend(self._consume_codepoint(REPLACEMENT_CHAR, bytes(buf[i : i + 1])))
                    i += 1
            elif (
                expected == 3
                and i + 2 < n
                and (buf[i + 1] & 0xC0) == 0x80
                and (buf[i + 2] & 0xC0) == 0x80
            ):
                cp = ((b0 & 0x0F) << 12) | ((buf[i + 1] & 0x3F) << 6) | (buf[i + 2] & 0x3F)
                if cp >= 0x800 and not (0xD800 <= cp <= 0xDFFF):
                    emitted.extend(self._consume_codepoint(cp, bytes(buf[i : i + 3])))
                    i += 3
                else:
                    emitted.extend(self._consume_codepoint(REPLACEMENT_CHAR, bytes(buf[i : i + 1])))
                    i += 1
            elif (
                expected == 4
                and i + 3 < n
                and (buf[i + 1] & 0xC0) == 0x80
                and (buf[i + 2] & 0xC0) == 0x80
                and (buf[i + 3] & 0xC0) == 0x80
            ):
                cp = (
                    ((b0 & 0x07) << 18)
                    | ((buf[i + 1] & 0x3F) << 12)
                    | ((buf[i + 2] & 0x3F) << 6)
                    | (buf[i + 3] & 0x3F)
                )
                if 0x10000 <= cp <= 0x10FFFF:
                    emitted.extend(self._consume_codepoint(cp, bytes(buf[i : i + 4])))
                    i += 4
                else:
                    emitted.extend(self._consume_codepoint(REPLACEMENT_CHAR, bytes(buf[i : i + 1])))
                    i += 1
            else:
                emitted.extend(self._consume_codepoint(REPLACEMENT_CHAR, bytes(buf[i : i + 1])))
                i += 1

        if i > 0:
            del buf[:i]
        return emitted

    def feed(self, chunk: str | bytes | bytearray) -> list[StreamCluster]:
        """Feed an arbitrary UTF-8 chunk and return all newly finalized clusters."""
        raw = chunk.encode("utf-8", errors="surrogatepass") if isinstance(chunk, str) else bytes(chunk)
        if not raw:
            return []
        self._pending_utf8.extend(raw)
        return self._drain_buffer(eof=False)

    def finish(self) -> list[StreamCluster]:
        """Flush trailing incomplete bytes and emit the final cluster."""
        emitted = self._drain_buffer(eof=True)
        if self._has_active_cluster:
            emitted.append(
                StreamCluster(
                    text=self._cur_cluster_bytes.decode("utf-8", errors="replace"),
                    cluster_id=self._next_cluster_id,
                    byte_start=self._cur_byte_start,
                    byte_end=self._total_bytes_consumed,
                    cp_start=self._cur_cp_start,
                    cp_end=self._total_cps,
                )
            )
            self._next_cluster_id += 1
            self._cur_cluster_bytes.clear()
            self._has_active_cluster = False
        return emitted

    def stream_chunks(self, chunks: Iterator[str | bytes | bytearray]) -> Iterator[StreamCluster]:
        """Yield finalized `StreamCluster` objects lazily across an iterable of chunks."""
        for chunk in chunks:
            yield from self.feed(chunk)
        yield from self.finish()

