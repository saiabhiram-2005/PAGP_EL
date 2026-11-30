"""64-bit Transformation Monoid primitives for associative parallel-prefix DFA scans.

Every deterministic automaton with |Q| <= 16 states has transition functions
T : {0..15} -> {0..15} that pack losslessly into a single `uint64` register:

    nibble s of T  =  (T >> (4 * s)) & 0xF  =  T(s)

Composition `(A (+) B)(s) = B(A(s))` is strictly associative with identity
`IDENTITY_U64 = 0xFEDCBA9876543210`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

MAX_STATES = 16
IDENTITY_U64 = np.uint64(0xFEDCBA9876543210)
BROADCAST_MUL_U64 = np.uint64(0x1111111111111111)


def pack_transition_u64(next_states: list[int] | np.ndarray) -> np.uint64:
    """Pack a length-<=16 state transition vector into a uint64 nibble map."""
    if len(next_states) > MAX_STATES:
        raise ValueError(f"Automaton has {len(next_states)} states; max supported is {MAX_STATES}.")
    val = 0
    for s in range(MAX_STATES):
        dst = int(next_states[s]) if s < len(next_states) else s
        if not (0 <= dst < MAX_STATES):
            raise ValueError(f"Invalid target state {dst} for source state {s}.")
        val |= (dst & 0xF) << (4 * s)
    return np.uint64(val)


def unpack_transition_u64(t: int | np.uint64, num_states: int = MAX_STATES) -> list[int]:
    """Unpack a uint64 nibble transition map into a list of next states."""
    iv = int(t)
    return [(iv >> (4 * s)) & 0xF for s in range(num_states)]


def compose_u64_py(a: int, b: int) -> int:
    """Pure-Python associative composition (a (+) b)(s) = b(a(s))."""
    res = 0
    for s in range(16):
        mid = (a >> (4 * s)) & 0xF
        out = (b >> (4 * mid)) & 0xF
        res |= out << (4 * s)
    return res


def apply_u64_py(t: int, state: int) -> int:
    """Evaluate packed transformation `t` at `state`."""
    return (t >> (4 * state)) & 0xF


def broadcast_u64_py(state: int) -> int:
    """Construct the constant transformation T(s) = state for all s in 0..15."""
    return (state & 0xF) * 0x1111111111111111


@njit(inline="always")
def compose_u64_jit(a: np.uint64, b: np.uint64) -> np.uint64:
    """Numba JIT associative composition (a (+) b)(s) = b(a(s)) in register bitwise ops."""
    res = np.uint64(0)
    mask = np.uint64(0xF)
    for s in range(16):
        shift = np.uint64(4 * s)
        mid = (a >> shift) & mask
        out = (b >> (mid << np.uint64(2))) & mask
        res |= out << shift
    return res


@njit(inline="always")
def apply_u64_jit(t: np.uint64, state: int) -> int:
    """Evaluate packed uint64 transition function `t` at `state`."""
    return int((t >> np.uint64(4 * state)) & np.uint64(0xF))


@njit(inline="always")
def broadcast_u64_jit(state: int) -> np.uint64:
    """Construct constant uint64 transition function T(s) = state for all s."""
    return np.uint64(state & 0xF) * np.uint64(0x1111111111111111)


@dataclass(frozen=True)
class AutomatonSpec:
    """Compiled deterministic Mealy machine + 64-bit monoid tables for a profile."""

    name: str
    mode: str
    script_profile: str | None
    num_states: int
    num_symbols: int
    initial_state: int
    state_names: tuple[str, ...]
    symbol_names: tuple[str, ...]
    rule_names: tuple[str, ...]
    rule_descriptions: tuple[str, ...]
    # Flat contiguous tables ready for Numba CPU JIT and CUDA constant/global memory
    next_state: np.ndarray  # shape (16, num_symbols) uint8
    break_flag: np.ndarray  # shape (16, num_symbols) uint8 (1 = boundary before symbol)
    rule_id: np.ndarray  # shape (16, num_symbols) uint8
    symbol_transition_u64: np.ndarray  # shape (num_symbols,) uint64
    is_constant_symbol: np.ndarray  # shape (num_symbols,) uint8 (1 if T_sym is constant)
    constant_target: np.ndarray  # shape (num_symbols,) uint8 (target state if constant)
    # Two-stage paged code-point classifier LUT
    stage1: np.ndarray  # shape (4352,) uint16
    stage2: np.ndarray  # shape (num_pages * 256,) uint8

    def classify_codepoint(self, cp: int) -> int:
        """O(1) branchless lookup of symbol class for a Unicode scalar value."""
        if cp < 0 or cp > 0x10FFFF:
            return 0
        return int(self.stage2[(int(self.stage1[cp >> 8]) << 8) | (cp & 0xFF)])

