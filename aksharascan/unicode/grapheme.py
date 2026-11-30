"""Exact Unicode 17.0.0 UAX #29 Extended Grapheme Cluster Automaton.

Implements every normative rule GB1–GB999 cleanly in a 13-state deterministic
Mealy automaton compiled to a 64-bit associative transformation monoid.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from aksharascan.unicode.automaton import (
    MAX_STATES,
    AutomatonSpec,
    pack_transition_u64,
)
from aksharascan.unicode.properties import (
    NUM_UAX29_STATES,
    NUM_UAX29_SYMBOLS,
    Uax29State,
    Uax29Symbol,
)
from aksharascan.unicode.tables import load_uax29_tables

UAX29_RULES: tuple[tuple[str, str], ...] = (
    ("GB1", "Break at the start of text (sot ÷ Any)."),
    ("GB3", "Do not break between CR and LF (CR × LF)."),
    ("GB4", "Break after controls, CR, and LF ((Control | CR | LF) ÷ Any)."),
    ("GB5", "Break before controls, CR, and LF (Any ÷ (Control | CR | LF))."),
    ("GB6", "Do not break Hangul syllable sequence (L × (L | V | LV | LVT))."),
    ("GB7", "Do not break Hangul syllable sequence ((LV | V) × (V | T))."),
    ("GB8", "Do not break Hangul syllable sequence ((LVT | T) × T)."),
    ("GB9", "Do not break before extending characters or ZWJ (× (Extend | ZWJ))."),
    ("GB9a", "Do not break before SpacingMarks (× SpacingMark)."),
    ("GB9b", "Do not break after Prepend characters (Prepend ×)."),
    (
        "GB9c",
        "Do not break within Indic conjunct sequences "
        "(InCB=Consonant [Extend|Linker]* Linker [Extend|Linker]* × InCB=Consonant).",
    ),
    (
        "GB11",
        "Do not break within emoji ZWJ sequences "
        "(Extended_Pictographic Extend* ZWJ × Extended_Pictographic).",
    ),
    ("GB12_13", "Do not break within emoji flag pairs (odd Regional_Indicator × RI)."),
    ("GB999", "Otherwise, break everywhere (Any ÷ Any)."),
)

RULE_INDEX: dict[str, int] = {name: idx for idx, (name, _) in enumerate(UAX29_RULES)}


def _uax29_transition(state: int, sym: int) -> tuple[int, int, int]:
    """Return `(break_flag, next_state, rule_idx)` for UAX #29 `(state, sym)`."""
    S = Uax29State
    Y = Uax29Symbol

    # Compute default next_state for base / resetting symbols first
    if sym == Y.CR:
        base_next = S.CR
    elif sym == Y.LF or sym == Y.CONTROL:
        base_next = S.CTRL_LF
    elif sym == Y.PREPEND:
        base_next = S.PREPEND
    elif sym == Y.L:
        base_next = S.L
    elif sym == Y.LV or sym == Y.V:
        base_next = S.LV_V
    elif sym == Y.LVT or sym == Y.T:
        base_next = S.LVT_T
    elif sym == Y.RI:
        base_next = S.RI_ODD
    elif sym == Y.EXT_PICT:
        base_next = S.EP_EXT
    elif sym == Y.INCB_CONS:
        base_next = S.INCB_C
    else:
        base_next = S.OTHER

    # GB1: sot ÷ Any
    if state == S.SOT:
        return 1, int(base_next), RULE_INDEX["GB1"]

    # GB3: CR × LF
    if state == S.CR and sym == Y.LF:
        return 0, int(S.CTRL_LF), RULE_INDEX["GB3"]

    # GB4: (Control | CR | LF) ÷ Any
    if state == S.CR or state == S.CTRL_LF:
        return 1, int(base_next), RULE_INDEX["GB4"]

    # GB5: Any ÷ (Control | CR | LF)
    if sym == Y.CR or sym == Y.LF or sym == Y.CONTROL:
        return 1, int(base_next), RULE_INDEX["GB5"]

    # GB6: L × (L | V | LV | LVT)
    if state == S.L and sym in (Y.L, Y.V, Y.LV, Y.LVT):
        return 0, int(base_next), RULE_INDEX["GB6"]

    # GB7: (LV | V) × (V | T)
    if state == S.LV_V and sym in (Y.V, Y.T):
        return 0, int(base_next), RULE_INDEX["GB7"]

    # GB8: (LVT | T) × T
    if state == S.LVT_T and sym == Y.T:
        return 0, int(base_next), RULE_INDEX["GB8"]

    # GB9: × (Extend | ZWJ)
    if sym in (Y.EXTEND_INCB_EXT, Y.EXTEND_INCB_LNK, Y.EXTEND_ONLY, Y.ZWJ):
        if state == S.EP_EXT:
            if sym == Y.ZWJ:
                nxt = S.EP_ZWJ
            else:
                # All three Extend variants satisfy GB11 Extend*
                nxt = S.EP_EXT
        elif state == S.INCB_C:
            if sym == Y.EXTEND_INCB_LNK:
                nxt = S.INCB_CL
            elif sym in (Y.EXTEND_INCB_EXT, Y.ZWJ):
                nxt = S.INCB_C
            else:
                # EXTEND_ONLY (U+200C ZWNJ) has InCB=None -> breaks GB9c chain
                nxt = S.OTHER
        elif state == S.INCB_CL:
            if sym in (Y.EXTEND_INCB_EXT, Y.EXTEND_INCB_LNK, Y.ZWJ):
                nxt = S.INCB_CL
            else:
                # EXTEND_ONLY (U+200C ZWNJ) has InCB=None -> breaks GB9c chain
                nxt = S.OTHER
        else:
            nxt = S.OTHER
        return 0, int(nxt), RULE_INDEX["GB9"]

    # GB9a: × SpacingMark
    if sym == Y.SPACING_MARK:
        return 0, int(S.OTHER), RULE_INDEX["GB9a"]

    # GB9b: Prepend ×
    if state == S.PREPEND:
        return 0, int(base_next), RULE_INDEX["GB9b"]

    # GB9c: InCB=Consonant [InCB=Extend|Linker]* Linker [InCB=Extend|Linker]* × InCB=Consonant
    if state == S.INCB_CL and sym == Y.INCB_CONS:
        return 0, int(S.INCB_C), RULE_INDEX["GB9c"]

    # GB11: Extended_Pictographic Extend* ZWJ × Extended_Pictographic
    if state == S.EP_ZWJ and sym == Y.EXT_PICT:
        return 0, int(S.EP_EXT), RULE_INDEX["GB11"]

    # GB12 / GB13: odd RI × RI -> transitions to RI_EVEN (bisimilar to OTHER)
    if state == S.RI_ODD and sym == Y.RI:
        return 0, int(S.OTHER), RULE_INDEX["GB12_13"]

    # GB999: Any ÷ Any
    return 1, int(base_next), RULE_INDEX["GB999"]


def compile_monoid_arrays(
    next_state: np.ndarray,
    num_states: int,
    num_symbols: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compile packed uint64 transition functions and constant-symbol fast-path flags."""
    sym_u64 = np.empty(num_symbols, dtype=np.uint64)
    is_const = np.zeros(num_symbols, dtype=np.uint8)
    const_target = np.zeros(num_symbols, dtype=np.uint8)

    for sym in range(num_symbols):
        col = [int(next_state[s, sym]) for s in range(num_states)]
        # Pad unused states (if num_states < 16) with identity or constant target
        unique_targets = set(col)
        if len(unique_targets) == 1:
            target = next(iter(unique_targets))
            is_const[sym] = 1
            const_target[sym] = target
            padded = [target] * MAX_STATES
        else:
            padded = col + list(range(num_states, MAX_STATES))
        sym_u64[sym] = pack_transition_u64(padded)

    return sym_u64, is_const, const_target


@lru_cache(maxsize=1)
def get_uax29_automaton() -> AutomatonSpec:
    """Build and cache the exact Unicode 17.0.0 UAX #29 AutomatonSpec."""
    stage1, stage2 = load_uax29_tables()
    next_state = np.zeros((MAX_STATES, NUM_UAX29_SYMBOLS), dtype=np.uint8)
    break_flag = np.zeros((MAX_STATES, NUM_UAX29_SYMBOLS), dtype=np.uint8)
    rule_id = np.zeros((MAX_STATES, NUM_UAX29_SYMBOLS), dtype=np.uint8)

    for s in range(NUM_UAX29_STATES):
        for sym in range(NUM_UAX29_SYMBOLS):
            brk, nxt, rid = _uax29_transition(s, sym)
            break_flag[s, sym] = brk
            next_state[s, sym] = nxt
            rule_id[s, sym] = rid

    # Unused states 13..15 map cleanly to themselves
    for s in range(NUM_UAX29_STATES, MAX_STATES):
        for sym in range(NUM_UAX29_SYMBOLS):
            next_state[s, sym] = s
            break_flag[s, sym] = 1
            rule_id[s, sym] = RULE_INDEX["GB999"]

    sym_u64, is_const, const_target = compile_monoid_arrays(
        next_state, NUM_UAX29_STATES, NUM_UAX29_SYMBOLS
    )

    return AutomatonSpec(
        name="unicode_17_0_uax29",
        mode="unicode_grapheme",
        script_profile=None,
        num_states=NUM_UAX29_STATES,
        num_symbols=NUM_UAX29_SYMBOLS,
        initial_state=int(Uax29State.SOT),
        state_names=tuple(s.name for s in Uax29State),
        symbol_names=tuple(y.name for y in Uax29Symbol),
        rule_names=tuple(r[0] for r in UAX29_RULES),
        rule_descriptions=tuple(r[1] for r in UAX29_RULES),
        next_state=np.ascontiguousarray(next_state),
        break_flag=np.ascontiguousarray(break_flag),
        rule_id=np.ascontiguousarray(rule_id),
        symbol_transition_u64=np.ascontiguousarray(sym_u64),
        is_constant_symbol=np.ascontiguousarray(is_const),
        constant_target=np.ascontiguousarray(const_target),
        stage1=stage1,
        stage2=stage2,
    )

