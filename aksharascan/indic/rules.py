"""Extensible Indic script-profile architecture compiled into the 16-state uint64 monoid.

Any Brahmic Indic script can define a `ScriptProfile` specifying its script-local
consonants, virama, nukta, dependent vowel signs (matras), syllable modifiers,
and consonant stackers. Compiling the profile extends the 13-state Unicode 17.0.0
UAX #29 automaton with 3 script-orthographic states (total 16 states, fitting in
one uint64 register), preserving full UAX #29 conformance for all non-target text.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache

import numpy as np

from aksharascan.exceptions import UnsupportedModeError
from aksharascan.unicode.automaton import MAX_STATES, AutomatonSpec
from aksharascan.unicode.grapheme import (
    UAX29_RULES,
    _uax29_transition,
    compile_monoid_arrays,
)
from aksharascan.unicode.properties import (
    NUM_UAX29_STATES,
    NUM_UAX29_SYMBOLS,
    Uax29State,
    Uax29Symbol,
)
from aksharascan.unicode.tables import (
    load_uax29_tables,
    pack_two_stage_table,
    unpack_two_stage_table,
)


class IndicExtraSymbol(IntEnum):
    """6 Indic orthographic symbol classes appended after the 18 UAX #29 symbols."""

    IND_CONS = NUM_UAX29_SYMBOLS + 0  # 18: Script consonant (triggers akshara onset / conjunct)
    IND_VIRAMA = NUM_UAX29_SYMBOLS + 1  # 19: Script virama / halant
    IND_NUKTA = NUM_UAX29_SYMBOLS + 2  # 20: Script nukta (keeps consonant active for virama)
    IND_MATRA = NUM_UAX29_SYMBOLS + 3  # 21: Dependent vowel sign / length mark
    IND_MODIFIER = NUM_UAX29_SYMBOLS + 4  # 22: Syllable-final bindu / anusvara / visarga
    IND_STACKER = NUM_UAX29_SYMBOLS + 5  # 23: Consonant stacker (e.g. Jihvamuliya / Upadhmaniya)


NUM_INDIC_SYMBOLS = NUM_UAX29_SYMBOLS + len(IndicExtraSymbol)  # 24


class IndicExtraState(IntEnum):
    """3 Indic orthographic states appended after the 13 UAX #29 states (total = 16)."""

    IND_C = NUM_UAX29_STATES + 0  # 13: Consonant [Nukta | ZWJ]*
    IND_CV = NUM_UAX29_STATES + 1  # 14: Consonant [Nukta | ZWJ]* Virama [ZWJ]*
    IND_STACK = NUM_UAX29_STATES + 2  # 15: Pre-consonant stacker (binds strictly to IND_CONS)


NUM_INDIC_STATES = NUM_UAX29_STATES + len(IndicExtraState)  # 16 == MAX_STATES


INDIC_EXTRA_RULES: tuple[tuple[str, str], ...] = (
    ("IND_VIRAMA", "Attach virama/halant to preceding consonant and open conjunct context."),
    ("IND_CONJUNCT", "Do not break consonant conjunct across virama (C + Virama [ZWJ]* × C)."),
    ("IND_NUKTA", "Attach nukta to preceding consonant while preserving conjunct capability."),
    ("IND_ZWJ_PRE", "Attach ZWJ after consonant while preserving virama conjunct capability (e.g. Repha/eyelash Ra)."),
    ("IND_ZWJ_POST", "Attach ZWJ after virama while keeping explicit conjunct open (C + Virama + ZWJ × C)."),
    ("IND_ZWNJ_ATTACH", "Attach ZWNJ to halant consonant and close conjunct context so next consonant breaks."),
    ("IND_MATRA", "Attach dependent vowel sign / length mark to current akshara and close conjunct context."),
    ("IND_MODIFIER", "Attach anusvara / visarga / candrabindu modifier to current akshara."),
    ("IND_STACKER", "Bind script stacker sign (e.g. Jihvamuliya/Upadhmaniya) to following consonant."),
    ("IND_DOUBLE_VIRAMA", "Attach malformed second virama without chaining a following consonant."),
)

ALL_INDIC_RULES: tuple[tuple[str, str], ...] = UAX29_RULES + INDIC_EXTRA_RULES
INDIC_RULE_INDEX: dict[str, int] = {name: i for i, (name, _) in enumerate(ALL_INDIC_RULES)}


@dataclass(frozen=True)
class ScriptProfile:
    """Declarative specification for an Indic orthographic akshara profile."""

    name: str
    display_name: str
    unicode_block: str
    description: str
    consonants: frozenset[int]
    viramas: frozenset[int]
    nuktas: frozenset[int]
    matras: frozenset[int]
    modifiers: frozenset[int]
    stackers: frozenset[int] = frozenset()
    allow_zwj_before_virama: bool = True
    allow_zwj_after_virama: bool = True
    zwnj_breaks_conjunct: bool = True
    double_virama_breaks_conjunct: bool = True


_PROFILE_REGISTRY: dict[str, ScriptProfile] = {}


def register_script_profile(profile: ScriptProfile) -> None:
    """Register an Indic script profile by its canonical lowercase name."""
    key = profile.name.lower()
    _PROFILE_REGISTRY[key] = profile
    get_indic_automaton.cache_clear()


def list_script_profiles() -> list[str]:
    """Return sorted names of all registered Indic script profiles."""
    return sorted(_PROFILE_REGISTRY.keys())


def get_script_profile(name: str) -> ScriptProfile:
    key = name.lower()
    if key not in _PROFILE_REGISTRY:
        available = ", ".join(list_script_profiles())
        raise UnsupportedModeError(
            f"Unknown Indic script profile {name!r}. Registered profiles: {available}"
        )
    return _PROFILE_REGISTRY[key]


def _indic_transition(state: int, sym: int, profile: ScriptProfile) -> tuple[int, int, int]:
    """Compute `(break_flag, next_state, rule_idx)` for 16-state Indic + UAX #29 DFA."""
    S = Uax29State
    IS = IndicExtraState
    Y = Uax29Symbol
    IY = IndicExtraSymbol
    R = INDIC_RULE_INDEX

    # Base fallback transitions for the 6 Indic extra symbols when starting fresh
    if sym == IY.IND_CONS:
        sym_base_next = int(IS.IND_C)
    elif sym == IY.IND_STACKER:
        sym_base_next = int(IS.IND_STACK)
    else:
        sym_base_next = int(S.OTHER)

    # ---- Rule GB1: sot ÷ Any ----
    if state == S.SOT:
        if sym < NUM_UAX29_SYMBOLS:
            return _uax29_transition(state, sym)
        return 1, sym_base_next, R["GB1"]

    # ---- Rule GB4: (Control | CR | LF) ÷ Any (higher priority than Indic marks) ----
    if state == S.CR or state == S.CTRL_LF:
        if sym < NUM_UAX29_SYMBOLS:
            return _uax29_transition(state, sym)
        return 1, sym_base_next, R["GB4"]

    # ---- Rule GB5: Any ÷ (Control | CR | LF) ----
    if sym in (Y.CR, Y.LF, Y.CONTROL):
        return 1, (int(S.CR) if sym == Y.CR else int(S.CTRL_LF)), R["GB5"]

    # ---- Case A: Current symbol is one of the 6 Indic script symbols ----
    if sym == IY.IND_CONS:
        if state == IS.IND_CV:
            return 0, int(IS.IND_C), R["IND_CONJUNCT"]
        if state == IS.IND_STACK:
            return 0, int(IS.IND_C), R["IND_STACKER"]
        if state == S.PREPEND:
            return 0, int(IS.IND_C), R["GB9b"]
        return 1, int(IS.IND_C), R["GB999"]

    if sym == IY.IND_VIRAMA:
        if state == IS.IND_C:
            return 0, int(IS.IND_CV), R["IND_VIRAMA"]
        if state == IS.IND_CV:
            nxt = int(S.OTHER) if profile.double_virama_breaks_conjunct else int(IS.IND_CV)
            return 0, nxt, R["IND_DOUBLE_VIRAMA"]
        if state == S.EP_EXT:
            return 0, int(S.EP_EXT), R["GB9"]
        # Stray virama after matra/vowel/other attaches as Extend mark without opening conjunct
        return 0, int(S.OTHER), R["GB9"]

    if sym == IY.IND_NUKTA:
        if state == IS.IND_C:
            return 0, int(IS.IND_C), R["IND_NUKTA"]
        if state == S.EP_EXT:
            return 0, int(S.EP_EXT), R["GB9"]
        return 0, int(S.OTHER), R["GB9"]

    if sym == IY.IND_MATRA:
        return 0, int(S.OTHER), R["IND_MATRA"]

    if sym == IY.IND_MODIFIER:
        return 0, int(S.OTHER), R["IND_MODIFIER"]

    if sym == IY.IND_STACKER:
        if state == S.PREPEND:
            return 0, int(IS.IND_STACK), R["GB9b"]
        return 1, int(IS.IND_STACK), R["GB999"]

    # ---- Case B: Current state is one of the 3 Indic states, symbol is UAX #29 ----
    if state == IS.IND_C:
        if sym == Y.ZWJ and profile.allow_zwj_before_virama:
            return 0, int(IS.IND_C), R["IND_ZWJ_PRE"]
        if sym == Y.EXTEND_ONLY:
            return 0, int(S.OTHER), R["GB9"]
        if sym in (Y.EXTEND_INCB_EXT, Y.EXTEND_INCB_LNK, Y.ZWJ):
            return 0, int(S.OTHER), R["GB9"]
        if sym == Y.SPACING_MARK:
            return 0, int(S.OTHER), R["GB9a"]
        # Delegate break & next_state as if coming from OTHER
        return _uax29_transition(int(S.OTHER), sym)

    if state == IS.IND_CV:
        if sym == Y.ZWJ and profile.allow_zwj_after_virama:
            return 0, int(IS.IND_CV), R["IND_ZWJ_POST"]
        if sym == Y.EXTEND_ONLY:  # U+200C ZWNJ
            nxt = int(S.OTHER) if profile.zwnj_breaks_conjunct else int(IS.IND_CV)
            return 0, nxt, R["IND_ZWNJ_ATTACH"]
        if sym in (Y.EXTEND_INCB_EXT, Y.EXTEND_INCB_LNK, Y.ZWJ):
            return 0, int(S.OTHER), R["GB9"]
        if sym == Y.SPACING_MARK:
            return 0, int(S.OTHER), R["GB9a"]
        return _uax29_transition(int(S.OTHER), sym)

    if state == IS.IND_STACK:
        # Stacker only binds to IND_CONS (handled above); standard combining marks attach via GB9/GB9a
        return _uax29_transition(int(S.OTHER), sym)

    # ---- Case C: Both state and symbol are pure UAX #29 ----
    return _uax29_transition(state, sym)


@lru_cache(maxsize=8)
def get_indic_automaton(profile_name: str = "kannada") -> AutomatonSpec:
    """Compile and cache the 16-state AutomatonSpec for a registered Indic script profile."""
    profile = get_script_profile(profile_name)
    base_stage1, base_stage2 = load_uax29_tables()
    flat = unpack_two_stage_table(base_stage1, base_stage2)

    for cp in profile.consonants:
        flat[cp] = int(IndicExtraSymbol.IND_CONS)
    for cp in profile.viramas:
        flat[cp] = int(IndicExtraSymbol.IND_VIRAMA)
    for cp in profile.nuktas:
        flat[cp] = int(IndicExtraSymbol.IND_NUKTA)
    for cp in profile.matras:
        flat[cp] = int(IndicExtraSymbol.IND_MATRA)
    for cp in profile.modifiers:
        flat[cp] = int(IndicExtraSymbol.IND_MODIFIER)
    for cp in profile.stackers:
        flat[cp] = int(IndicExtraSymbol.IND_STACKER)

    stage1, stage2 = pack_two_stage_table(flat)

    next_state = np.zeros((MAX_STATES, NUM_INDIC_SYMBOLS), dtype=np.uint8)
    break_flag = np.zeros((MAX_STATES, NUM_INDIC_SYMBOLS), dtype=np.uint8)
    rule_id = np.zeros((MAX_STATES, NUM_INDIC_SYMBOLS), dtype=np.uint8)

    for s in range(NUM_INDIC_STATES):
        for sym in range(NUM_INDIC_SYMBOLS):
            brk, nxt, rid = _indic_transition(s, sym, profile)
            break_flag[s, sym] = brk
            next_state[s, sym] = nxt
            rule_id[s, sym] = rid

    sym_u64, is_const, const_target = compile_monoid_arrays(
        next_state, NUM_INDIC_STATES, NUM_INDIC_SYMBOLS
    )

    state_names = tuple(s.name for s in Uax29State) + tuple(s.name for s in IndicExtraState)
    symbol_names = tuple(y.name for y in Uax29Symbol) + tuple(y.name for y in IndicExtraSymbol)

    return AutomatonSpec(
        name=f"indic_akshara_{profile.name}",
        mode="indic_akshara",
        script_profile=profile.name,
        num_states=NUM_INDIC_STATES,
        num_symbols=NUM_INDIC_SYMBOLS,
        initial_state=int(Uax29State.SOT),
        state_names=state_names,
        symbol_names=symbol_names,
        rule_names=tuple(r[0] for r in ALL_INDIC_RULES),
        rule_descriptions=tuple(r[1] for r in ALL_INDIC_RULES),
        next_state=np.ascontiguousarray(next_state),
        break_flag=np.ascontiguousarray(break_flag),
        rule_id=np.ascontiguousarray(rule_id),
        symbol_transition_u64=np.ascontiguousarray(sym_u64),
        is_constant_symbol=np.ascontiguousarray(is_const),
        constant_target=np.ascontiguousarray(const_target),
        stage1=np.ascontiguousarray(stage1),
        stage2=np.ascontiguousarray(stage2),
    )

