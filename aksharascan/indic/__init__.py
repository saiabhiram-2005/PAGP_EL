"""Extensible Indic orthographic akshara segmentation profiles."""

from aksharascan.indic.rules import (
    ScriptProfile,
    get_indic_automaton,
    get_script_profile,
    list_script_profiles,
    register_script_profile,
)
from aksharascan.indic.profiles import kannada, tamil  # noqa: F401 (registers built-in profiles)

__all__ = [
    "ScriptProfile",
    "get_indic_automaton",
    "get_script_profile",
    "list_script_profiles",
    "register_script_profile",
]
