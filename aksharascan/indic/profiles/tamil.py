"""Tamil orthographic akshara profile (U+0B80–U+0BFF) demonstrating multi-script extensibility.

Added after the primary Kannada profile to demonstrate that AksharaScan supports
additional Indic scripts declaratively without modifying any CPU or CUDA kernel.
Like Kannada Virama (U+0CCD), Tamil Sign Virama / Pulli (U+0BCD) is omitted from
Unicode 17.0.0 `InCB=Linker`.
"""

from __future__ import annotations

from aksharascan.indic.rules import ScriptProfile, register_script_profile

TAMIL_CONSONANTS: frozenset[int] = frozenset(
    {
        0x0B95, 0x0B99, 0x0B9A, 0x0B9C, 0x0B9E, 0x0B9F,
        0x0BA3, 0x0BA4, 0x0BA8, 0x0BA9, 0x0BAA, 0x0BAE,
        0x0BAF, 0x0BB0, 0x0BB1, 0x0BB2, 0x0BB3, 0x0BB4,
        0x0BB5, 0x0BB6, 0x0BB7, 0x0BB8, 0x0BB9,
    }
)
TAMIL_VIRAMAS: frozenset[int] = frozenset({0x0BCD})  # Tamil Sign Virama (Pulli)
TAMIL_MATRAS: frozenset[int] = frozenset(
    {
        0x0BBE, 0x0BBF, 0x0BC0, 0x0BC1, 0x0BC2,
        0x0BC6, 0x0BC7, 0x0BC8, 0x0BCA, 0x0BCB, 0x0BCC, 0x0BD7,
    }
)
TAMIL_MODIFIERS: frozenset[int] = frozenset({0x0B82})  # Tamil Sign Anusvara

TAMIL_PROFILE = ScriptProfile(
    name="tamil",
    display_name="Tamil Orthographic Conjunct Profile (U+0B80–U+0BFF)",
    unicode_block="U+0B80–U+0BFF",
    description=(
        "Extensible demonstration profile for Tamil script (Grantha/Pulli conjuncts such as "
        "க்ஷ and ஸ்ரீ) compiled into the exact same 16-state uint64 monoid engine."
    ),
    consonants=TAMIL_CONSONANTS,
    viramas=TAMIL_VIRAMAS,
    nuktas=frozenset(),
    matras=TAMIL_MATRAS,
    modifiers=TAMIL_MODIFIERS,
    stackers=frozenset(),
)

register_script_profile(TAMIL_PROFILE)

