# Kannada Orthographic Akshara Specification (`indic_akshara` / `kannada`)

## 1. Motivation: Empirical Gap in Unicode 17.0.0 UAX #29

In official **Unicode 17.0.0** (`DerivedCoreProperties.txt`), `Indic_Conjunct_Break=Linker` (`InCB=Linker`) includes 20 code points (Devanagari `U+094D`, Bengali `U+09CD`, Gujarati `U+0ACD`, Oriya `U+0B4D`, Telugu `U+0C4D`, Malayalam `U+0D4D`, etc.), but assigns **Kannada Virama (`U+0CCD`)** to `InCB=Extend` and all Kannada consonants to `InCB=None`.

Consequently, strict UAX #29 engines — verified locally on **ICU 78.3 (`root` and `kn_IN`)**, **StringZilla 5.3.2**, and **Python `regex 2026.11.19`** — break Kannada conjuncts:
- `ಕನ್ನಡ` → `['ಕ', 'ನ್', 'ನ', 'ಡ']` (splits `ನ್ನ`)
- `ಸ್ತ್ರೀ` → `['ಸ್', 'ತ್', 'ರೀ']` (splits 3-consonant conjunct)
- `ಕರ್ನಾಟಕ` → `['ಕ', 'ರ್', 'ನಾ', 'ಟ', 'ಕ']` (splits Arkavattu/Repha `ರ್ನಾ`)

AksharaScan preserves strict UAX #29 in `mode="unicode_grapheme"` and models Kannada orthographic syllables explicitly in `mode="indic_akshara", script_profile="kannada"`.

---

## 2. Formal Syllable Grammar & Code-Point Classification (`U+0C80`–`U+0CFF`)

```
KannadaAkshara :=
    [Stacker] (Consonant [Nukta] (Virama [ZWJ] | ZWJ Virama))*
    Consonant [Nukta] (Virama [ZWJ | ZWNJ]? | Matra* [LengthMark]*)
    [Modifier]*
  | IndependentVowel [Nukta]? [Modifier]*
  | DeadConsonant [Modifier]*
```

| Symbol Class | Code Points | Orthographic Role |
|---|---|---|
| `IND_CONS` | `U+0C95`–`U+0CA8`, `U+0CAA`–`U+0CB3`, `U+0CB5`–`U+0CB9`, `U+0CDE` | Consonants (`ಕ`–`ಹ`, `ೞ`) initiating or continuing conjuncts |
| `IND_VIRAMA` | `U+0CCD` (`್`) | Halant / conjunct joiner |
| `IND_NUKTA` | `U+0CBC` (`಼`) | Attaches to consonant without closing conjunct context |
| `IND_MATRA` | `U+0CBE`–`U+0CC4`, `U+0CC6`–`U+0CC8`, `U+0CCA`–`U+0CCC`, `U+0CD5`, `U+0CD6`, `U+0CE2`, `U+0CE3` | Dependent vowel signs & decomposed length marks |
| `IND_MODIFIER` | `U+0C81` (`ಁ`), `U+0C82` (`ಂ`), `U+0C83` (`ಃ`), `U+0CF3` (`ೳ`) | Syllable-final Candrabindu, Anusvara, Visarga |
| `IND_STACKER` | `U+0CF1` (`ೱ`), `U+0CF2` (`ೲ`) | Jihvamuliya & Upadhmaniya (bind strictly to following `IND_CONS`) |
| `OTHER` (standalone) | Independent vowels (`U+0C85`–`U+0C94`, `U+0CE0`, `U+0CE1`), `U+0C80`, Avagraha (`U+0CBD`), Nakaara Pollu (`U+0CDD`), digits (`U+0CE6`–`U+0CEF`) | Standalone orthographic bases accepting trailing modifiers without conjunct chaining |

---

## 3. Explicit Rule & Edge-Case Matrix

| Rule ID | Sequence Example | Output | Rationale |
|---|---|---|---|
| `IND_CONJUNCT` | `ಕನ್ನಡ`, `ಸ್ತ್ರೀ`, `ಕರ್ನಾಟಕ` | `['ಕ','ನ್ನ','ಡ']`, `['ಸ್ತ್ರೀ']`, `['ಕ','ರ್ನಾ','ಟ','ಕ']` | Consonants joined by `U+0CCD` form one orthographic akshara (including Repha/Arkavattu). |
| `IND_NUKTA` | `ಫ + ಼ + ್ + ಕ` | `['ಫ಼್ಕ']` | Nukta modifies the consonant while keeping virama conjunct formation open. |
| `IND_ZWJ_POST` | `ರ + ್ + ZWJ + ಕ` | `['ರ್‍ಕ']` | Explicit post-virama ZWJ keeps the conjunct intact. |
| `IND_ZWJ_PRE` | `ರ + ZWJ + ್ + ಕ` | `['ರ‍್ಕ']` | Pre-virama ZWJ (eyelash/subjoined Ra override) keeps the conjunct intact. |
| `IND_ZWNJ_ATTACH` | `ಕ + ್ + ZWNJ + ಕ` | `['ಕ್‌', 'ಕ']` | ZWNJ explicitly suppresses conjunct ligature formation, breaking before the next consonant. |
| `IND_MATRA` | `ಕ + ೆ + ೂ + ೕ + ಂ` | `['ಕೋಂ']` | Decomposed multi-part vowels & length marks attach to the syllable nucleus and close conjunct context. |
| `IND_STACKER` | `ೱಕ`, `ೱ ` | `['ೱಕ']`, `['ೱ', ' ']` | Stackers bind strictly to a following Kannada consonant, not spaces/punctuation. |
| `IND_DOUBLE_VIRAMA` | `ಕ + ್ + ್ + ನ` | `['ಕ್್', 'ನ']` | Malformed double virama attaches safely without chaining the following consonant. |
| Malformed Matra+Virama | `ಕ + ಿ + ್ + ನ` | `['ಕಿ್', 'ನ']` | Matra closes `IND_C` context, so a stray virama never corruptly merges the next consonant. |
| Scope Caveat | Historical Vedic / archaic Kannada | Documented limitation | Does not claim 100% linguistic committee ratification for archaic/Vedic manuscript typography; rules are explicit, versioned, and independently inspectable. |

