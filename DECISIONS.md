# Architectural Decision Records (ADR)

This log documents key engineering decisions made during the autonomous development of **AksharaScan**, including rationale, alternatives considered, and trade-offs.

---

## ADR-001: Python 3.11 Virtual Environment via `uv`
- **Context:** Local macOS system Python is 3.14.6, where `numba` and `numba-cuda` ecosystem wheels lag behind CPython 3.14.
- **Decision:** Standardize on Python 3.11 (`.venv` via `uv`, CPython 3.11.15) with `pyproject.toml` supporting `>=3.11`.
- **Rationale:** Full compatibility with `numba==0.68.1`, `numba-cuda` on Google Colab/Kaggle (Python 3.11/3.12), `numpy`, `streamlit`, `plotly`, `regex`, and `stringzilla`.

## ADR-002: Target Unicode 17.0.0 UCD + Direct `libicuuc` 78.3 Verification Bridge
- **Context:** Local Homebrew provides `icu4c@78` (ICU 78.3, implementing **Unicode 17.0.0**), while Python's stdlib `unicodedata` on 3.11 ships Unicode 14.0.0 (which predates `GB9c` Indic Conjunct Break!).
- **Decision:** Bundle/fetch official **Unicode 17.0.0** UCD files (`GraphemeBreakProperty.txt`, `DerivedCoreProperties.txt`, `emoji-data.txt`, `GraphemeBreakTest.txt`, `IndicSyllabicCategory.txt`, `IndicPositionalCategory.txt`) as the authoritative property source, compile them into compact two-stage paged binary lookup tables, and bridge to system `libicuuc` via `ctypes` (with optional `PyICU` support) as a live reference oracle.
- **Rationale:** Guarantees 100% alignment with modern Unicode 17.0.0 (including `GB9c`) and zero C++ extension build fragility across macOS ARM64 and Linux/Colab.

## ADR-003: 16-State `uint64` Bit-Packed Transformation Monoid
- **Context:** Parallelizing context-dependent UAX #29 and Kannada akshara segmentation requires composing finite-state transition functions associatively in parallel-prefix scans. Naive matrix multiplication ($O(|Q|^3)$) or byte-array composition ($O(|Q|)$ global memory accesses per composition) would dominate GPU runtime.
- **Decision:** Minimize the exact Unicode 17.0.0 UAX #29 automaton to **13 states** and the combined UAX #29 + Kannada Akshara automaton to **16 states**, packing each transformation $T : \{0..15\} \to \{0..15\}$ into a single **`uint64` register** (16 × 4-bit nibbles), paired with a **synchronizing constant-function fast-path** inside chunk summarization.
- **Rationale:** 8 bytes per chunk summary, zero global memory traffic during composition, strictly algebraic associativity, and ~2 ALU ops per code point on natural text chunks while maintaining 100% exactness on worst-case adversarial inputs (e.g., 1M consecutive Regional Indicators or combining marks).

## ADR-004: Strict Separation of `unicode_grapheme` and `indic_akshara` Modes
- **Context:** Empirical inspection of Unicode 17.0.0 `DerivedCoreProperties.txt` and live execution of ICU 78.3 (`root` and `kn_IN`) and StringZilla 5.3.2 proved that Kannada Virama (`U+0CCD`) is **not** `InCB=Linker`, causing all standard UAX #29 engines to split Kannada conjuncts (`ಕನ್ನಡ` → `['ಕ', 'ನ್', 'ನ', 'ಡ']`).
- **Decision:** Implement two explicitly named segmentation modes:
  - `unicode_grapheme`: Strictly conformant Unicode 17.0.0 UAX #29 (`GB1`–`GB999`), verified 100% against all 766 official `GraphemeBreakTest.txt` cases and ICU 78.3.
  - `indic_akshara`: Extensible Indic orthographic syllable profile architecture, initially shipping the `kannada` profile (plus extensible hooks for future Indic scripts), keeping Kannada conjuncts, Arkavattu/Repha, nukta, ZWJ conjuncts, split matras, and stackers intact while respecting `ZWNJ` conjunct suppression.
- **Rationale:** Prevents conflating Unicode conformance with linguistic orthography while solving a genuine, empirically verified Indic text-processing gap.

## ADR-005: Two-Stage Paged Lookup Tables (~55 KB) for Property Classification
- **Context:** Full flat arrays over all 1,114,112 Unicode code points consume 1.1 MB (spilling L1/small L2 caches); binary search over range intervals introduces warp divergence and $O(\log R)$ memory hops.
- **Decision:** Deduplicate 256-entry property blocks into a two-stage paged table (`stage1[4352]` `uint16` + `stage2[num_blocks * 256]` `uint8`).
- **Rationale:** Branchless $O(1)$ lookup (`stage2[(stage1[cp >> 8] << 8) | (cp & 0xFF)]`), ~50–60 KB total footprint fitting cleanly inside GPU L2 cache and Apple Silicon L1/L2 cache, zero warp divergence.

## ADR-006: Honest GPU Availability & Zero Silent Misrepresentation
- **Context:** Local development runs on an Apple M5 MacBook Air without an NVIDIA CUDA GPU.
- **Decision:**
  - `cuda_available()` probes `numba.cuda` honestly and returns `False` when CUDA is absent.
  - Explicitly requesting `backend="gpu"` without CUDA raises `GPUNotAvailableError` (unless `allow_fallback=True` is passed, in which case `backend_used` and `fallback_reason` explicitly report CPU execution).
  - Real CUDA kernels are implemented with `numba.cuda`, structurally verified via algorithmic equivalence & CUDASIM functional tests, and packaged in reproducible Google Colab / Kaggle notebooks (`notebooks/colab_gpu_setup.ipynb`, `notebooks/gpu_benchmark.ipynb`) for real NVIDIA GPU benchmarking.
  - Local benchmarks strictly report Apple M5 CPU numbers and never fabricate or extrapolate GPU timings.

## ADR-007: Fair Multi-Tier CPU Baselines
- **Context:** Comparing a GPU kernel against a slow pure-Python loop produces misleading speedups.
- **Decision:** Implement and benchmark:
  1. `cpu_reference`: Transparent pure-Python rule-tracing reference.
  2. `cpu_optimized_serial`: Numba `@njit` fused UTF-8 decode + 2-stage LUT + branch-minimal DFA directly on UTF-8 `uint8` bytes.
  3. `cpu_optimized_parallel`: Numba `@njit(parallel=True)` multi-core chunk-prefix monoid engine matching the GPU algorithm.
  4. External native baselines: ICU 78.3 (`libicuuc` C++), StringZilla 5.3.2 (NEON SIMD C++), and `regex` (`\X` C).
- **Rationale:** Establishes a rigorous, credible baseline for evaluating GPU acceleration and adaptive break-even points.

## ADR-008: React + TypeScript + FastAPI Developer Workbench (Replacing Streamlit)
- **Context:** The user requested replacing the Streamlit prototype with a dedicated, polished React UI.
- **Decision:** Build a decoupled **React 19 + TypeScript + Vite + Recharts** single-page developer workbench (`frontend/`) backed by a typed **FastAPI** REST server (`aksharascan/server.py`) that also serves `frontend/dist` directly for zero-config single-command deployment.
- **Rationale:** Eliminates Streamlit rerender latency, enables crisp interactive cluster-chip selection, modern CSS `color-scheme`/`light-dark()` theming, sticky accessible data tables, code-split lazy views, and clean API separation reusable by external developer tools.


