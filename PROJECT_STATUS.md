# AksharaScan — Project Status Log

**Last Updated:** 2026-11-23
**Environment:** Apple M5 (10 cores, 16 GB RAM, macOS arm64), Python 3.11.15 (`.venv`), ICU 78.3 (Unicode 17.0.0), StringZilla 5.3.2, Numba 0.68.1, FastAPI 0.165.0, React 19 + Vite 6 + Recharts. Local CUDA GPU: Unavailable (Colab/Kaggle notebooks validated and ready for remote NVIDIA execution).

---

## Phase Checklist

- [x] **Phase A — Research & Feasibility**
  - [x] Workspace inspection, git initialization & Python 3.11 environment setup (`uv`)
  - [x] Official Unicode 17.0.0 UCD acquisition (`GraphemeBreakProperty.txt`, `GraphemeBreakTest.txt`, `DerivedCoreProperties.txt`, `emoji-data.txt`, `IndicSyllabicCategory.txt`, `IndicPositionalCategory.txt`)
  - [x] Empirical verification of Unicode 17.0.0 property space (18 distinct tuples, 0 collisions) and Kannada `InCB=Linker` omission across ICU 78.3 (`root` & `kn_IN`), StringZilla 5.3.2, and `regex 2026.11.19`
  - [x] Verified Literature Review (`research/LITERATURE_REVIEW.md`)
  - [x] Formal `uint64` transformation monoid algorithm & proofs (`research/ALGORITHM.md`)
  - [x] Defensible Novelty & PAGP Syllabus Mapping (`research/NOVELTY.md`, `research/PAGP_MAPPING.md`, `DECISIONS.md`)
- [x] **Phase B — CPU Correctness & Core Package**
  - [x] Deduplicated 36.2 KB two-stage paged Unicode 17.0.0 LUT (`aksharascan/unicode/tables.py`, `ucd_17_0_tables.npz`)
  - [x] UTF-8 decoder & exact byte-offset extraction with strict/replacement modes (`aksharascan/unicode/decoder.py`)
  - [x] Exact 13-state UAX #29 & 16-state Kannada (+ Tamil extensible) `uint64` monoid compiler (`aksharascan/unicode/grapheme.py`, `aksharascan/indic/`)
  - [x] Pure-Python CPU reference with per-code-point rule provenance (`aksharascan/cpu/reference.py`)
  - [x] Optimized single-pass JIT serial & multi-core parallel-prefix CPU engines (`aksharascan/cpu/optimized.py`)
  - [x] Live ICU 78.3 verification bridge (`aksharascan/unicode/icu_bridge.py`)
  - [x] 766/766 official Unicode 17.0.0 tests + 766/766 ICU equivalence + Kannada & Tamil suites passing
- [x] **Phase C — GPU Architecture (Numba CUDA + CuPy Comparison)**
  - [x] Honest CUDA & CuPy detection (`aksharascan/gpu/availability.py`, zero simulator misrepresentation)
  - [x] Naive GPU baseline (`gpu_naive`: uncoarsened $O(N \log N)$ global Hillis-Steele scan)
  - [x] Parallel-prefix GPU engine (`gpu_prefix`: raw UTF-8 H2D, 5 fused kernels, synchronizing fast-path, shared-memory Blelloch scan, reusable `DeviceBufferPool`)
  - [x] Hierarchical Blelloch scan & CuPy `cumsum` comparison (`aksharascan/gpu/scans.py`)
  - [x] Functional verification of actual `@cuda.jit` naive & parallel-prefix kernels under `NUMBA_ENABLE_CUDASIM=1` (including multi-block Blelloch recursion)
- [x] **Phase D — Optimization, Adaptive Runtime & Diagnostics**
  - [x] Apple M5 chunk-size sweep & CPU parallel optimization (peak **2.49 GB/s** on 10 MB Kannada, **3.01 GB/s** on 10 MB adversarial)
  - [x] Workload-aware adaptive CPU/GPU dispatcher with persisted calibration (`aksharascan/runtime/adaptive.py`, `data/calibration.json`)
  - [x] GPU Performance Advisor strictly separating measured vs. estimated metrics (`aksharascan/runtime/advisor.py`)
  - [x] Boundary-aware streaming engine (`aksharascan/runtime/streaming.py`, verified across 1–17 byte arbitrary splits)
  - [x] Differential testing engine & delta-debugging minimizer (`aksharascan/testing/differential.py`)
- [x] **Phase E — Benchmarks, Product Dashboard & Notebooks**
  - [x] 9 deterministic distributions + 6 size tiers (`1KB`–`100MB`) + dataset licensing guide (`data/README.md`)
  - [x] Executed real Apple M5 benchmarks (`1KB`–`10MB` & all 9 distributions @ `1MB`), exported CSV/JSON reports to `data/reports/`, recorded in `EXPERIMENT_LOG.md`
  - [x] Polished 5-view React + TypeScript + Vite + Recharts developer workbench (`frontend/`) powered by FastAPI (`aksharascan/server.py`), replacing Streamlit
  - [x] Validated Google Colab & Kaggle GPU notebooks (`notebooks/colab_gpu_setup.ipynb`, `notebooks/gpu_benchmark.ipynb`)
  - [x] Complete documentation (`README.md`, `docs/ARCHITECTURE.md`, `docs/API.md`, `docs/KANNADA_RULES.md`, `docs/BENCHMARKS.md`, `docs/LIMITATIONS.md`)
- [x] **Phase F — Local Validation**
  - [x] Full pytest suite (107 passed, 2 real-CUDA-hardware tests cleanly skipped locally, including FastAPI REST endpoint tests)
  - [x] Production React TypeScript build (`tsc -b && vite build`) verified with 0 errors and live visual browser QA across all 5 views
  - [x] Both `.ipynb` notebooks schema-validated via `nbformat`

---

## Remaining External Action (Requires Remote NVIDIA GPU)
- Run `notebooks/gpu_benchmark.ipynb` on a free Google Colab (T4 / L4) or Kaggle (T4 / P100) GPU runtime to collect real NVIDIA CUDA H2D / Kernel / D2H timings and upload the exported JSON into the Streamlit Performance Lab.
