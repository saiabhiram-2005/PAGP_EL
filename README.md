# AksharaScan — GPU-Accelerated Indic Text Processing Engine

**AksharaScan** is a high-performance Unicode grapheme cluster (**Unicode 17.0.0 UAX #29**) and Indic orthographic syllable (**Kannada Akshara**) segmentation engine built on an **associative 64-bit transformation-monoid parallel-prefix architecture** for multi-core CPUs and NVIDIA CUDA GPUs.

---

## Core Research Insight

> **Can context-dependent Unicode grapheme and Indic orthographic segmentation be expressed as an associative parallel computation and accelerated on GPUs while preserving bit-exact equivalence with sequential execution?**

1. **Empirical Motivation (Verified on Unicode 17.0.0, ICU 78.3, and StringZilla 5.3.2):**
   In official Unicode 17.0.0 (`DerivedCoreProperties.txt`), `Indic_Conjunct_Break=Linker` (`InCB=Linker`) contains 20 code points (covering Devanagari, Telugu, Malayalam, etc.) but **omits Kannada Virama (`U+0CCD`, assigned `InCB=Extend`) and all Kannada consonants (`InCB=None`)**. Consequently, every standard UAX #29 engine — including **ICU 78.3 (`root` and `kn_IN`)**, **StringZilla 5.3.2**, and **`regex \X`** — splits Kannada conjuncts:
   - `ಕನ್ನಡ` → `['ಕ', 'ನ್', 'ನ', 'ಡ']` *(UAX #29 / ICU)* vs. **`['ಕ', 'ನ್ನ', 'ಡ']`** *(AksharaScan `indic_akshara`)*
   - `ಸ್ತ್ರೀ` → `['ಸ್', 'ತ್', 'ರೀ']` *(UAX #29 / ICU)* vs. **`['ಸ್ತ್ರೀ']`** *(AksharaScan `indic_akshara`)*
   - `ಕರ್ನಾಟಕ` → `['ಕ', 'ರ್', 'ನಾ', 'ಟ', 'ಕ']` *(UAX #29 / ICU)* vs. **`['ಕ', 'ರ್ನಾ', 'ಟ', 'ಕ']`** *(AksharaScan `indic_akshara`)*

2. **Exact 16-State `uint64` Transformation Monoid:**
   We prove that complete Unicode 17.0.0 UAX #29 (`GB1`–`GB999`, including unbounded Regional Indicator parity, Emoji ZWJ chains, and `GB9c` Indic conjuncts) requires **13 states** over **18 symbol classes**, and adding Kannada orthographic akshara rules brings the total to **exactly 16 states** (`0..15`). Every state transformation $T: Q \to Q$ packs losslessly into **one 64-bit integer (`uint64`: 16 × 4-bit nibbles)**, forming an associative monoid $(Q^Q, \circ, \mathrm{id})$ executable via hierarchical Blelloch parallel-prefix scans.

3. **Synchronizing Fast-Path + Self-Synchronizing UTF-8 Chunking:**
   - **17 of 24** symbols in Kannada mode (and **13 of 18** in UAX #29) induce constant state transformations, collapsing 16-lane monoid composition to a 1-lookup scalar pass on >99.9% of natural text chunks while retaining 100% worst-case exactness on adversarial inputs.
   - UTF-8 self-synchronization (`(byte & 0xC0) != 0x80`) parallelizes UTF-8 decoding across CPU cores and GPU threads directly from raw UTF-8 bytes (eliminating host UTF-8 decode and shrinking PCIe H2D transfer by up to 4×).
   - A deduplicated two-stage Unicode 17.0.0 paged lookup table compresses all 1,114,112 code points into **36.2 KB** (L1/L2 cache resident, branchless `O(1)` lookup).

---

## Measured Performance (Apple M5 CPU — Verified Locally)

Measured on **Apple M5 (10 cores, 16 GB RAM)**, Python 3.11.15, Numba 0.68.1 (`mode="indic_akshara"`, `return_clusters=False`, 2 warmups, median of 5 repeats; see `EXPERIMENT_LOG.md` and `data/reports/`):

| Workload (10 MB) | `cpu_optimized_serial` (Numba JIT) | `cpu_optimized_parallel` (64-bit Monoid) | Speedup vs. Serial JIT |
|---|---:|---:|---:|
| Pure Kannada (`pure_kannada`) | 677.1 MB/s (15.49 ms) | **2,096.8–2,485.7 MB/s (4.22–5.00 ms)** | **3.10×–3.57×** |
| Pure ASCII (`pure_ascii`) | 224.5 MB/s (46.70 ms) | **1,247.5 MB/s (8.41 ms)** | **5.56×** |
| Adversarial Chains (`adversarial`) | 884.3 MB/s (11.86 ms) | **3,006.0 MB/s (3.49 ms)** | **3.40×** |

*(Real NVIDIA CUDA GPU benchmarks are not fabricated locally; run `notebooks/gpu_benchmark.ipynb` on Google Colab or Kaggle to measure `gpu_naive` vs. `gpu_prefix` H2D/kernel/D2H breakdowns and upload the exported JSON into the React Performance Lab.)*

---

## Quick Start

### Installation
```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

*(On Google Colab / Kaggle with an NVIDIA GPU, also install `numba-cuda` and optionally `cupy-cuda12x`; see `notebooks/colab_gpu_setup.ipynb`.)*

### Python API
```python
import aksharascan

# Kannada Orthographic Akshara mode
res = aksharascan.segment("ಕನ್ನಡ ಭಾಷೆ ಮತ್ತು ಕರ್ನಾಟಕ", mode="indic_akshara", backend="auto")
print(res.clusters)
# ['ಕ', 'ನ್ನ', 'ಡ', ' ', 'ಭಾ', 'ಷೆ', ' ', 'ಮ', 'ತ್ತು', ' ', 'ಕ', 'ರ್ನಾ', 'ಟ', 'ಕ']

# Strict Unicode 17.0.0 UAX #29 mode (100% conformant with official GraphemeBreakTest.txt & ICU 78.3)
uax = aksharascan.segment("ಕನ್ನಡ ಭಾಷೆ", mode="unicode_grapheme", backend="auto")
print(uax.clusters)
# ['ಕ', 'ನ್', 'ನ', 'ಡ', ' ', 'ಭಾ', 'ಷೆ']

# Side-by-side comparison & rule provenance
cmp = aksharascan.compare_modes("ಸ್ತ್ರೀ ಕರ್ನಾಟಕ")
print("Disagreement CP indices:", cmp.disagreement_indices)
```

### Launch the React Developer Workbench
Build the frontend once and serve both the React UI and FastAPI backend from a single server:
```bash
cd frontend && npm install && npm run build && cd ..
.venv/bin/uvicorn aksharascan.server:app --port 8000
# Open http://127.0.0.1:8000
```
Or run Vite HMR alongside FastAPI in development:
```bash
.venv/bin/uvicorn aksharascan.server:app --reload --port 8000
cd frontend && npm run dev   # http://127.0.0.1:5173 (proxies /api -> 8000)
```

### Run the Verification Suite
```bash
pytest -v
```
Includes **766/766** official Unicode 17.0.0 `GraphemeBreakTest.txt` tests, live **ICU 78.3** equivalence, Kannada + Tamil orthographic suites, chunk-boundary & streaming invariance (`1..128` B), differential fuzzing with delta-debugging minimization, and real `@cuda.jit` kernel verification under `NUMBA_ENABLE_CUDASIM=1`.

---

## Repository Layout

```
aksharascan/
  api.py, config.py, exceptions.py    # Public API & structured results
  unicode/                            # UTF-8 decoder, UCD 17.0.0 36.2 KB LUT, 64-bit monoid, UAX #29, ICU bridge
  indic/                              # Extensible ScriptProfile compiler + Kannada & Tamil profiles
  cpu/                                # cpu_reference (with explain), cpu_optimized_serial, cpu_optimized_parallel
  gpu/                                # CUDA availability, naive & 5-launch parallel-prefix kernels, Blelloch/CuPy scans
  runtime/                            # Adaptive dispatcher, GPU Performance Advisor, boundary-aware streaming
  benchmark/                          # 9 distributions, size tiers (1KB–100MB), runner, CSV/JSON exporters
  testing/                            # Differential testing engine & ddmin failure minimizer
  server.py                           # FastAPI REST API + production React SPA static server
frontend/                             # 5-view React + TypeScript + Vite + Recharts workbench
tests/                                # Unit, Unicode 17.0.0, Indic, chunk-boundary, CPU/GPU equivalence, perf tests
notebooks/                            # Ready-to-run Google Colab & Kaggle GPU setup and benchmark notebooks
research/                             # Verified literature review, formal algorithm proofs, novelty, PAGP mapping
docs/                                 # Architecture, API, Kannada rulebook, benchmarks, honest limitations
data/                                 # Official Unicode 17.0.0 UCD files, provenance README, measured reports
```

---

## Documentation Index

- [Literature Review & Competitive Analysis](research/LITERATURE_REVIEW.md)
- [Algorithmic Proofs (`uint64` Monoid & Blelloch Scan)](research/ALGORITHM.md)
- [Novelty & Differentiation](research/NOVELTY.md)
- [PAGP Syllabus Mapping](research/PAGP_MAPPING.md)
- [System Architecture](docs/ARCHITECTURE.md)
- [Kannada Orthographic Rules](docs/KANNADA_RULES.md)
- [Python API Reference](docs/API.md)
- [Benchmarks & Break-Even Analysis](docs/BENCHMARKS.md)
- [Known Limitations](docs/LIMITATIONS.md)
- [Datasets & Licenses](data/README.md)
- [Architectural Decisions](DECISIONS.md) · [Experiment Log](EXPERIMENT_LOG.md) · [Project Status](PROJECT_STATUS.md)

