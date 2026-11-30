# AksharaScan Experiment Log

Every benchmark or optimization experiment below reflects **actual measured execution** on real hardware. No numbers are fabricated or extrapolated across GPUs.

---

## Experiment 001 — Unicode 17.0.0 Property Space & Kannada `InCB` Conformance Audit
- **Date:** 2026-11-23
- **Hardware:** Apple M5 (10 cores, 16 GB RAM, macOS arm64)
- **Software:** Python 3.11.15, ICU 78.3 (`libicuuc.78.3.dylib`, Unicode 17.0), StringZilla 5.3.2, `regex 2026.11.19`
- **Dataset:** Official Unicode 17.0.0 UCD (`GraphemeBreakProperty.txt`, `DerivedCoreProperties.txt`, `emoji-data.txt`, `GraphemeBreakTest.txt` — 766 cases)
- **Result:**
  - Exhaustive enumeration across all 1,114,112 code points yielded **exactly 18** distinct `(GCB, Extended_Pictographic, InCB)` tuples and **0** multi-property overlaps.
  - Two-stage paged LUT compressed 1.11M code points to **36.2 KB** (`stage1[4352]` `uint16` + 111 unique 256-byte pages in `stage2[28416]` `uint8`).
  - `InCB=Linker` contains exactly 20 code points and **omits Kannada Virama (`U+0CCD`, `InCB=Extend`)**.
  - Verified live: ICU 78.3 (`root` and `kn_IN`), StringZilla 5.3.2, and `regex \X` all split Kannada conjuncts (`ಕನ್ನಡ` → `['ಕ', 'ನ್', 'ನ', 'ಡ']`, `ಸ್ತ್ರೀ` → `['ಸ್', 'ತ್', 'ರೀ']`, `ಕರ್ನಾಟಕ` → `['ಕ', 'ರ್', 'ನಾ', 'ಟ', 'ಕ']`).
  - AksharaScan passed **766/766 (100%)** official Unicode 17.0.0 `GraphemeBreakTest.txt` cases across `cpu_reference`, `cpu_optimized_serial`, `cpu_optimized_parallel(chunk=1, 3)`, and live ICU 78.3 equivalence.
- **Interpretation:** Validates both the 16-state `uint64` monoid formulation (13 UAX #29 + 3 Kannada states) and the necessity of a dedicated `indic_akshara` profile.

---

## Experiment 002 — Apple M5 Multi-Core Parallel-Prefix Chunk-Size Sweep
- **Date:** 2026-11-23
- **Hardware:** Apple M5 (10 cores, 16 GB RAM)
- **Dataset:** 10 MB `pure_kannada` (UTF-8, `mode="indic_akshara"`, `return_clusters=False`)
- **Configuration:** 2 warmups, 5 timed repeats, median latency reported.

| Backend / Chunk Size | Median Latency (ms) | Throughput (MB/s) | Speedup vs. Serial JIT |
|---|---:|---:|---:|
| `cpu_optimized_serial` (Numba JIT fused UTF-8) | 15.04 | 697.1 | 1.00× |
| `cpu_optimized_parallel` (`chunk_size = 512 B`) | 4.48 | 2,339.1 | 3.36× |
| `cpu_optimized_parallel` (`chunk_size = 1,024 B`) | 4.33 | 2,419.0 | 3.47× |
| `cpu_optimized_parallel` (`chunk_size = 4,096 B`) | 4.29 | 2,446.8 | 3.51× |
| `cpu_optimized_parallel` (`chunk_size = 16,384 B`) | 4.25 | 2,465.9 | 3.54× |
| `cpu_optimized_parallel` (`chunk_size = 65,536 B`) | 4.25 | 2,467.3 | 3.54× |
| `cpu_optimized_parallel` (`chunk_size = 131,072 B`) | **4.22** | **2,485.7** | **3.57×** |

- **Interpretation:** Self-synchronizing UTF-8 chunking + 64-bit monoid prefix scan with the synchronizing fast-path achieves **2.49 GB/s** on Apple M5 CPU (~3.57× over already-fast 697 MB/s single-core JIT!). Larger chunks (16–128 KB) minimize inter-chunk prefix-scan array overhead while giving all 10 cores ample work.
- **Next Experiment:** Size scaling (`1KB`–`10MB`) and external baseline comparison to measure exact break-even point.

---

## Experiment 003 — Size Scaling (`1KB`–`10MB`) & External Baselines on Apple M5
- **Date:** 2026-11-23
- **Hardware:** Apple M5 (10 cores, 16 GB RAM, CUDA Unavailable locally)
- **Artifacts:** `data/reports/apple_m5_size_scaling.json`, `data/reports/apple_m5_size_scaling.csv`
- **Configuration:** `mode="indic_akshara"` (AksharaScan) vs. UAX #29 external baselines (`stringzilla 5.3.2`, `ICU 78.3`, `regex 2026.11.19`), 2 warmups, 5 repeats (`return_clusters=False` for AksharaScan array output; exact work scope documented in JSON/CSV).

### Key Measured Results (Median Latency & Throughput)

| Distribution | Size | `cpu_reference` | `cpu_optimized_serial` | `cpu_optimized_parallel` | `StringZilla 5.3.2` (Py iter, UAX29) | `ICU 78.3` (list[str], UAX29) | `regex \X` (list[str], UAX29) |
|---|---|---:|---:|---:|---:|---:|---:|
| `pure_kannada` | 10 KB | 1.914 ms (5.3 MB/s) | **0.030 ms (343.7 MB/s)** | 0.348 ms (29.4 MB/s) | 0.063 ms (162.6 MB/s) | 0.671 ms (15.3 MB/s) | 0.216 ms (47.4 MB/s) |
| `pure_kannada` | 1 MB | 196.3 ms (5.3 MB/s) | 1.538 ms (681.8 MB/s) | **0.793 ms (1,322.4 MB/s)** | 6.572 ms (159.6 MB/s) | 69.85 ms (15.0 MB/s) | 22.83 ms (45.9 MB/s) |
| `pure_kannada` | 10 MB | *(skipped >1MB)* | 15.49 ms (677.1 MB/s) | **5.001 ms (2,096.8 MB/s)** | 64.61 ms (162.3 MB/s) | *(>1MB skipped)* | *(>1MB skipped)* |
| `pure_ascii` | 1 MB | 460.0 ms (2.3 MB/s) | 3.844 ms (272.7 MB/s) | **1.236 ms (848.2 MB/s)** | 20.72 ms (50.6 MB/s) | 260.4 ms (4.0 MB/s) | 70.41 ms (14.9 MB/s) |
| `pure_ascii` | 10 MB | *(skipped >1MB)* | 46.70 ms (224.5 MB/s) | **8.405 ms (1,247.5 MB/s)** | 202.6 ms (51.7 MB/s) | *(>1MB skipped)* | *(>1MB skipped)* |
| `adversarial` | 10 MB | *(skipped >1MB)* | 11.86 ms (884.3 MB/s) | **3.488 ms (3,006.0 MB/s)** | 176.4 ms (59.5 MB/s) | *(>1MB skipped)* | *(>1MB skipped)* |

- **Interpretation:**
  1. **Measured CPU Parallel Break-Even:** At 10 KB, Numba's thread-pool dispatch overhead (~0.31 ms) makes `cpu_optimized_serial` 11.6× faster than `cpu_optimized_parallel` — directly justifying AksharaScan's adaptive threshold in `aksharascan/runtime/adaptive.py`. By 1 MB, `cpu_optimized_parallel` achieves 1.75×–3.11× speedup over serial JIT; by 10 MB it hits **3.10×–5.56×** speedup (**1.25–3.01 GB/s**!).
  2. **Honest External Baseline Note:** StringZilla 5.3.2's Python `utf8_graphemes` API pays Python-to-C iterator overhead once per cluster (~1M calls/MB for ASCII vs. ~350K calls/MB for 3-byte Kannada), whereas AksharaScan pays a single native boundary crossing per buffer and returns compact NumPy boundary/cluster-ID arrays (plus full Kannada akshara support). In pure C++, StringZilla's SIMD iterator avoids Python object call overhead.

---

## Experiment 004 — All 9 Distributions @ 1 MB on Apple M5
- **Date:** 2026-11-23
- **Artifacts:** `data/reports/apple_m5_all9_distributions_1mb.json`, `data/reports/apple_m5_all9_distributions_1mb.csv`
- **Summary (`cpu_optimized_parallel` @ 1 MB):**
  - `pure_ascii`: **850.0 MB/s** (`1.234 ms`)
  - `pure_kannada`: **1,355.8 MB/s** (`0.773 ms`)
  - `kannada_conjuncts`: **1,338.4 MB/s** (`0.783 ms`)
  - `kannada_marks`: **1,305.8 MB/s** (`0.803 ms`)
  - `kannada_english_mixed`: **968.3 MB/s** (`1.083 ms`)
  - `mixed_indic`: **1,292.9 MB/s** (`0.811 ms`)
  - `repeated_chars`: **1,247.2 MB/s** (`0.841 ms`)
  - `random_unicode`: **1,242.0 MB/s** (`0.844 ms`)
  - `adversarial`: **1,450.1 MB/s** (`0.723 ms`)
- **Interpretation:** Consistent **0.85–1.45 GB/s** across all 9 distributions including worst-case adversarial long-range context chains — proving zero performance cliff on complex Kannada conjuncts, combining marks, or adversarial non-resetting runs!
- **Next Experiment (Remote NVIDIA GPU):** Execute `notebooks/gpu_benchmark.ipynb` on Google Colab (T4 / L4 / A100) or Kaggle to record measured CUDA `gpu_naive` vs. `gpu_prefix` H2D/kernel/D2H timings and GPU break-even curves.

