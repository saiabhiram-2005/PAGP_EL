# Benchmark Methodology & Measured Results

## 1. Strict Benchmarking Principles

1. **No Strawman Baselines:** In addition to `cpu_reference` (pure Python), we benchmark against `cpu_optimized_serial` (single-pass fused Numba JIT operating directly on UTF-8 bytes), `cpu_optimized_parallel` (10-core parallel-prefix monoid engine), **ICU 78.3 (`libicuuc` C++)**, **StringZilla 5.3.2 (NEON SIMD C++)**, and **`regex 2026.11.19` (`\X` C)**.
2. **Warm-Up & Variability:** Every measurement discards warm-up runs (`warmup >= 2`) to eliminate JIT/CUDA context initialization noise and reports **median**, **IQR**, **min**, and **max** across repeated runs.
3. **Apples-to-Apples Speedup Separation:** We never compare GPU kernel-only latency against CPU end-to-end latency. Reports record three distinct metrics:
   - **End-to-End Speedup** (`CPU total / GPU total`)
   - **GPU Processing Speedup** (`CPU total / (H2D + Kernel + D2H)`)
   - **Kernel-Only Speedup** (`CPU total / GPU kernel`)
4. **Zero Fabricated GPU Numbers:** Local benchmarks below were measured on an Apple M5 MacBook Air (CPU only). NVIDIA GPU numbers must be generated on real CUDA hardware via `notebooks/gpu_benchmark.ipynb`.

---

## 2. Measured Apple M5 CPU Results (2026-11-23)

Hardware: **Apple M5 (10 cores, 16 GB RAM, macOS arm64)**, Python 3.11.15, Numba 0.68.1, ICU 78.3, StringZilla 5.3.2.
Full reproducible JSON/CSV data: `data/reports/apple_m5_size_scaling.{json,csv}` and `data/reports/apple_m5_all9_distributions_1mb.{json,csv}`.

### Size Scaling & Break-Even (`pure_kannada`, `mode="indic_akshara"`, `return_clusters=False`)

| Size | `cpu_reference` | `cpu_optimized_serial` | `cpu_optimized_parallel` | Speedup (Parallel vs. Serial JIT) | Speedup (Parallel vs. Python Ref) |
|---|---:|---:|---:|---:|---:|
| 10 KB | 1.914 ms (5.3 MB/s) | **0.030 ms (343.7 MB/s)** | 0.348 ms (29.4 MB/s) | 0.09× *(thread overhead)* | 5.5× |
| 1 MB | 196.3 ms (5.3 MB/s) | 1.538 ms (681.8 MB/s) | **0.793 ms (1,322.4 MB/s)** | **1.94×** | **247.6×** |
| 10 MB | *(>1MB skipped)* | 15.49 ms (677.1 MB/s) | **4.22–5.00 ms (2.10–2.49 GB/s)** | **3.10×–3.57×** | — |

### 10 MB Peak Throughput Across Distributions (Apple M5)

| Distribution | `cpu_optimized_serial` | `cpu_optimized_parallel` | Speedup vs. Serial JIT |
|---|---:|---:|---:|
| `pure_ascii` (10 MB) | 224.5 MB/s (46.70 ms) | **1,247.5 MB/s (8.41 ms)** | **5.56×** |
| `pure_kannada` (10 MB) | 677.1 MB/s (15.49 ms) | **2,096.8–2,485.7 MB/s (4.22–5.00 ms)** | **3.10×–3.57×** |
| `adversarial` (10 MB) | 884.3 MB/s (11.86 ms) | **3,006.0 MB/s (3.49 ms)** | **3.40×** |

### External Baseline Context (@ 1 MB `pure_kannada`)
- **AksharaScan `cpu_optimized_parallel` (`indic_akshara`, NumPy boundary + ID arrays):** `0.773 ms` (**1,355.8 MB/s**)
- **AksharaScan `cpu_optimized_serial` (`indic_akshara`, NumPy boundary + ID arrays):** `1.539 ms` (**681.5 MB/s**)
- **StringZilla 5.3.2 (`utf8_graphemes` Python iterator, UAX #29 only):** `6.552 ms` (**160.0 MB/s**) — note: pays per-cluster Python iterator call overhead (~350K calls/MB); native C++ SIMD is substantially faster without Python iteration overhead, though it still implements UAX #29 only (splitting Kannada conjuncts).
- **`regex 2026.11.19` (`\X` returning Python `list[str]`, UAX #29 only):** `22.831 ms` (**45.9 MB/s**)
- **ICU 78.3 (`libicuuc` UTF-16 `BreakIterator` returning Python `list[str]`, UAX #29 only):** `69.846 ms` (**15.0 MB/s**)

---

## 3. Reproducing NVIDIA GPU Benchmarks on Colab / Kaggle

Open `notebooks/gpu_benchmark.ipynb` on Google Colab (T4 / L4 / A100) or Kaggle (T4 / P100). It automatically runs:
1. Bit-exact CPU vs. GPU (`gpu_naive` and `gpu_prefix`) verification.
2. Chunk-size (`64..1024`) and thread-block (`128..512`) sweeps.
3. Custom shared-memory Blelloch scan vs. CuPy `cumsum` comparison.
4. `1 KB` to `100 MB` scaling with CUDA-event H2D / Kernel / D2H breakdown and JSON/CSV export uploadable into the React Performance Lab.

