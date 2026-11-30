# Known Limitations & Honest Engineering Scope

AksharaScan prioritizes technical rigor and transparency over inflated claims. The following limitations are explicitly acknowledged:

1. **No Local NVIDIA Hardware Benchmarks Included Yet:**
   - Local development and testing were executed on an Apple M5 MacBook Air (CPU only).
   - While all CUDA kernels (`gpu_naive` and `gpu_prefix`) are fully implemented in `numba.cuda` and functionally verified bit-for-bit under `NUMBA_ENABLE_CUDASIM=1` (including multi-block Blelloch scan recursion), **actual NVIDIA GPU latency, bandwidth, and PCIe break-even numbers must be measured on real CUDA hardware** using `notebooks/gpu_benchmark.ipynb` on Google Colab or Kaggle.

2. **PCIe Transfer & Small-Payload GPU Break-Even:**
   - Segmentation has low arithmetic intensity (memory-bandwidth bound). For small inputs (typically `< 512 KB – 1 MB` over PCIe), host-to-device and device-to-host transfer + kernel launch overhead will exceed Apple Silicon / modern x86 CPU execution time. AksharaScan treats CPU fallback via `backend="auto"` as a primary feature, not a failure.

3. **Python String Materialization Overhead (`return_clusters=True`):**
   - Computing boundary flags, cluster IDs, and UTF-8 byte offsets runs at multi-GB/s in compiled native/GPU code, whereas materializing millions of Python `str` objects (`return_clusters=True`) is bounded by CPython heap allocation speed. High-throughput downstream pipelines should pass `return_clusters=False` and consume `byte_offsets`, `codepoint_ranges`, and `cluster_ids` directly.

4. **Linguistic Scope of `indic_akshara` (`kannada`):**
   - Our Kannada profile handles modern Kannada conjuncts, Arkavattu/Repha, nukta, ZWJ/ZWNJ join control, decomposed split matras, modifiers, Nakaara Pollu (`U+0CDD`), and Jihvamuliya/Upadhmaniya stackers (`U+0CF1`/`U+0CF2`), and is validated against an explicit documented test suite.
   - We do **not** claim 100% linguistic ratification across all historical/epigraphic/Vedic Kannada manuscripts without independent scholarly review.

5. **16-State Monoid Upper Bound (`uint64`):**
   - Packing state transformations into a single `uint64` requires $|Q| \le 16$ states (13 for UAX #29, 16 for UAX #29 + an Indic script profile). A future profile requiring $> 16$ states (e.g., simultaneously customizing multiple scripts with conflicting state machines in one pass) would require widening the monoid carrier to `uint64 × 2` (32 states, 5 bits/state) or running per-script passes.

6. **Word / Sentence / Line Breaking Scope:**
   - AksharaScan currently targets **Extended Grapheme Cluster** (UAX #29 §3) and **Indic Orthographic Akshara** segmentation, not word breaking (UAX #29 §4), sentence breaking (UAX #29 §5), or line breaking (UAX #14).

7. **Fair Comparison Caveat on External Baselines:**
   - Local StringZilla 5.3.2 timings measure its public Python `utf8_graphemes()` iterator API (which incurs Python-per-cluster call overhead) rather than its pure C++ interface.

