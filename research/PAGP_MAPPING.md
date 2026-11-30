# PAGP Syllabus & Architecture Mapping

This document maps every core Parallel Architecture and GPU Programming (PAGP) concept directly to concrete implementations, experiments, and files in **AksharaScan**.

| PAGP Concept | Role in AksharaScan | Concrete Code Location |
|---|---|---|
| **Data-Level Parallelism & Thread Hierarchy** | Grid / block / thread decomposition over code points and coarsened text chunks (`gridDim`, `blockDim`, `threadIdx`, `blockIdx`) | `aksharascan/gpu/kernels.py`, `aksharascan/gpu/chunk_summary.py` |
| **Parallel-Prefix Algorithms (Blelloch Scan)** | Work-efficient up-sweep / down-sweep exclusive scan implemented both for associative `uint64` transition composition and integer cluster-ID compaction; contrasted against naive $O(N \log N)$ Hillis-Steele global-memory baseline | `aksharascan/gpu/scans.py`, `aksharascan/gpu/execution.py` |
| **Associative Monoids & Algebraic Parallelization** | Lifting sequential DFA segmentation (`GB1`–`GB999` + Kannada aksharas) into the 16-state transformation monoid $(Q^Q, \circ, \mathrm{id})$ packed in `uint64` | `aksharascan/unicode/automaton.py`, `research/ALGORITHM.md` |
| **GPU Memory Hierarchy** | Global memory (coalesced UTF-8 / code-point arrays), shared memory (`cuda.shared.array` for block-level Blelloch scans), constant memory (`cuda.const.array_like` for 144–256 B transition & break tables), registers (`uint64` state transforms), L2-resident ~55 KB two-stage UCD LUT | `aksharascan/gpu/kernels.py`, `aksharascan/unicode/tables.py` |
| **Synchronization & Barriers** | Intra-block `cuda.syncthreads()` across Blelloch scan phases and inter-block grid synchronization via hierarchical multi-kernel scan | `aksharascan/gpu/scans.py`, `aksharascan/gpu/execution.py` |
| **Coalesced Memory Access & Thread Coarsening** | Configurable chunk size $B \in \{32, 64, 128, 256, 512\}$ balancing memory coalescing, arithmetic intensity, and inter-chunk scan reduction | `aksharascan/gpu/chunk_summary.py`, `notebooks/gpu_benchmark.ipynb` |
| **Warp Divergence & Branch Elimination** | Branchless 2-stage LUT classification (`stage2[(stage1[cp>>8]<<8)|(cp&0xFF)]`), table-driven DFA transitions, and synchronizing fast-path analysis on uniform vs. mixed/adversarial inputs | `aksharascan/gpu/kernels.py`, `aksharascan/runtime/advisor.py` |
| **Kernel Fusion & Launch Overhead** | Contrasting unfused multi-pass `gpu_naive` ($O(\log N)$ launches) against fused chunk-summary + block-scan and fused local-segmentation + cluster-count passes in `gpu_prefix`, plus reusable `DeviceBufferPool` | `aksharascan/gpu/execution.py` |
| **PCIe Data-Transfer Bottleneck & Break-Even Modeling** | Explicit CUDA-event breakdown (`h2d_ms`, `kernel_ms`, `d2h_ms`, `total_ms`) showing why small inputs (< break-even threshold) belong on CPU and large batches amortize transfers | `aksharascan/benchmark/metrics.py`, `aksharascan/runtime/adaptive.py` |
| **Heterogeneous CPU–GPU Execution** | Transparent adaptive dispatcher selecting between Apple Silicon / x86 JIT CPU (serial / multi-core parallel-prefix) and CUDA GPU based on calibrated latency models | `aksharascan/runtime/adaptive.py`, `aksharascan/runtime/dispatcher.py` |
| **Performance Modeling & Roofline Diagnostics** | GPU Performance Advisor estimating effective memory bandwidth utilization, transfer-to-compute ratio, occupancy heuristics, and chunk-size trade-offs (strictly separating measured vs. estimated metrics) | `aksharascan/runtime/advisor.py` |
| **Multi-Core CPU Parallelism** | Numba `@njit(parallel=True)` shared-memory CPU implementation of the exact same chunk-summary + prefix-scan algorithm, enabling apples-to-apples scaling study on Apple M5 10-core CPU | `aksharascan/cpu/optimized.py` |

