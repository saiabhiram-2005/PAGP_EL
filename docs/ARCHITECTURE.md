# AksharaScan System Architecture

## 1. High-Level Layered Design

```
┌────────────────────────────────────────────────────────────────────────────┐
│  User Interfaces: Public Python API (aksharascan.api) & Streamlit App      │
├────────────────────────────────────────────────────────────────────────────┤
│  Runtime Layer: Adaptive Dispatcher · GPU Advisor · Boundary-Aware Stream  │
├──────────────────────────────────────┬─────────────────────────────────────┤
│  CPU Backends (aksharascan/cpu/)     │  GPU Backends (aksharascan/gpu/)    │
│  • cpu_reference (Python + explain)  │  • gpu_naive (O(N log N) H-S scan)  │
│  • cpu_optimized_serial (Numba JIT)  │  • gpu_prefix (5-launch Blelloch)   │
│  • cpu_optimized_parallel (prange)   │  • DeviceAutomatonCache & Pool      │
├──────────────────────────────────────┴─────────────────────────────────────┤
│  Automaton & Profile Compiler (16-State uint64 Transformation Monoid)      │
│  • unicode_grapheme: Unicode 17.0.0 UAX #29 (13 states, 18 symbols)        │
│  • indic_akshara: Extensible ScriptProfile (Kannada & Tamil — 16 states)   │
├────────────────────────────────────────────────────────────────────────────┤
│  Foundation: Self-Synchronizing UTF-8 Decoder · 36.2 KB 2-Stage UCD LUT    │
└────────────────────────────────────────────────────────────────────────────┘
```

## 2. Why Self-Synchronizing UTF-8 Chunking Matters

UTF-8 guarantees that every byte satisfying `(b & 0xC0) != 0x80` starts a code point (or invalid single-byte error). Defining `align(p)` as the smallest index `>= p` where `p == N` or `(utf8[p] & 0xC0) != 0x80` creates an **exact, non-overlapping partition** `[align(k*B), align((k+1)*B))` across threads with zero inter-thread coordination during UTF-8 decoding — cutting GPU H2D bandwidth up to 4× compared to transferring host-decoded `int32` code points.

## 3. Two-Stage Paged Lookup Table (36.2 KB)

All 1,114,112 Unicode 17.0.0 scalar values are partitioned into 4,352 256-entry pages. Identical pages are deduplicated into 111 unique pages:
- `stage1`: `uint16[4352]` = 8,704 bytes
- `stage2`: `uint8[111 * 256]` = 28,416 bytes
- **Total:** **36.2 KB** — fits completely inside CPU L1/L2 cache and GPU L2 cache with branchless `O(1)` lookup `stage2[(stage1[cp >> 8] << 8) | (cp & 0xFF)]`.

## 4. GPU Memory Hierarchy Mapping (`gpu_prefix`)

| Data Structure | GPU Memory Tier | Footprint | Access Pattern |
|---|---|---|---|
| Raw UTF-8 input buffer | Global Memory | $M$ bytes | Coalesced chunk reads |
| `stage1` + `stage2` LUT | Global → L2 / Read-Only Cache | 36.2 KB | Random within 36 KB (high L2 hit rate) |
| `next_state`, `break_flag`, `sym_u64` | Global / L1 Constant Cache | < 1 KB | Uniform across warps |
| `s_T[BS]` & `s_cp[BS]` Blelloch buffers | Shared Memory (`cuda.shared.array`) | 3 KB / block (`BS=256`) | Power-of-2 up/down sweep |
| Active `uint64` transition `acc_T` & scalar `state` | Thread Registers | 12 bytes / thread | Pure register bitwise ops |
| `DeviceBufferPool` | Persistent Global Memory | Reused across calls | Eliminates `cudaMalloc` jitter |

## 5. Five Execution Backends (Bit-Exact Equivalence)

1. `cpu_reference`: Pure Python, readable, supports full `explain=True` rule provenance.
2. `cpu_optimized_serial`: Single-pass Numba `@njit` directly on UTF-8 bytes.
3. `cpu_optimized_parallel`: Multi-core Numba `@njit(parallel=True)` twin of the GPU monoid prefix scan.
4. `gpu_naive`: Honest GPU baseline using host UTF-8 decode + uncoarsened $O(N \log N)$ global-memory Hillis-Steele passes.
5. `gpu_prefix`: Optimized 5-launch CUDA parallel-prefix engine with raw UTF-8 H2D, synchronizing fast-path, shared-memory Blelloch scan, and device buffer pool.

