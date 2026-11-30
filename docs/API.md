# AksharaScan Python API Reference

## Quick Start

```python
import aksharascan

# 1. Kannada Orthographic Akshara segmentation
res = aksharascan.segment(
    "ಕನ್ನಡ ಭಾಷೆ",
    mode="indic_akshara",
    script_profile="kannada",
    backend="auto",
)
print(res.clusters)         # ['ಕ', 'ನ್ನ', 'ಡ', ' ', 'ಭಾ', 'ಷೆ']
print(res.byte_offsets)     # array([ 0,  3, 12, 15, 16, 22, 28], dtype=int32)
print(res.boundary_flags)   # array([1, 1, 0, 0, 1, 1, 1, 0, 1, 0], dtype=uint8)
print(res.cluster_ids)      # array([0, 1, 1, 1, 2, 3, 4, 4, 5, 5], dtype=int32)
print(res.backend_used)     # e.g. 'cpu_optimized_serial' or 'gpu_prefix'

# 2. Strict Unicode 17.0.0 UAX #29 Extended Grapheme Clusters
uax = aksharascan.segment("ಕನ್ನಡ ಭಾಷೆ", mode="unicode_grapheme", backend="auto")
print(uax.clusters)         # ['ಕ', 'ನ್', 'ನ', 'ಡ', ' ', 'ಭಾ', 'ಷೆ']
```

---

## Core Functions

### `aksharascan.segment(text, *, mode="unicode_grapheme", script_profile="kannada", backend="auto", chunk_size=256, block_size=256, allow_fallback=False, return_clusters=True, return_metrics=True, explain=False, strict_utf8=False, use_cupy_scan=False)`
- **`text`**: `str | bytes | bytearray | np.ndarray[uint8]`
- **`mode`**: `"unicode_grapheme"` or `"indic_akshara"`
- **`script_profile`**: `"kannada"` (default), `"tamil"`, or any custom profile registered via `aksharascan.indic.register_script_profile()`
- **`backend`**: `"auto"`, `"cpu"`, `"cpu_reference"`, `"cpu_optimized_serial"`, `"cpu_optimized_parallel"`, `"gpu"`, `"gpu_naive"`, `"gpu_prefix"`
- **`allow_fallback`**: Defaults to `False`. Explicitly requesting `"gpu"` without CUDA raises `GPUNotAvailableError` so no backend is ever misrepresented. Set `allow_fallback=True` to permit transparent fallback (recorded in `result.backend_used` and `result.fallback_reason`).
- **Returns**: `SegmentationResult` containing `.clusters`, `.codepoint_ranges`, `.byte_offsets`, `.boundary_flags`, `.cluster_ids`, `.backend_used`, `.metrics`, `.decision`, and optional `.explanations`.

### `aksharascan.segment_batch(texts, ...)`
Packs a sequence of documents using `U+001E` (Control reset delimiter) into one contiguous UTF-8 buffer to amortize parallel/GPU launch overhead, then returns one `SegmentationResult` per input document.

### `aksharascan.explain(text, *, mode="unicode_grapheme", script_profile="kannada") -> list[ExplainStep]`
Returns per-code-point provenance including `codepoint`, `unicode_name`, `symbol_class`, `gcb_property`, `incb_property`, `prev_state`, `next_state`, `is_boundary`, `rule_id`, and human-readable `reason`.

### `aksharascan.compare_modes(text, *, script_profile="kannada") -> ModeComparison`
Compares `unicode_grapheme`, `indic_akshara`, and live `ICU BreakIterator` (when installed), returning exact disagreement code-point indices and per-step explanations.

### `aksharascan.StreamSegmenter(mode="unicode_grapheme", script_profile="kannada")`
Boundary-aware incremental segmenter accepting arbitrarily split UTF-8 byte chunks via `.feed(chunk)` and `.finish()`, returning `StreamCluster` records with global byte & code-point offsets.

### `aksharascan.diagnose(result) -> AdvisorReport`
Runs the Performance Advisor on a `SegmentationResult`, separating directly measured timings from analytical estimates and returning actionable optimization guidance.

