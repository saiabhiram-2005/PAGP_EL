"""FastAPI backend server powering the AksharaScan React developer workbench.

Exposes structured REST endpoints for:
- Real-time Unicode UAX #29 & Indic Akshara segmentation
- Side-by-side ICU / UAX #29 / Kannada Akshara comparison + rule provenance
- 16-state uint64 transformation monoid inspection
- Reproducible benchmark execution, report retrieval, and CSV/JSON export
- Live GPU/CPU Performance Advisor diagnostics & differential verification
- Serving the compiled React production bundle from `frontend/dist` when present
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import aksharascan
from aksharascan.benchmark.datasets import DISTRIBUTIONS, SIZE_TIERS, generate_dataset_bytes
from aksharascan.benchmark.metrics import collect_hardware_environment
from aksharascan.benchmark.reports import suite_to_csv, suite_to_json
from aksharascan.benchmark.runner import run_benchmark_suite
from aksharascan.exceptions import AksharaScanError, GPUNotAvailableError, UnsupportedModeError
from aksharascan.indic import list_script_profiles
from aksharascan.runtime.dispatcher import resolve_automaton
from aksharascan.testing.differential import run_differential_suite
from aksharascan.unicode.automaton import unpack_transition_u64
from aksharascan.unicode.tables import table_memory_bytes

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "data" / "reports"
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"

PRESET_TEXTS: list[dict[str, str]] = [
    {
        "id": "kannada_prose",
        "label": "Kannada Prose & Conjuncts",
        "text": "ಕನ್ನಡ ಭಾಷೆ ಮತ್ತು ಕರ್ನಾಟಕ ರಾಜ್ಯದ ಶ್ರೀಮಂತ ಸಂಸ್ಕೃತಿ. ಸ್ತ್ರೀ, ಕ್ಷತ್ರಿಯ, ವಿದ್ಯಾರ್ಥಿ, ಸ್ವಾತಂತ್ರ್ಯ!",
    },
    {
        "id": "arkavattu_zwj",
        "label": "Arkavattu, ZWJ & ZWNJ",
        "text": "ಕರ್ನಾಟಕ | ರ್\u200dಕ | ರ\u200d್ಕ | ಕ್\u200cಕ | ಫ಼್ಕ | ೱಕ | ೲಪ | ಅಂ ಅಃ",
    },
    {
        "id": "mixed_emoji",
        "label": "Mixed Kannada + English + Emoji",
        "text": "AksharaScan processes ಕನ್ನಡ (ಕರ್ನಾಟಕ, ಸ್ತ್ರೀ) + English + 👨‍👩‍👧‍👦🇮🇳 flags + क्षत्रिय!",
    },
    {
        "id": "malformed_edge",
        "label": "Malformed & Edge Cases",
        "text": "್ಕ ಕ\u0cbf\u0ccdನ ಕ\u0ccd\u0ccdನ ಕ\u0cc6\u0cc2\u0cd5\u0c82 ೝ \r\n🇮🇳🇮🇳🇮🇳",
    },
    {
        "id": "tamil_ext",
        "label": "Tamil Extensibility",
        "text": "தமிழ் க்ஷ ஸ்ரீ — Tamil Pulli conjuncts via extensible ScriptProfile!",
    },
]

RESEARCH_DOC_CATALOG: list[dict[str, str]] = [
    {"id": "literature", "title": "Literature Review", "path": "research/LITERATURE_REVIEW.md"},
    {"id": "algorithm", "title": "Algorithm & Monoid Proofs", "path": "research/ALGORITHM.md"},
    {"id": "novelty", "title": "Novelty & Differentiation", "path": "research/NOVELTY.md"},
    {"id": "pagp", "title": "PAGP Syllabus Mapping", "path": "research/PAGP_MAPPING.md"},
    {"id": "kannada_rules", "title": "Kannada Rulebook", "path": "docs/KANNADA_RULES.md"},
    {"id": "datasets", "title": "Datasets & Licenses", "path": "data/README.md"},
    {"id": "benchmarks", "title": "Benchmark Methodology", "path": "docs/BENCHMARKS.md"},
    {"id": "experiments", "title": "Experiment Log", "path": "EXPERIMENT_LOG.md"},
    {"id": "decisions", "title": "Architectural Decisions", "path": "DECISIONS.md"},
    {"id": "limitations", "title": "Known Limitations", "path": "docs/LIMITATIONS.md"},
]

app = FastAPI(
    title="AksharaScan API",
    version=aksharascan.__version__,
    description="GPU-Accelerated Indic Text Processing & Parallel-Prefix Unicode Segmentation Engine",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SegmentRequest(BaseModel):
    text: str
    mode: str = "indic_akshara"
    script_profile: str = "kannada"
    backend: str = "auto"
    chunk_size: int = Field(default=256, ge=1, le=1_048_576)
    block_size: int = Field(default=256, ge=32, le=512)
    allow_fallback: bool = False
    strict_utf8: bool = False


class CompareRequest(BaseModel):
    text: str
    script_profile: str = "kannada"


class BenchmarkRunRequest(BaseModel):
    sizes: list[str] = Field(default_factory=lambda: ["1KB", "10KB", "100KB", "1MB"])
    distributions: list[str] = Field(
        default_factory=lambda: ["pure_ascii", "pure_kannada", "kannada_conjuncts", "adversarial"]
    )
    mode: str = "indic_akshara"
    script_profile: str = "kannada"
    repeats: int = Field(default=5, ge=3, le=11)
    include_external: bool = True


class DiagnoseRequest(BaseModel):
    distribution: str = "kannada_conjuncts"
    size_label: str = "100KB"
    mode: str = "indic_akshara"
    script_profile: str = "kannada"
    backend: str = "auto"
    chunk_size: int = Field(default=16384, ge=1, le=1_048_576)


class DifferentialRequest(BaseModel):
    random_cases: int = Field(default=60, ge=10, le=300)


@app.get("/api/health")
def health() -> dict[str, Any]:
    gpu = aksharascan.get_gpu_info()
    return {
        "status": "ok",
        "version": aksharascan.__version__,
        "cuda_available": gpu.available,
        "gpu_name": gpu.name,
    }


@app.get("/api/environment")
def get_environment() -> dict[str, Any]:
    return {
        "version": aksharascan.__version__,
        "environment": collect_hardware_environment(),
        "script_profiles": list_script_profiles(),
        "distributions": list(DISTRIBUTIONS),
        "size_tiers": SIZE_TIERS,
        "presets": PRESET_TEXTS,
    }


@app.post("/api/segment")
def api_segment(req: SegmentRequest) -> dict[str, Any]:
    try:
        res = aksharascan.segment(
            req.text,
            mode=req.mode,
            script_profile=req.script_profile,
            backend=req.backend,
            chunk_size=req.chunk_size,
            block_size=req.block_size,
            allow_fallback=req.allow_fallback,
            return_clusters=True,
            return_metrics=True,
            strict_utf8=req.strict_utf8,
        )
    except GPUNotAvailableError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error_type": "GPUNotAvailableError", "message": str(exc)},
        ) from exc
    except AksharaScanError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error_type": type(exc).__name__, "message": str(exc)},
        ) from exc

    clusters = res.clusters or []
    cap = 1000
    cluster_items = []
    for idx, cl in enumerate(clusters[:cap]):
        cp_s, cp_e = int(res.codepoint_ranges[idx, 0]), int(res.codepoint_ranges[idx, 1])
        b_s, b_e = int(res.byte_offsets[idx]), int(res.byte_offsets[idx + 1])
        cluster_items.append(
            {
                "id": idx,
                "text": cl,
                "codepoints_hex": [f"U+{ord(ch):04X}" for ch in cl],
                "cp_start": cp_s,
                "cp_end": cp_e,
                "byte_start": b_s,
                "byte_end": b_e,
                "byte_len": b_e - b_s,
            }
        )

    advisor = aksharascan.diagnose(res) if res.metrics is not None else None
    return {
        "mode": res.mode,
        "script_profile": res.script_profile,
        "backend_used": res.backend_used,
        "fallback_reason": res.fallback_reason,
        "num_clusters": res.num_clusters,
        "num_codepoints": res.num_codepoints,
        "truncated": len(clusters) > cap,
        "clusters": cluster_items,
        "metrics": res.metrics.to_dict() if res.metrics else None,
        "decision": asdict(res.decision) if res.decision else None,
        "advisor": (
            {
                "bottleneck": advisor.bottleneck,
                "measured": advisor.measured,
                "estimated": advisor.estimated,
                "recommendations": advisor.recommendations,
            }
            if advisor
            else None
        ),
    }


@app.post("/api/compare")
def api_compare(req: CompareRequest) -> dict[str, Any]:
    try:
        cmp = aksharascan.compare_modes(req.text, script_profile=req.script_profile)
    except UnsupportedModeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    disagree_set = set(cmp.disagreement_indices)
    steps = []
    for u_step, i_step in zip(cmp.unicode_steps, cmp.indic_steps):
        steps.append(
            {
                "index": u_step.index,
                "char": u_step.char,
                "codepoint": u_step.codepoint,
                "codepoint_hex": f"U+{u_step.codepoint:04X}",
                "utf8_offset": u_step.utf8_offset,
                "utf8_length": u_step.utf8_length,
                "unicode_name": u_step.unicode_name,
                "gcb_property": u_step.gcb_property,
                "incb_property": u_step.incb_property,
                "uax29_boundary": u_step.is_boundary,
                "uax29_rule": u_step.rule_id,
                "uax29_reason": u_step.reason,
                "uax29_cluster_id": u_step.cluster_id,
                "uax29_state": f"{u_step.prev_state} → {u_step.next_state}",
                "indic_boundary": i_step.is_boundary,
                "indic_rule": i_step.rule_id,
                "indic_reason": i_step.reason,
                "indic_cluster_id": i_step.cluster_id,
                "indic_symbol": i_step.symbol_class,
                "indic_state": f"{i_step.prev_state} → {i_step.next_state}",
                "icu_boundary": (
                    bool(cmp.icu_boundaries[u_step.index]) if cmp.icu_boundaries is not None else None
                ),
                "disagrees": u_step.index in disagree_set,
            }
        )

    uax_diff_clusters = sorted({cmp.unicode_steps[i].cluster_id for i in cmp.disagreement_indices})
    ind_diff_clusters = sorted({cmp.indic_steps[i].cluster_id for i in cmp.disagreement_indices})

    return {
        "text": cmp.text,
        "script_profile": req.script_profile,
        "unicode_grapheme_clusters": cmp.unicode_grapheme_clusters,
        "indic_akshara_clusters": cmp.indic_akshara_clusters,
        "icu_clusters": cmp.icu_clusters,
        "disagreement_indices": cmp.disagreement_indices,
        "icu_disagreement_indices": cmp.icu_disagreement_indices,
        "uax_diff_clusters": uax_diff_clusters,
        "indic_diff_clusters": ind_diff_clusters,
        "steps": steps,
    }


@app.get("/api/automaton/{mode}")
def api_automaton(mode: str, script_profile: str = "kannada") -> dict[str, Any]:
    try:
        spec = resolve_automaton(mode, script_profile)
    except UnsupportedModeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    symbols = []
    for sym_id in range(spec.num_symbols):
        t_u64 = int(spec.symbol_transition_u64[sym_id])
        symbols.append(
            {
                "id": sym_id,
                "name": spec.symbol_names[sym_id],
                "packed_hex": f"0x{t_u64:016X}",
                "is_constant": bool(spec.is_constant_symbol[sym_id]),
                "constant_target": (
                    spec.state_names[int(spec.constant_target[sym_id])]
                    if spec.is_constant_symbol[sym_id]
                    else None
                ),
                "transitions": unpack_transition_u64(t_u64, spec.num_states),
            }
        )

    return {
        "name": spec.name,
        "mode": spec.mode,
        "script_profile": spec.script_profile,
        "num_states": spec.num_states,
        "num_symbols": spec.num_symbols,
        "constant_symbol_count": int(spec.is_constant_symbol.sum()),
        "lut_bytes": table_memory_bytes(spec.stage1, spec.stage2),
        "stage1_entries": int(spec.stage1.shape[0]),
        "stage2_pages": int(spec.stage2.shape[0] // 256),
        "state_names": list(spec.state_names),
        "symbols": symbols,
    }


@app.get("/api/reports")
def api_list_reports() -> dict[str, Any]:
    if not REPORTS_DIR.exists():
        return {"reports": []}
    files = sorted(REPORTS_DIR.glob("*.json"))
    out = []
    for p in files:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            out.append(
                {
                    "filename": p.name,
                    "timestamp_iso": data.get("timestamp_iso"),
                    "cpu_brand": data.get("environment", {}).get("cpu_brand"),
                    "gpu_name": data.get("environment", {}).get("gpu", {}).get("name"),
                    "gpu_available": data.get("environment", {}).get("gpu", {}).get("available", False),
                    "row_count": len(data.get("results", [])),
                }
            )
        except Exception:
            continue
    return {"reports": out}


@app.get("/api/reports/{filename}")
def api_get_report(filename: str) -> dict[str, Any]:
    safe_name = Path(filename).name
    target = REPORTS_DIR / safe_name
    if not target.exists() or target.suffix != ".json":
        raise HTTPException(status_code=404, detail=f"Report {safe_name!r} not found.")
    return json.loads(target.read_text(encoding="utf-8"))


@app.post("/api/benchmark/run")
def api_run_benchmark(req: BenchmarkRunRequest) -> dict[str, Any]:
    valid_sizes = [s for s in req.sizes if s in SIZE_TIERS and s != "100MB"]
    valid_dists = [d for d in req.distributions if d in DISTRIBUTIONS]
    if not valid_sizes or not valid_dists:
        raise HTTPException(status_code=400, detail="Select at least one valid size and distribution.")
    suite = run_benchmark_suite(
        sizes=valid_sizes,
        distributions=valid_dists,
        mode=req.mode,
        script_profile=req.script_profile,
        warmup=2,
        repeats=req.repeats,
        include_external=req.include_external,
        return_clusters=False,
        max_cpu_ref_bytes=102_400,
    )
    payload = json.loads(suite_to_json(suite))
    payload["csv"] = suite_to_csv(suite)
    return payload


@app.post("/api/diagnose")
def api_diagnose(req: DiagnoseRequest) -> dict[str, Any]:
    if req.distribution not in DISTRIBUTIONS or req.size_label not in SIZE_TIERS:
        raise HTTPException(status_code=400, detail="Invalid distribution or size_label.")
    target_bytes = min(SIZE_TIERS[req.size_label], SIZE_TIERS["10MB"])
    raw = generate_dataset_bytes(req.distribution, target_bytes)
    try:
        res = aksharascan.segment(
            raw,
            mode=req.mode,
            script_profile=req.script_profile,
            backend=req.backend,
            chunk_size=req.chunk_size,
            return_clusters=False,
            return_metrics=True,
        )
    except AksharaScanError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    adv = aksharascan.diagnose(res)
    return {
        "backend_used": res.backend_used,
        "decision": asdict(res.decision) if res.decision else None,
        "bottleneck": adv.bottleneck,
        "measured": adv.measured,
        "estimated": adv.estimated,
        "recommendations": adv.recommendations,
        "gpu_info": adv.gpu_info.to_dict(),
    }


@app.post("/api/verify/differential")
def api_verify_differential(req: DifferentialRequest) -> dict[str, Any]:
    rep_uax = run_differential_suite(mode="unicode_grapheme", random_cases=req.random_cases)
    rep_kn = run_differential_suite(
        mode="indic_akshara", script_profile="kannada", random_cases=req.random_cases
    )
    return {
        "passed": rep_uax.passed and rep_kn.passed,
        "unicode_grapheme": {
            "passed": rep_uax.passed,
            "cases_tested": rep_uax.cases_tested,
            "engines_compared": rep_uax.engines_compared,
            "failure_count": len(rep_uax.failures),
        },
        "indic_akshara": {
            "passed": rep_kn.passed,
            "cases_tested": rep_kn.cases_tested,
            "engines_compared": rep_kn.engines_compared,
            "failure_count": len(rep_kn.failures),
        },
    }


@app.get("/api/docs")
def api_docs() -> dict[str, Any]:
    docs = []
    for item in RESEARCH_DOC_CATALOG:
        path = REPO_ROOT / item["path"]
        docs.append(
            {
                "id": item["id"],
                "title": item["title"],
                "path": item["path"],
                "content": path.read_text(encoding="utf-8") if path.exists() else "",
            }
        )
    return {"docs": docs}


# Serve production React build when `frontend/dist` exists
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")

