"""API tests for the AksharaScan FastAPI server powering the React frontend."""

from __future__ import annotations

from fastapi.testclient import TestClient

from aksharascan.gpu.availability import cuda_available
from aksharascan.server import app

client = TestClient(app)


def test_health_and_environment_endpoints() -> None:
    r_h = client.get("/api/health")
    assert r_h.status_code == 200
    assert r_h.json()["status"] == "ok"

    r_env = client.get("/api/environment")
    assert r_env.status_code == 200
    body = r_env.json()
    assert "kannada" in body["script_profiles"]
    assert "environment" in body and "presets" in body


def test_segment_and_compare_endpoints() -> None:
    r_seg = client.post(
        "/api/segment",
        json={"text": "ಕನ್ನಡ ಭಾಷೆ", "mode": "indic_akshara", "script_profile": "kannada", "backend": "auto"},
    )
    assert r_seg.status_code == 200
    data = r_seg.json()
    assert [c["text"] for c in data["clusters"]] == ["ಕ", "ನ್ನ", "ಡ", " ", "ಭಾ", "ಷೆ"]
    assert data["advisor"] is not None

    # Honest error on GPU without fallback when CUDA is unavailable
    if not cuda_available():
        r_gpu = client.post("/api/segment", json={"text": "ಕನ್ನಡ", "backend": "gpu", "allow_fallback": False})
        assert r_gpu.status_code == 400
        assert r_gpu.json()["detail"]["error_type"] == "GPUNotAvailableError"

    r_cmp = client.post("/api/compare", json={"text": "ಕನ್ನಡ ಸ್ತ್ರೀ", "script_profile": "kannada"})
    assert r_cmp.status_code == 200
    cmp_data = r_cmp.json()
    assert cmp_data["unicode_grapheme_clusters"] == ["ಕ", "ನ್", "ನ", "ಡ", " ", "ಸ್", "ತ್", "ರೀ"]
    assert cmp_data["indic_akshara_clusters"] == ["ಕ", "ನ್ನ", "ಡ", " ", "ಸ್ತ್ರೀ"]
    assert len(cmp_data["disagreement_indices"]) == 3


def test_automaton_reports_diagnose_docs_endpoints() -> None:
    r_aut = client.get("/api/automaton/indic_akshara?script_profile=kannada")
    assert r_aut.status_code == 200
    aut = r_aut.json()
    assert aut["num_states"] == 16
    assert aut["num_symbols"] == 24
    assert aut["lut_bytes"] < 64 * 1024

    r_rep = client.get("/api/reports")
    assert r_rep.status_code == 200
    reports = r_rep.json()["reports"]
    if reports:
        r_one = client.get(f"/api/reports/{reports[0]['filename']}")
        assert r_one.status_code == 200
        assert "results" in r_one.json()

    r_diag = client.post(
        "/api/diagnose",
        json={"distribution": "pure_kannada", "size_label": "10KB", "backend": "auto"},
    )
    assert r_diag.status_code == 200
    assert "measured" in r_diag.json() and "estimated" in r_diag.json()

    r_docs = client.get("/api/docs")
    assert r_docs.status_code == 200
    assert len(r_docs.json()["docs"]) >= 8


def test_react_production_spa_and_assets_served() -> None:
    import re
    from pathlib import Path

    dist_index = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist" / "index.html"
    if not dist_index.exists():
        return
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert '<div id="root">' in r_root.text
    assets = re.findall(r'(?:src|href)="(/assets/[^"]+)"', r_root.text)
    assert len(assets) >= 2
    for asset in assets:
        ra = client.get(asset)
        assert ra.status_code == 200 and len(ra.content) > 100

