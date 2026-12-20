"""Automated tests for backend health and Phase 1 status endpoints."""

from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_health_endpoint_returns_ok() -> None:
    """Verify /health reports actual application liveness."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "Source-Cited PDF Research Assistant"
    assert "version" in data


def test_status_endpoint_reports_phase_two_a_truthfully() -> None:
    """Verify /api/v1/status reports Phase 2-A and does not claim unimplemented AI features."""
    response = client.get("/api/v1/status")
    assert response.status_code == 200
    data = response.json()
    assert "Phase 2-A" in data["phase"]
    assert data["default_privacy_mode"] == "local_private"
    assert data["intelligence_is_mock"] is False
    assert data["capabilities"]["api_foundation"]["implemented"] is True
    assert data["capabilities"]["contract_validation"]["implemented"] is True
    assert data["capabilities"]["database_persistence"]["implemented"] is True
    assert data["capabilities"]["pdf_ingestion"]["implemented"] is False
    assert data["capabilities"]["llm_inference"]["implemented"] is False
    assert data["capabilities"]["claim_verification"]["implemented"] is False
