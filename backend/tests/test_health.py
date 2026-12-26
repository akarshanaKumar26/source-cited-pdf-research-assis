"""Automated tests for backend health and platform status endpoints."""

from fastapi.testclient import TestClient

from backend.app.main import app, create_app

client = TestClient(app)


def test_health_endpoint_returns_ok() -> None:
    """Verify /health reports actual application liveness."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "Source-Cited PDF Research Assistant"
    assert "version" in data


def test_status_endpoint_reports_platform_capabilities_truthfully() -> None:
    """Verify /api/v1/status accurately reports Phase 2-D-2 and live runner state."""
    # Without lifespan started, runner is unavailable
    response = client.get("/api/v1/status")
    assert response.status_code == 200
    data = response.json()
    assert "Phase 2-D-2" in data["phase"]
    assert data["default_privacy_mode"] == "local_private"
    assert data["intelligence_is_mock"] is False

    caps = data["capabilities"]
    assert caps["api_foundation"]["implemented"] is True
    assert caps["contract_validation"]["implemented"] is True

    # Local session auth is implemented; cloud auth and sync remain disabled
    assert caps["authentication"] == {
        "implemented": True,
        "status": "local_session_operational",
    }
    assert caps["cloud_authentication"]["implemented"] is False
    assert caps["cloud_sync"]["implemented"] is False

    # Implemented local-private platform capabilities
    assert caps["workspaces"]["implemented"] is True
    assert caps["documents"]["implemented"] is True
    assert caps["pdf_content"]["implemented"] is True
    assert caps["processing_jobs"]["implemented"] is True
    assert caps["conversations"]["implemented"] is True
    assert caps["extraction_persistence"] == {
        "implemented": True,
        "status": "sqlite_pages_and_chunks_operational",
    }
    assert caps["database_persistence"] == {
        "implemented": True,
        "status": "sqlite_local_operational",
    }
    assert caps["background_processing"] == {
        "implemented": False,
        "status": "local_single_worker_unavailable",
    }

    # Unimplemented full ingestion (embedding/indexing), live QA, and independent authorization
    assert caps["pdf_ingestion"]["implemented"] is False
    assert caps["question_answering"]["implemented"] is False
    assert caps["retrieval"]["implemented"] is False
    assert caps["llm_inference"]["implemented"] is False
    assert caps["claim_verification"]["implemented"] is False
    assert caps["evidence_authorization"]["implemented"] is False

    # With lifespan active, runner reports accepting; when shutting down, reports shutting_down
    live_app = create_app()
    with TestClient(live_app) as live_client:
        live_status = live_client.get("/api/v1/status").json()
        assert live_status["capabilities"]["background_processing"] == {
            "implemented": True,
            "status": "local_single_worker_accepting",
        }
        with live_app.state.job_runner._lock:
            live_app.state.job_runner._shutting_down = True
        shutting_status = live_client.get("/api/v1/status").json()
        assert shutting_status["capabilities"]["background_processing"] == {
            "implemented": True,
            "status": "local_single_worker_shutting_down",
        }
        with live_app.state.job_runner._lock:
            live_app.state.job_runner._shutting_down = False
