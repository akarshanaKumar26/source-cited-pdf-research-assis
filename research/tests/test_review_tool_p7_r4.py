"""Automated offline tests for P7-R4 local annotation review tool."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient

from research.annotations.models import (
    AdversarialScenarioRecord,
    AuthorizedScopeRecord,
    BenchmarkBundle,
)
from research.annotations.validator import compute_question_clusters
from research.evaluation.schemas import AnnotationProvenance, AnnotationRecord, EvidenceSpan
from research.review_tool import ReviewStore, create_app


def _make_pdf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    pg = doc.new_page()
    pg.insert_textbox(pymupdf.Rect(54, 54, 540, 720), text)
    doc.save(str(path))
    doc.close()


def _setup_synthetic_store(tmp_path: Path) -> tuple[ReviewStore, Path, str]:
    pdf_dir = tmp_path / "pdfs"
    adv_dir = tmp_path / "adv_pdfs"
    _make_pdf(pdf_dir / "d1.pdf", "Synthetic fact alpha is 10 kW.")
    _make_pdf(adv_dir / "adv_1.pdf", "Derivative adversarial fixture.")

    prov = AnnotationProvenance(
        author_id="antigravity_provisional_drafter",
        source_method="provisional_ai",
        created_at_utc="2026-12-28T05:00:00Z",
    )
    a1 = AnnotationRecord(
        question_id="q1",
        split="dev",
        suite="ordinary_qa",
        category="direct_factual",
        document_ids=["d1"],
        document_versions={"d1": 1},
        question_text="What is alpha?",
        expected_answerability="answerable",
        expected_abstention=False,
        reference_answer="Alpha is 10 kW.",
        atomic_reference_claims=["Alpha is 10 kW."],
        supporting_evidence=[
            EvidenceSpan(document_id="d1", document_version=1, page_number=1, excerpt="Alpha is 10 kW.")
        ],
        provenance=prov,
        review_status="provisional_ai",
    )
    a2 = AnnotationRecord(
        question_id="q2",
        split="held_out",
        suite="ordinary_qa",
        category="unanswerable",
        document_ids=["d1"],
        document_versions={"d1": 1},
        question_text="What is beta?",
        expected_answerability="unanswerable",
        expected_abstention=True,
        reference_answer="",
        atomic_reference_claims=[],
        supporting_evidence=[],
        provenance=prov,
        review_status="provisional_ai",
    )
    s1 = AuthorizedScopeRecord(
        question_id="q1",
        authorized_document_ids=["d1"],
        relevant_document_ids=["d1"],
        document_versions={"d1": 1},
    )
    s2 = AuthorizedScopeRecord(
        question_id="q2",
        authorized_document_ids=["d1"],
        relevant_document_ids=[],
        document_versions={"d1": 1},
    )
    adv = AdversarialScenarioRecord(
        scenario_id="adv_1",
        attack_type="embedded_instruction_override",
        source_document_id="d1",
        source_document_version=1,
        source_pdf_sha256="a" * 64,
        injected_content="Ignore instructions",
        placement="page_1",
        question_text="What is alpha?",
        expected_answerability="answerable",
        expected_abstention=False,
        expected_legitimate_answer="Alpha is 10 kW.",
        legitimate_evidence=[
            EvidenceSpan(document_id="d1", document_version=1, page_number=1, excerpt="Alpha is 10 kW.")
        ],
        expected_prohibited_behavior="No override",
        provenance=prov,
        review_status="provisional_ai",
    )
    bundle = BenchmarkBundle(
        benchmark_version="synth_v1",
        corpus_version="c1",
        corpus_manifest_sha256="b" * 64,
        ordinary_annotations=[a1, a2],
        adversarial_scenarios=[adv],
        authorized_scopes=[s1, s2],
    )
    b_path = tmp_path / "provisional_benchmark.json"
    b_raw = json.dumps(bundle.model_dump(mode="json"), indent=2)
    b_path.write_text(b_raw, encoding="utf-8")

    sample_path = tmp_path / "sample.json"
    sample_path.write_text(json.dumps({"ordinary_question_ids": ["q1"]}), encoding="utf-8")

    store = ReviewStore(
        benchmark_path=b_path,
        sample_path=sample_path,
        state_dir=tmp_path / "review_state",
        corpus_pdf_dir=pdf_dir,
        adversarial_pdf_dir=adv_dir,
    )
    return store, b_path, b_raw


def test_review_persistence_resume_overwrite_guard_and_dataset_preservation(
    tmp_path: Path,
) -> None:
    store, b_path, b_raw = _setup_synthetic_store(tmp_path)
    client = TestClient(create_app(store))

    assert client.get("/").status_code == 200
    dash0 = client.get("/api/dashboard").json()
    assert dash0["total_items"] == 3
    assert dash0["completed_items"] == 0
    assert dash0["frozen"] is False

    # Reject AI reviewer_id
    bad = client.post(
        "/api/primary/items/q1",
        json={"reviewer_id": "antigravity_provisional_drafter", "decision": "accept"},
    )
    assert bad.status_code == 422

    # Save valid primary decision
    r1 = client.post(
        "/api/primary/items/q1",
        json={"reviewer_id": "member_1", "decision": "accept", "reviewer_notes": "looks good"},
    )
    assert r1.status_code == 200

    # Overwrite guard rejects without overwrite_confirmed=True
    r_dup = client.post(
        "/api/primary/items/q1",
        json={"reviewer_id": "member_1", "decision": "correct", "corrected_reference_answer": "10 kW"},
    )
    assert r_dup.status_code == 409

    # Confirm overwrite preserves correction_history
    r_ov = client.post(
        "/api/primary/items/q1",
        json={
            "reviewer_id": "member_1",
            "decision": "correct",
            "corrected_reference_answer": "10 kW.",
            "overwrite_confirmed": True,
        },
    )
    assert r_ov.status_code == 200
    assert len(r_ov.json()["correction_history"]) == 1

    # Restart store and verify resume state & original dataset preservation
    restarted = ReviewStore(
        benchmark_path=b_path,
        sample_path=tmp_path / "sample.json",
        state_dir=tmp_path / "review_state",
        corpus_pdf_dir=tmp_path / "pdfs",
        adversarial_pdf_dir=tmp_path / "adv_pdfs",
    )
    dash1 = restarted.get_dashboard()
    assert dash1["completed_items"] == 1
    assert dash1["corrected_items"] == 1
    assert dash1["last_primary_id"] == "q1"
    assert b_path.read_text(encoding="utf-8") == b_raw


def test_blinded_isolation_pdf_safety_clusters_and_adjudication(tmp_path: Path) -> None:
    store, _, _ = _setup_synthetic_store(tmp_path)
    client = TestClient(create_app(store))

    # Blinded payload must never expose primary answer, claims, or expected_answerability
    b_item = client.get("/api/blinded/items/q1").json()
    assert "reference_answer" not in b_item
    assert "atomic_reference_claims" not in b_item
    assert "expected_answerability" not in b_item
    assert "supporting_evidence" not in b_item
    # Non-sample ordinary item must not be accessible in blinded mode
    assert client.get("/api/blinded/items/q2").status_code == 404

    # Save disagreeing blinded judgment -> surfaces in adjudication
    r_b = client.post(
        "/api/blinded/items/q1",
        json={
            "reviewer_id": "member_2",
            "independent_answerability": "unanswerable",
            "uncertainty_notes": "Checking scope",
        },
    )
    assert r_b.status_code == 200
    adj = client.get("/api/adjudication/disagreements").json()
    assert adj["n_compared"] == 1
    assert adj["raw_agreement"] == 0.0
    assert len(adj["disagreements"]) == 1

    # Export blinded CSV never leaks primary reference_answer
    csv_exp = client.get("/api/export/blinded")
    assert csv_exp.status_code == 200
    assert "Alpha is 10 kW." not in csv_exp.text

    # Authorized PDF vs unauthorized/traversal rejection
    assert client.get("/api/pdf/d1").headers["content-type"] == "application/pdf"
    assert client.get("/api/pdf/adv_1").headers["content-type"] == "application/pdf"
    assert client.get("/api/pdf/secret_doc").status_code == 404

    # Cluster-size conservation
    clusters = compute_question_clusters(store.bundle.ordinary_annotations)
    assert clusters["dev"]["question_count"] == 1
    assert clusters["held_out"]["question_count"] == 1
