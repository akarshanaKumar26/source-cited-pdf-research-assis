"""Loopback-only FastAPI application for local human annotation review (P7-R4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from research.review_tool.store import PrimaryDecision, ReviewStore

_STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


class PrimaryReviewPayload(BaseModel):
    reviewer_id: str = Field(min_length=1)
    decision: PrimaryDecision
    corrected_reference_answer: str = ""
    corrected_claims: list[str] = Field(default_factory=list)
    reviewer_notes: str = ""
    overwrite_confirmed: bool = False


class BlindedReviewPayload(BaseModel):
    reviewer_id: str = Field(min_length=1)
    independent_answerability: str = Field(min_length=1)
    independent_reference_answer: str = ""
    independent_doc_pages: str = ""
    independent_evidence_excerpt: str = ""
    numerical_or_attribution_notes: str = ""
    uncertainty_notes: str = ""


class AdjudicationPayload(BaseModel):
    adjudicator_id: str = Field(min_length=1)
    final_answerability: str = Field(min_length=1)
    final_reference_answer: str = ""
    resolution_notes: str = ""


def create_app(store: ReviewStore | None = None) -> FastAPI:
    """Create the local annotation review FastAPI application."""
    repo_root = Path(__file__).resolve().parents[2]
    active_store = store or ReviewStore(
        benchmark_path=repo_root / "research" / "datasets" / "provisional_benchmark.json",
        sample_path=repo_root / "research" / "datasets" / "provisional_review_sample.json",
        state_dir=repo_root / "research" / "datasets" / "review_state",
        corpus_pdf_dir=repo_root / "research" / "datasets" / "pdfs",
        adversarial_pdf_dir=repo_root / "research" / "datasets" / "adversarial_pdfs",
    )

    app = FastAPI(title="Local Annotation Review Tool (P7-R4)", version="0.1.0")
    app.state.store = active_store

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(_STATIC_INDEX.read_text(encoding="utf-8"))

    @app.get("/api/dashboard")
    def dashboard() -> dict[str, Any]:
        return active_store.get_dashboard()

    @app.get("/api/primary/items")
    def list_primary(
        category: str | None = Query(default=None),
        status: str | None = Query(default=None),
        split: str | None = Query(default=None),
        suite: str | None = Query(default=None),
        ai_outcome: str | None = Query(default=None),
        prioritized_only: bool = Query(default=False),
    ) -> list[dict[str, Any]]:
        return active_store.list_primary_items(
            category=category,
            status=status,
            split=split,
            suite=suite,
            ai_outcome=ai_outcome,
            prioritized_only=prioritized_only,
        )

    @app.get("/api/primary/items/{item_id}")
    def get_primary(item_id: str) -> dict[str, Any]:
        try:
            return active_store.get_primary_item(item_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/primary/items/{item_id}")
    def save_primary(item_id: str, body: PrimaryReviewPayload) -> dict[str, Any]:
        try:
            entry = active_store.save_primary_review(
                item_id=item_id,
                reviewer_id=body.reviewer_id,
                decision=body.decision,
                corrected_reference_answer=body.corrected_reference_answer,
                corrected_claims=body.corrected_claims,
                reviewer_notes=body.reviewer_notes,
                overwrite_confirmed=body.overwrite_confirmed,
            )
            return entry.model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/blinded/items")
    def list_blinded() -> list[dict[str, Any]]:
        return active_store.list_blinded_items()

    @app.get("/api/blinded/items/{item_id}")
    def get_blinded(item_id: str) -> dict[str, Any]:
        try:
            return active_store.get_blinded_item(item_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/blinded/items/{item_id}")
    def save_blinded(item_id: str, body: BlindedReviewPayload) -> dict[str, Any]:
        try:
            entry = active_store.save_blinded_review(
                item_id=item_id,
                reviewer_id=body.reviewer_id,
                independent_answerability=body.independent_answerability,
                independent_reference_answer=body.independent_reference_answer,
                independent_doc_pages=body.independent_doc_pages,
                independent_evidence_excerpt=body.independent_evidence_excerpt,
                numerical_or_attribution_notes=body.numerical_or_attribution_notes,
                uncertainty_notes=body.uncertainty_notes,
            )
            return entry.model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/adjudication/disagreements")
    def adjudication_summary() -> dict[str, Any]:
        return active_store.get_adjudication_summary()

    @app.post("/api/adjudication/items/{item_id}")
    def save_adjudication(item_id: str, body: AdjudicationPayload) -> dict[str, Any]:
        try:
            entry = active_store.save_adjudication(
                item_id=item_id,
                adjudicator_id=body.adjudicator_id,
                final_answerability=body.final_answerability,
                final_reference_answer=body.final_reference_answer,
                resolution_notes=body.resolution_notes,
            )
            return entry.model_dump(mode="json")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/export/blinded", response_class=PlainTextResponse)
    def export_blinded() -> PlainTextResponse:
        return PlainTextResponse(
            active_store.export_blinded_csv_text(),
            media_type="text/csv",
        )

    @app.get("/api/pdf/{doc_id}")
    def serve_pdf(doc_id: str) -> FileResponse:
        try:
            pdf_path = active_store.resolve_authorized_pdf_path(doc_id)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail="PDF not found or unauthorized") from exc
        if not pdf_path.exists():
            raise HTTPException(status_code=404, detail="PDF file missing on disk")
        return FileResponse(
            pdf_path,
            media_type="application/pdf",
            headers={"Content-Disposition": f"inline; filename={doc_id}.pdf"},
        )

    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=8765)
