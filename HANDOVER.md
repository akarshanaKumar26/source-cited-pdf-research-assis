# Project Handover — Phase 1 Integrated (PR Pending Merge to `main`)

## 1. Current Repository State

- **Active Integration Branch:** `integration/phase1` (pending PR review by Member 2 and merge authorization to `main`; Phase 1 is **not** yet published to `main`).
- **Approved Checkpoints:**
  - `origin/main` (Phase 0): `16077cc27de891895e8eef8e5527bed33323f4a8`
  - `origin/feature/intelligence` (Member 1 Phase 1): `75eb11cf4b61945bfbb37ace9a1583dad68c6180`
  - `origin/feature/platform` (Member 2 Phase 1): `27bd47b3398f802ec1dd58b5f5ded48c0c5754b8`
  - `integration/phase1` (Cross-Module Integration): `897c213ab72555c49a8a50de367093d74a1b2751` (plus subsequent documentation commit)
- **Remote:** `origin` -> `https://github.com/akarshanaKumar26/source-cited-pdf-research-assis.git`

## 2. Completed Milestones (Phase 1)

1. **Member 1 (`feature/intelligence` — `75eb11c`):** Prepared Python `3.12.10` (`intelligence/.venv`), established `intelligence/` typed interfaces and `IntelligenceOrchestrator` (including extraction-only `extract_and_chunk_document`), implemented `1.0.0` contract adapters & runtime validators, created `intelligence.testing` synthetic adapters/fixtures, and initialized `research/` experiment config & dataset manifest templates.
2. **Member 2 (`feature/platform` — `27bd47b`):** Implemented Phase 1 backend foundation routes (`/api/v1/runtime/boundary`, `/api/v1/questions/validate`, `/api/v1/questions/preview`, `/api/v1/privacy/validate-routing`), `UnconfiguredIntelligenceAdapter` default, `DeterministicTestIntelligenceAdapter` (dev/test only), `local_runtime/` & `worker/` boundary interfaces, `ErrorResponse` mapping, privacy routing guards, and updated Next.js frontend status/boundary UI.
3. **Cross-Module Integration (`integration/phase1` — `897c213`):** Merged both branches with zero conflicts, created test-only `CrossModuleDeterministicBridge` (`backend/app/services/cross_module_test_bridge.py`), and verified bidirectional contract conversion, extraction-only flow, all 8 QA preview scenarios, authorization/privacy boundaries, and error translation in `tests/integration/test_phase1_cross_module.py`.

## 3. Environment Standard & Startup Instructions

- **Python Standard:** **Python `3.12.10`** (`tests/.venv` for integrated validation; `intelligence/.venv` for Member 1).
- **Frontend Standard:** Node.js `v24.15.0`, npm `11.12.1`, Next.js `15.5.29`.
- **Development Startup:**
  - Backend (default `disabled` adapter): `.\tests\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`
  - Frontend: `cd frontend; npm run start -- -H 127.0.0.1 -p 3000` (or `npm run dev`)
- **Validation Commands:**
  - `.\tests\.venv\Scripts\python.exe -m pip check`
  - `.\tests\.venv\Scripts\python.exe -m ruff check backend intelligence research local_runtime worker tests`
  - `.\tests\.venv\Scripts\python.exe -m pytest backend/tests intelligence/tests local_runtime/tests tests/integration -v`
  - `cd frontend; npx tsc --noEmit; npm run lint; npm run build`

## 4. Implemented vs. Test-Only vs. Deferred Functionality

- **Implemented (Foundation):** Repository structure, `1.0.0` contracts, FastAPI foundation endpoints, runtime contract validators, privacy routing validation, `ErrorResponse` mapping, Next.js status UI, and research configuration schemas.
- **Test-Only (Never Enabled in Production):** `CrossModuleDeterministicBridge`, `DeterministicTestIntelligenceAdapter`, and `intelligence.testing` synthetic fixtures.
- **Not Yet Implemented (Deferred to Phases 2–9):** Real PDF extraction (PyMuPDF), file uploads, SQLite/Supabase persistence, production authentication & RLS, embeddings, FAISS/pgvector/BM25 retrieval, Ollama/cloud LLM inference, real claim verification, OCR, and background job execution.

## 5. Outstanding Technical Requirements (TD-01 – TD-04)

- **TD-01 — Explicit Authorization Context:** Before real retrieval integration, intelligence QA interfaces must receive application-resolved authorized document IDs, document versions, and applicable trusted evidence. Missing authorization context must fail closed. Client-supplied identifiers must never be treated as proof of authorization, and omitted authorization scope must be explicitly distinguished from an explicitly empty scope.
- **TD-02 — Processing-Stage Callbacks:** Introduce intermediate processing-stage callbacks only when actual ingestion and job progress requirements justify them. The platform retains ownership of `ProcessingJob` lifecycle.
- **TD-03 — Local Runtime Security:** Before local-private MVP acceptance, verify `Origin` and `Host` validation, local companion authentication, safe redirect behavior, trusted internal file paths, and effective outbound-network restrictions. Synthetic socket interception is not proof of complete offline privacy.
- **TD-04 — Dependency Warning:** Track the existing `StarletteDeprecationWarning` involving `httpx` vs `httpx2` compatibility (`starlette==1.10.0`). Do not blindly upgrade or replace dependencies to remove the warning.

## 6. Next Authorized Actions

1. Member 2 reviews the `integration/phase1` -> `main` pull request.
2. Merge `integration/phase1` into `main` (preserving both feature histories; no squash/rebase) only after explicit Member 2 review confirmation and supervisor authorization.
3. Await supervisor prompt before starting **Phase 2: PDF ingestion and document workspace**.
