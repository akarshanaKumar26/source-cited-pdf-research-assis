# Phase 1 Platform Integration & Boundary Notes

## 1. Typed Shared Contract Locations (v1.0.0)
- **JSON Schema Source of Truth:** `contracts/schemas/*.v1.schema.json` (read-only protected)
- **Backend Pydantic Models:** `backend/app/schemas/contracts.py`
- **Backend Runtime Validators:** `backend/app/schemas/validators.py`
- **Frontend TypeScript Types:** `frontend/src/types/contracts.ts`

## 2. Intelligence Adapter Boundary
- **Protocol:** `backend/app/services/intelligence_boundary.py` (`IntelligenceAdapter`)
- **Production-Safe Default:** `UnconfiguredIntelligenceAdapter` (`INTELLIGENCE_PROVIDER_MODE=disabled`), returning HTTP 503 (`INTELLIGENCE_PROVIDER_UNAVAILABLE`).
- **Development Test Adapter:** `DeterministicTestIntelligenceAdapter` (`INTELLIGENCE_PROVIDER_MODE=deterministic_test`), forbidden when `APP_ENV=production`. Returns synthetic v1.0.0 fixtures only; never represents real AI inference.

## 3. Unresolved Integration Requirements for Member 1 (`intelligence/`)
Before Phase 2+ wiring of `INTELLIGENCE_PROVIDER_MODE=intelligence_package`, Member 1 and Member 2 must confirm:
1. Exact Python entry-point signature(s) in `intelligence/` for document ingestion and verified QA.
2. Whether ingestion runs synchronously or returns an asynchronous job handle / stage callbacks.
3. Exact exception types or `ErrorResponse`-compatible failure payloads raised by `intelligence/` when Ollama or embeddings are unavailable.
4. Location of Member 1's shared synthetic fixtures so `DeterministicTestIntelligenceAdapter` can reference or align with them.

## 4. Privacy & Local Companion Security Boundaries
- **Local-Private Mode (`local_private`):** Requests must route only to a loopback URL (`127.0.0.1`, `localhost`, `::1`). Hosted routing is rejected with `LOCAL_PRIVATE_HOSTED_ROUTING_BLOCKED`.
- **Cloud-Synced Mode (`cloud_synced`):** Requires `sync_consent_granted=true` and `sync_consent_timestamp` plus configured cloud API URL.
- **Future Localhost Hardening (Phase 2+/9):** `local_runtime/service/boundary.py` will enforce per-session localhost bearer tokens and strict `Origin`/`Host` header checks on mutating endpoints.
