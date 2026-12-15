# Environment Requirements & Compatibility Assessment

## 1. Verified Host Toolchain (Phase 0 Machine)

| Tool | Observed Version | Notes |
| :--- | :--- | :--- |
| **OS** | Windows (PowerShell 5.1) | Native development workflow |
| **Python** | `3.14.0` | Only Python installed on host (`py -0p`) |
| **Node.js** | `v24.15.0` | Native runtime |
| **npm** | `11.12.1` | Manages `frontend/package-lock.json` |
| **Git** | `2.54.0.windows.1` | — |
| **Ollama / PostgreSQL** | Not installed | Deferred (not required in Phase 0) |

## 2. Verified Installed Environments

### Backend & Dev Python Virtual Environment (`.venv`)
Installed from `backend/requirements.txt` and `requirements-dev.txt` on **Python 3.14.0** (verified with `ruff` and `pytest`):
- `fastapi==0.168.1`, `starlette==1.10.0`, `uvicorn==0.57.0`
- `pydantic==2.14.4`, `pydantic-core==2.50.5`, `pydantic-settings==2.16.4`
- `httpx==0.29.0`, `python-multipart==0.0.34`
- `sqlalchemy==2.1.10`, `alembic==1.20.1`
- `pytest==9.2.0`, `ruff==0.17.7`, `jsonschema==4.26.0` (with `referencing==0.37.0`)

### Frontend (`frontend/package.json` & `frontend/package-lock.json`)
Installed and verified with `tsc --noEmit`, `npm run lint`, and `npm run build`:
- `next`: `15.5.29` (declared `^15.3.0`)
- `react` / `react-dom`: `^19.0.0`
- `typescript`: `^5.8.0`
- `tailwindcss` / `@tailwindcss/postcss`: `^4.1.0`
- `eslint`: `^9.0.0`, `eslint-config-next`: `^15.3.0`

## 3. Untested Planned Manifests & Python 3.12 Assessment

| Manifest | Declared Packages | Phase 0 Status | Python 3.12 vs 3.14 Assessment |
| :--- | :--- | :--- | :--- |
| `intelligence/requirements.txt` | `pymupdf>=1.24.0`, `sentence-transformers>=3.0.0`, `faiss-cpu>=1.8.0`, `rank-bm25>=0.2.2` | **Not installed / untested** | **Assumption (untested on this host):** Python 3.12 has mature prebuilt Windows wheels for PyTorch, `sentence-transformers`, `faiss-cpu`, and `pymupdf`. Python 3.14.0 may lack prebuilt Windows wheels for `faiss-cpu` or `torch` until upstream releases catch up. |
| `research/requirements.txt` | `pandas>=2.2.0`, `numpy>=1.26.0`, `scikit-learn>=1.5.0`, `matplotlib>=3.9.0`, `jupyter>=1.1.0` | **Not installed / untested** | **Assumption (untested on this host):** Mature Python 3.12 wheels exist on Windows; Python 3.14 wheel availability should be verified before Phase 7. |

- **Target Shared Development Runtime:** Standardize on **Python 3.12** for shared team development (especially Member 1 `feature/intelligence` ML dependencies in Phases 2–3) and **Node.js 24.x** (`v24.15.0` verified on host) / `npm 11.x`.
- **Host Status:** Python 3.12 is not currently installed on this initialization host (only Python `3.14.0` is installed); installing and verifying Python 3.12 compatibility with `intelligence/requirements.txt` and `research/requirements.txt` remains an environment preparation task rather than a locally verified check. Keep `pyproject.toml` `requires-python = ">=3.11"` so Phase 0 backend and contract tests run on Python 3.11–3.14.

## 4. Potential Dependency Constraints & Uncertainties

1. **`pyproject.toml` vs `requirements*.txt`:** Currently `pyproject.toml` and `backend/requirements.txt` both declare backend deps with lower-bound ranges (`>=`). Exact lockfiles (e.g., `pip freeze` or `uv.lock`) are not yet enforced for Python.
2. **Supabase Python SDK (Phase 8):** Not yet added; compatibility with `httpx==0.29.0` and `pydantic>=2.9.0` must be checked when Phase 8 begins.
3. **Celery on Windows:** Celery official support for native Windows workers is limited; Redis/Celery remain deferred pending worker architecture review.

## 5. Pytest `StarletteDeprecationWarning` Assessment

- **Observed Warning:**
  `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated; install httpx2 instead.`
- **Root Cause (Verified in `.venv/Lib/site-packages/starlette/testclient.py` lines 29–44):**
  `starlette==1.10.0` (pulled in by `fastapi==0.168.1`) attempts `import httpx2 as httpx` first, falls back to `import httpx` (`0.29.0`), and emits this warning.
- **Assessment:** Test execution (`2 passed`) and HTTP behavior are unaffected. Do **not** blindly install `httpx2` or downgrade FastAPI/Starlette merely to silence this upstream transition warning.
