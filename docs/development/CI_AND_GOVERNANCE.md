# CI & Repository Governance Guide

## 1. GitHub Actions Workflow (`.github/workflows/ci.yml`)

- **Triggers:** `pull_request` (targeting `main`), `push` (to `main`), and `workflow_dispatch`.
- **Permissions & Concurrency:** Least-privilege `contents: read` only; supersedes older in-progress runs per ref. Never uses `pull_request_target` or repository secrets.
- **Hosted Runner & Python Resolution Policy:**
  - All three jobs pin `runs-on: ubuntu-24.04` (avoiding `ubuntu-latest`, which moved to Ubuntu 26.04 and lacked prebuilt Python `3.12.10` x64 toolcache binaries in `actions/setup-python@v5`).
  - Both Python jobs request `python-version: '3.12'` (minor-version resolution) and log `python --version`. Local development continues using Python `3.12.10`, so CI and local environments may use different Python 3.12 patch versions while keeping dependency lockfiles pinned.
- **Jobs:**
  1. `repo-safety` (**Repo Safety & Hygiene**): Runs `python scripts/validation/check_repo_hygiene.py` against `git ls-files` to reject tracked `.env` files, private PDFs, model weights, `.venv`, `node_modules`, `.next`, private datasets, or Docker files (while allowing `.env.example`, `research/datasets/manifest.example.json`, lockfiles, and `.gitkeep`). *Note: This does not replace comprehensive secret scanning.*
  2. `python-quality` (**Python Lint & Tests**): Sets up Python `'3.12'` on `ubuntu-24.04` with pip caching, installs `backend/requirements.txt` + `requirements-dev.txt` + `scripts/validation/requirements-ci.txt` + `intelligence/requirements-phase2.lock.txt` (falling back to `requirements-phase1.lock.txt` on Phase 1 branches), runs `pip check`, provisions `tokenizer.json` when Phase 2 is present, runs `ruff check`, and executes `pytest` across `backend/tests`, `intelligence/tests`, `local_runtime/tests`, and `tests/integration`.
  3. `frontend-quality` (**Frontend Typecheck, Lint & Build**): Sets up Node.js `22` LTS on `ubuntu-24.04` with npm caching, runs `npm ci`, `npm run typecheck`, `npm run lint`, and `npm run build` in `frontend/`.

## 2. Phase 2 Tokenizer Provisioning (`scripts/validation/provision_ci_tokenizer.py`)

- Downloads **only** `tokenizer.json` from `sentence-transformers/all-MiniLM-L6-v2` at pinned revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (no PyTorch or embedding weights).
- Also populates the default `main` ref in the HuggingFace cache via `hf_hub_download(..., local_files_only=False)` so fresh runners without pre-existing `refs/main` resolve `hf_hub_download(..., local_files_only=True)` in the runtime tokenizer loader.
- Verifies SHA-256 (`be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037`) on both pinned and default lookups, confirms `local_files_only=True` resolution succeeds, and runs subsequent pytest checks with `HF_HUB_OFFLINE=1`.

## 3. Recommended Branch Protection & PR Policy

- **Required Status Checks on `main`:**
  - `Repo Safety & Hygiene`
  - `Python Lint & Tests`
  - `Frontend Typecheck, Lint & Build`
- **Recommended `main` Protection:** Require pull requests before merging, require status checks to pass, require conversation resolution, disallow force-pushes and branch deletion.
- **Independent Module PR Policy (`.github/CODEOWNERS`):**
  - Member 1 (`@akarshanaKumar26`) owns `intelligence/` and `research/`.
  - Member 2 (`@aishvarya-p`) owns `frontend/`, `backend/`, `local_runtime/`, `worker/`, and `infrastructure/`.
  - Ordinary module-specific PRs do not require the other member's approval.
  - Shared areas (`contracts/`, `tests/`, `docs/`, `.github/`, `scripts/`, root manifests) require joint review from both members.
  - `CODEOWNERS` is a review-routing aid, not a complete authorization mechanism.

## 4. Interpreting Failed CI Jobs & Known Limitations

- **`Repo Safety & Hygiene` failure:** An ignored/prohibited artifact was force-added to Git; `git rm --cached <file>` removes it from tracking.
- **`Python Lint & Tests` failure:** Check Ruff formatting/lint rules or pytest tracebacks; reproduce locally with `.\tests\.venv\Scripts\python.exe -m pytest -v`.
- **`Frontend Typecheck, Lint & Build` failure:** Reproduce in `frontend/` via `npm ci && npm run typecheck && npm run lint && npm run build`.
- **Known Limitations:** Action tags (`@v4`, `@v5`) are used rather than hardcoded commit SHAs (can be pinned via Dependabot); Linux CI runners (`ubuntu-latest`) do not test Windows-specific PowerShell scripts.
