# Local Runtime (`local_runtime/`)

Configuration and loopback security boundary helpers for `local_private` on-device execution.

## Purpose and Scope

- Defines loopback-only defaults and validation helpers so `local_private` traffic stays on the local machine.
- Reused directly by the backend's `HostAndOriginMiddleware` (`backend/app/core/security.py`).

## Configuration (`local_runtime/configuration/settings.py`)

`LocalRuntimeSettings` (environment prefix `LOCAL_RUNTIME_`, reads `.env`, ignores extra keys):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `LOCAL_RUNTIME_HOST` | `"127.0.0.1"` | Local bind host |
| `LOCAL_RUNTIME_PORT` | `8000` | Local bind port |
| `LOCAL_RUNTIME_ALLOWED_ORIGINS` | `"http://localhost:3000,http://127.0.0.1:3000"` | Comma-separated allowed browser origins |
| `LOCAL_RUNTIME_LOCAL_STORAGE_DIR` | `"./local_data/storage"` | Local PDF storage directory |
| `LOCAL_RUNTIME_LOCAL_SQLITE_PATH` | `"./local_data/metadata.db"` | Local SQLite database path |
| `LOCAL_RUNTIME_REQUIRE_LOOPBACK_BIND` | `True` | Enforce loopback binding |

## Security Helpers (`local_runtime/service/boundary.py`)

- `LOOPBACK_HOSTS`: `frozenset({"127.0.0.1", "localhost", "::1"})`.
- `is_loopback_bind_host(host)`: Verifies bind host resolves to a loopback address.
- `is_allowed_host_header(host_header, allow_testserver=False)`: Rejects empty hosts, `@`, `/`, `\`, and non-loopback hostnames (defends against DNS rebinding). Permits `testserver` only when `allow_testserver=True` (backend enables this only in `test`/`testing` or pytest).
- `is_allowed_local_origin(origin, allowed_origins)`: Matches browser `Origin` (trailing slash stripped) against the explicit allowlist.

### Relationship to Backend Middleware

`HostAndOriginMiddleware` (`backend/app/core/security.py`) calls these helpers on every HTTP request:
- Invalid `Host` → `403 UNTRUSTED_HOST`.
- State-changing methods (`POST`, `PUT`, `PATCH`, `DELETE`) with disallowed `Origin` → `403 UNTRUSTED_ORIGIN`.
- Requests omitting `Origin` with `Sec-Fetch-Site: cross-site` → `403 UNTRUSTED_ORIGIN`.

## Filesystem Boundaries

Active workspace directory and PDF storage enforcement lives in `backend/app/database/session.py` (`resolve_workspace_storage_root()`) and `backend/app/storage/local_pdf_storage.py` (filename validation, raw symlink rejection before `.resolve()`, and `is_relative_to()` containment).

- **Unused placeholder:** `local_runtime/storage/` currently contains only `__init__.py`; local PDF storage is implemented in `backend/app/storage/local_pdf_storage.py`.

## Validation

```powershell
.\.venv\Scripts\python.exe -m pytest local_runtime/tests/test_boundary.py -v
```

## Limitations

- These helpers enforce loopback HTTP boundaries against browser cross-origin and DNS-rebinding requests; they do **not** defend against arbitrary code execution or privileged processes already running on the same local machine.
