# Frontend (`frontend/`)

Responsive Next.js App Router interface for managing `local_private` workspaces, PDF documents, processing status, PDF viewing, and conversations.

## Stack and Scripts (`frontend/package.json`)

- **Dependencies:** `next` `^15.3.0`, `react` / `react-dom` `^19.0.0`, `pdfjs-dist` `^4.10.38`
- **Dev dependencies:** `typescript` `^5.8.0`, `tailwindcss` / `@tailwindcss/postcss` `^4.1.0`, `eslint` `^9.0.0`, `eslint-config-next` `^15.3.0`, `@eslint/eslintrc` `^3.3.0`, `@types/node` `^22.0.0`, `@types/react` `^19.0.0`, `@types/react-dom` `^19.0.0`

| Script | Command |
| :--- | :--- |
| `dev` | `npm --prefix frontend run dev` (`next dev`) |
| `build` | `npm --prefix frontend run build` (`next build`) |
| `start` | `npm --prefix frontend run start` (`next start`) |
| `typecheck` | `npm --prefix frontend run typecheck` (`tsc --noEmit`) |
| `lint` | `npm --prefix frontend run lint` (`eslint .`) |

## Key Components

- **`src/components/WorkspaceManager.tsx`:** Workspace creation, selection, and rename; PDF upload; document list with status badges (`Pending`, `Processing`, `Ready`, `Failed`), version/page count/size metadata, sanitized error messages, explicit notice for `INDEXING_NOT_CONFIGURED` (never presented as QA-ready); document deletion with `window.confirm(...)`, disabled during `pending`/`processing`, and pure functional state updaters (`setViewingDoc`, `setPageJumpRequest`, `setCitationError`) guarded against workspace switches and unmounts.
- **`src/components/PdfViewer.tsx`:** PDF.js canvas viewer with zoom (`0.5`–`2.5`, step `0.25`), 16 MP canvas pixel cap (`16_777_216`), document- and version-aware citation page-jump requests, render cancellation, and reload on `workspaceId`/`documentId`/`documentVersion` change.
- **`src/components/ConversationPanel.tsx`:** Workspace conversation list/create/select/delete, question submission, honest QA-unavailable display when the backend intelligence adapter is not configured, and clickable citation callbacks into `PdfViewer`.
- **`src/components/StatusStates.tsx`:** Reusable `ErrorBanner`, `LoadingBanner`, and `PrivacyModeBadge`.
- **`src/lib/api-client.ts`:** Typed fetch client with ephemeral in-memory Bearer token store (`POST /api/v1/auth/local-session`), deduplicated concurrent token bootstrap, automatic 401 refresh retry (`EXPIRED_SESSION_TOKEN` / `INVALID_SESSION_TOKEN`), `204 No Content` handling, and `ApiClientError` parsing. Includes `deleteDocument()` and `getJob()`.

## Processing Status Polling

In `WorkspaceManager.tsx`:
- Polls `listDocuments(workspaceId)` silently every `3000ms` (`POLL_INTERVAL_MS`) only while at least one document is `pending` or `processing`.
- Bounded to `40` attempts (`MAX_POLL_ATTEMPTS`), then pauses with a status message prompting manual refresh.
- Stops on all-terminal states, silent poll errors, workspace switches, or unmount. Uses request-sequence refs to drop stale responses.

## Validation

```powershell
npm --prefix frontend run typecheck
npm --prefix frontend run lint
npm --prefix frontend run build
```

## Limitations

- **No automated JavaScript/React test runner** is currently configured in `frontend/package.json` (validation relies on `typecheck`, `lint`, and production `build`).
- Document deletion uses browser `window.confirm(...)` rather than a custom modal dialog.
- Real citation-highlighted QA answers depend on Member 1 indexing, retrieval, generation, and verification integration.
