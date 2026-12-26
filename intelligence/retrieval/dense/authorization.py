"""Explicit application-resolved authorization scope for dense retrieval (TD-01)."""

from pydantic import BaseModel, ConfigDict, Field


class RetrievalAuthorizationScope(BaseModel):
    """Trusted authorization context constructed by the application layer.

    Rules:
    - Missing scope (None) must fail closed.
    - Empty authorized_document_ids (frozenset()) returns no evidence.
    - Client-supplied document_ids may only narrow (intersect), never expand, scope.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    workspace_id: str = Field(min_length=1)
    authorized_document_ids: frozenset[str]
    expected_document_versions: dict[str, int] = Field(default_factory=dict)

    def narrow_document_ids(self, requested_document_ids: list[str] | None) -> frozenset[str]:
        """Intersect optional client-requested IDs with authorized_document_ids."""
        if requested_document_ids is None:
            return self.authorized_document_ids
        requested = {doc_id for doc_id in requested_document_ids if doc_id}
        return self.authorized_document_ids.intersection(requested)

    def is_chunk_authorized(
        self,
        workspace_id: str,
        document_id: str,
        document_version: int,
        allowed_doc_ids: frozenset[str],
    ) -> bool:
        """Return True iff workspace, document_id, and document_version are authorized."""
        if workspace_id != self.workspace_id:
            return False
        if document_id not in allowed_doc_ids:
            return False
        expected_ver = self.expected_document_versions.get(document_id)
        return expected_ver is None or document_version == expected_ver
