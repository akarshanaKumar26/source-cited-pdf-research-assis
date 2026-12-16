"""Lightweight background job abstraction compatible with native Windows execution.

Redis and Celery remain deferred until asynchronous workload requirements justify them.
"""

from collections.abc import Awaitable, Callable
from typing import Protocol

from backend.app.schemas.contracts import ProcessingJob


class BackgroundJobRunner(Protocol):
    """Minimal job submission and status interface for local and hosted workers."""

    runner_name: str

    async def enqueue(
        self,
        job: ProcessingJob,
        task: Callable[[], Awaitable[ProcessingJob]],
    ) -> ProcessingJob:
        """Schedule or execute a background processing task."""
        ...

    async def get_status(self, workspace_id: str, job_id: str) -> ProcessingJob | None:
        """Return the latest status for a submitted ProcessingJob."""
        ...
