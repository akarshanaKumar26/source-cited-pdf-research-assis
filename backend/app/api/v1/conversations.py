"""Version 1 workspace-scoped conversation and question submission endpoints (P2-D-2)."""

import secrets
from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response, status

from backend.app.core.dependencies import (
    get_conversation_service,
    get_intelligence_adapter,
    require_local_session,
)
from backend.app.core.errors import ProviderUnavailableError
from backend.app.schemas.contracts import QuestionRequest
from backend.app.schemas.conversation import (
    ConversationCreateRequest,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationMessageCreateRequest,
    ConversationQuestionSubmitRequest,
    ConversationQuestionSubmitResponse,
    ConversationSummary,
)
from backend.app.services.conversation_service import SQLiteConversationService
from backend.app.services.intelligence_boundary import IntelligenceAdapter

router = APIRouter(
    prefix="/workspaces/{workspace_id}/conversations",
    tags=["conversations"],
    dependencies=[Depends(require_local_session)],
)


@router.post(
    "",
    response_model=ConversationSummary,
    status_code=status.HTTP_201_CREATED,
    summary="Create a workspace-scoped research conversation",
)
async def create_conversation(
    workspace_id: str,
    payload: ConversationCreateRequest,
    service: Annotated[SQLiteConversationService, Depends(get_conversation_service)],
) -> ConversationSummary:
    """Create a conversation inside an authorized local_private workspace."""
    return service.create_conversation(workspace_id, payload)


@router.get(
    "",
    response_model=ConversationListResponse,
    summary="List conversations in a workspace",
)
async def list_conversations(
    workspace_id: str,
    service: Annotated[SQLiteConversationService, Depends(get_conversation_service)],
) -> ConversationListResponse:
    """List conversations belonging to an authorized local_private workspace."""
    items = service.list_conversations(workspace_id)
    return ConversationListResponse(conversations=items, total=len(items))


@router.get(
    "/{conversation_id}",
    response_model=ConversationDetailResponse,
    summary="Retrieve a conversation with ordered messages",
)
async def get_conversation(
    workspace_id: str,
    conversation_id: str,
    service: Annotated[SQLiteConversationService, Depends(get_conversation_service)],
) -> ConversationDetailResponse:
    """Retrieve conversation metadata and chronologically ordered messages."""
    return service.get_conversation(workspace_id, conversation_id)


@router.delete(
    "/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a conversation and its messages",
)
async def delete_conversation(
    workspace_id: str,
    conversation_id: str,
    service: Annotated[SQLiteConversationService, Depends(get_conversation_service)],
) -> Response:
    """Delete a workspace-scoped conversation and cascade-delete its messages."""
    service.delete_conversation(workspace_id, conversation_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/{conversation_id}/messages",
    response_model=ConversationQuestionSubmitResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit a user question message to a conversation",
)
async def submit_conversation_message(
    workspace_id: str,
    conversation_id: str,
    payload: ConversationQuestionSubmitRequest,
    request: Request,
    service: Annotated[SQLiteConversationService, Depends(get_conversation_service)],
    adapter: Annotated[IntelligenceAdapter, Depends(get_intelligence_adapter)],
) -> ConversationQuestionSubmitResponse:
    """Persist a user question and report honest QA availability without fake answers."""
    user_message = service.add_message(
        workspace_id,
        conversation_id,
        ConversationMessageCreateRequest(role="user", content=payload.content),
    )
    question_request = QuestionRequest(
        query_id=f"q_{secrets.token_hex(12)}",
        workspace_id=workspace_id,
        privacy_mode="local_private",
        question_text=user_message.content,
    )
    try:
        answer = await adapter.answer_question(question_request)
    except ProviderUnavailableError as exc:
        return ConversationQuestionSubmitResponse(
            user_message=user_message,
            assistant_message=None,
            qa_available=False,
            qa_error=exc.to_error_response(request_id=request.headers.get("X-Request-ID")),
        )

    assistant_content = (
        answer.answer_text
        or answer.abstention_detail
        or "Abstained due to insufficient verified evidence."
    )
    assistant_message = service.add_message(
        workspace_id,
        conversation_id,
        ConversationMessageCreateRequest(
            role="assistant",
            content=assistant_content,
            answer_payload=answer,
        ),
    )
    return ConversationQuestionSubmitResponse(
        user_message=user_message,
        assistant_message=assistant_message,
        qa_available=True,
        qa_error=None,
    )
