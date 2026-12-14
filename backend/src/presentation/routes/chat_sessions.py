from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.core.use_cases.chat_session_use_case import ChatSessionUseCase
from src.di.container import get_chat_session_use_case
from src.domain.models.chat_session import ChatSessionStatus, ChatSessionSummary
from src.presentation.schemas.chat_session import (
    ChatMessageMetadataSchema,
    ChatSessionSummaryResponse,
    CreateChatSessionRequest,
    MigrateGuestMessagesRequest,
    PaginatedChatMessagesResponse,
    StoredChatMessageResponse,
    UpdateChatSessionRequest,
)

router = APIRouter(prefix="/api/chat/sessions", tags=["chat-sessions"])


def _to_session_response(session: ChatSessionSummary) -> ChatSessionSummaryResponse:
    return ChatSessionSummaryResponse(
        session_id=session.session_id,
        profile_id=session.profile_id,
        title=session.title,
        status=session.status,
        last_mood=session.last_mood,
        affection_points=session.affection_points,
        message_count=session.message_count,
        created_at=session.created_at,
        updated_at=session.updated_at,
    )


@router.get("", response_model=list[ChatSessionSummaryResponse])
async def list_chat_sessions(
    session_status: ChatSessionStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    use_case: ChatSessionUseCase = Depends(get_chat_session_use_case),
) -> list[ChatSessionSummaryResponse]:
    sessions = await use_case.list_sessions(
        status=session_status,
        limit=limit,
        offset=offset,
    )
    return [_to_session_response(item) for item in sessions]


@router.post(
    "",
    response_model=ChatSessionSummaryResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_chat_session(
    request: CreateChatSessionRequest | None = None,
    use_case: ChatSessionUseCase = Depends(get_chat_session_use_case),
) -> ChatSessionSummaryResponse:
    created = await use_case.create_session(title=request.title if request else None)
    return _to_session_response(created)


@router.post(
    "/migrate",
    response_model=ChatSessionSummaryResponse,
    status_code=status.HTTP_201_CREATED,
)
async def migrate_guest_messages(
    request: MigrateGuestMessagesRequest,
    use_case: ChatSessionUseCase = Depends(get_chat_session_use_case),
) -> ChatSessionSummaryResponse:
    try:
        session, _saved = await use_case.migrate_guest_messages(
            [(item.sender_type, item.content) for item in request.messages],
            title=request.title,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return _to_session_response(session)


@router.patch("/{session_id}", response_model=ChatSessionSummaryResponse)
async def update_chat_session(
    session_id: str,
    request: UpdateChatSessionRequest,
    use_case: ChatSessionUseCase = Depends(get_chat_session_use_case),
) -> ChatSessionSummaryResponse:
    try:
        updated = await use_case.update_session(
            session_id,
            title=request.title,
            status=request.status,
        )
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return _to_session_response(updated)


@router.get("/{session_id}/messages", response_model=PaginatedChatMessagesResponse)
async def get_chat_session_messages(
    session_id: str,
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=30, ge=1, le=200),
    use_case: ChatSessionUseCase = Depends(get_chat_session_use_case),
) -> PaginatedChatMessagesResponse:
    try:
        paginated = await use_case.get_history(
            session_id,
            page=page,
            limit=limit,
        )
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return PaginatedChatMessagesResponse(
        session_id=paginated.session_id,
        messages=[
            StoredChatMessageResponse(
                id=msg.id,
                session_id=msg.session_id,
                sender_type=msg.sender_type,
                content=msg.content,
                metadata=ChatMessageMetadataSchema.model_validate(
                    msg.metadata.model_dump()
                ),
                created_at=msg.created_at,
            )
            for msg in paginated.messages
        ],
        page=paginated.page,
        limit=paginated.limit,
        total_count=paginated.total_count,
        has_more=paginated.has_more,
    )


@router.delete("/{session_id}")
async def delete_chat_session(
    session_id: str,
    use_case: ChatSessionUseCase = Depends(get_chat_session_use_case),
) -> dict[str, object]:
    try:
        deleted = await use_case.delete_session(session_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return {"deleted": deleted, "session_id": session_id}
