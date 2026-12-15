import json
from pathlib import Path
from typing import Any, AsyncIterator
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse, StreamingResponse

from src.core.interfaces.animation import BaseAnimationCatalog
from src.core.interfaces.mcp import BaseToolProvider
from src.core.services.emotion_policy import AnimationSelector
from src.core.use_cases.agent_use_case import AgentUseCase
from src.di.container import (
    Container,
    get_agent_use_case,
    get_animation_catalog,
    get_container,
    get_tool_provider,
)
from src.presentation.schemas.agent import (
    AgentChatRequest,
    AgentChatResponse,
    AgentConfigResponse,
    AgentToolsResponse,
    EmotionEvaluationSchema,
    MCPServerStatusSchema,
    MCPToolInfoSchema,
    ProviderOptionSchema,
)

router = APIRouter(prefix="/api/agent", tags=["agent"])


def _resolve_use_case(
    http_request: Request,
    provider: str | None,
    default_use_case: AgentUseCase,
    di: Container,
) -> AgentUseCase:
    clean_provider = (provider or "").strip().lower()
    if not clean_provider:
        return default_use_case
    if get_agent_use_case in http_request.app.dependency_overrides:
        return default_use_case
    return di.get_agent_use_case(provider_name=clean_provider)


@router.post("/chat", response_model=AgentChatResponse)
async def run_agent_chat(
    request: AgentChatRequest,
    http_request: Request,
    use_case: AgentUseCase = Depends(get_agent_use_case),
    di: Container = Depends(get_container),
) -> AgentChatResponse:
    try:
        resolved_use_case = _resolve_use_case(
            http_request, request.provider, use_case, di
        )
        response = await resolved_use_case.execute(
            messages=request.messages,
            thread_id=request.thread_id,
            affection_points=request.affection_points,
        )
    except ConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    eval_data = response.emotion_evaluation
    return AgentChatResponse(
        content=response.content,
        model=response.model,
        provider=response.provider,
        thread_id=response.thread_id,
        assistant_mood=response.assistant_mood.value,
        affection_points=response.affection_points,
        relationship_tier=response.relationship_tier.value,
        emotion_evaluation=EmotionEvaluationSchema(
            emotion=eval_data.emotion.value,
            user_emotion=eval_data.user_emotion.value,
            user_attitude=eval_data.user_attitude.value,
            attitude_target=eval_data.attitude_target.value,
            intent=eval_data.intent,
            attitude_confidence=eval_data.attitude_confidence,
            assistant_mood=eval_data.assistant_mood.value,
            emotion_intensity=eval_data.emotion_intensity,
            affection_delta=eval_data.affection_delta,
            positive_streak=eval_data.positive_streak,
            negative_streak=eval_data.negative_streak,
            animation=eval_data.animation,
            facial_expression=eval_data.facial_expression,
            response_style=eval_data.response_style.value,
            probabilities=eval_data.probabilities,
        ),
        metadata=response.metadata,
    )


@router.post("/stream")
async def stream_agent_chat(
    request: AgentChatRequest,
    http_request: Request,
    use_case: AgentUseCase = Depends(get_agent_use_case),
    di: Container = Depends(get_container),
) -> StreamingResponse:
    if not request.thread_id.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="thread_id must not be blank",
        )
    try:
        resolved_use_case = _resolve_use_case(
            http_request, request.provider, use_case, di
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    async def event_generator() -> AsyncIterator[str]:
        try:
            async for event in resolved_use_case.execute_stream(
                messages=request.messages,
                thread_id=request.thread_id,
                affection_points=request.affection_points,
            ):
                payload = json.dumps(event.data, ensure_ascii=False)
                yield f"event: {event.event}\ndata: {payload}\n\n"
        except ValueError as exc:
            error_payload = json.dumps({"message": str(exc)}, ensure_ascii=False)
            yield f"event: error\ndata: {error_payload}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.delete("/threads/{thread_id}")
async def reset_agent_thread(
    thread_id: str,
    use_case: AgentUseCase = Depends(get_agent_use_case),
) -> dict[str, Any]:
    try:
        await use_case.reset_thread(thread_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return {"deleted": True, "thread_id": thread_id}


@router.get("/tools", response_model=AgentToolsResponse)
async def list_agent_tools(
    tool_provider: BaseToolProvider = Depends(get_tool_provider),
) -> AgentToolsResponse:
    overview = tool_provider.get_overview()
    return AgentToolsResponse(
        enabled=overview.enabled,
        builtin_enabled=overview.builtin_enabled,
        tools=[
            MCPToolInfoSchema(
                name=tool.name,
                description=tool.description,
                server=tool.server,
                available=tool.available,
            )
            for tool in overview.tools
        ],
        servers=[
            MCPServerStatusSchema(
                name=srv.name,
                transport=srv.transport,
                connected=srv.connected,
                tool_count=srv.tool_count,
                error=srv.error,
            )
            for srv in overview.servers
        ],
    )


@router.get("/config", response_model=AgentConfigResponse)
async def get_agent_config(
    di: Container = Depends(get_container),
    catalog: BaseAnimationCatalog = Depends(get_animation_catalog),
) -> AgentConfigResponse:
    active_provider = di.config.llm_provider.lower()
    providers = [
        ProviderOptionSchema(
            id="gemini",
            model=di.config.gemini_model,
            configured=bool(di.config.gemini_api_key.strip()),
        ),
        ProviderOptionSchema(
            id="ollama",
            model=di.config.ollama_model,
            configured=bool(di.config.ollama_base_url.strip()),
        ),
    ]
    animations = catalog.list_animations()
    affection_cfg = di.get_affection_config()
    return AgentConfigResponse(
        active_provider=active_provider,
        active_model=di.resolve_llm_model_name(active_provider),
        providers=providers,
        animations=animations,
        default_idle=AnimationSelector.find_idle_animation(animations),
        affection_min=affection_cfg.min_points,
        affection_max=affection_cfg.max_points,
    )


@router.get("/animations/file/{asset_path:path}")
async def get_animation_asset_file(
    asset_path: str,
    catalog: BaseAnimationCatalog = Depends(get_animation_catalog),
) -> FileResponse:
    raw_dir = getattr(catalog, "animations_dir", None)
    if not isinstance(raw_dir, Path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Animation directory is unavailable",
        )
    base_dir = raw_dir.resolve()
    candidate = (base_dir / asset_path).resolve()
    if not candidate.is_relative_to(base_dir) or not candidate.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Animation file not found",
        )
    return FileResponse(candidate)
