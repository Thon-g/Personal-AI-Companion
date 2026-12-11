from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from src.core.use_cases.chat_use_case import ChatUseCase
from src.di.container import Container, get_chat_use_case, get_container
from src.presentation.schemas.chat import ChatRequest, ChatResponse, ProviderStatusResponse

router = APIRouter(prefix="/api/chat", tags=["chat"])


@router.post("/generate", response_model=ChatResponse)
async def generate_chat(
    request: ChatRequest,
    use_case: ChatUseCase = Depends(get_chat_use_case),
) -> ChatResponse:
    try:
        response = await use_case.execute(request.messages)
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

    return ChatResponse(
        content=response.content,
        model=response.model,
        provider=response.provider,
        metadata=response.metadata,
    )


@router.post("/stream")
async def stream_chat(
    request: ChatRequest,
    use_case: ChatUseCase = Depends(get_chat_use_case),
) -> StreamingResponse:
    generator = use_case.execute_stream(request.messages)
    return StreamingResponse(generator, media_type="text/plain; charset=utf-8")


@router.get("/status", response_model=ProviderStatusResponse)
async def get_status(di: Container = Depends(get_container)) -> ProviderStatusResponse:
    provider = di.config.llm_provider
    model_by_provider = {
        "ollama": di.config.ollama_model,
        "gemini": di.config.gemini_model,
    }
    return ProviderStatusResponse(
        provider=provider,
        model=model_by_provider.get(provider, "unknown"),
        status="configured",
    )
