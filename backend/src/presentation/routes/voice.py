from fastapi import APIRouter, Depends, HTTPException, status

from src.core.interfaces.speech import BaseVoiceReferenceCatalog
from src.di.container import (
    Container,
    get_container,
    get_voice_manager,
    get_voice_reference_catalog,
)
from src.domain.models.speech import VoiceSessionConfig
from src.infrastructure.realtime.webrtc_voice_manager import WebRTCVoiceManager
from src.presentation.schemas.voice import (
    VoiceOfferRequest,
    VoiceOfferResponse,
    VoiceReferenceSchema,
    VoiceStatusResponse,
)

router = APIRouter(prefix="/api/voice", tags=["voice"])


@router.get("/status", response_model=VoiceStatusResponse)
async def get_voice_status(
    di: Container = Depends(get_container),
    catalog: BaseVoiceReferenceCatalog = Depends(get_voice_reference_catalog),
) -> VoiceStatusResponse:
    cfg = di.config
    manager = di.get_voice_manager() if cfg.voice_enabled else None
    stt_model = (
        cfg.stt_model
        if cfg.stt_provider.lower() == "qwen3_asr"
        else cfg.whisper_model
    )
    return VoiceStatusResponse(
        enabled=cfg.voice_enabled,
        stt_provider=cfg.stt_provider,
        stt_model=stt_model,
        tts_provider=cfg.tts_provider,
        voice_reference_count=len(catalog.list_references()),
        active_sessions=manager.active_session_count if manager else 0,
    )


@router.get("/references", response_model=list[VoiceReferenceSchema])
async def list_voice_references(
    catalog: BaseVoiceReferenceCatalog = Depends(get_voice_reference_catalog),
) -> list[VoiceReferenceSchema]:
    return [
        VoiceReferenceSchema(
            voice_id=ref.voice_id,
            mood=ref.mood,
            relationship_tier=ref.relationship_tier,
            transcript=ref.transcript,
            audio_path=ref.audio_path,
        )
        for ref in catalog.list_references()
    ]


@router.post("/offer", response_model=VoiceOfferResponse)
async def create_webrtc_offer(
    request: VoiceOfferRequest,
    di: Container = Depends(get_container),
    voice_manager: WebRTCVoiceManager = Depends(get_voice_manager),
) -> VoiceOfferResponse:
    if not di.config.voice_enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Voice pipeline is disabled",
        )
    try:
        session_cfg = VoiceSessionConfig(
            thread_id=request.thread_id.strip() or "default",
            provider=(request.provider or "").strip().lower() or None,
            affection_points=request.affection_points,
            tts_enabled=request.tts_enabled,
            barge_in_enabled=request.barge_in_enabled,
            language=(request.language or "").strip() or None,
        )
        session_id, answer_sdp, answer_type = await voice_manager.handle_offer(
            sdp=request.sdp,
            sdp_type=request.type,
            session_id=request.session_id,
            session_config=session_cfg,
        )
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

    return VoiceOfferResponse(
        session_id=session_id,
        sdp=answer_sdp,
        type=answer_type,
    )


@router.delete("/sessions/{session_id}")
async def close_webrtc_session(
    session_id: str,
    voice_manager: WebRTCVoiceManager = Depends(get_voice_manager),
) -> dict[str, object]:
    closed = await voice_manager.close_session(session_id)
    return {"closed": closed, "session_id": session_id}
