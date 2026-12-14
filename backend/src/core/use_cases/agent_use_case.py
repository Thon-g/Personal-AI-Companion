import logging
from typing import Any, AsyncIterator, Sequence
from src.core.interfaces.agent import BaseAgentService
from src.core.use_cases.chat_session_use_case import ChatSessionUseCase
from src.domain.models.chat import ChatMessage, ChatRole
from src.domain.models.chat_session import ChatMessageMetadata
from src.domain.models.assistant import (
    AffectionPolicyConfig,
    AgentResponse,
    AgentStreamEvent,
    clamp_affection_points,
)

logger = logging.getLogger(__name__)


class AgentUseCase:
    """Application use case orchestrating stateful personal assistant turns."""

    def __init__(
        self,
        agent_service: BaseAgentService,
        affection_config: AffectionPolicyConfig | None = None,
        chat_session_use_case: ChatSessionUseCase | None = None,
    ):
        self._agent_service = agent_service
        self._affection_config = affection_config
        self._chat_session_use_case = chat_session_use_case

    @staticmethod
    def _extract_last_user_text(messages: Sequence[ChatMessage]) -> str:
        for msg in reversed(messages):
            if msg.role == ChatRole.USER and msg.content.strip():
                return msg.content.strip()
        return messages[-1].content.strip() if messages else ""

    def _validate_inputs(
        self,
        messages: Sequence[ChatMessage],
        thread_id: str,
        affection_points: int | None,
    ) -> tuple[str, int | None]:
        if not messages:
            raise ValueError("messages must not be empty")
        normalized_thread_id = thread_id.strip()
        if not normalized_thread_id:
            raise ValueError("thread_id must not be blank")
        resolved_affection = (
            clamp_affection_points(affection_points, self._affection_config)
            if affection_points is not None
            else None
        )
        return normalized_thread_id, resolved_affection

    async def execute(
        self,
        messages: Sequence[ChatMessage],
        thread_id: str = "default",
        affection_points: int | None = None,
        persist_history: bool = True,
    ) -> AgentResponse:
        normalized_thread_id, clamped_affection = self._validate_inputs(
            messages, thread_id, affection_points
        )
        response = await self._agent_service.run(
            messages=messages,
            thread_id=normalized_thread_id,
            affection_points=clamped_affection,
        )
        if persist_history and self._chat_session_use_case is not None:
            user_text = self._extract_last_user_text(messages)
            if user_text and response.content.strip():
                eval_data = response.emotion_evaluation
                tools_used = [
                    str(item)
                    for item in (response.metadata.get("tools_used") or [])
                    if str(item).strip()
                ]
                meta = ChatMessageMetadata(
                    assistant_mood=response.assistant_mood.value,
                    user_emotion=eval_data.user_emotion.value,
                    emotion_intensity=eval_data.emotion_intensity,
                    affection_delta=eval_data.affection_delta,
                    affection_points=response.affection_points,
                    relationship_tier=response.relationship_tier.value,
                    animation=eval_data.animation,
                    tools_used=tools_used,
                    source="text",
                    provider=response.provider,
                    model=response.model,
                )
                try:
                    await self._chat_session_use_case.record_turn(
                        session_id=normalized_thread_id,
                        user_text=user_text,
                        assistant_text=response.content,
                        metadata=meta,
                    )
                except Exception:
                    logger.exception(
                        "Failed to record chat turn for session=%s", normalized_thread_id
                    )
        return response

    async def execute_stream(
        self,
        messages: Sequence[ChatMessage],
        thread_id: str = "default",
        affection_points: int | None = None,
        persist_history: bool = True,
    ) -> AsyncIterator[AgentStreamEvent]:
        normalized_thread_id, clamped_affection = self._validate_inputs(
            messages, thread_id, affection_points
        )
        user_text = self._extract_last_user_text(messages)
        meta_acc: dict[str, Any] = {
            "assistant_mood": "neutral",
            "user_emotion": "neutral",
            "emotion_intensity": 0.5,
            "affection_delta": 0,
            "affection_points": clamped_affection if clamped_affection is not None else 50,
            "relationship_tier": "neutral",
            "animation": "",
            "tool_calls": [],
            "tool_results": [],
        }

        async for event in self._agent_service.stream(
            messages=messages,
            thread_id=normalized_thread_id,
            affection_points=clamped_affection,
        ):
            if event.event == "emotion_update":
                meta_acc["assistant_mood"] = str(
                    event.data.get("assistant_mood", meta_acc["assistant_mood"])
                )
                meta_acc["user_emotion"] = str(
                    event.data.get(
                        "user_emotion",
                        event.data.get("emotion", meta_acc["user_emotion"]),
                    )
                )
                meta_acc["emotion_intensity"] = float(
                    event.data.get("emotion_intensity", meta_acc["emotion_intensity"])
                )
                meta_acc["affection_delta"] = int(
                    event.data.get("affection_delta", meta_acc["affection_delta"])
                )
                meta_acc["affection_points"] = int(
                    event.data.get("affection_points", meta_acc["affection_points"])
                )
                meta_acc["relationship_tier"] = str(
                    event.data.get("relationship_tier", meta_acc["relationship_tier"])
                )
            elif event.event == "play_animation":
                meta_acc["animation"] = str(event.data.get("animation") or "")
            elif event.event == "tool_call":
                calls = event.data.get("tools") or []
                if isinstance(calls, list):
                    meta_acc["tool_calls"].extend(calls)
            elif event.event == "tool_result":
                meta_acc["tool_results"].append(dict(event.data))
            elif (
                event.event == "done"
                and persist_history
                and self._chat_session_use_case is not None
            ):
                assistant_text = str(event.data.get("content") or "").strip()
                if user_text and assistant_text:
                    tools_used = [
                        str(t)
                        for t in (event.data.get("tools_used") or [])
                        if str(t).strip()
                    ]
                    done_meta = ChatMessageMetadata(
                        assistant_mood=str(
                            event.data.get("assistant_mood", meta_acc["assistant_mood"])
                        ),
                        user_emotion=meta_acc["user_emotion"],
                        emotion_intensity=meta_acc["emotion_intensity"],
                        affection_delta=meta_acc["affection_delta"],
                        affection_points=int(
                            event.data.get("affection_points", meta_acc["affection_points"])
                        ),
                        relationship_tier=str(
                            event.data.get(
                                "relationship_tier", meta_acc["relationship_tier"]
                            )
                        ),
                        animation=meta_acc["animation"],
                        tools_used=tools_used,
                        tool_calls=meta_acc["tool_calls"],
                        tool_results=meta_acc["tool_results"],
                        source="text",
                    )
                    try:
                        await self._chat_session_use_case.record_turn(
                            session_id=normalized_thread_id,
                            user_text=user_text,
                            assistant_text=assistant_text,
                            metadata=done_meta,
                        )
                    except Exception:
                        logger.exception(
                            "Failed to record streamed turn for session=%s",
                            normalized_thread_id,
                        )
            yield event

    async def reset_thread(self, thread_id: str) -> None:
        normalized_thread_id = thread_id.strip()
        if not normalized_thread_id:
            raise ValueError("thread_id must not be blank")
        await self._agent_service.reset_thread(normalized_thread_id)
        if self._chat_session_use_case is not None:
            await self._chat_session_use_case.delete_session(
                normalized_thread_id,
                delete_graph_state=False,
            )
