from typing import Callable
from src.agent.graph import LangGraphAgentService
from src.config.settings import BACKEND_DIR, Settings, settings
from src.core.interfaces.agent import BaseAgentService
from src.core.interfaces.animation import BaseAnimationCatalog
from src.core.interfaces.chat_session import (
    BaseChatMessageRepository,
    BaseChatSessionRepository,
)
from src.core.interfaces.embeddings import BaseEmbeddingService
from src.core.interfaces.judge import BaseJudgeService
from src.core.interfaces.llm import BaseLLMService
from src.core.interfaces.mcp import BaseToolProvider, BaseToolRouter
from src.core.interfaces.memory import (
    BaseCheckpointerProvider,
    BaseDocumentExtractor,
    BaseKnowledgeRepository,
    BaseMemoryRepository,
)
from src.domain.models.assistant import AffectionPolicyConfig
from src.core.interfaces.speech import (
    BaseSTTService,
    BaseTTSService,
    BaseVADService,
    BaseVoiceReferenceCatalog,
)
from src.core.services.emotion_policy import AnimationSelector, EmotionPolicy
from src.core.use_cases.agent_use_case import AgentUseCase
from src.core.use_cases.chat_session_use_case import ChatSessionUseCase
from src.core.use_cases.chat_use_case import ChatUseCase
from src.core.use_cases.knowledge_use_case import KnowledgeUseCase
from src.infrastructure.assets.document_text_extractor import DocumentTextExtractor
from src.infrastructure.assets.folder_animation_catalog import FolderAnimationCatalog
from src.infrastructure.db.postgres_chat_session_repository import (
    InMemoryChatSessionRepository,
    PostgresChatSessionRepository,
)
from src.infrastructure.db.postgres_checkpointer import (
    InMemoryCheckpointerProvider,
    PostgresCheckpointerProvider,
)
from src.infrastructure.db.postgres_manager import PostgresDatabaseManager
from src.infrastructure.embeddings.ollama_embedding_service import OllamaEmbeddingService
from src.infrastructure.judge.laya_judge_service import LayaJudgeService
from src.infrastructure.llm.gemini_service import GeminiService
from src.infrastructure.llm.ollama_service import OllamaService
from src.infrastructure.mcp.mcp_manager import MCPToolManager
from src.infrastructure.mcp.tool_router import LayaToolRouter
from src.infrastructure.mcp.tools_server import create_builtin_mcp_server
from src.infrastructure.realtime.webrtc_voice_manager import WebRTCVoiceManager
from src.infrastructure.speech.edge_tts_service import EdgeTTSService
from src.infrastructure.speech.faster_whisper_service import FasterWhisperService
from src.infrastructure.speech.folder_voice_reference_catalog import (
    FolderVoiceReferenceCatalog,
)
from src.infrastructure.speech.qwen3_asr_service import Qwen3ASRService
from src.infrastructure.speech.silero_vad_service import SileroVADService
from src.infrastructure.speech.vieneu_tts_service import VieNeuTTSService
from src.infrastructure.vector_store.pgvector_knowledge_repository import (
    PgVectorKnowledgeRepository,
)
from src.infrastructure.vector_store.pgvector_memory_repository import (
    PgVectorMemoryRepository,
)


class Container:
    """Dependency injection container managing service instances."""

    def __init__(self, config: Settings = settings):
        self._config = config
        self._services: dict[str, BaseLLMService] = {}
        self._factories: dict[str, Callable[[], BaseLLMService]] = {
            "ollama": self._create_ollama_service,
            "gemini": self._create_gemini_service,
        }
        self._judge_services: dict[str, BaseJudgeService] = {}
        self._judge_factories: dict[str, Callable[[], BaseJudgeService]] = {
            "laya": self._create_laya_judge_service,
        }
        self._embedding_services: dict[str, BaseEmbeddingService] = {}
        self._embedding_factories: dict[str, Callable[[], BaseEmbeddingService]] = {
            "ollama": self._create_ollama_embedding_service,
        }
        self._animation_catalog: BaseAnimationCatalog | None = None
        self._affection_config: AffectionPolicyConfig | None = None
        self._emotion_policy: EmotionPolicy | None = None
        self._document_extractor: BaseDocumentExtractor | None = None
        self._db_manager: PostgresDatabaseManager | None = None
        self._checkpointer_provider: BaseCheckpointerProvider | None = None
        self._memory_repository: BaseMemoryRepository | None = None
        self._knowledge_repository: BaseKnowledgeRepository | None = None
        self._tool_provider: BaseToolProvider | None = None
        self._tool_router: BaseToolRouter | None = None
        self._agent_services: dict[str, BaseAgentService] = {}
        self._stt_services: dict[str, BaseSTTService] = {}
        self._stt_factories: dict[str, Callable[[], BaseSTTService]] = {
            "qwen3_asr": self._create_qwen3_asr_service,
            "faster_whisper": self._create_faster_whisper_service,
        }
        self._tts_services: dict[str, BaseTTSService] = {}
        self._tts_factories: dict[str, Callable[[], BaseTTSService]] = {
            "vieneu": self._create_vieneu_tts_service,
            "edge_tts": self._create_edge_tts_service,
        }
        self._voice_reference_catalog: BaseVoiceReferenceCatalog | None = None
        self._chat_session_repository: (
            PostgresChatSessionRepository | InMemoryChatSessionRepository | None
        ) = None
        self._chat_session_use_case: ChatSessionUseCase | None = None
        self._voice_manager: WebRTCVoiceManager | None = None

    @property
    def config(self) -> Settings:
        return self._config

    def _create_ollama_service(self) -> BaseLLMService:
        return OllamaService(
            base_url=self._config.ollama_base_url,
            model_name=self._config.ollama_model,
            temperature=self._config.ollama_temperature,
        )

    def _create_gemini_service(self) -> BaseLLMService:
        return GeminiService(
            api_key=self._config.gemini_api_key,
            model_name=self._config.gemini_model,
            temperature=self._config.gemini_temperature,
        )

    def get_affection_config(self) -> AffectionPolicyConfig:
        if self._affection_config is None:
            self._affection_config = AffectionPolicyConfig(
                min_points=self._config.affection_min,
                max_points=self._config.affection_max,
                initial_points=self._config.affection_initial,
                tier_cold_max=self._config.affection_tier_cold_max,
                tier_neutral_max=self._config.affection_tier_neutral_max,
                tier_warm_max=self._config.affection_tier_warm_max,
                attitude_confidence_threshold=self._config.affection_attitude_confidence_threshold,
                friendly_delta=self._config.affection_friendly_delta,
                warm_delta=self._config.affection_warm_delta,
                rude_delta=self._config.affection_rude_delta,
                hostile_delta=self._config.affection_hostile_delta,
                positive_streak_step=self._config.affection_positive_streak_step,
                positive_streak_bonus=self._config.affection_positive_streak_bonus,
                positive_streak_max_delta=self._config.affection_positive_streak_max_delta,
                negative_streak_step=self._config.affection_negative_streak_step,
                negative_streak_bonus=self._config.affection_negative_streak_bonus,
                negative_streak_max_delta=self._config.affection_negative_streak_max_delta,
                negative_streak_decay=self._config.affection_negative_streak_decay,
                neutral_resets_streak=self._config.affection_neutral_resets_streak,
            )
        return self._affection_config

    def _create_laya_judge_service(self) -> BaseJudgeService:
        return LayaJudgeService(
            model_id_or_path=self._config.laya_model,
            subfolder=self._config.laya_subfolder,
            device=self._config.laya_device,
            affection_config=self.get_affection_config(),
        )

    def _create_ollama_embedding_service(self) -> BaseEmbeddingService:
        return OllamaEmbeddingService(
            base_url=self._config.ollama_base_url,
            model_name=self._config.embedding_model,
        )

    def _create_qwen3_asr_service(self) -> BaseSTTService:
        return Qwen3ASRService(
            model_id_or_path=self._config.stt_model,
            device=self._config.stt_device,
            default_language=self._config.stt_language,
            max_new_tokens=self._config.stt_max_new_tokens,
        )

    def _create_faster_whisper_service(self) -> BaseSTTService:
        return FasterWhisperService(
            model_size_or_path=self._config.whisper_model,
            device=self._config.stt_device,
            compute_type=self._config.whisper_compute_type,
            default_language=self._config.stt_language,
        )

    def _create_vieneu_tts_service(self) -> BaseTTSService:
        return VieNeuTTSService(
            mode=self._config.vieneu_mode,
            backbone_repo=self._config.vieneu_backbone_repo,
            device=self._config.vieneu_device,
            backend=self._config.vieneu_backend,
            preset_voice=self._config.vieneu_preset_voice,
            streaming=self._config.vieneu_streaming,
        )

    def _create_edge_tts_service(self) -> BaseTTSService:
        return EdgeTTSService(voice=self._config.edge_tts_voice)

    def resolve_llm_model_name(self, provider_name: str | None = None) -> str:
        provider = (provider_name or self._config.llm_provider).lower()
        model_by_provider = {
            "ollama": self._config.ollama_model,
            "gemini": self._config.gemini_model,
        }
        return model_by_provider.get(provider, "unknown")

    def get_llm_service(self, provider_name: str | None = None) -> BaseLLMService:
        provider = (provider_name or self._config.llm_provider).lower()
        if provider in self._services:
            return self._services[provider]

        factory = self._factories.get(provider)
        if factory is None:
            raise ValueError(f"Unsupported LLM provider: {provider}")

        service = factory()
        self._services[provider] = service
        return service

    def get_judge_service(self, provider_name: str | None = None) -> BaseJudgeService:
        provider = (provider_name or self._config.judge_provider).lower()
        if provider in self._judge_services:
            return self._judge_services[provider]

        factory = self._judge_factories.get(provider)
        if factory is None:
            raise ValueError(f"Unsupported Judge provider: {provider}")

        service = factory()
        self._judge_services[provider] = service
        return service

    def get_animation_catalog(self) -> BaseAnimationCatalog:
        if self._animation_catalog is None:
            self._animation_catalog = FolderAnimationCatalog(
                animations_dir=self._config.animations_dir,
                base_dir=BACKEND_DIR,
            )
        return self._animation_catalog

    def get_emotion_policy(self) -> EmotionPolicy:
        if self._emotion_policy is None:
            selector = AnimationSelector(
                intensity_threshold=self._config.animation_intensity_threshold,
                cooldown_turns=self._config.animation_cooldown_turns,
            )
            self._emotion_policy = EmotionPolicy(
                animation_selector=selector,
                affection_config=self.get_affection_config(),
            )
        return self._emotion_policy

    def get_document_extractor(self) -> BaseDocumentExtractor:
        if self._document_extractor is None:
            self._document_extractor = DocumentTextExtractor()
        return self._document_extractor

    def get_db_manager(self) -> PostgresDatabaseManager:
        if self._db_manager is None:
            self._db_manager = PostgresDatabaseManager(
                dsn=self._config.database_url,
                embedding_dim=self._config.embedding_dim,
                min_size=self._config.db_pool_min_size,
                max_size=self._config.db_pool_max_size,
            )
        return self._db_manager

    def get_checkpointer_provider(self) -> BaseCheckpointerProvider:
        if self._checkpointer_provider is None:
            if self._config.checkpointer_provider == "postgres":
                self._checkpointer_provider = PostgresCheckpointerProvider(
                    db_manager=self.get_db_manager()
                )
            else:
                self._checkpointer_provider = InMemoryCheckpointerProvider()
        return self._checkpointer_provider

    def get_embedding_service(
        self, provider_name: str | None = None
    ) -> BaseEmbeddingService:
        provider = (provider_name or self._config.embedding_provider).lower()
        if provider in self._embedding_services:
            return self._embedding_services[provider]

        factory = self._embedding_factories.get(provider)
        if factory is None:
            raise ValueError(f"Unsupported embedding provider: {provider}")

        service = factory()
        self._embedding_services[provider] = service
        return service

    def get_memory_repository(self) -> BaseMemoryRepository:
        if self._memory_repository is None:
            self._memory_repository = PgVectorMemoryRepository(
                db_manager=self.get_db_manager()
            )
        return self._memory_repository

    def get_knowledge_repository(self) -> BaseKnowledgeRepository:
        if self._knowledge_repository is None:
            self._knowledge_repository = PgVectorKnowledgeRepository(
                db_manager=self.get_db_manager()
            )
        return self._knowledge_repository

    def get_tool_provider(self) -> BaseToolProvider:
        if self._tool_provider is None:
            knowledge_uc = (
                self.get_knowledge_use_case() if self._config.memory_enabled else None
            )
            self._tool_provider = MCPToolManager(
                enabled=self._config.mcp_enabled,
                builtin_enabled=self._config.mcp_builtin_enabled,
                builtin_server_factory=lambda: create_builtin_mcp_server(
                    knowledge_use_case=knowledge_uc
                ),
                servers_json=self._config.mcp_servers_json,
                tool_name_prefix=self._config.mcp_tool_name_prefix,
                allowed_tools=self._config.mcp_allowed_tools,
                blocked_tools=self._config.mcp_blocked_tools,
                max_result_chars=self._config.mcp_max_result_chars,
            )
        return self._tool_provider

    def get_tool_router(self, judge_provider: str | None = None) -> BaseToolRouter:
        if self._tool_router is None:
            self._tool_router = LayaToolRouter(
                judge_service=self.get_judge_service(judge_provider),
                max_active_tools=self._config.mcp_max_active_tools,
                enabled=self._config.mcp_tool_routing_enabled,
            )
        return self._tool_router

    def get_voice_reference_catalog(self) -> BaseVoiceReferenceCatalog:
        if self._voice_reference_catalog is None:
            self._voice_reference_catalog = FolderVoiceReferenceCatalog(
                voice_refs_dir=self._config.voice_refs_dir,
                base_dir=BACKEND_DIR,
            )
        return self._voice_reference_catalog

    def get_stt_service(self, provider_name: str | None = None) -> BaseSTTService:
        provider = (provider_name or self._config.stt_provider).lower()
        if provider in self._stt_services:
            return self._stt_services[provider]
        factory = self._stt_factories.get(provider)
        if factory is None:
            raise ValueError(f"Unsupported STT provider: {provider}")
        service = factory()
        self._stt_services[provider] = service
        return service

    def get_tts_service(self, provider_name: str | None = None) -> BaseTTSService:
        provider = (provider_name or self._config.tts_provider).lower()
        if provider in self._tts_services:
            return self._tts_services[provider]
        factory = self._tts_factories.get(provider)
        if factory is None:
            raise ValueError(f"Unsupported TTS provider: {provider}")
        service = factory()
        self._tts_services[provider] = service
        return service

    def create_vad_service(self) -> BaseVADService:
        return SileroVADService()

    def get_chat_session_repository(
        self,
    ) -> BaseChatSessionRepository | BaseChatMessageRepository:
        if self._chat_session_repository is None:
            if (
                self._config.checkpointer_provider == "postgres"
                or self._config.memory_enabled
            ):
                self._chat_session_repository = PostgresChatSessionRepository(
                    db_manager=self.get_db_manager()
                )
            else:
                self._chat_session_repository = InMemoryChatSessionRepository()
        return self._chat_session_repository

    async def _reset_thread_state(self, thread_id: str) -> None:
        saver = self.get_checkpointer_provider().get_saver()
        if saver is not None and hasattr(saver, "adelete_thread"):
            await saver.adelete_thread(thread_id)
        if self._config.memory_enabled:
            await self.get_memory_repository().delete_memories_by_thread(thread_id)

    def get_chat_session_use_case(self) -> ChatSessionUseCase:
        if self._chat_session_use_case is None:
            repo = self.get_chat_session_repository()
            assert isinstance(repo, BaseChatSessionRepository)
            assert isinstance(repo, BaseChatMessageRepository)
            self._chat_session_use_case = ChatSessionUseCase(
                session_repository=repo,
                message_repository=repo,
                reset_thread_fn=self._reset_thread_state,
                initial_affection_points=self._config.affection_initial,
            )
        return self._chat_session_use_case

    def get_voice_manager(self) -> WebRTCVoiceManager:
        if self._voice_manager is None:
            self._voice_manager = WebRTCVoiceManager(
                agent_factory=lambda provider_name: self.get_agent_use_case(
                    provider_name=provider_name
                ),
                stt_service=self.get_stt_service(),
                tts_service=self.get_tts_service(),
                vad_factory=self.create_vad_service,
                voice_catalog=self.get_voice_reference_catalog(),
                stun_url=self._config.webrtc_stun_url,
                vad_threshold=self._config.vad_threshold,
                vad_min_silence_ms=self._config.vad_min_silence_ms,
                vad_speech_pad_ms=self._config.vad_speech_pad_ms,
                vad_min_speech_ms=self._config.vad_min_speech_ms,
                vad_barge_in_frames=self._config.vad_barge_in_frames,
                stt_streaming=self._config.stt_streaming,
                stt_partial_interval_ms=self._config.stt_partial_interval_ms,
                tts_first_clause_chars=self._config.tts_first_clause_chars,
                tts_min_sentence_chars=self._config.tts_min_sentence_chars,
                tts_prebuffer_ms=self._config.tts_prebuffer_ms,
                chat_session_use_case=self.get_chat_session_use_case(),
            )
        return self._voice_manager

    async def initialize_resources(self) -> None:
        if self._config.checkpointer_provider == "postgres" or self._config.memory_enabled:
            await self.get_checkpointer_provider().setup()
        if self._config.laya_preload:
            await self.get_judge_service().warmup()
        if self._config.mcp_enabled:
            await self.get_tool_provider().setup()
        if self._config.voice_enabled and self._config.voice_preload:
            await self.get_stt_service().warmup()
            await self.get_tts_service().warmup()
            await self.create_vad_service().warmup()

    async def shutdown_resources(self) -> None:
        if self._voice_manager is not None:
            await self._voice_manager.close_all()
        for stt_service in self._stt_services.values():
            await stt_service.close()
        for tts_service in self._tts_services.values():
            await tts_service.close()
        if self._tool_provider is not None:
            await self._tool_provider.close()
        if self._checkpointer_provider is not None:
            await self._checkpointer_provider.close()
        elif self._db_manager is not None:
            await self._db_manager.close()

    def get_agent_service(
        self,
        provider_name: str | None = None,
        judge_provider: str | None = None,
    ) -> BaseAgentService:
        llm_provider = (provider_name or self._config.llm_provider).lower()
        judge_key = (judge_provider or self._config.judge_provider).lower()
        cache_key = f"{llm_provider}:{judge_key}"
        if cache_key in self._agent_services:
            return self._agent_services[cache_key]

        embedding_service = (
            self.get_embedding_service() if self._config.memory_enabled else None
        )
        memory_repository = (
            self.get_memory_repository() if self._config.memory_enabled else None
        )
        knowledge_repository = (
            self.get_knowledge_repository() if self._config.memory_enabled else None
        )
        tool_provider = (
            self.get_tool_provider() if self._config.mcp_enabled else None
        )
        tool_router = (
            self.get_tool_router(judge_key)
            if self._config.mcp_enabled and self._config.mcp_tool_routing_enabled
            else None
        )

        service = LangGraphAgentService(
            judge_service=self.get_judge_service(judge_key),
            llm_service=self.get_llm_service(llm_provider),
            animation_catalog=self.get_animation_catalog(),
            emotion_policy=self.get_emotion_policy(),
            checkpointer=self.get_checkpointer_provider().get_saver(),
            embedding_service=embedding_service,
            memory_repository=memory_repository,
            knowledge_repository=knowledge_repository,
            memory_enabled=self._config.memory_enabled,
            memory_top_k=self._config.memory_top_k,
            knowledge_top_k=self._config.knowledge_top_k,
            summarize_threshold=self._config.summarize_message_threshold,
            tool_provider=tool_provider,
            tool_router=tool_router,
            max_tool_iterations=self._config.mcp_max_tool_iterations,
            provider_name=llm_provider,
            model_name=self.resolve_llm_model_name(llm_provider),
            affection_config=self.get_affection_config(),
        )
        self._agent_services[cache_key] = service
        return service

    def get_chat_use_case(self, provider_name: str | None = None) -> ChatUseCase:
        return ChatUseCase(llm_service=self.get_llm_service(provider_name))

    def get_agent_use_case(
        self,
        provider_name: str | None = None,
        judge_provider: str | None = None,
    ) -> AgentUseCase:
        return AgentUseCase(
            agent_service=self.get_agent_service(
                provider_name=provider_name,
                judge_provider=judge_provider,
            ),
            affection_config=self.get_affection_config(),
            chat_session_use_case=self.get_chat_session_use_case(),
        )

    def get_knowledge_use_case(self) -> KnowledgeUseCase:
        return KnowledgeUseCase(
            embedding_service=self.get_embedding_service(),
            knowledge_repository=self.get_knowledge_repository(),
            document_extractor=self.get_document_extractor(),
            chunk_size=self._config.knowledge_chunk_size,
            chunk_overlap=self._config.knowledge_chunk_overlap,
            default_top_k=self._config.knowledge_top_k,
        )


container = Container()


def get_container() -> Container:
    return container


def get_llm_service() -> BaseLLMService:
    return container.get_llm_service()


def get_judge_service() -> BaseJudgeService:
    return container.get_judge_service()


def get_animation_catalog() -> BaseAnimationCatalog:
    return container.get_animation_catalog()


def get_chat_use_case() -> ChatUseCase:
    return container.get_chat_use_case()


def get_agent_use_case() -> AgentUseCase:
    return container.get_agent_use_case()


def get_knowledge_use_case() -> KnowledgeUseCase:
    return container.get_knowledge_use_case()


def get_tool_provider() -> BaseToolProvider:
    return container.get_tool_provider()


def get_voice_reference_catalog() -> BaseVoiceReferenceCatalog:
    return container.get_voice_reference_catalog()


def get_voice_manager() -> WebRTCVoiceManager:
    return container.get_voice_manager()


def get_chat_session_use_case() -> ChatSessionUseCase:
    return container.get_chat_session_use_case()
