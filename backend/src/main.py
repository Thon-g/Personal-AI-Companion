from contextlib import asynccontextmanager
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.config.settings import settings
from src.di.container import container
from src.presentation.routes.agent import router as agent_router
from src.presentation.routes.chat import router as chat_router
from src.presentation.routes.chat_sessions import router as chat_sessions_router
from src.presentation.routes.knowledge import router as knowledge_router
from src.presentation.routes.voice import router as voice_router


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await container.initialize_resources()
    try:
        yield
    finally:
        await container.shutdown_resources()


class ApplicationFactory:
    """Factory creating and configuring the FastAPI application instance."""

    @staticmethod
    def create_app() -> FastAPI:
        app = FastAPI(
            title="Personal Assistant Backend",
            version="1.0.0",
            debug=settings.debug,
            lifespan=lifespan,
        )

        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        app.include_router(chat_router)
        app.include_router(chat_sessions_router)
        app.include_router(agent_router)
        app.include_router(knowledge_router)
        app.include_router(voice_router)

        @app.get("/health", tags=["system"])
        async def health_check() -> dict[str, str]:
            return {"status": "ok"}

        return app


app = ApplicationFactory.create_app()


def start() -> None:
    uvicorn.run(
        "src.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )


if __name__ == "__main__":
    start()
