"""FastAPI main application - STT-TTS System."""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .api import health, stt, tts


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup."""
    print("Loading STT model...")
    from .services.stt_service import get_stt_service
    get_stt_service()
    print("STT model ready.")

    print("Loading TTS model...")
    from .services.tts_service import get_tts_service
    get_tts_service()
    print("TTS model ready.")

    print(f"Server running at http://{settings.host}:{settings.port}")
    yield
    print("Shutting down...")


app = FastAPI(
    title=settings.app_name,
    description="Speech-to-Text & Text-to-Speech System with custom deep learning models",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(health.router, tags=["Health"])
app.include_router(stt.router, tags=["Speech-to-Text"])
app.include_router(tts.router, tags=["Text-to-Speech"])


@app.get("/")
async def root():
    return {
        "name": settings.app_name,
        "version": "1.0.0",
        "docs": "/docs",
        "modes": [
            "STT Active - Real-time microphone transcription",
            "STT Passive - Audio file upload transcription",
            "TTS Active - Text to synthesized speech",
            "TTS File - Document to audio conversion",
        ]
    }
