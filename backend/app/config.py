"""Application configuration."""

import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Server
    app_name: str = "STT-TTS System"
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = True

    # Paths
    model_dir: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "checkpoints")
    upload_dir: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "uploads")
    stt_checkpoint: str = "stt_model.pt"
    tts_checkpoint: str = "tts_model.pt"
    hifigan_checkpoint: str = "hifigan_generator.pt"
    lm_checkpoint: str = "ngram_lm.json"

    # Audio settings
    sample_rate: int = 16000
    n_mels: int = 80
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024

    # Model settings
    device: str = "cpu"  # "cuda" if GPU available
    stt_hidden_size: int = 512
    stt_num_layers: int = 5
    tts_max_decoder_steps: int = 1000
    tts_num_speakers: int = 10
    use_lm: bool = True
    lm_weight: float = 0.3

    # Upload limits
    max_upload_size: int = 50 * 1024 * 1024  # 50MB
    supported_audio_formats: list = ["wav", "mp3", "flac", "ogg"]
    supported_text_formats: list = ["txt", "pdf", "docx"]

    # CORS
    cors_origins: list = ["*"]

    # Celery / Redis
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    class Config:
        env_file = ".env"


settings = Settings()

# Ensure directories exist
os.makedirs(settings.model_dir, exist_ok=True)
os.makedirs(settings.upload_dir, exist_ok=True)
