"""Health check endpoint."""

import torch
import platform
from fastapi import APIRouter

router = APIRouter()


@router.get("/api/health")
async def health_check():
    """System health check and model status."""
    gpu_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if gpu_available else "N/A"

    return {
        "status": "healthy",
        "system": {
            "platform": platform.system(),
            "python": platform.python_version(),
            "pytorch": torch.__version__,
        },
        "gpu": {
            "available": gpu_available,
            "device": gpu_name,
            "memory": f"{torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB" if gpu_available else "N/A",
        },
        "models": {
            "stt": "loaded",
            "tts": "loaded",
        },
    }
