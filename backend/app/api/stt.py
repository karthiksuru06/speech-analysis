"""Speech-to-Text API endpoints with async jobs and confidence scores."""

import os
import base64
import json
import tempfile
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, UploadFile, File, Query
from fastapi.responses import JSONResponse

from ..services.stt_service import get_stt_service
from ..services.audio_utils import generate_srt, generate_vtt
from ..config import settings

router = APIRouter()


@router.websocket("/api/stt/stream")
async def stt_stream(websocket: WebSocket):
    """
    WebSocket endpoint for real-time audio streaming transcription.
    Now returns confidence scores per word.
    """
    await websocket.accept()
    stt_service = get_stt_service()
    audio_buffer = []

    try:
        while True:
            data = await websocket.receive_text()
            message = json.loads(data)

            if "audio" in message:
                audio_bytes = base64.b64decode(message["audio"])
                audio_chunk = np.frombuffer(audio_bytes, dtype=np.float32)
                audio_buffer.append(audio_chunk)

                total_samples = sum(len(c) for c in audio_buffer)
                if total_samples >= settings.sample_rate * 0.4:
                    combined = np.concatenate(audio_buffer)
                    result = stt_service.transcribe_chunk(combined)

                    await websocket.send_json({
                        "text": result["text"],
                        "is_final": False,
                        "word_confidences": result.get("word_confidences", []),
                        "samples_processed": total_samples,
                    })

                    overlap = int(settings.sample_rate * 0.05)
                    audio_buffer = [combined[-overlap:]] if len(combined) > overlap else []

            elif message.get("action") == "stop":
                if audio_buffer:
                    combined = np.concatenate(audio_buffer)
                    result = stt_service.transcribe_chunk(combined)
                    await websocket.send_json({
                        "text": result["text"],
                        "is_final": True,
                        "word_confidences": result.get("word_confidences", []),
                    })
                    audio_buffer = []
                break

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({"error": str(e)})
        except Exception:
            pass


@router.post("/api/stt/upload")
async def stt_upload(
    file: UploadFile = File(...),
    format: str = Query("json", description="Output format: json, txt, srt, vtt"),
    beam_search: bool = Query(False, description="Use beam search decoding"),
    async_mode: bool = Query(False, description="Use async processing for large files"),
):
    """
    Upload audio file for batch transcription.
    Supports async mode for large files via Celery.
    Now includes word-level confidence scores.
    """
    ext = file.filename.rsplit('.', 1)[-1].lower() if file.filename else ""
    if ext not in settings.supported_audio_formats:
        return JSONResponse(
            status_code=400,
            content={"error": f"Unsupported format: {ext}. Supported: {settings.supported_audio_formats}"}
        )

    content = await file.read()
    if len(content) > settings.max_upload_size:
        return JSONResponse(
            status_code=400,
            content={"error": f"File too large. Max size: {settings.max_upload_size // (1024*1024)}MB"}
        )

    with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    # Async mode for large files (>5MB)
    if async_mode or len(content) > 5 * 1024 * 1024:
        try:
            from ..services.tasks import async_transcribe_file
            task = async_transcribe_file.delay(tmp_path, beam_search, format)
            return JSONResponse(content={
                "job_id": task.id,
                "status": "processing",
                "message": "Large file queued for async processing. Poll /api/stt/job/{job_id} for status.",
            })
        except Exception:
            # Celery not available, fall through to sync
            pass

    try:
        stt_service = get_stt_service()
        result = stt_service.transcribe_file(tmp_path, use_beam_search=beam_search)

        response = {
            "text": result["text"],
            "segments": result["segments"],
            "duration": result["duration"],
            "word_confidences": result.get("word_confidences", []),
        }

        if format == "srt":
            response["srt"] = generate_srt(result["segments"])
        elif format == "vtt":
            response["vtt"] = generate_vtt(result["segments"])

        return JSONResponse(content=response)

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"Failed to transcribe audio: {str(e)}"}
        )

    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


@router.get("/api/stt/job/{job_id}")
async def stt_job_status(job_id: str):
    """Check status of an async transcription job."""
    try:
        from ..services.celery_app import celery_app
        task = celery_app.AsyncResult(job_id)

        if task.state == "PENDING":
            return JSONResponse(content={"job_id": job_id, "status": "pending", "progress": 0})
        elif task.state == "PROCESSING":
            meta = task.info or {}
            return JSONResponse(content={
                "job_id": job_id,
                "status": "processing",
                "progress": meta.get("progress", 0),
                "message": meta.get("status", ""),
            })
        elif task.state == "SUCCESS":
            return JSONResponse(content={
                "job_id": job_id,
                "status": "completed",
                "result": task.result,
            })
        else:
            return JSONResponse(content={
                "job_id": job_id,
                "status": "failed",
                "error": str(task.info),
            })
    except ImportError:
        return JSONResponse(
            status_code=503,
            content={"error": "Celery not configured. Async mode unavailable."}
        )
