"""Text-to-Speech API endpoints with streaming SSE and speaker selection."""

import os
import json
from fastapi import APIRouter, UploadFile, File, Form, Query
from fastapi.responses import Response, JSONResponse, StreamingResponse

from ..services.tts_service import get_tts_service, extract_text_from_file, SPEAKER_NAMES
from ..config import settings

router = APIRouter()


@router.get("/api/tts/speakers")
async def list_speakers():
    """List available speaker voices."""
    return JSONResponse(content={"speakers": SPEAKER_NAMES})


@router.post("/api/tts/synthesize")
async def tts_synthesize(
    text: str = Form(...),
    speed: float = Form(1.0),
    pitch: float = Form(1.0),
    speaker_id: int = Form(0),
    stream: bool = Form(False),
):
    """
    Synthesize speech from text input.
    Supports speaker selection and streaming mode.
    """
    if not text.strip():
        return JSONResponse(status_code=400, content={"error": "Text cannot be empty"})
    if len(text) > 5000:
        return JSONResponse(status_code=400, content={"error": "Text too long. Max 5000 characters."})

    speed = max(0.5, min(2.0, speed))
    pitch = max(0.5, min(2.0, pitch))
    speaker_id = max(0, min(settings.tts_num_speakers - 1, speaker_id))

    try:
        tts_service = get_tts_service()

        # Streaming mode: return audio chunks sentence by sentence via SSE
        if stream:
            async def generate_sse():
                chunk_idx = 0
                async for wav_chunk in tts_service.synthesize_streaming(
                    text, speed=speed, pitch=pitch, speaker_id=speaker_id
                ):
                    import base64
                    audio_b64 = base64.b64encode(wav_chunk).decode('utf-8')
                    data = json.dumps({
                        "chunk_index": chunk_idx,
                        "audio_base64": audio_b64,
                        "is_last": False,
                    })
                    yield f"data: {data}\n\n"
                    chunk_idx += 1

                # Send completion signal
                yield f"data: {json.dumps({'is_last': True, 'total_chunks': chunk_idx})}\n\n"

            return StreamingResponse(
                generate_sse(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
            )

        # Non-streaming: return complete WAV
        wav_bytes = await tts_service.synthesize_text(
            text, speed=speed, pitch=pitch, speaker_id=speaker_id
        )

        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "Content-Disposition": "attachment; filename=synthesized.wav",
                "Content-Length": str(len(wav_bytes)),
            }
        )
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@router.post("/api/tts/file")
async def tts_file(
    file: UploadFile = File(...),
    speaker_id: int = Query(0, description="Speaker voice ID"),
    async_mode: bool = Query(False, description="Use async processing"),
):
    """
    Upload text file and generate audio per section.
    Supports speaker selection and async mode.
    """
    ext = file.filename.rsplit('.', 1)[-1].lower() if file.filename else ""
    if ext not in settings.supported_text_formats:
        return JSONResponse(
            status_code=400,
            content={"error": f"Unsupported format: {ext}. Supported: {settings.supported_text_formats}"}
        )

    content = await file.read()
    if len(content) > settings.max_upload_size:
        return JSONResponse(
            status_code=400,
            content={"error": f"File too large. Max: {settings.max_upload_size // (1024*1024)}MB"}
        )

    try:
        text_content = extract_text_from_file(content, file.filename)
        if text_content.startswith("[Error"):
            return JSONResponse(status_code=500, content={"error": text_content})

        # Async mode for large documents
        if async_mode:
            try:
                from ..services.tasks import async_synthesize_file
                task = async_synthesize_file.delay(text_content)
                return JSONResponse(content={
                    "job_id": task.id,
                    "status": "processing",
                    "message": "Document queued for synthesis. Poll /api/tts/job/{job_id} for status.",
                })
            except Exception:
                pass

        tts_service = get_tts_service()
        zip_bytes = await tts_service.synthesize_file(text_content, speaker_id=speaker_id)

        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={
                "Content-Disposition": f"attachment; filename={file.filename.rsplit('.', 1)[0]}_audio.zip",
                "Content-Length": str(len(zip_bytes)),
            }
        )
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@router.get("/api/tts/download/{result_id}")
async def download_tts_result(result_id: str):
    """Download completed async TTS result as ZIP."""
    # Sanitize result_id to prevent path traversal
    safe_id = os.path.basename(result_id)
    zip_path = os.path.join(settings.upload_dir, f"tts_{safe_id}.zip")

    if not os.path.exists(zip_path):
        return JSONResponse(status_code=404, content={"error": "Result not found or expired."})

    with open(zip_path, 'rb') as f:
        zip_bytes = f.read()

    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={
            "Content-Disposition": f"attachment; filename=synthesized_audio_{safe_id}.zip",
            "Content-Length": str(len(zip_bytes)),
        }
    )


@router.get("/api/tts/job/{job_id}")
async def tts_job_status(job_id: str):
    """Check status of an async TTS job."""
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
            result = task.result
            # Return download path
            return JSONResponse(content={
                "job_id": job_id,
                "status": "completed",
                "download_url": f"/api/tts/download/{result['result_id']}",
                "sections": result.get("sections", 0),
            })
        else:
            return JSONResponse(content={"job_id": job_id, "status": "failed", "error": str(task.info)})
    except ImportError:
        return JSONResponse(status_code=503, content={"error": "Celery not configured."})
