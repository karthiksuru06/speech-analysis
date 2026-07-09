"""Celery async tasks for long-running STT/TTS operations."""

import os
import uuid
import json
import asyncio
from .celery_app import celery_app
from ..config import settings


@celery_app.task(bind=True, name="stt.transcribe_file")
def async_transcribe_file(self, file_path: str, use_beam_search: bool = False,
                          output_format: str = "json"):
    """
    Async transcription of audio file.
    Stores result in uploads dir and returns result dict.
    """
    self.update_state(state="PROCESSING", meta={"progress": 0, "status": "Loading audio..."})

    from .stt_service import get_stt_service
    from .audio_utils import generate_srt, generate_vtt

    stt_service = get_stt_service()

    self.update_state(state="PROCESSING", meta={"progress": 30, "status": "Transcribing..."})
    result = stt_service.transcribe_file(file_path, use_beam_search=use_beam_search)

    self.update_state(state="PROCESSING", meta={"progress": 80, "status": "Formatting output..."})

    output = {
        "text": result["text"],
        "segments": result["segments"],
        "duration": result["duration"],
        "confidence": result.get("word_confidences", []),
    }

    if output_format == "srt":
        output["srt"] = generate_srt(result["segments"])
    elif output_format == "vtt":
        output["vtt"] = generate_vtt(result["segments"])

    # Save result to file
    result_id = str(uuid.uuid4())
    result_path = os.path.join(settings.upload_dir, f"result_{result_id}.json")
    with open(result_path, 'w') as f:
        json.dump(output, f)

    self.update_state(state="PROCESSING", meta={"progress": 100, "status": "Complete"})

    # Clean up temp file
    if os.path.exists(file_path):
        os.unlink(file_path)

    return {"result_id": result_id, **output}


@celery_app.task(bind=True, name="tts.synthesize_file")
def async_synthesize_file(self, text_content: str):
    """
    Async TTS for large documents.
    Returns path to generated ZIP file.
    """
    self.update_state(state="PROCESSING", meta={"progress": 0, "status": "Preparing text..."})

    from .tts_service import get_tts_service

    tts_service = get_tts_service()
    paragraphs = tts_service._split_paragraphs(text_content)
    total = max(len(paragraphs), 1)

    # Generate audio per paragraph with progress updates
    import io
    import zipfile

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
        for i, para in enumerate(paragraphs):
            if not para.strip():
                continue

            progress = int((i / total) * 90) + 5
            self.update_state(state="PROCESSING", meta={
                "progress": progress,
                "status": f"Synthesizing section {i+1}/{total}...",
            })

            wav_bytes = asyncio.run(tts_service.synthesize_text(para.strip()))
            zf.writestr(f"section_{i + 1:03d}.wav", wav_bytes)

    # Save ZIP to uploads dir
    result_id = str(uuid.uuid4())
    zip_path = os.path.join(settings.upload_dir, f"tts_{result_id}.zip")
    with open(zip_path, 'wb') as f:
        f.write(zip_buffer.getvalue())

    self.update_state(state="PROCESSING", meta={"progress": 100, "status": "Complete"})

    return {
        "result_id": result_id,
        "zip_path": zip_path,
        "sections": total,
    }
