"""Speech-to-Text inference service with Whisper, custom model fallback, and confidence scores."""

import os
import io
import tempfile
import torch
import numpy as np
from typing import List, Optional

from ..config import settings
from ..models.stt_model import SpeechToTextModel, VOCAB_SIZE
from ..models.language_model import NgramLanguageModel, build_default_ngram_lm
from .audio_utils import (
    load_audio, load_audio_from_bytes, compute_mel_spectrogram,
    normalize_audio, trim_silence, audio_to_wav_bytes,
)

# Try to import Whisper
try:
    import whisper
    HAS_WHISPER = True
except ImportError:
    HAS_WHISPER = False


class STTService:
    """Handles STT model loading and inference. Uses Whisper when available, custom model as fallback."""

    def __init__(self):
        self.model: Optional[SpeechToTextModel] = None
        self.whisper_model = None
        self.lm: Optional[NgramLanguageModel] = None
        self.device = torch.device(settings.device)
        self._use_whisper = False
        self._has_custom_checkpoint = False
        self._load_whisper()
        self._load_model()
        self._load_lm()

    def _load_whisper(self):
        """Load OpenAI Whisper model for production-quality transcription."""
        if not HAS_WHISPER:
            print("Whisper not installed. Will use custom model only.")
            return

        try:
            whisper_size = "base"
            print(f"Loading Whisper '{whisper_size}' model...")
            self.whisper_model = whisper.load_model(whisper_size, device=str(self.device))
            self._use_whisper = True
            print(f"Whisper '{whisper_size}' model loaded successfully.")
        except Exception as e:
            print(f"Failed to load Whisper: {e}. Will use custom model.")

    def _load_model(self):
        """Load custom STT model from checkpoint or initialize fresh."""
        self.model = SpeechToTextModel(
            n_mels=settings.n_mels,
            hidden_size=settings.stt_hidden_size,
            num_gru_layers=settings.stt_num_layers,
            vocab_size=VOCAB_SIZE,
        ).to(self.device)

        checkpoint_path = os.path.join(settings.model_dir, settings.stt_checkpoint)
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            self._has_custom_checkpoint = True
            print(f"Loaded custom STT model from {checkpoint_path}")
            # Keep Whisper as primary if available (better production quality).
            # Custom model is available as fallback via transcribe_with_custom_model().
            if self._use_whisper:
                print("Using Whisper as primary STT (custom model available as fallback).")
            else:
                print("Whisper not available. Using custom trained STT model.")
        else:
            if self._use_whisper:
                print("No custom STT checkpoint. Using Whisper for transcription.")
            else:
                print("No STT checkpoint found. Using untrained model (demo mode).")

        self.model.eval()

    def _load_lm(self):
        """Load language model for beam search fusion."""
        if not settings.use_lm:
            return

        lm_path = os.path.join(settings.model_dir, settings.lm_checkpoint)
        if os.path.exists(lm_path):
            self.lm = NgramLanguageModel()
            self.lm.load(lm_path)
            print(f"Loaded LM from {lm_path}")
        else:
            self.lm = build_default_ngram_lm()
            # Persist the LM so it loads faster next time
            try:
                self.lm.save(lm_path)
                print(f"Built and saved n-gram language model to {lm_path}")
            except Exception as e:
                print(f"Built default n-gram LM (save failed: {e})")

    # -----------------------------------------------------------------------
    # Whisper-based transcription
    # -----------------------------------------------------------------------

    def _transcribe_with_whisper(self, audio: np.ndarray) -> dict:
        """Transcribe audio using OpenAI Whisper with word-level timestamps."""
        audio = audio.astype(np.float32)
        duration = len(audio) / settings.sample_rate

        # Whisper expects float32 audio at 16kHz
        result = self.whisper_model.transcribe(
            audio,
            language="en",
            word_timestamps=True,
            fp16=(self.device.type == "cuda"),
        )

        text = result.get("text", "").strip()

        # Extract word-level segments and confidences
        segments = []
        word_confidences = []

        for seg in result.get("segments", []):
            for word_info in seg.get("words", []):
                word = word_info.get("word", "").strip()
                if not word:
                    continue
                prob = word_info.get("probability", 0.9)
                start = word_info.get("start", 0.0)
                end = word_info.get("end", 0.0)
                segments.append({
                    "text": word,
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "confidence": round(prob, 3),
                })
                word_confidences.append({
                    "word": word,
                    "confidence": round(prob, 3),
                })

        # Fallback if no word-level data
        if not segments and text:
            segments = self._generate_timestamps(text, audio, duration)
            for word in text.split():
                word_confidences.append({"word": word, "confidence": 0.95})

        return {
            "text": text,
            "segments": segments,
            "duration": round(duration, 3),
            "word_confidences": word_confidences,
        }

    def _transcribe_file_with_whisper(self, file_path: str) -> dict:
        """Transcribe an audio file using Whisper."""
        result = self.whisper_model.transcribe(
            file_path,
            language="en",
            word_timestamps=True,
            fp16=(self.device.type == "cuda"),
        )

        text = result.get("text", "").strip()

        # Get duration from audio
        try:
            audio, _ = load_audio(file_path, sr=settings.sample_rate)
            duration = len(audio) / settings.sample_rate
        except Exception:
            duration = result.get("segments", [{}])[-1].get("end", 0.0) if result.get("segments") else 0.0

        segments = []
        word_confidences = []

        for seg in result.get("segments", []):
            for word_info in seg.get("words", []):
                word = word_info.get("word", "").strip()
                if not word:
                    continue
                prob = word_info.get("probability", 0.9)
                segments.append({
                    "text": word,
                    "start": round(word_info.get("start", 0.0), 3),
                    "end": round(word_info.get("end", 0.0), 3),
                    "confidence": round(prob, 3),
                })
                word_confidences.append({"word": word, "confidence": round(prob, 3)})

        if not segments and text:
            segments = self._generate_timestamps(text, np.zeros(1), duration)
            for word in text.split():
                word_confidences.append({"word": word, "confidence": 0.95})

        return {
            "text": text,
            "segments": segments,
            "duration": round(duration, 3),
            "word_confidences": word_confidences,
        }

    # -----------------------------------------------------------------------
    # Custom model transcription (original pipeline)
    # -----------------------------------------------------------------------

    def _transcribe_with_custom_model(self, audio: np.ndarray,
                                       use_beam_search: bool = False) -> dict:
        """Transcribe using the custom CNN+BiGRU+CTC model."""
        audio = normalize_audio(audio)
        audio = trim_silence(audio)

        mel = compute_mel_spectrogram(audio)
        mel_tensor = torch.FloatTensor(mel).unsqueeze(0).to(self.device)
        input_lengths = torch.tensor([mel.shape[1]], device=self.device)

        with torch.no_grad():
            logits, output_lengths = self.model(mel_tensor, input_lengths)

            word_confidences = []
            conf_results = self.model.greedy_decode_with_confidence(logits)
            if conf_results:
                word_confidences = conf_results[0].get('word_confidences', [])

            if use_beam_search:
                texts = self.model.beam_search_decode(
                    logits, beam_width=10,
                    lm=self.lm, lm_weight=settings.lm_weight,
                )
            else:
                texts = self.model.greedy_decode(logits)

        text = texts[0] if texts else ""
        duration = len(audio) / settings.sample_rate
        segments = self._generate_timestamps(text, audio, duration)

        if word_confidences:
            for i, seg in enumerate(segments):
                if i < len(word_confidences):
                    seg['confidence'] = word_confidences[i]['confidence']
                else:
                    seg['confidence'] = 0.0

        return {
            "text": text,
            "segments": segments,
            "duration": duration,
            "word_confidences": word_confidences,
        }

    # -----------------------------------------------------------------------
    # Public API (routes through Whisper or custom model)
    # -----------------------------------------------------------------------

    def transcribe_audio(self, audio: np.ndarray,
                         use_beam_search: bool = False,
                         return_confidence: bool = True) -> dict:
        """Transcribe audio waveform to text."""
        if self._use_whisper:
            return self._transcribe_with_whisper(audio)
        return self._transcribe_with_custom_model(audio, use_beam_search)

    def transcribe_file(self, file_path: str,
                        use_beam_search: bool = False) -> dict:
        """Transcribe an audio file."""
        if self._use_whisper:
            return self._transcribe_file_with_whisper(file_path)
        audio, sr = load_audio(file_path, sr=settings.sample_rate)
        return self._transcribe_with_custom_model(audio, use_beam_search)

    def transcribe_bytes(self, audio_bytes: bytes,
                         use_beam_search: bool = False) -> dict:
        """Transcribe audio from bytes."""
        audio, sr = load_audio_from_bytes(audio_bytes, sr=settings.sample_rate)
        return self.transcribe_audio(audio, use_beam_search)

    def transcribe_chunk(self, audio_chunk: np.ndarray) -> dict:
        """Transcribe a short audio chunk for streaming."""
        if len(audio_chunk) < 400:
            return {"text": "", "word_confidences": []}

        if self._use_whisper:
            # Whisper works on short chunks too
            audio_chunk = audio_chunk.astype(np.float32)
            if np.max(np.abs(audio_chunk)) < 0.001:
                return {"text": "", "word_confidences": []}
            result = self._transcribe_with_whisper(audio_chunk)
            return {
                "text": result["text"],
                "word_confidences": result["word_confidences"],
            }

        # Custom model fallback
        mel = compute_mel_spectrogram(audio_chunk)
        if mel.shape[1] < 2:
            return {"text": "", "word_confidences": []}

        mel_tensor = torch.FloatTensor(mel).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits, _ = self.model(mel_tensor)
            conf_results = self.model.greedy_decode_with_confidence(logits)

        if conf_results:
            return {
                "text": conf_results[0]['text'],
                "word_confidences": conf_results[0]['word_confidences'],
            }
        return {"text": "", "word_confidences": []}

    def _generate_timestamps(self, text: str, audio: np.ndarray,
                             duration: float) -> List[dict]:
        """Generate approximate word-level timestamps."""
        words = text.split()
        if not words:
            return []

        total_chars = sum(len(w) for w in words)
        if total_chars == 0:
            return []

        segments = []
        current_time = 0.0

        for word in words:
            word_duration = (len(word) / total_chars) * duration
            segments.append({
                "text": word,
                "start": round(current_time, 3),
                "end": round(current_time + word_duration, 3),
                "confidence": 1.0,
            })
            current_time += word_duration

        return segments


# Singleton instance
_stt_service: Optional[STTService] = None


def get_stt_service() -> STTService:
    """Get or create STT service singleton."""
    global _stt_service
    if _stt_service is None:
        _stt_service = STTService()
    return _stt_service
