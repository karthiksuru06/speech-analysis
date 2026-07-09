"""Text-to-Speech inference service with Edge-TTS, custom model fallback, and speaker support."""

import os
import io
import asyncio
import threading
import zipfile
import torch
import numpy as np
from typing import Optional, List, AsyncGenerator

from ..config import settings
from ..models.tts_model import TextToSpeechModel, TTS_VOCAB_SIZE, text_to_sequence
from ..models.vocoder import HiFiGANVocoder, GriffinLimVocoder
from .audio_utils import audio_to_wav_bytes, normalize_audio, load_audio_from_bytes

# Try to import Edge-TTS
try:
    import edge_tts
    HAS_EDGE_TTS = True
except ImportError:
    HAS_EDGE_TTS = False

# Microsoft Edge Neural voices mapped to speaker IDs
EDGE_VOICES = {
    0: "en-US-AriaNeural",
    1: "en-US-JennyNeural",
    2: "en-US-GuyNeural",
    3: "en-US-AvaNeural",
    4: "en-US-ChristopherNeural",
    5: "en-US-AndrewNeural",
    6: "en-US-AnaNeural",
    7: "en-US-BrianNeural",
    8: "en-US-EricNeural",
    9: "en-US-MichelleNeural",
}

# Speaker names for the multi-speaker system
SPEAKER_NAMES = {
    0: "Default (Aria)",
    1: "Speaker A (Jenny)",
    2: "Speaker B (Guy)",
    3: "Speaker C (Ava - Warm)",
    4: "Speaker D (Christopher - Deep)",
    5: "Speaker E (Andrew - Neutral)",
    6: "Speaker F (Ana - Energetic)",
    7: "Speaker G (Brian - Calm)",
    8: "Speaker H (Eric - Professional)",
    9: "Speaker I (Michelle - Friendly)",
}


class TTSService:
    """Handles TTS model loading and inference. Uses Edge-TTS when available, custom model as fallback."""

    def __init__(self):
        self.model: Optional[TextToSpeechModel] = None
        self.vocoder = None
        self.device = torch.device(settings.device)
        self._inference_lock = threading.Lock()
        self._use_edge_tts = False
        self._has_custom_checkpoint = False
        self._load_edge_tts()
        self._load_model()

    def _load_edge_tts(self):
        """Check if Edge-TTS is available."""
        if not HAS_EDGE_TTS:
            print("edge-tts not installed. Will use custom model only.")
            return
        self._use_edge_tts = True
        print("Edge-TTS available. Will use Microsoft Neural voices for synthesis.")

    def _load_model(self):
        """Load custom TTS model and vocoder (fallback when Edge-TTS unavailable)."""
        self.model = TextToSpeechModel(
            vocab_size=TTS_VOCAB_SIZE,
            n_mels=settings.n_mels,
            max_decoder_steps=settings.tts_max_decoder_steps,
            num_speakers=settings.tts_num_speakers,
        ).to(self.device)

        checkpoint_path = os.path.join(settings.model_dir, settings.tts_checkpoint)
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            self._has_custom_checkpoint = True
            print(f"Loaded custom TTS model from {checkpoint_path}")
            # Keep Edge-TTS as primary if available (better production quality).
            # Custom model is available as fallback via _synthesize_with_custom_model().
            if self._use_edge_tts:
                print("Using Edge-TTS as primary TTS (custom model available as fallback).")
            else:
                print("Edge-TTS not available. Using custom trained TTS model.")
        else:
            if self._use_edge_tts:
                print("No custom TTS checkpoint. Using Edge-TTS for synthesis.")
            else:
                print("No TTS checkpoint found. Using untrained model (demo mode).")

        self.model.eval()

        # Initialize vocoder for custom model fallback
        hifigan_path = os.path.join(settings.model_dir, settings.hifigan_checkpoint)
        self.vocoder = HiFiGANVocoder(
            checkpoint_path=hifigan_path,
            n_mels=settings.n_mels,
            device=settings.device,
            n_fft=settings.n_fft,
            hop_length=settings.hop_length,
            win_length=settings.win_length,
            sample_rate=settings.sample_rate,
        )
        vocoder_type = "HiFi-GAN" if self.vocoder.is_neural else "Griffin-Lim"
        print(f"Using {vocoder_type} vocoder (for custom model).")

    def get_available_speakers(self) -> dict:
        """Return available speaker voices."""
        return SPEAKER_NAMES

    # -------------------------------------------------------------------
    # Edge-TTS synthesis
    # -------------------------------------------------------------------

    async def _synthesize_with_edge_tts(self, text: str, speed: float = 1.0,
                                         pitch: float = 1.0,
                                         speaker_id: Optional[int] = None) -> bytes:
        """Synthesize speech using Microsoft Edge Neural TTS."""
        voice = EDGE_VOICES.get(speaker_id if speaker_id is not None else 0, EDGE_VOICES[0])

        # Convert speed/pitch to edge-tts format
        rate_pct = int((speed - 1.0) * 100)
        rate_str = f"+{rate_pct}%" if rate_pct >= 0 else f"{rate_pct}%"

        pitch_hz = int((pitch - 1.0) * 50)
        pitch_str = f"+{pitch_hz}Hz" if pitch_hz >= 0 else f"{pitch_hz}Hz"

        audio_bytes = await self._edge_tts_stream(voice, text, rate_str, pitch_str)

        # Fallback to default voice if requested voice fails
        if not audio_bytes and voice != EDGE_VOICES[0]:
            audio_bytes = await self._edge_tts_stream(EDGE_VOICES[0], text, rate_str, pitch_str)

        if not audio_bytes:
            silence = np.zeros(int(settings.sample_rate * 0.5), dtype=np.float32)
            return audio_to_wav_bytes(silence)

        # Convert MP3 to WAV
        audio, sr = load_audio_from_bytes(audio_bytes, sr=settings.sample_rate)
        audio = normalize_audio(audio)
        return audio_to_wav_bytes(audio)

    async def _edge_tts_stream(self, voice: str, text: str,
                                rate: str, pitch: str) -> bytes:
        """Stream audio from Edge-TTS, returning raw MP3 bytes."""
        try:
            communicate = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
            audio_bytes = b""
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio_bytes += chunk["data"]
            return audio_bytes
        except Exception as e:
            print(f"Edge-TTS error with voice {voice}: {e}")
            return b""

    # -------------------------------------------------------------------
    # Custom model synthesis (fallback)
    # -------------------------------------------------------------------

    def _synthesize_with_custom_model(self, text: str, speed: float = 1.0,
                                       pitch: float = 1.0,
                                       speaker_id: Optional[int] = None) -> bytes:
        """Synthesize using the custom Tacotron2-style model."""
        text = self._normalize_text(text)
        sequence = text_to_sequence(text)

        if not sequence:
            silence = np.zeros(int(settings.sample_rate * 0.5), dtype=np.float32)
            return audio_to_wav_bytes(silence)

        text_tensor = torch.LongTensor(sequence).to(self.device)
        text_lengths = torch.tensor([len(sequence)], device=self.device)

        spk = None
        if speaker_id is not None:
            spk = torch.tensor([speaker_id], device=self.device)

        with self._inference_lock:
            with torch.no_grad():
                result = self.model.synthesize(text_tensor, text_lengths, speaker_id=spk)
                mel = result['mel_postnet']

        if speed != 1.0:
            mel = self._adjust_speed(mel, speed)
        if pitch != 1.0:
            mel = self._adjust_pitch(mel, pitch)

        audio = self.vocoder.mel_to_audio(mel.squeeze(0))
        audio = normalize_audio(audio)

        return audio_to_wav_bytes(audio)

    # -------------------------------------------------------------------
    # Public API (routes through Edge-TTS or custom model)
    # -------------------------------------------------------------------

    async def synthesize_text(self, text: str, speed: float = 1.0,
                               pitch: float = 1.0,
                               speaker_id: Optional[int] = None) -> bytes:
        """Synthesize speech from text. Returns WAV audio bytes."""
        if self._use_edge_tts:
            return await self._synthesize_with_edge_tts(text, speed, pitch, speaker_id)
        return self._synthesize_with_custom_model(text, speed, pitch, speaker_id)

    async def synthesize_streaming(self, text: str, speed: float = 1.0,
                                    pitch: float = 1.0,
                                    speaker_id: Optional[int] = None) -> AsyncGenerator[bytes, None]:
        """Stream synthesized audio sentence by sentence. Yields WAV audio chunks."""
        sentences = self._split_sentences(text)
        for sentence in sentences:
            if not sentence.strip():
                continue
            wav_bytes = await self.synthesize_text(
                sentence.strip(), speed=speed, pitch=pitch, speaker_id=speaker_id
            )
            yield wav_bytes

    async def synthesize_file(self, text_content: str,
                               speaker_id: Optional[int] = None) -> bytes:
        """Synthesize speech from file text content. Returns ZIP archive."""
        paragraphs = self._split_paragraphs(text_content)

        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
            for i, para in enumerate(paragraphs):
                if not para.strip():
                    continue
                wav_bytes = await self.synthesize_text(para.strip(), speaker_id=speaker_id)
                zf.writestr(f"section_{i + 1:03d}.wav", wav_bytes)

        return zip_buffer.getvalue()

    # -------------------------------------------------------------------
    # Helper methods
    # -------------------------------------------------------------------

    def _normalize_text(self, text: str) -> str:
        """Normalize text for custom TTS processing."""
        text = text.lower().strip()
        replacements = {
            "mr.": "mister", "mrs.": "missus", "dr.": "doctor",
            "st.": "saint", "jr.": "junior", "sr.": "senior",
            "&": "and", "%": "percent", "+": "plus", "=": "equals",
        }
        for old, new in replacements.items():
            text = text.replace(old, new)

        import re
        def num_to_words(match):
            n = int(match.group())
            if n < 20:
                words = ["zero", "one", "two", "three", "four", "five",
                         "six", "seven", "eight", "nine", "ten",
                         "eleven", "twelve", "thirteen", "fourteen", "fifteen",
                         "sixteen", "seventeen", "eighteen", "nineteen"]
                return words[n]
            return match.group()

        text = re.sub(r'\b\d{1,2}\b', num_to_words, text)
        text = re.sub(r'[^a-z\s\'\-\.\,\!\?\;\:\(\)\"]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences for streaming."""
        import re
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s for s in sentences if s.strip()]

    def _adjust_speed(self, mel: torch.Tensor, speed: float) -> torch.Tensor:
        mel_np = mel.cpu().numpy()
        original_length = mel_np.shape[2]
        new_length = max(1, int(original_length / speed))
        x_old = np.linspace(0, 1, original_length)
        x_new = np.linspace(0, 1, new_length)
        new_mel = np.zeros((mel_np.shape[0], mel_np.shape[1], new_length))
        for b in range(mel_np.shape[0]):
            for m in range(mel_np.shape[1]):
                new_mel[b, m] = np.interp(x_new, x_old, mel_np[b, m])
        return torch.FloatTensor(new_mel).to(mel.device)

    def _adjust_pitch(self, mel: torch.Tensor, pitch: float) -> torch.Tensor:
        mel_np = mel.cpu().numpy().copy()
        shift = int((pitch - 1.0) * 10)
        if shift > 0:
            mel_np[:, shift:, :] = mel_np[:, :-shift, :]
            mel_np[:, :shift, :] = mel_np[:, shift:shift + 1, :]
        elif shift < 0:
            mel_np[:, :shift, :] = mel_np[:, -shift:, :]
            mel_np[:, shift:, :] = mel_np[:, shift - 1:shift, :]
        return torch.FloatTensor(mel_np).to(mel.device)

    def _split_paragraphs(self, text: str) -> List[str]:
        paragraphs = text.split('\n\n')
        if len(paragraphs) <= 1:
            paragraphs = text.split('\n')
        result = []
        for p in paragraphs:
            p = p.strip()
            if p:
                if len(p) > 500:
                    sentences = p.replace('. ', '.\n').split('\n')
                    result.extend(s.strip() for s in sentences if s.strip())
                else:
                    result.append(p)
        return result


def extract_text_from_file(file_bytes: bytes, filename: str) -> str:
    """Extract text from uploaded file."""
    ext = filename.rsplit('.', 1)[-1].lower()
    if ext == 'txt':
        return file_bytes.decode('utf-8', errors='ignore')
    elif ext == 'pdf':
        try:
            from PyPDF2 import PdfReader
            reader = PdfReader(io.BytesIO(file_bytes))
            return "\n\n".join(page.extract_text() for page in reader.pages)
        except ImportError:
            return "[Error: PyPDF2 not installed.]"
    elif ext == 'docx':
        try:
            from docx import Document
            doc = Document(io.BytesIO(file_bytes))
            return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except ImportError:
            return "[Error: python-docx not installed.]"
    return f"[Unsupported file format: {ext}]"


# Singleton instance
_tts_service: Optional[TTSService] = None


def get_tts_service() -> TTSService:
    global _tts_service
    if _tts_service is None:
        _tts_service = TTSService()
    return _tts_service
