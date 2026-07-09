"""Audio processing utilities."""

import io
import struct
import numpy as np
from typing import Optional, Tuple, List

try:
    import librosa
    import soundfile as sf
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False

from ..config import settings


def load_audio(file_path: str, sr: int = None) -> Tuple[np.ndarray, int]:
    """Load audio file and resample."""
    sr = sr or settings.sample_rate
    if HAS_LIBROSA:
        audio, sample_rate = librosa.load(file_path, sr=sr, mono=True)
    else:
        audio, sample_rate = sf.read(file_path)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sample_rate != sr:
            # Simple resampling via interpolation
            duration = len(audio) / sample_rate
            new_length = int(duration * sr)
            audio = np.interp(
                np.linspace(0, len(audio), new_length),
                np.arange(len(audio)),
                audio
            )
    return audio.astype(np.float32), sr


def load_audio_from_bytes(audio_bytes: bytes, sr: int = None) -> Tuple[np.ndarray, int]:
    """Load audio from bytes buffer."""
    sr = sr or settings.sample_rate
    buffer = io.BytesIO(audio_bytes)
    if HAS_LIBROSA:
        audio, sample_rate = librosa.load(buffer, sr=sr, mono=True)
    else:
        audio, sample_rate = sf.read(buffer)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
    return audio.astype(np.float32), sr


def compute_mel_spectrogram(audio: np.ndarray, sr: int = None,
                            n_mels: int = None, n_fft: int = None,
                            hop_length: int = None) -> np.ndarray:
    """Compute log-mel spectrogram from audio."""
    sr = sr or settings.sample_rate
    n_mels = n_mels or settings.n_mels
    n_fft = n_fft or settings.n_fft
    hop_length = hop_length or settings.hop_length

    if HAS_LIBROSA:
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=sr, n_mels=n_mels,
            n_fft=n_fft, hop_length=hop_length,
        )
        log_mel = librosa.power_to_db(mel_spec, ref=np.max)
    else:
        # Manual mel spectrogram computation
        log_mel = _compute_mel_manual(audio, sr, n_mels, n_fft, hop_length)

    return log_mel


def _compute_mel_manual(audio, sr, n_mels, n_fft, hop_length):
    """Manual mel spectrogram when librosa unavailable."""
    # STFT
    pad_length = n_fft // 2
    audio_padded = np.pad(audio, (pad_length, pad_length), mode='reflect')
    n_frames = 1 + (len(audio_padded) - n_fft) // hop_length
    window = np.hanning(n_fft)

    stft = np.zeros((n_fft // 2 + 1, n_frames))
    for i in range(n_frames):
        start = i * hop_length
        frame = audio_padded[start:start + n_fft] * window
        spectrum = np.fft.rfft(frame)
        stft[:, i] = np.abs(spectrum) ** 2

    # Mel filterbank
    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_low = hz_to_mel(0)
    mel_high = hz_to_mel(sr / 2)
    mel_points = np.linspace(mel_low, mel_high, n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)

    filterbank = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(n_mels):
        lower, center, upper = hz_points[i], hz_points[i + 1], hz_points[i + 2]
        for j, freq in enumerate(freqs):
            if lower <= freq <= center:
                filterbank[i, j] = (freq - lower) / (center - lower + 1e-10)
            elif center < freq <= upper:
                filterbank[i, j] = (upper - freq) / (upper - center + 1e-10)

    mel_spec = np.dot(filterbank, stft)
    log_mel = 10.0 * np.log10(np.maximum(mel_spec, 1e-10))
    log_mel -= np.max(log_mel)

    return log_mel


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Normalize audio amplitude to [-1, 1]."""
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val
    return audio


def trim_silence(audio: np.ndarray, threshold: float = 0.01) -> np.ndarray:
    """Trim leading and trailing silence."""
    mask = np.abs(audio) > threshold
    if not mask.any():
        return audio
    indices = np.where(mask)[0]
    return audio[indices[0]:indices[-1] + 1]


def audio_to_wav_bytes(audio: np.ndarray, sr: int = None) -> bytes:
    """Convert audio numpy array to WAV bytes."""
    sr = sr or settings.sample_rate
    audio = np.clip(audio, -1.0, 1.0)
    audio_int16 = (audio * 32767).astype(np.int16)

    buffer = io.BytesIO()
    num_samples = len(audio_int16)
    data_size = num_samples * 2  # 16-bit = 2 bytes per sample

    # WAV header
    buffer.write(b'RIFF')
    buffer.write(struct.pack('<I', 36 + data_size))
    buffer.write(b'WAVE')
    buffer.write(b'fmt ')
    buffer.write(struct.pack('<I', 16))  # Subchunk1Size
    buffer.write(struct.pack('<H', 1))   # PCM format
    buffer.write(struct.pack('<H', 1))   # Mono
    buffer.write(struct.pack('<I', sr))  # Sample rate
    buffer.write(struct.pack('<I', sr * 2))  # Byte rate
    buffer.write(struct.pack('<H', 2))   # Block align
    buffer.write(struct.pack('<H', 16))  # Bits per sample
    buffer.write(b'data')
    buffer.write(struct.pack('<I', data_size))
    buffer.write(audio_int16.tobytes())

    return buffer.getvalue()


def generate_srt(segments: List[dict]) -> str:
    """Generate SRT subtitle format from timestamp segments."""
    lines = []
    for i, seg in enumerate(segments, 1):
        start = _format_timestamp_srt(seg['start'])
        end = _format_timestamp_srt(seg['end'])
        lines.append(f"{i}")
        lines.append(f"{start} --> {end}")
        lines.append(seg['text'])
        lines.append("")
    return "\n".join(lines)


def generate_vtt(segments: List[dict]) -> str:
    """Generate WebVTT subtitle format from timestamp segments."""
    lines = ["WEBVTT", ""]
    for seg in segments:
        start = _format_timestamp_vtt(seg['start'])
        end = _format_timestamp_vtt(seg['end'])
        lines.append(f"{start} --> {end}")
        lines.append(seg['text'])
        lines.append("")
    return "\n".join(lines)


def _format_timestamp_srt(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _format_timestamp_vtt(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
