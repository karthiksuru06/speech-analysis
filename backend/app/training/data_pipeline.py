"""
Data Pipeline & Preprocessing
Handles dataset loading, feature extraction, augmentation, and DataLoader creation.
"""

import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional, List

try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False


# ==================== Text Processing ====================

class CharTokenizer:
    """Character-level tokenizer for STT."""

    def __init__(self):
        self.char_to_idx = {
            '<blank>': 0, ' ': 1, "'": 2,
            'a': 3, 'b': 4, 'c': 5, 'd': 6, 'e': 7, 'f': 8, 'g': 9,
            'h': 10, 'i': 11, 'j': 12, 'k': 13, 'l': 14, 'm': 15, 'n': 16,
            'o': 17, 'p': 18, 'q': 19, 'r': 20, 's': 21, 't': 22, 'u': 23,
            'v': 24, 'w': 25, 'x': 26, 'y': 27, 'z': 28, '-': 29, '.': 30,
        }
        self.idx_to_char = {v: k for k, v in self.char_to_idx.items()}
        self.vocab_size = len(self.char_to_idx)

    def encode(self, text: str) -> List[int]:
        text = self.normalize(text)
        return [self.char_to_idx[c] for c in text if c in self.char_to_idx]

    def decode(self, indices: List[int]) -> str:
        return ''.join(self.idx_to_char.get(i, '') for i in indices if i != 0)

    def normalize(self, text: str) -> str:
        text = text.lower().strip()
        import re
        text = re.sub(r'[^a-z\s\'\-\.]', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text


# ==================== Audio Preprocessing ====================

def load_and_preprocess_audio(file_path: str, sr: int = 16000) -> np.ndarray:
    """Load, resample, normalize, and trim audio."""
    if HAS_LIBROSA:
        audio, _ = librosa.load(file_path, sr=sr, mono=True)
    else:
        import soundfile as sf
        audio, orig_sr = sf.read(file_path)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

    # Normalize amplitude
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val

    # Trim silence
    if HAS_LIBROSA:
        audio, _ = librosa.effects.trim(audio, top_db=20)

    return audio.astype(np.float32)


def compute_mel_spectrogram(audio: np.ndarray, sr: int = 16000,
                            n_mels: int = 80, n_fft: int = 1024,
                            hop_length: int = 256) -> np.ndarray:
    """Compute 80-band log-mel spectrogram."""
    if HAS_LIBROSA:
        mel = librosa.feature.melspectrogram(
            y=audio, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length
        )
        log_mel = librosa.power_to_db(mel, ref=np.max)
    else:
        # Fallback manual computation
        from ..services.audio_utils import compute_mel_spectrogram as compute_mel
        log_mel = compute_mel(audio, sr, n_mels, n_fft, hop_length)

    return log_mel.astype(np.float32)


def compute_mfcc(audio: np.ndarray, sr: int = 16000, n_mfcc: int = 13) -> np.ndarray:
    """Compute MFCCs."""
    if HAS_LIBROSA:
        return librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc).astype(np.float32)
    return np.zeros((n_mfcc, len(audio) // 256), dtype=np.float32)


# ==================== Data Augmentation ====================

class SpecAugment:
    """SpecAugment: time and frequency masking for spectrograms."""

    def __init__(self, freq_mask_param: int = 15, time_mask_param: int = 35,
                 num_freq_masks: int = 2, num_time_masks: int = 2):
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks

    def __call__(self, spectrogram: np.ndarray) -> np.ndarray:
        """Apply SpecAugment to a spectrogram (n_mels, time)."""
        spec = spectrogram.copy()
        n_mels, n_time = spec.shape

        # Frequency masking
        for _ in range(self.num_freq_masks):
            f = random.randint(0, self.freq_mask_param)
            f0 = random.randint(0, max(0, n_mels - f))
            spec[f0:f0 + f, :] = 0

        # Time masking
        for _ in range(self.num_time_masks):
            t = random.randint(0, min(self.time_mask_param, n_time - 1))
            t0 = random.randint(0, max(0, n_time - t))
            spec[:, t0:t0 + t] = 0

        return spec


def speed_perturbation(audio: np.ndarray, sr: int = 16000,
                       speed_range: Tuple[float, float] = (0.9, 1.1)) -> np.ndarray:
    """Apply random speed perturbation."""
    speed = random.uniform(*speed_range)
    if HAS_LIBROSA:
        return librosa.effects.time_stretch(audio, rate=speed)
    # Simple resampling fallback
    new_length = int(len(audio) / speed)
    return np.interp(
        np.linspace(0, len(audio), new_length),
        np.arange(len(audio)), audio
    ).astype(np.float32)


# ==================== Datasets ====================

class LibriSpeechDataset(Dataset):
    """LibriSpeech dataset loader for STT training."""

    def __init__(self, root_dir: str, split: str = "train-clean-100",
                 n_mels: int = 80, augment: bool = True):
        self.root_dir = os.path.join(root_dir, split)
        self.n_mels = n_mels
        self.augment = augment
        self.tokenizer = CharTokenizer()
        self.spec_augment = SpecAugment() if augment else None
        self.samples = self._load_manifest()

    def _load_manifest(self) -> List[dict]:
        """Scan directory for audio-transcript pairs."""
        samples = []
        if not os.path.exists(self.root_dir):
            print(f"Warning: Dataset directory not found: {self.root_dir}")
            return samples

        for speaker_dir in sorted(os.listdir(self.root_dir)):
            speaker_path = os.path.join(self.root_dir, speaker_dir)
            if not os.path.isdir(speaker_path):
                continue
            for chapter_dir in sorted(os.listdir(speaker_path)):
                chapter_path = os.path.join(speaker_path, chapter_dir)
                if not os.path.isdir(chapter_path):
                    continue
                # Read transcript file
                trans_file = os.path.join(chapter_path, f"{speaker_dir}-{chapter_dir}.trans.txt")
                if os.path.exists(trans_file):
                    with open(trans_file, 'r') as f:
                        for line in f:
                            parts = line.strip().split(' ', 1)
                            if len(parts) == 2:
                                uid, text = parts
                                audio_path = os.path.join(chapter_path, f"{uid}.flac")
                                if os.path.exists(audio_path):
                                    samples.append({"audio": audio_path, "text": text})

        print(f"Loaded {len(samples)} samples from {self.root_dir}")
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]

        # Load and preprocess audio
        audio = load_and_preprocess_audio(sample["audio"])

        # Speed perturbation
        if self.augment and random.random() > 0.5:
            audio = speed_perturbation(audio)

        # Compute mel spectrogram
        mel = compute_mel_spectrogram(audio, n_mels=self.n_mels)

        # SpecAugment
        if self.spec_augment:
            mel = self.spec_augment(mel)

        # Tokenize text
        tokens = self.tokenizer.encode(sample["text"])

        return {
            "mel": torch.FloatTensor(mel),
            "mel_length": mel.shape[1],
            "tokens": torch.LongTensor(tokens),
            "token_length": len(tokens),
            "text": sample["text"],
        }


class ManifestDataset(Dataset):
    """JSONL manifest dataset loader for STT training (custom data format)."""

    def __init__(self, manifest_path: str, n_mels: int = 80, augment: bool = True):
        self.n_mels = n_mels
        self.augment = augment
        self.tokenizer = CharTokenizer()
        self.spec_augment = SpecAugment() if augment else None
        self.samples = self._load_manifest(manifest_path)

    def _load_manifest(self, manifest_path: str) -> List[dict]:
        """Load samples from JSONL manifest file."""
        import json
        samples = []
        if not os.path.exists(manifest_path):
            print(f"Warning: Manifest not found: {manifest_path}")
            return samples

        with open(manifest_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                audio_path = entry["audio_path"]
                if os.path.exists(audio_path):
                    samples.append({"audio": audio_path, "text": entry["text"]})

        print(f"Loaded {len(samples)} samples from manifest")
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]

        audio = load_and_preprocess_audio(sample["audio"])

        if self.augment and random.random() > 0.5:
            audio = speed_perturbation(audio)

        mel = compute_mel_spectrogram(audio, n_mels=self.n_mels)

        if self.spec_augment:
            mel = self.spec_augment(mel)

        tokens = self.tokenizer.encode(sample["text"])

        return {
            "mel": torch.FloatTensor(mel),
            "mel_length": mel.shape[1],
            "tokens": torch.LongTensor(tokens),
            "token_length": len(tokens),
            "text": sample["text"],
        }


class LJSpeechDataset(Dataset):
    """LJSpeech dataset loader for TTS training."""

    def __init__(self, root_dir: str, n_mels: int = 80):
        self.root_dir = root_dir
        self.n_mels = n_mels
        self.samples = self._load_manifest()

    def _load_manifest(self) -> List[dict]:
        """Load LJSpeech metadata."""
        samples = []
        metadata_path = os.path.join(self.root_dir, "metadata.csv")
        wavs_dir = os.path.join(self.root_dir, "wavs")

        if not os.path.exists(metadata_path):
            print(f"Warning: metadata.csv not found at {metadata_path}")
            return samples

        with open(metadata_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('|')
                if len(parts) >= 3:
                    uid = parts[0]
                    text = parts[2]  # Normalized text
                    audio_path = os.path.join(wavs_dir, f"{uid}.wav")
                    if os.path.exists(audio_path):
                        samples.append({"audio": audio_path, "text": text})

        print(f"Loaded {len(samples)} samples from LJSpeech")
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]

        audio = load_and_preprocess_audio(sample["audio"], sr=22050)
        mel = compute_mel_spectrogram(audio, sr=22050, n_mels=self.n_mels)

        # Text to character sequence
        from ..models.tts_model import text_to_sequence
        text_seq = text_to_sequence(sample["text"])

        return {
            "mel": torch.FloatTensor(mel),
            "mel_length": mel.shape[1],
            "text": torch.LongTensor(text_seq),
            "text_length": len(text_seq),
            "raw_text": sample["text"],
        }


# ==================== DataLoaders ====================

def collate_stt_batch(batch):
    """Collate function for STT with dynamic padding."""
    mel_lengths = [item["mel_length"] for item in batch]
    token_lengths = [item["token_length"] for item in batch]
    max_mel_len = max(mel_lengths)
    max_token_len = max(token_lengths)
    n_mels = batch[0]["mel"].size(0)

    padded_mels = torch.zeros(len(batch), n_mels, max_mel_len)
    padded_tokens = torch.zeros(len(batch), max_token_len, dtype=torch.long)

    for i, item in enumerate(batch):
        mel = item["mel"]
        padded_mels[i, :, :mel.size(1)] = mel
        tokens = item["tokens"]
        padded_tokens[i, :len(tokens)] = tokens

    return {
        "mels": padded_mels,
        "mel_lengths": torch.LongTensor(mel_lengths),
        "tokens": padded_tokens,
        "token_lengths": torch.LongTensor(token_lengths),
    }


def collate_tts_batch(batch):
    """Collate function for TTS with dynamic padding."""
    mel_lengths = [item["mel_length"] for item in batch]
    text_lengths = [item["text_length"] for item in batch]
    max_mel_len = max(mel_lengths)
    max_text_len = max(text_lengths)
    n_mels = batch[0]["mel"].size(0)

    padded_mels = torch.zeros(len(batch), n_mels, max_mel_len)
    padded_texts = torch.zeros(len(batch), max_text_len, dtype=torch.long)

    for i, item in enumerate(batch):
        padded_mels[i, :, :item["mel"].size(1)] = item["mel"]
        padded_texts[i, :item["text"].size(0)] = item["text"]

    return {
        "mels": padded_mels,
        "mel_lengths": torch.LongTensor(mel_lengths),
        "texts": padded_texts,
        "text_lengths": torch.LongTensor(text_lengths),
    }


def create_stt_dataloaders(data_dir: str, batch_size: int = 16,
                           num_workers: int = 4) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation DataLoaders for STT.

    Supports two data formats:
    1. JSONL manifest (manifest.jsonl in data_dir) - custom generated data
    2. LibriSpeech directory structure (speaker/chapter/trans.txt)
    """
    manifest_path = os.path.join(data_dir, "manifest.jsonl")

    if os.path.exists(manifest_path):
        # Use manifest-based dataset, split 90/10 for train/val
        full_dataset = ManifestDataset(manifest_path, augment=True)
        val_dataset_raw = ManifestDataset(manifest_path, augment=False)

        total = len(full_dataset)
        train_size = int(0.9 * total)
        val_size = total - train_size

        train_dataset, _ = torch.utils.data.random_split(full_dataset, [train_size, val_size])
        _, val_dataset = torch.utils.data.random_split(val_dataset_raw, [train_size, val_size])

        print(f"Using manifest dataset: {train_size} train, {val_size} val")
    else:
        train_dataset = LibriSpeechDataset(data_dir, split="train-clean-100", augment=True)
        val_dataset = LibriSpeechDataset(data_dir, split="dev-clean", augment=False)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, collate_fn=collate_stt_batch,
        pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate_stt_batch,
        pin_memory=True,
    )

    return train_loader, val_loader


def create_tts_dataloaders(data_dir: str, batch_size: int = 16,
                           num_workers: int = 4) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation DataLoaders for TTS."""
    dataset = LJSpeechDataset(data_dir)

    # Split 95/5
    train_size = int(0.95 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, collate_fn=collate_tts_batch,
        pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate_tts_batch,
        pin_memory=True,
    )

    return train_loader, val_loader
