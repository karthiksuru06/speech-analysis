"""
Vocoder module - Supports both Griffin-Lim and HiFi-GAN neural vocoder.
Griffin-Lim: Mathematical approximation (fallback)
HiFi-GAN: Neural vocoder for near-human quality (preferred)
"""

import os
import numpy as np
import torch
from typing import Optional


class GriffinLimVocoder:
    """
    Griffin-Lim vocoder for converting mel spectrograms to audio waveforms.
    Uses iterative STFT phase reconstruction.
    """

    def __init__(self, n_fft: int = 1024, hop_length: int = 256,
                 win_length: int = 1024, n_mels: int = 80,
                 sample_rate: int = 16000, n_iter: int = 60,
                 power: float = 1.5):
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mels = n_mels
        self.sample_rate = sample_rate
        self.n_iter = n_iter
        self.power = power

        # Create mel filterbank
        self.mel_basis = self._create_mel_filterbank()
        self.mel_basis_inv = np.linalg.pinv(self.mel_basis)

    def _create_mel_filterbank(self) -> np.ndarray:
        """Create mel-scale filterbank matrix."""
        n_freqs = self.n_fft // 2 + 1

        # Mel scale conversion
        def hz_to_mel(hz):
            return 2595.0 * np.log10(1.0 + hz / 700.0)

        def mel_to_hz(mel):
            return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

        mel_low = hz_to_mel(0)
        mel_high = hz_to_mel(self.sample_rate / 2)
        mel_points = np.linspace(mel_low, mel_high, self.n_mels + 2)
        hz_points = mel_to_hz(mel_points)

        freqs = np.linspace(0, self.sample_rate / 2, n_freqs)
        filterbank = np.zeros((self.n_mels, n_freqs))

        for i in range(self.n_mels):
            lower = hz_points[i]
            center = hz_points[i + 1]
            upper = hz_points[i + 2]

            for j, freq in enumerate(freqs):
                if lower <= freq <= center:
                    filterbank[i, j] = (freq - lower) / (center - lower + 1e-10)
                elif center < freq <= upper:
                    filterbank[i, j] = (upper - freq) / (upper - center + 1e-10)

        return filterbank

    def mel_to_linear(self, mel_spectrogram: np.ndarray) -> np.ndarray:
        """Convert mel spectrogram back to linear spectrogram."""
        return np.maximum(1e-10, np.dot(self.mel_basis_inv, mel_spectrogram))

    def griffin_lim(self, spectrogram: np.ndarray) -> np.ndarray:
        """
        Griffin-Lim iterative phase reconstruction.
        Args:
            spectrogram: (n_freqs, T) magnitude spectrogram
        Returns:
            (samples,) reconstructed waveform
        """
        angles = np.exp(2j * np.pi * np.random.rand(*spectrogram.shape))
        S_complex = spectrogram * angles
        window = np.hanning(self.win_length)

        for _ in range(self.n_iter):
            # Inverse STFT
            audio = self._istft(S_complex, window)
            # Forward STFT
            S_est = self._stft(audio, window)
            # Update phase
            angles = np.exp(1j * np.angle(S_est))
            S_complex = spectrogram * angles

        audio = self._istft(S_complex, window)
        return np.real(audio).astype(np.float32)

    def _stft(self, audio: np.ndarray, window: np.ndarray) -> np.ndarray:
        """Short-time Fourier transform."""
        # Pad audio (use 'constant' if audio is too short for 'reflect')
        pad_length = self.n_fft // 2
        if len(audio) >= 2:
            audio = np.pad(audio, (pad_length, pad_length), mode='reflect')
        else:
            audio = np.pad(audio, (pad_length, pad_length), mode='constant')

        n_frames = 1 + (len(audio) - self.n_fft) // self.hop_length
        frames = np.zeros((self.n_fft, n_frames), dtype=np.complex128)

        for i in range(n_frames):
            start = i * self.hop_length
            frame = audio[start:start + self.n_fft] * window
            frames[:, i] = np.fft.fft(frame)

        return frames[:self.n_fft // 2 + 1]

    def _istft(self, stft_matrix: np.ndarray, window: np.ndarray) -> np.ndarray:
        """Inverse short-time Fourier transform."""
        n_frames = stft_matrix.shape[1]
        expected_length = self.n_fft + self.hop_length * (n_frames - 1)

        # Reconstruct full spectrum
        full_stft = np.zeros((self.n_fft, n_frames), dtype=np.complex128)
        full_stft[:self.n_fft // 2 + 1] = stft_matrix
        full_stft[self.n_fft // 2 + 1:] = np.conj(stft_matrix[-2:0:-1])

        audio = np.zeros(expected_length)
        window_sum = np.zeros(expected_length)

        for i in range(n_frames):
            start = i * self.hop_length
            audio[start:start + self.n_fft] += np.real(np.fft.ifft(full_stft[:, i])) * window
            window_sum[start:start + self.n_fft] += window ** 2

        # Normalize
        nonzero = window_sum > 1e-10
        audio[nonzero] /= window_sum[nonzero]

        # Remove padding
        pad = self.n_fft // 2
        return audio[pad:-pad] if pad > 0 else audio

    def mel_to_audio(self, mel_spectrogram, denormalize: bool = True) -> np.ndarray:
        """
        Convert mel spectrogram to audio waveform.
        Args:
            mel_spectrogram: (n_mels, T) mel spectrogram (torch.Tensor or np.ndarray)
            denormalize: whether to denormalize from log scale
        Returns:
            (samples,) audio waveform as numpy array
        """
        if isinstance(mel_spectrogram, torch.Tensor):
            mel_spectrogram = mel_spectrogram.cpu().numpy()

        if mel_spectrogram.ndim == 3:
            mel_spectrogram = mel_spectrogram.squeeze(0)

        # Handle edge case: very short mel (< 4 frames can't be processed by Griffin-Lim)
        min_frames = max(4, self.n_fft // self.hop_length + 1)
        if mel_spectrogram.shape[1] < min_frames:
            # Pad with repeated frames to reach minimum length
            pad_width = min_frames - mel_spectrogram.shape[1]
            mel_spectrogram = np.pad(
                mel_spectrogram, ((0, 0), (0, pad_width)), mode='edge'
            )

        # Denormalize from log mel
        if denormalize:
            mel_spectrogram = np.exp(mel_spectrogram)

        # Raise to power for better quality
        mel_spectrogram = mel_spectrogram ** self.power

        # Convert mel to linear spectrogram
        linear_spec = self.mel_to_linear(mel_spectrogram)

        # Griffin-Lim reconstruction
        audio = self.griffin_lim(linear_spec)

        # Normalize audio to [-1, 1]
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val

        return audio


class HiFiGANVocoder:
    """
    HiFi-GAN neural vocoder wrapper.
    Uses the HiFi-GAN generator for high-quality mel-to-audio conversion.
    Falls back to Griffin-Lim if no trained checkpoint is available.
    """

    def __init__(self, checkpoint_path: Optional[str] = None,
                 n_mels: int = 80, device: str = 'cpu',
                 n_fft: int = 1024, hop_length: int = 256,
                 win_length: int = 1024, sample_rate: int = 16000):
        self.device = torch.device(device)
        self.n_mels = n_mels
        self.model = None
        self._use_neural = False

        # Try to load HiFi-GAN generator
        if checkpoint_path and os.path.exists(checkpoint_path):
            try:
                from .hifi_gan import HiFiGANGenerator
                self.model = HiFiGANGenerator(n_mels=n_mels).to(self.device)
                checkpoint = torch.load(checkpoint_path, map_location=self.device)
                if isinstance(checkpoint, dict) and 'generator' in checkpoint:
                    self.model.load_state_dict(checkpoint['generator'])
                elif isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    self.model.load_state_dict(checkpoint)
                self.model.eval()
                self._use_neural = True
                print("HiFi-GAN vocoder loaded successfully.")
            except Exception as e:
                print(f"Failed to load HiFi-GAN: {e}. Falling back to Griffin-Lim.")
                self.model = None
        else:
            print("No HiFi-GAN checkpoint found. Using Griffin-Lim fallback.")

        # Griffin-Lim fallback
        self.griffin_lim = GriffinLimVocoder(
            n_fft=n_fft, hop_length=hop_length,
            win_length=win_length, n_mels=n_mels,
            sample_rate=sample_rate,
        )

    @property
    def is_neural(self) -> bool:
        return self._use_neural

    @torch.no_grad()
    def mel_to_audio(self, mel_spectrogram, denormalize: bool = True) -> np.ndarray:
        """
        Convert mel spectrogram to audio.
        Uses HiFi-GAN if available, otherwise Griffin-Lim.
        """
        if self._use_neural and self.model is not None:
            return self._neural_vocode(mel_spectrogram)
        else:
            return self.griffin_lim.mel_to_audio(mel_spectrogram, denormalize=denormalize)

    def _neural_vocode(self, mel_spectrogram) -> np.ndarray:
        """Generate audio using HiFi-GAN."""
        if isinstance(mel_spectrogram, np.ndarray):
            mel_spectrogram = torch.FloatTensor(mel_spectrogram)

        if mel_spectrogram.dim() == 2:
            mel_spectrogram = mel_spectrogram.unsqueeze(0)

        mel_spectrogram = mel_spectrogram.to(self.device)
        audio = self.model(mel_spectrogram)  # (B, 1, T)
        audio = audio.squeeze().cpu().numpy()

        # Normalize
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val

        return audio.astype(np.float32)
