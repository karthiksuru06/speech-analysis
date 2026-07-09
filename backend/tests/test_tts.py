"""Tests for TTS model and API."""

import torch
import numpy as np
import pytest
from app.models.tts_model import TextToSpeechModel, TTS_VOCAB_SIZE, text_to_sequence
from app.models.vocoder import GriffinLimVocoder


def test_text_to_sequence():
    """Test text tokenization."""
    seq = text_to_sequence("hello world")
    assert isinstance(seq, list)
    assert len(seq) > 0
    assert all(isinstance(i, int) for i in seq)


def test_tts_model_forward():
    """Test TTS model forward pass."""
    model = TextToSpeechModel(
        vocab_size=TTS_VOCAB_SIZE, n_mels=80,
        decoder_dim=256, encoder_conv_channels=128,
        encoder_lstm_hidden=64, max_decoder_steps=50,
    )
    text = torch.randint(0, TTS_VOCAB_SIZE, (2, 10))
    text_lengths = torch.tensor([10, 8])
    mel_target = torch.randn(2, 80, 20)
    mel_lengths = torch.tensor([20, 15])

    output = model(text, text_lengths, mel_target, mel_lengths)

    assert 'mel_output' in output
    assert 'mel_postnet' in output
    assert 'stop_output' in output
    assert 'alignments' in output
    assert output['mel_output'].shape == (2, 80, 20)


def test_tts_synthesize():
    """Test TTS inference."""
    model = TextToSpeechModel(
        vocab_size=TTS_VOCAB_SIZE, n_mels=80,
        decoder_dim=256, encoder_conv_channels=128,
        encoder_lstm_hidden=64, max_decoder_steps=10,
    )
    seq = text_to_sequence("hi")
    text_tensor = torch.LongTensor(seq)
    result = model.synthesize(text_tensor)
    assert 'mel_postnet' in result
    assert result['mel_postnet'].dim() == 3


def test_griffin_lim_vocoder():
    """Test vocoder mel-to-audio conversion."""
    vocoder = GriffinLimVocoder(n_iter=5)
    mel = np.random.randn(80, 50).astype(np.float32)
    audio = vocoder.mel_to_audio(mel, denormalize=False)
    assert isinstance(audio, np.ndarray)
    assert len(audio) > 0
    assert audio.dtype == np.float32


def test_vocoder_with_torch_tensor():
    """Test vocoder accepts torch tensors."""
    vocoder = GriffinLimVocoder(n_iter=5)
    mel = torch.randn(1, 80, 30)
    audio = vocoder.mel_to_audio(mel, denormalize=False)
    assert isinstance(audio, np.ndarray)
