"""Tests for STT model and API."""

import torch
import numpy as np
import pytest
from app.models.stt_model import SpeechToTextModel, VOCAB_SIZE, VOCAB, IDX_TO_CHAR
from app.training.evaluate import compute_wer, compute_cer


def test_stt_model_forward():
    """Test STT model forward pass shape."""
    model = SpeechToTextModel(n_mels=80, hidden_size=256, num_gru_layers=2)
    batch_size, n_mels, time_steps = 2, 80, 100
    x = torch.randn(batch_size, n_mels, time_steps)
    lengths = torch.tensor([100, 80])

    logits, output_lengths = model(x, lengths)

    assert logits.dim() == 3
    assert logits.size(0) == batch_size
    assert logits.size(2) == VOCAB_SIZE
    assert output_lengths.size(0) == batch_size


def test_stt_greedy_decode():
    """Test greedy CTC decoding."""
    model = SpeechToTextModel(n_mels=80, hidden_size=128, num_gru_layers=1)
    x = torch.randn(1, 80, 50)
    logits, _ = model(x)
    result = model.greedy_decode(logits)
    assert isinstance(result, list)
    assert len(result) == 1
    assert isinstance(result[0], str)


def test_stt_transcribe():
    """Test full transcription pipeline."""
    model = SpeechToTextModel(n_mels=80, hidden_size=128, num_gru_layers=1)
    x = torch.randn(1, 80, 100)
    result = model.transcribe(x)
    assert isinstance(result, list)


def test_vocab_mapping():
    """Test vocabulary is consistent."""
    assert len(VOCAB) == VOCAB_SIZE
    assert VOCAB['<blank>'] == 0
    for char, idx in VOCAB.items():
        assert IDX_TO_CHAR[idx] == char


def test_wer_computation():
    """Test WER metric."""
    refs = ["hello world", "the cat sat"]
    hyps = ["hello world", "the cat sat"]
    assert compute_wer(refs, hyps) == 0.0

    hyps_bad = ["goodbye world", "a dog stood"]
    wer = compute_wer(refs, hyps_bad)
    assert wer > 0


def test_cer_computation():
    """Test CER metric."""
    refs = ["hello"]
    hyps = ["hello"]
    assert compute_cer(refs, hyps) == 0.0

    hyps_bad = ["helo"]
    cer = compute_cer(refs, hyps_bad)
    assert cer > 0
