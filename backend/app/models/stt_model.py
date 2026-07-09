"""
Speech-to-Text Model - Custom from-scratch implementation
Architecture: CNN Feature Extractor + Bidirectional GRU Encoder + CTC Decoder
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict


# Character vocabulary
VOCAB = {
    '<blank>': 0, ' ': 1, "'": 2,
    'a': 3, 'b': 4, 'c': 5, 'd': 6, 'e': 7, 'f': 8, 'g': 9,
    'h': 10, 'i': 11, 'j': 12, 'k': 13, 'l': 14, 'm': 15, 'n': 16,
    'o': 17, 'p': 18, 'q': 19, 'r': 20, 's': 21, 't': 22, 'u': 23,
    'v': 24, 'w': 25, 'x': 26, 'y': 27, 'z': 28, '-': 29, '.': 30,
}
IDX_TO_CHAR = {v: k for k, v in VOCAB.items()}
VOCAB_SIZE = len(VOCAB)
BLANK_IDX = 0


class CNNFeatureExtractor(nn.Module):
    """3-layer CNN for extracting features from mel spectrograms."""

    def __init__(self, in_channels: int = 1):
        super().__init__()
        # stride=(2,1): downsample frequency but preserve time resolution for CTC
        self.conv_layers = nn.Sequential(
            # Layer 1: 1 -> 32 channels
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=(2, 1), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),

            # Layer 2: 32 -> 64 channels
            nn.Conv2d(32, 64, kernel_size=3, stride=(2, 1), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),

            # Layer 3: 64 -> 128 channels
            nn.Conv2d(64, 128, kernel_size=3, stride=(2, 1), padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 1, n_mels, time) mel spectrogram
        Returns:
            (batch, time', features) flattened CNN output
        """
        x = self.conv_layers(x)  # (B, 128, n_mels/8, time/8)
        batch, channels, freq, time = x.size()
        x = x.permute(0, 3, 1, 2)  # (B, time, channels, freq)
        x = x.contiguous().view(batch, time, channels * freq)  # (B, time, features)
        return x


class BiGRUEncoder(nn.Module):
    """5-layer Bidirectional GRU encoder."""

    def __init__(self, input_size: int, hidden_size: int = 512,
                 num_layers: int = 5, dropout: float = 0.3):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.layer_norm = nn.LayerNorm(hidden_size * 2)

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (batch, time, features)
            lengths: actual sequence lengths for packing
        Returns:
            (batch, time, hidden_size*2) encoder output
        """
        if lengths is not None:
            x = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu().clamp(min=1), batch_first=True, enforce_sorted=False
            )

        output, _ = self.gru(x)

        if lengths is not None:
            output, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True)

        output = self.layer_norm(output)
        return output


class SpeechToTextModel(nn.Module):
    """
    Complete STT model: CNN + BiGRU + FC + CTC
    """

    def __init__(self, n_mels: int = 80, hidden_size: int = 512,
                 num_gru_layers: int = 5, dropout: float = 0.3,
                 vocab_size: int = VOCAB_SIZE):
        super().__init__()
        self.n_mels = n_mels
        self.vocab_size = vocab_size

        # CNN feature extractor
        self.cnn = CNNFeatureExtractor(in_channels=1)

        # Calculate CNN output size: n_mels/8 * 128 channels
        cnn_output_size = 128 * (n_mels // 8)

        # Projection to GRU input size
        self.fc_input = nn.Linear(cnn_output_size, hidden_size)

        # Bidirectional GRU encoder
        self.encoder = BiGRUEncoder(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_gru_layers,
            dropout=dropout,
        )

        # Output projection to vocabulary
        self.fc_output = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, vocab_size),
        )

    def forward(self, x: torch.Tensor,
                input_lengths: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, n_mels, time) mel spectrogram
            input_lengths: (batch,) original time lengths
        Returns:
            logits: (batch, time', vocab_size)
            output_lengths: (batch,) compressed time lengths
        """
        # Add channel dimension: (B, 1, n_mels, time)
        x = x.unsqueeze(1)

        # CNN feature extraction
        x = self.cnn(x)  # (B, time', features)

        # Project to GRU input size
        x = self.fc_input(x)  # (B, time', hidden)

        # CNN uses stride=(2,1): frequency is downsampled but time is preserved
        if input_lengths is not None:
            output_lengths = input_lengths
        else:
            output_lengths = torch.full(
                (x.size(0),), x.size(1), dtype=torch.long, device=x.device
            )

        # BiGRU encoding
        x = self.encoder(x, output_lengths)  # (B, time', hidden*2)

        # Output projection
        logits = self.fc_output(x)  # (B, time', vocab_size)

        return logits, output_lengths

    def greedy_decode(self, logits: torch.Tensor) -> List[str]:
        """Greedy CTC decoding."""
        predictions = torch.argmax(logits, dim=-1)  # (B, T)
        decoded = []

        for pred in predictions:
            chars = []
            prev = BLANK_IDX
            for idx in pred:
                idx = idx.item()
                if idx != BLANK_IDX and idx != prev:
                    char = IDX_TO_CHAR.get(idx, '')
                    chars.append(char)
                prev = idx
            decoded.append(''.join(chars))

        return decoded

    def greedy_decode_with_confidence(self, logits: torch.Tensor) -> List[Dict]:
        """
        Greedy CTC decoding with per-character confidence scores.
        Returns list of dicts with 'text' and 'char_confidences'.
        """
        probs = F.softmax(logits, dim=-1)  # (B, T, vocab)
        predictions = torch.argmax(logits, dim=-1)  # (B, T)
        decoded = []

        for b in range(predictions.size(0)):
            chars = []
            confidences = []
            prev = BLANK_IDX

            for t in range(predictions.size(1)):
                idx = predictions[b, t].item()
                conf = probs[b, t, idx].item()

                if idx != BLANK_IDX and idx != prev:
                    char = IDX_TO_CHAR.get(idx, '')
                    chars.append(char)
                    confidences.append(conf)
                prev = idx

            # Aggregate to word-level confidence
            text = ''.join(chars)
            words = text.split()
            word_confidences = []
            char_idx = 0
            for word in words:
                word_confs = []
                for _ in word:
                    if char_idx < len(confidences):
                        word_confs.append(confidences[char_idx])
                    char_idx += 1
                # Skip space
                char_idx += 1
                avg_conf = sum(word_confs) / max(len(word_confs), 1)
                word_confidences.append({
                    'word': word,
                    'confidence': round(avg_conf, 3),
                })

            decoded.append({
                'text': text,
                'word_confidences': word_confidences,
            })

        return decoded

    def beam_search_decode(self, logits: torch.Tensor, beam_width: int = 10,
                           lm=None, lm_weight: float = 0.3) -> List[str]:
        """Beam search CTC decoding with optional LM fusion."""
        log_probs = F.log_softmax(logits, dim=-1)
        decoded = []

        for seq_log_probs in log_probs:
            if lm is not None:
                from .language_model import lm_beam_search_decode
                results = lm_beam_search_decode(
                    seq_log_probs, IDX_TO_CHAR, self.vocab_size,
                    blank_idx=BLANK_IDX, beam_width=beam_width,
                    lm=lm, lm_weight=lm_weight,
                )
                decoded.append(results[0][0] if results else '')
            else:
                # Standard beam search without LM
                beams = [('', 0.0)]

                for t in range(seq_log_probs.size(0)):
                    new_beams = {}
                    for prefix, score in beams:
                        for c in range(self.vocab_size):
                            char = IDX_TO_CHAR.get(c, '')
                            new_score = score + seq_log_probs[t, c].item()

                            if c == BLANK_IDX:
                                new_prefix = prefix
                            elif len(prefix) > 0 and char == prefix[-1]:
                                new_prefix = prefix
                            else:
                                new_prefix = prefix + char

                            if new_prefix in new_beams:
                                new_beams[new_prefix] = max(new_beams[new_prefix], new_score)
                            else:
                                new_beams[new_prefix] = new_score

                    beams = sorted(new_beams.items(), key=lambda x: x[1], reverse=True)[:beam_width]

                decoded.append(beams[0][0] if beams else '')

        return decoded

    @torch.no_grad()
    def transcribe(self, mel_spectrogram: torch.Tensor,
                   input_lengths: Optional[torch.Tensor] = None,
                   use_beam_search: bool = False,
                   beam_width: int = 10,
                   lm=None, lm_weight: float = 0.3,
                   return_confidence: bool = False) -> List:
        """
        Full inference pipeline.
        Args:
            mel_spectrogram: (batch, n_mels, time)
            input_lengths: optional lengths
            use_beam_search: use beam search instead of greedy
            beam_width: beam width for beam search
            lm: optional language model for beam search fusion
            lm_weight: LM interpolation weight
            return_confidence: return per-word confidence scores
        Returns:
            List of transcribed strings (or dicts if return_confidence=True)
        """
        self.eval()
        logits, _ = self.forward(mel_spectrogram, input_lengths)

        if return_confidence:
            return self.greedy_decode_with_confidence(logits)
        elif use_beam_search:
            return self.beam_search_decode(logits, beam_width, lm=lm, lm_weight=lm_weight)
        else:
            return self.greedy_decode(logits)
