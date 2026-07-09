"""
Text-to-Speech Model - Custom Tacotron2-style implementation from scratch
Architecture: Text Encoder + Location-Sensitive Attention + Autoregressive Decoder + Post-Net
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


# TTS Character vocabulary
TTS_VOCAB = {
    '<pad>': 0, ' ': 1, '!': 2, '"': 3, "'": 4, '(': 5, ')': 6,
    ',': 7, '-': 8, '.': 9, ':': 10, ';': 11, '?': 12,
    'a': 13, 'b': 14, 'c': 15, 'd': 16, 'e': 17, 'f': 18, 'g': 19,
    'h': 20, 'i': 21, 'j': 22, 'k': 23, 'l': 24, 'm': 25, 'n': 26,
    'o': 27, 'p': 28, 'q': 29, 'r': 30, 's': 31, 't': 32, 'u': 33,
    'v': 34, 'w': 35, 'x': 36, 'y': 37, 'z': 38,
}
TTS_VOCAB_SIZE = len(TTS_VOCAB)


def text_to_sequence(text: str) -> list:
    """Convert text string to sequence of character indices."""
    text = text.lower().strip()
    return [TTS_VOCAB.get(c, 0) for c in text if c in TTS_VOCAB]


class TextEncoder(nn.Module):
    """
    Character embedding + 3 Conv1D layers + Bidirectional LSTM
    """

    def __init__(self, vocab_size: int = TTS_VOCAB_SIZE, embed_dim: int = 256,
                 conv_channels: int = 512, conv_kernel: int = 5,
                 lstm_hidden: int = 256, dropout: float = 0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # 3 Conv1D layers with BatchNorm
        convolutions = []
        in_channels = embed_dim
        for _ in range(3):
            convolutions.extend([
                nn.Conv1d(in_channels, conv_channels, conv_kernel, padding=conv_kernel // 2),
                nn.BatchNorm1d(conv_channels),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            in_channels = conv_channels
        self.convolutions = nn.Sequential(*convolutions)

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            conv_channels, lstm_hidden, num_layers=1,
            batch_first=True, bidirectional=True
        )

    def forward(self, text: torch.Tensor, text_lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            text: (batch, max_text_len) character indices
            text_lengths: (batch,) actual lengths
        Returns:
            (batch, max_text_len, 512) encoder output
        """
        x = self.embedding(text)  # (B, T, embed_dim)
        x = x.transpose(1, 2)  # (B, embed_dim, T)
        x = self.convolutions(x)  # (B, conv_channels, T)
        x = x.transpose(1, 2)  # (B, T, conv_channels)

        if text_lengths is not None:
            x = nn.utils.rnn.pack_padded_sequence(
                x, text_lengths.cpu().clamp(min=1), batch_first=True, enforce_sorted=False
            )

        x, _ = self.lstm(x)

        if text_lengths is not None:
            x, _ = nn.utils.rnn.pad_packed_sequence(x, batch_first=True)

        return x  # (B, T, 512)


class LocationSensitiveAttention(nn.Module):
    """
    Location-sensitive attention mechanism.
    Combines content-based and location-based attention scoring.
    """

    def __init__(self, encoder_dim: int = 512, decoder_dim: int = 1024,
                 attention_dim: int = 128, attention_filters: int = 128,
                 attention_kernel: int = 31):
        super().__init__()
        self.query_layer = nn.Linear(decoder_dim, attention_dim, bias=False)
        self.memory_layer = nn.Linear(encoder_dim, attention_dim, bias=False)
        self.location_conv = nn.Conv1d(
            1, attention_filters, attention_kernel,
            padding=attention_kernel // 2, bias=False
        )
        self.location_layer = nn.Linear(attention_filters, attention_dim, bias=False)
        self.v = nn.Linear(attention_dim, 1, bias=False)
        self.score_mask_value = -float("inf")

    def forward(self, query: torch.Tensor, memory: torch.Tensor,
                prev_attention: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: (B, decoder_dim) decoder state
            memory: (B, T_enc, encoder_dim) encoder outputs
            prev_attention: (B, T_enc) previous attention weights
            mask: (B, T_enc) padding mask
        Returns:
            context: (B, encoder_dim)
            attention_weights: (B, T_enc)
        """
        # Content-based scoring
        processed_query = self.query_layer(query.unsqueeze(1))  # (B, 1, attn_dim)
        processed_memory = self.memory_layer(memory)  # (B, T_enc, attn_dim)

        # Location-based scoring
        location_input = prev_attention.unsqueeze(1)  # (B, 1, T_enc)
        processed_location = self.location_conv(location_input)  # (B, filters, T_enc)
        processed_location = self.location_layer(processed_location.transpose(1, 2))  # (B, T_enc, attn_dim)

        # Combined energy
        energy = self.v(torch.tanh(
            processed_query + processed_memory + processed_location
        )).squeeze(-1)  # (B, T_enc)

        if mask is not None:
            energy.masked_fill_(mask, self.score_mask_value)

        attention_weights = F.softmax(energy, dim=-1)  # (B, T_enc)
        context = torch.bmm(attention_weights.unsqueeze(1), memory).squeeze(1)  # (B, encoder_dim)

        return context, attention_weights


class PreNet(nn.Module):
    """Pre-net: 2 FC layers with dropout (always on)."""

    def __init__(self, in_dim: int, sizes: list = [256, 256]):
        super().__init__()
        layers = []
        prev = in_dim
        for size in sizes:
            layers.append(nn.Linear(prev, size))
            prev = size
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = F.dropout(F.relu(layer(x)), p=0.5, training=True)  # Dropout always on
        return x


class PostNet(nn.Module):
    """
    Post-net: 5 Conv1D layers for mel spectrogram refinement.
    """

    def __init__(self, n_mels: int = 80, postnet_channels: int = 512,
                 postnet_kernel: int = 5, num_layers: int = 5):
        super().__init__()
        layers = []

        # First layer
        layers.extend([
            nn.Conv1d(n_mels, postnet_channels, postnet_kernel, padding=postnet_kernel // 2),
            nn.BatchNorm1d(postnet_channels),
            nn.Tanh(),
            nn.Dropout(0.5),
        ])

        # Middle layers
        for _ in range(num_layers - 2):
            layers.extend([
                nn.Conv1d(postnet_channels, postnet_channels, postnet_kernel, padding=postnet_kernel // 2),
                nn.BatchNorm1d(postnet_channels),
                nn.Tanh(),
                nn.Dropout(0.5),
            ])

        # Last layer
        layers.extend([
            nn.Conv1d(postnet_channels, n_mels, postnet_kernel, padding=postnet_kernel // 2),
            nn.BatchNorm1d(n_mels),
            nn.Dropout(0.5),
        ])

        self.postnet = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args: x: (B, n_mels, T_mel)
        Returns: (B, n_mels, T_mel) residual correction
        """
        return self.postnet(x)


class Decoder(nn.Module):
    """Autoregressive decoder with pre-net, attention, LSTM, and projections."""

    def __init__(self, n_mels: int = 80, encoder_dim: int = 512,
                 decoder_dim: int = 1024, prenet_dim: int = 256,
                 attention_dim: int = 128, attention_filters: int = 128,
                 attention_kernel: int = 31, max_decoder_steps: int = 1000):
        super().__init__()
        self.n_mels = n_mels
        self.encoder_dim = encoder_dim
        self.decoder_dim = decoder_dim
        self.max_decoder_steps = max_decoder_steps

        self.prenet = PreNet(n_mels, [prenet_dim, prenet_dim])

        self.attention = LocationSensitiveAttention(
            encoder_dim, decoder_dim, attention_dim,
            attention_filters, attention_kernel
        )

        # 2-layer LSTM
        self.lstm = nn.LSTMCell(prenet_dim + encoder_dim, decoder_dim)
        self.lstm2 = nn.LSTMCell(decoder_dim, decoder_dim)

        # Output projections
        self.mel_projection = nn.Linear(decoder_dim + encoder_dim, n_mels)
        self.stop_projection = nn.Linear(decoder_dim + encoder_dim, 1)

    def _init_states(self, memory: torch.Tensor):
        """Initialize decoder states."""
        B = memory.size(0)
        T_enc = memory.size(1)
        device = memory.device

        self.h1 = torch.zeros(B, self.decoder_dim, device=device)
        self.c1 = torch.zeros(B, self.decoder_dim, device=device)
        self.h2 = torch.zeros(B, self.decoder_dim, device=device)
        self.c2 = torch.zeros(B, self.decoder_dim, device=device)

        self.attention_weights = torch.zeros(B, T_enc, device=device)
        self.context = torch.zeros(B, self.encoder_dim, device=device)

    def decode_step(self, prenet_output: torch.Tensor,
                    memory: torch.Tensor,
                    mask: Optional[torch.Tensor] = None):
        """Single decoder step."""
        # LSTM layer 1
        lstm_input = torch.cat([prenet_output, self.context], dim=-1)
        self.h1, self.c1 = self.lstm(lstm_input, (self.h1, self.c1))

        # LSTM layer 2
        self.h2, self.c2 = self.lstm2(self.h1, (self.h2, self.c2))

        # Attention
        self.context, self.attention_weights = self.attention(
            self.h2, memory, self.attention_weights, mask
        )

        # Projections
        decoder_output = torch.cat([self.h2, self.context], dim=-1)
        mel_output = self.mel_projection(decoder_output)
        stop_output = self.stop_projection(decoder_output).squeeze(-1)

        return mel_output, stop_output, self.attention_weights

    def forward(self, memory: torch.Tensor, mel_target: torch.Tensor,
                mask: Optional[torch.Tensor] = None):
        """
        Training forward pass with teacher forcing.
        Args:
            memory: (B, T_enc, encoder_dim)
            mel_target: (B, n_mels, T_mel)
            mask: (B, T_enc) encoder padding mask
        """
        self._init_states(memory)

        # Prepend zero frame
        go_frame = torch.zeros(memory.size(0), self.n_mels, device=memory.device)
        mel_inputs = torch.cat([go_frame.unsqueeze(2), mel_target], dim=2)  # (B, n_mels, T_mel+1)
        mel_inputs = mel_inputs.transpose(1, 2)  # (B, T_mel+1, n_mels)

        mel_outputs, stop_outputs, alignments = [], [], []

        for t in range(mel_target.size(2)):
            prenet_output = self.prenet(mel_inputs[:, t])
            mel_out, stop_out, attn_weights = self.decode_step(prenet_output, memory, mask)
            mel_outputs.append(mel_out)
            stop_outputs.append(stop_out)
            alignments.append(attn_weights)

        mel_outputs = torch.stack(mel_outputs, dim=2)  # (B, n_mels, T_mel)
        stop_outputs = torch.stack(stop_outputs, dim=1)  # (B, T_mel)
        alignments = torch.stack(alignments, dim=1)  # (B, T_mel, T_enc)

        return mel_outputs, stop_outputs, alignments

    @torch.no_grad()
    def inference(self, memory: torch.Tensor,
                  mask: Optional[torch.Tensor] = None):
        """Autoregressive inference."""
        self._init_states(memory)

        mel_input = torch.zeros(memory.size(0), self.n_mels, device=memory.device)
        mel_outputs, stop_outputs, alignments = [], [], []

        for _ in range(self.max_decoder_steps):
            prenet_output = self.prenet(mel_input)
            mel_out, stop_out, attn_weights = self.decode_step(prenet_output, memory, mask)
            mel_outputs.append(mel_out)
            stop_outputs.append(stop_out)
            alignments.append(attn_weights)
            mel_input = mel_out

            if torch.sigmoid(stop_out).item() > 0.5:
                break

        mel_outputs = torch.stack(mel_outputs, dim=2)
        stop_outputs = torch.stack(stop_outputs, dim=1)
        alignments = torch.stack(alignments, dim=1)

        return mel_outputs, stop_outputs, alignments


class SpeakerEncoder(nn.Module):
    """Speaker embedding module for multi-speaker TTS and voice adaptation."""

    def __init__(self, num_speakers: int = 10, embed_dim: int = 128,
                 encoder_dim: int = 512):
        super().__init__()
        self.num_speakers = num_speakers
        self.embedding = nn.Embedding(num_speakers, embed_dim)
        self.projection = nn.Linear(embed_dim, encoder_dim)

    def forward(self, speaker_id: torch.Tensor) -> torch.Tensor:
        """
        Args: speaker_id: (B,) speaker index
        Returns: (B, encoder_dim) speaker embedding
        """
        embed = self.embedding(speaker_id)
        return self.projection(embed)


class TextToSpeechModel(nn.Module):
    """
    Complete TTS model with multi-speaker support:
    TextEncoder + Speaker Embedding + Decoder (with Attention) + PostNet
    """

    def __init__(self, vocab_size: int = TTS_VOCAB_SIZE, embed_dim: int = 256,
                 encoder_conv_channels: int = 512, encoder_conv_kernel: int = 5,
                 encoder_lstm_hidden: int = 256, n_mels: int = 80,
                 decoder_dim: int = 1024, prenet_dim: int = 256,
                 attention_dim: int = 128, attention_filters: int = 128,
                 attention_kernel: int = 31, postnet_channels: int = 512,
                 max_decoder_steps: int = 1000,
                 num_speakers: int = 10, speaker_embed_dim: int = 128):
        super().__init__()
        self.n_mels = n_mels
        self.num_speakers = num_speakers
        encoder_dim = encoder_lstm_hidden * 2  # Bidirectional

        self.encoder = TextEncoder(
            vocab_size, embed_dim, encoder_conv_channels,
            encoder_conv_kernel, encoder_lstm_hidden
        )

        # Speaker encoder for multi-speaker support
        self.speaker_encoder = SpeakerEncoder(num_speakers, speaker_embed_dim, encoder_dim)

        self.decoder = Decoder(
            n_mels, encoder_dim, decoder_dim, prenet_dim,
            attention_dim, attention_filters, attention_kernel,
            max_decoder_steps
        )

        self.postnet = PostNet(n_mels, postnet_channels)

    def forward(self, text: torch.Tensor, text_lengths: torch.Tensor,
                mel_target: torch.Tensor,
                mel_lengths: Optional[torch.Tensor] = None,
                speaker_id: Optional[torch.Tensor] = None) -> dict:
        """
        Training forward pass.
        Args:
            text: (B, T_text) character indices
            text_lengths: (B,) text lengths
            mel_target: (B, n_mels, T_mel) target mel spectrogram
            mel_lengths: (B,) mel lengths
            speaker_id: (B,) optional speaker index for multi-speaker
        """
        # Encode text
        encoder_output = self.encoder(text, text_lengths)  # (B, T_text, enc_dim)

        # Add speaker embedding if provided
        if speaker_id is not None:
            speaker_embed = self.speaker_encoder(speaker_id)  # (B, enc_dim)
            encoder_output = encoder_output + speaker_embed.unsqueeze(1)

        # Create mask for padding
        mask = None
        if text_lengths is not None:
            max_len = encoder_output.size(1)
            ids = torch.arange(max_len, device=text.device)
            mask = ids.unsqueeze(0) >= text_lengths.unsqueeze(1)

        # Decode
        mel_output, stop_output, alignments = self.decoder(encoder_output, mel_target, mask)

        # Post-net refinement
        mel_postnet = mel_output + self.postnet(mel_output)

        return {
            'mel_output': mel_output,
            'mel_postnet': mel_postnet,
            'stop_output': stop_output,
            'alignments': alignments,
        }

    @torch.no_grad()
    def synthesize(self, text: torch.Tensor,
                   text_lengths: Optional[torch.Tensor] = None,
                   speaker_id: Optional[torch.Tensor] = None) -> dict:
        """
        Inference: generate mel spectrogram from text.
        Args:
            text: (B, T_text) or (T_text,) character indices
            speaker_id: optional (B,) or scalar speaker index
        """
        self.eval()
        if text.dim() == 1:
            text = text.unsqueeze(0)
        if text_lengths is None:
            text_lengths = torch.tensor([text.size(1)], device=text.device)

        encoder_output = self.encoder(text, text_lengths)

        # Add speaker embedding
        if speaker_id is not None:
            if isinstance(speaker_id, int):
                speaker_id = torch.tensor([speaker_id], device=text.device)
            if speaker_id.dim() == 0:
                speaker_id = speaker_id.unsqueeze(0)
            speaker_embed = self.speaker_encoder(speaker_id)
            encoder_output = encoder_output + speaker_embed.unsqueeze(1)

        mask = None
        if text_lengths is not None:
            max_len = encoder_output.size(1)
            ids = torch.arange(max_len, device=text.device)
            mask = ids.unsqueeze(0) >= text_lengths.unsqueeze(1)

        mel_output, stop_output, alignments = self.decoder.inference(encoder_output, mask)
        mel_postnet = mel_output + self.postnet(mel_output)

        return {
            'mel_output': mel_output,
            'mel_postnet': mel_postnet,
            'stop_output': stop_output,
            'alignments': alignments,
        }
