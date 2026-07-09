"""
Language Model for STT Beam Search Decoding
Provides n-gram and small Transformer LM for contextual error correction.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from collections import defaultdict


# ==================== N-gram Language Model ====================

class NgramLanguageModel:
    """
    N-gram language model for shallow fusion during CTC beam search.
    Stores character-level n-gram probabilities.
    """

    def __init__(self, n: int = 3, smoothing: float = 0.1):
        self.n = n
        self.smoothing = smoothing
        self.ngram_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.context_counts: Dict[str, int] = defaultdict(int)
        self.vocab: set = set()
        self._trained = False

    def train_on_texts(self, texts: List[str]):
        """Train n-gram model on a list of text strings."""
        for text in texts:
            text = text.lower().strip()
            # Pad with start/end tokens
            padded = '<' * (self.n - 1) + text + '>'
            for i in range(len(padded) - self.n + 1):
                context = padded[i:i + self.n - 1]
                char = padded[i + self.n - 1]
                self.ngram_counts[context][char] += 1
                self.context_counts[context] += 1
                self.vocab.add(char)

        self._trained = True

    def score(self, text: str) -> float:
        """
        Compute log probability of a text string.
        Returns total log probability.
        """
        if not self._trained:
            return 0.0

        text = text.lower()
        padded = '<' * (self.n - 1) + text
        log_prob = 0.0
        vocab_size = max(len(self.vocab), 1)

        for i in range(self.n - 1, len(padded)):
            context = padded[i - self.n + 1:i]
            char = padded[i]

            # Laplace smoothing
            count = self.ngram_counts[context][char]
            total = self.context_counts[context]

            prob = (count + self.smoothing) / (total + self.smoothing * vocab_size)
            log_prob += math.log(max(prob, 1e-10))

        return log_prob

    def score_next_char(self, context: str, char: str) -> float:
        """Score a single next character given context."""
        if not self._trained:
            return 0.0

        context = context.lower()
        # Get last n-1 characters as context
        ctx = context[-(self.n - 1):] if len(context) >= self.n - 1 else '<' * (self.n - 1 - len(context)) + context

        count = self.ngram_counts[ctx][char]
        total = self.context_counts[ctx]
        vocab_size = max(len(self.vocab), 1)

        prob = (count + self.smoothing) / (total + self.smoothing * vocab_size)
        return math.log(max(prob, 1e-10))

    def save(self, path: str):
        """Save model to file."""
        import json
        data = {
            'n': self.n,
            'smoothing': self.smoothing,
            'ngram_counts': {k: dict(v) for k, v in self.ngram_counts.items()},
            'context_counts': dict(self.context_counts),
            'vocab': list(self.vocab),
        }
        with open(path, 'w') as f:
            json.dump(data, f)

    def load(self, path: str):
        """Load model from file."""
        import json
        with open(path, 'r') as f:
            data = json.load(f)
        self.n = data['n']
        self.smoothing = data['smoothing']
        self.ngram_counts = defaultdict(lambda: defaultdict(int))
        for k, v in data['ngram_counts'].items():
            for k2, v2 in v.items():
                self.ngram_counts[k][k2] = v2
        self.context_counts = defaultdict(int, data['context_counts'])
        self.vocab = set(data['vocab'])
        self._trained = True


# ==================== Small Transformer Language Model ====================

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class TransformerLM(nn.Module):
    """
    Small Transformer language model for character-level text scoring.
    Used for rescoring beam search candidates.
    """

    def __init__(self, vocab_size: int = 31, d_model: int = 128,
                 nhead: int = 4, num_layers: int = 2,
                 dim_feedforward: int = 256, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(d_model, vocab_size)

        self._init_weights()

    def _init_weights(self):
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        nn.init.zeros_(self.fc_out.bias)
        nn.init.uniform_(self.fc_out.weight, -0.1, 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T) character indices
        Returns:
            (B, T, vocab_size) next-character logits
        """
        seq_len = x.size(1)
        # Causal mask
        mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()

        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        x = self.dropout(x)
        x = self.transformer(x, mask=mask)
        x = self.fc_out(x)

        return x

    @torch.no_grad()
    def score_text(self, text_indices: torch.Tensor) -> float:
        """
        Score a text sequence by computing average log probability.
        Args:
            text_indices: (T,) character indices
        Returns:
            average log probability
        """
        self.eval()
        if text_indices.dim() == 1:
            text_indices = text_indices.unsqueeze(0)

        logits = self.forward(text_indices)  # (1, T, vocab)
        log_probs = F.log_softmax(logits, dim=-1)

        total_log_prob = 0.0
        for t in range(text_indices.size(1) - 1):
            next_token = text_indices[0, t + 1].item()
            total_log_prob += log_probs[0, t, next_token].item()

        length = max(text_indices.size(1) - 1, 1)
        return total_log_prob / length


# ==================== LM-Fused Beam Search ====================

def lm_beam_search_decode(
    log_probs: torch.Tensor,
    idx_to_char: dict,
    vocab_size: int,
    blank_idx: int = 0,
    beam_width: int = 10,
    lm: Optional[NgramLanguageModel] = None,
    lm_weight: float = 0.3,
    word_bonus: float = 0.0,
) -> List[Tuple[str, float]]:
    """
    CTC beam search with optional LM shallow fusion.

    Args:
        log_probs: (T, vocab_size) log probabilities from acoustic model
        idx_to_char: mapping from index to character
        vocab_size: vocabulary size
        blank_idx: CTC blank index
        beam_width: number of beams
        lm: optional n-gram language model
        lm_weight: interpolation weight for LM scores
        word_bonus: bonus score for word boundaries (spaces)

    Returns:
        List of (text, score) tuples sorted by score
    """
    T = log_probs.size(0)

    # Each beam: (prefix, am_score, lm_score)
    beams = [('', 0.0, 0.0)]

    for t in range(T):
        new_beams: Dict[str, Tuple[float, float]] = {}

        for prefix, am_score, lm_score in beams:
            for c in range(vocab_size):
                char = idx_to_char.get(c, '')
                new_am = am_score + log_probs[t, c].item()

                if c == blank_idx:
                    new_prefix = prefix
                    new_lm = lm_score
                elif len(prefix) > 0 and char == prefix[-1]:
                    new_prefix = prefix
                    new_lm = lm_score
                else:
                    new_prefix = prefix + char
                    # Score with LM
                    if lm is not None:
                        new_lm = lm_score + lm.score_next_char(prefix, char) * lm_weight
                    else:
                        new_lm = lm_score

                    # Word boundary bonus
                    if char == ' ':
                        new_lm += word_bonus

                combined = new_am + new_lm
                key = new_prefix

                if key in new_beams:
                    old_am, old_lm = new_beams[key]
                    if new_am + new_lm > old_am + old_lm:
                        new_beams[key] = (new_am, new_lm)
                else:
                    new_beams[key] = (new_am, new_lm)

        # Keep top beam_width
        sorted_beams = sorted(
            [(k, v[0], v[1]) for k, v in new_beams.items()],
            key=lambda x: x[1] + x[2],
            reverse=True
        )[:beam_width]
        beams = sorted_beams

    return [(b[0], b[1] + b[2]) for b in beams]


def build_default_ngram_lm() -> NgramLanguageModel:
    """Build a default English character n-gram LM from common text."""
    lm = NgramLanguageModel(n=3, smoothing=0.1)
    common_texts = [
        "the quick brown fox jumps over the lazy dog",
        "hello world how are you doing today",
        "speech recognition is a fascinating field of study",
        "the weather is nice today and the sun is shining",
        "please transcribe the following audio recording",
        "deep learning has revolutionized natural language processing",
        "the cat sat on the mat and looked at the bird",
        "artificial intelligence is transforming every industry",
        "this is a test of the speech to text system",
        "i think therefore i am a famous philosophical statement",
        "to be or not to be that is the question",
        "the united states of america is a large country",
        "machine learning algorithms can detect patterns in data",
        "the conference will begin at nine o'clock in the morning",
        "thank you for attending today's presentation on technology",
    ]
    lm.train_on_texts(common_texts * 10)
    return lm
