"""
TTS Training Script
MSE + L1 mel loss, guided attention loss, teacher forcing schedule.
"""

import os
import sys
import time
import argparse
import torch
import torch.nn as nn
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from app.models.tts_model import TextToSpeechModel, TTS_VOCAB_SIZE
from app.models.vocoder import GriffinLimVocoder
from app.training.data_pipeline import create_tts_dataloaders


def guided_attention_loss(alignments: torch.Tensor, text_lengths: torch.Tensor,
                          mel_lengths: torch.Tensor, g: float = 0.2) -> torch.Tensor:
    """
    Guided attention loss to encourage diagonal alignments.
    Penalizes attention weights that deviate from the diagonal.
    """
    B, T_dec, T_enc = alignments.shape
    device = alignments.device

    # Create guide matrix
    W = torch.zeros(B, T_dec, T_enc, device=device)
    for b in range(B):
        N = text_lengths[b].item()
        T = mel_lengths[b].item()
        for n in range(T_enc):
            for t in range(T_dec):
                W[b, t, n] = 1 - np.exp(-(n / max(N, 1) - t / max(T, 1)) ** 2 / (2 * g ** 2))

    return torch.mean(alignments * W)


def train_tts(args):
    device = torch.device(args.device)
    print(f"Training TTS on {device}")

    # Create model
    model = TextToSpeechModel(
        vocab_size=TTS_VOCAB_SIZE,
        n_mels=80,
        max_decoder_steps=1000,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # Loss functions
    mse_loss = nn.MSELoss()
    l1_loss = nn.L1Loss()
    bce_loss = nn.BCEWithLogitsLoss()

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    # DataLoaders
    train_loader, val_loader = create_tts_dataloaders(
        args.data_dir, batch_size=args.batch_size, num_workers=args.num_workers
    )

    # Vocoder for sample generation
    vocoder = GriffinLimVocoder()

    # Training loop
    best_loss = float('inf')
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(os.path.join(args.checkpoint_dir, "samples"), exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        start_time = time.time()

        # Teacher forcing ratio decay
        tf_ratio = max(0.5, 1.0 - epoch * 0.01)

        for batch_idx, batch in enumerate(train_loader):
            mels = batch["mels"].to(device)
            mel_lengths = batch["mel_lengths"].to(device)
            texts = batch["texts"].to(device)
            text_lengths = batch["text_lengths"].to(device)

            optimizer.zero_grad()

            # Forward pass
            output = model(texts, text_lengths, mels, mel_lengths)

            # Mel reconstruction loss (before post-net)
            mel_loss = mse_loss(output['mel_output'], mels) + l1_loss(output['mel_output'], mels)

            # Mel reconstruction loss (after post-net)
            postnet_loss = mse_loss(output['mel_postnet'], mels) + l1_loss(output['mel_postnet'], mels)

            # Stop token loss
            stop_target = torch.zeros_like(output['stop_output'])
            for i in range(len(mel_lengths)):
                if mel_lengths[i] < stop_target.size(1):
                    stop_target[i, mel_lengths[i] - 1:] = 1.0
            stop_loss = bce_loss(output['stop_output'], stop_target)

            # Guided attention loss
            attn_loss = guided_attention_loss(output['alignments'], text_lengths, mel_lengths)

            # Total loss
            loss = mel_loss + postnet_loss + stop_loss + args.attn_weight * attn_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            epoch_loss += loss.item()

            if (batch_idx + 1) % args.log_interval == 0:
                avg_loss = epoch_loss / (batch_idx + 1)
                print(f"  Epoch {epoch} [{batch_idx+1}/{len(train_loader)}] "
                      f"Loss: {avg_loss:.4f} (mel: {mel_loss.item():.4f}, "
                      f"post: {postnet_loss.item():.4f}, stop: {stop_loss.item():.4f}, "
                      f"attn: {attn_loss.item():.4f})")

        scheduler.step()

        # Epoch summary
        avg_loss = epoch_loss / max(len(train_loader), 1)
        elapsed = time.time() - start_time
        print(f"Epoch {epoch}/{args.epochs} - Loss: {avg_loss:.4f} - TF: {tf_ratio:.2f} - Time: {elapsed:.1f}s")

        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_path = os.path.join(args.checkpoint_dir, "tts_model.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_loss,
            }, save_path)
            print(f"  Saved best model (Loss: {best_loss:.4f})")

        # Generate samples
        if epoch % args.sample_interval == 0:
            generate_samples(model, vocoder, device, epoch, args.checkpoint_dir)

        # Save periodic checkpoint
        if epoch % args.save_interval == 0:
            save_path = os.path.join(args.checkpoint_dir, f"tts_epoch_{epoch}.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'loss': avg_loss,
            }, save_path)

    print(f"Training complete. Best loss: {best_loss:.4f}")


@torch.no_grad()
def generate_samples(model, vocoder, device, epoch, checkpoint_dir):
    """Generate audio samples from test sentences."""
    model.eval()
    from app.models.tts_model import text_to_sequence
    from app.services.audio_utils import audio_to_wav_bytes

    test_sentences = [
        "hello world, this is a test of the text to speech system.",
        "the quick brown fox jumps over the lazy dog.",
        "deep learning enables machines to understand speech.",
    ]

    for i, text in enumerate(test_sentences):
        seq = text_to_sequence(text)
        text_tensor = torch.LongTensor(seq).unsqueeze(0).to(device)
        text_lengths = torch.tensor([len(seq)], device=device)

        result = model.synthesize(text_tensor, text_lengths)
        mel = result['mel_postnet'].squeeze(0).cpu().numpy()
        audio = vocoder.mel_to_audio(mel)

        wav_bytes = audio_to_wav_bytes(audio)
        path = os.path.join(checkpoint_dir, "samples", f"epoch{epoch}_sample{i+1}.wav")
        with open(path, 'wb') as f:
            f.write(wav_bytes)

    print(f"  Generated {len(test_sentences)} samples")
    model.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TTS Model")
    parser.add_argument("--data-dir", type=str, required=True, help="Path to LJSpeech data")
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--attn-weight", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--sample-interval", type=int, default=5)
    parser.add_argument("--save-interval", type=int, default=10)
    args = parser.parse_args()

    train_tts(args)
