"""
STT Training Script
AdamW optimizer, OneCycleLR scheduler, CTC loss, mixed precision training.
"""

import os
import sys
import time
import argparse
import torch
import torch.nn as nn

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from app.models.stt_model import SpeechToTextModel, VOCAB_SIZE
from app.training.data_pipeline import create_stt_dataloaders
from app.training.evaluate import compute_wer, compute_cer


def train_stt(args):
    device = torch.device(args.device)
    print(f"Training STT on {device}")

    # Create model
    model = SpeechToTextModel(
        n_mels=80,
        hidden_size=args.hidden_size,
        num_gru_layers=args.num_layers,
        dropout=args.dropout,
        vocab_size=VOCAB_SIZE,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # Loss function
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)

    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    # DataLoaders
    train_loader, val_loader = create_stt_dataloaders(
        args.data_dir, batch_size=args.batch_size, num_workers=args.num_workers
    )

    total_steps = max(len(train_loader) * args.epochs, 1)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=total_steps
    )

    use_amp = args.fp16 and device.type == 'cuda'
    if use_amp:
        from torch.cuda.amp import GradScaler, autocast
        scaler = GradScaler(enabled=True)

    # Training loop
    best_wer = float('inf')
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        start_time = time.time()

        for batch_idx, batch in enumerate(train_loader):
            mels = batch["mels"].to(device)
            mel_lengths = batch["mel_lengths"].to(device)
            tokens = batch["tokens"].to(device)
            token_lengths = batch["token_lengths"].to(device)

            optimizer.zero_grad()

            if use_amp:
                with autocast(enabled=True):
                    logits, output_lengths = model(mels, mel_lengths)
                    log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
                    loss = ctc_loss(log_probs, tokens, output_lengths, token_lengths)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits, output_lengths = model(mels, mel_lengths)
                log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
                loss = ctc_loss(log_probs, tokens, output_lengths, token_lengths)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

            scheduler.step()
            epoch_loss += loss.item()

            if (batch_idx + 1) % args.log_interval == 0:
                avg_loss = epoch_loss / (batch_idx + 1)
                lr = scheduler.get_last_lr()[0]
                print(f"  Epoch {epoch} [{batch_idx+1}/{len(train_loader)}] "
                      f"Loss: {avg_loss:.4f} LR: {lr:.6f}")

        # Epoch summary
        avg_loss = epoch_loss / max(len(train_loader), 1)
        elapsed = time.time() - start_time
        print(f"Epoch {epoch}/{args.epochs} - Loss: {avg_loss:.4f} - Time: {elapsed:.1f}s")

        # Validation
        if epoch % args.val_interval == 0 and len(val_loader) > 0:
            try:
                val_wer = validate(model, val_loader, device)
                print(f"  Validation WER: {val_wer:.2f}%")

                if val_wer < best_wer:
                    best_wer = val_wer
                    save_path = os.path.join(args.checkpoint_dir, "stt_model.pt")
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'wer': best_wer,
                        'loss': avg_loss,
                    }, save_path)
                    print(f"  Saved best model (WER: {best_wer:.2f}%)")
            except Exception as e:
                print(f"  Validation error: {e}")

        # Save best by loss as fallback (useful when val set is small)
        if best_wer == float('inf'):
            save_path = os.path.join(args.checkpoint_dir, "stt_model.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, save_path)

        # Save periodic checkpoint
        if epoch % args.save_interval == 0:
            save_path = os.path.join(args.checkpoint_dir, f"stt_epoch_{epoch}.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, save_path)

    print(f"Training complete. Best WER: {best_wer:.2f}%")


@torch.no_grad()
def validate(model, val_loader, device):
    """Run validation and compute WER."""
    model.eval()
    all_refs, all_hyps = [], []

    for batch in val_loader:
        mels = batch["mels"].to(device)
        mel_lengths = batch["mel_lengths"].to(device)

        logits, _ = model(mels, mel_lengths)
        predictions = model.greedy_decode(logits)

        # We need reference texts from batch
        tokens = batch["tokens"]
        token_lengths = batch["token_lengths"]
        from app.models.stt_model import IDX_TO_CHAR
        for i in range(tokens.size(0)):
            ref = ''.join(IDX_TO_CHAR.get(t.item(), '') for t in tokens[i, :token_lengths[i]])
            all_refs.append(ref)
            all_hyps.append(predictions[i])

    wer = compute_wer(all_refs, all_hyps)
    model.train()
    return wer * 100


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train STT Model")
    parser.add_argument("--data-dir", type=str, required=True, help="Path to LibriSpeech data")
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--fp16", action="store_true", default=False)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--val-interval", type=int, default=1)
    parser.add_argument("--save-interval", type=int, default=5)
    args = parser.parse_args()

    train_stt(args)
