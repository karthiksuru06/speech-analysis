"""
Dataset Fix & Augmentation Script
Validates, repairs, and augments existing training data.
- Fixes broken WAV files
- Removes invalid entries from manifest
- Adds audio augmentation (noise, speed perturbation) for data diversity
- Rebuilds manifest from existing WAV files

Usage:
    python scripts/generate_dataset_fix.py --data_dir data --action validate
    python scripts/generate_dataset_fix.py --data_dir data --action augment --factor 2
    python scripts/generate_dataset_fix.py --data_dir data --action rebuild
"""

import os
import sys
import json
import struct
import argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def read_wav(wav_path):
    """Read a WAV file and return (audio_float32, sample_rate)."""
    with open(wav_path, 'rb') as f:
        riff = f.read(4)
        if riff != b'RIFF':
            raise ValueError("Not a WAV file")
        f.read(4)  # chunk size
        wave = f.read(4)
        if wave != b'WAVE':
            raise ValueError("Not a WAV file")

        sample_rate = 16000
        num_channels = 1
        audio_data = b""

        while True:
            chunk_id = f.read(4)
            if len(chunk_id) < 4:
                break
            chunk_size = struct.unpack('<I', f.read(4))[0]

            if chunk_id == b'fmt ':
                fmt_data = f.read(chunk_size)
                num_channels = struct.unpack('<H', fmt_data[2:4])[0]
                sample_rate = struct.unpack('<I', fmt_data[4:8])[0]
            elif chunk_id == b'data':
                audio_data = f.read(chunk_size)
            else:
                f.read(chunk_size)

    if not audio_data:
        raise ValueError("No audio data found")

    audio = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32767.0
    if num_channels > 1:
        audio = audio.reshape(-1, num_channels).mean(axis=1)

    return audio, sample_rate


def write_wav(wav_path, audio, sample_rate=16000):
    """Write a float32 audio array to a WAV file."""
    audio = np.clip(audio, -1.0, 1.0)
    audio_int16 = (audio * 32767).astype(np.int16)
    data_size = len(audio_int16) * 2

    with open(wav_path, 'wb') as f:
        f.write(b'RIFF')
        f.write(struct.pack('<I', 36 + data_size))
        f.write(b'WAVE')
        f.write(b'fmt ')
        f.write(struct.pack('<I', 16))
        f.write(struct.pack('<H', 1))       # PCM
        f.write(struct.pack('<H', 1))       # Mono
        f.write(struct.pack('<I', sample_rate))
        f.write(struct.pack('<I', sample_rate * 2))
        f.write(struct.pack('<H', 2))
        f.write(struct.pack('<H', 16))
        f.write(b'data')
        f.write(struct.pack('<I', data_size))
        f.write(audio_int16.tobytes())


def validate_manifest(data_dir):
    """Validate manifest entries and remove invalid ones."""
    manifest_path = os.path.join(data_dir, "manifest.jsonl")
    if not os.path.exists(manifest_path):
        print(f"ERROR: Manifest not found at {manifest_path}")
        return

    with open(manifest_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]

    print(f"Validating {len(lines)} manifest entries...")

    valid_lines = []
    missing_count = 0
    invalid_count = 0
    corrupt_count = 0

    for line in lines:
        entry = json.loads(line)
        audio_path = entry["audio_path"]

        if not os.path.exists(audio_path):
            missing_count += 1
            print(f"  MISSING: {os.path.basename(audio_path)}")
            continue

        try:
            audio, sr = read_wav(audio_path)
            duration = len(audio) / sr

            if duration < 0.1:
                print(f"  TOO SHORT ({duration:.2f}s): {os.path.basename(audio_path)}")
                invalid_count += 1
                continue

            if np.max(np.abs(audio)) < 0.001:
                print(f"  SILENT: {os.path.basename(audio_path)}")
                invalid_count += 1
                continue

            entry["duration"] = round(duration, 3)
            valid_lines.append(json.dumps(entry))

        except Exception as e:
            corrupt_count += 1
            print(f"  CORRUPT: {os.path.basename(audio_path)} - {e}")

    with open(manifest_path, 'w') as f:
        f.write('\n'.join(valid_lines))

    print(f"\nValidation complete:")
    print(f"  Valid:   {len(valid_lines)}")
    print(f"  Missing: {missing_count}")
    print(f"  Invalid: {invalid_count}")
    print(f"  Corrupt: {corrupt_count}")
    print(f"  Cleaned manifest written to {manifest_path}")


def augment_dataset(data_dir, augment_factor=2):
    """Create augmented copies of training data with noise and speed perturbation."""
    manifest_path = os.path.join(data_dir, "manifest.jsonl")
    wavs_dir = os.path.join(data_dir, "wavs")

    if not os.path.exists(manifest_path):
        print(f"ERROR: Manifest not found at {manifest_path}")
        return

    with open(manifest_path, 'r') as f:
        original_lines = [line.strip() for line in f if line.strip()]

    print(f"Augmenting {len(original_lines)} samples (factor={augment_factor})...")

    new_lines = []
    for aug_idx in range(1, augment_factor):
        for i, line in enumerate(original_lines):
            entry = json.loads(line)
            audio_path = entry["audio_path"]

            if not os.path.exists(audio_path):
                continue

            try:
                audio, sr = read_wav(audio_path)

                # Apply random augmentation
                aug_type = np.random.choice(["noise", "speed", "both"])

                if aug_type in ("noise", "both"):
                    noise_level = np.random.uniform(0.001, 0.01)
                    noise = np.random.randn(len(audio)).astype(np.float32) * noise_level
                    audio = audio + noise

                if aug_type in ("speed", "both"):
                    speed = np.random.uniform(0.9, 1.1)
                    new_length = int(len(audio) / speed)
                    audio = np.interp(
                        np.linspace(0, len(audio) - 1, new_length),
                        np.arange(len(audio)),
                        audio
                    ).astype(np.float32)

                # Normalize
                peak = np.max(np.abs(audio))
                if peak > 0:
                    audio = audio / peak * 0.9

                # Save augmented file
                base_name = os.path.splitext(os.path.basename(audio_path))[0]
                aug_name = f"{base_name}_aug{aug_idx}.wav"
                aug_path = os.path.join(wavs_dir, aug_name)
                write_wav(aug_path, audio, sr)

                duration = len(audio) / sr
                new_entry = {
                    "audio_path": os.path.abspath(aug_path),
                    "text": entry["text"],
                    "duration": round(duration, 3),
                }
                if "speaker_id" in entry:
                    new_entry["speaker_id"] = entry["speaker_id"]

                new_lines.append(json.dumps(new_entry))

                if (i + 1) % 50 == 0:
                    print(f"  Aug {aug_idx}: [{i+1}/{len(original_lines)}] generated")

            except Exception as e:
                print(f"  ERROR augmenting {os.path.basename(audio_path)}: {e}")

    # Append augmented entries to manifest
    all_lines = original_lines + new_lines
    with open(manifest_path, 'w') as f:
        f.write('\n'.join(all_lines))

    print(f"\nAugmentation complete:")
    print(f"  Original:  {len(original_lines)} samples")
    print(f"  Augmented: {len(new_lines)} new samples")
    print(f"  Total:     {len(all_lines)} samples")


def rebuild_manifest(data_dir, sample_rate=16000):
    """Rebuild manifest from existing WAV files in the wavs directory."""
    wavs_dir = os.path.join(data_dir, "wavs")
    metadata_path = os.path.join(data_dir, "metadata.csv")

    if not os.path.exists(wavs_dir):
        print(f"ERROR: wavs directory not found at {wavs_dir}")
        return

    # Load metadata for text lookup
    text_lookup = {}
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('|')
                if len(parts) >= 3:
                    text_lookup[parts[0]] = parts[2]

    wav_files = sorted(f for f in os.listdir(wavs_dir) if f.endswith('.wav'))
    print(f"Found {len(wav_files)} WAV files in {wavs_dir}")

    manifest_lines = []
    for wav_file in wav_files:
        wav_path = os.path.join(wavs_dir, wav_file)
        wav_id = os.path.splitext(wav_file)[0]

        try:
            audio, sr = read_wav(wav_path)
            duration = len(audio) / sr

            text = text_lookup.get(wav_id, "")
            if not text:
                base_id = wav_id.rsplit('_aug', 1)[0]
                text = text_lookup.get(base_id, "")

            if not text:
                print(f"  WARNING: No text for {wav_id}, skipping")
                continue

            speaker_id = 0
            if "_S" in wav_id:
                try:
                    spk_part = wav_id.split("_S")[1].split("_")[0]
                    speaker_id = int(spk_part)
                except (IndexError, ValueError):
                    pass

            manifest_lines.append(json.dumps({
                "audio_path": os.path.abspath(wav_path),
                "text": text.lower().strip(),
                "duration": round(duration, 3),
                "speaker_id": speaker_id,
            }))

        except Exception as e:
            print(f"  ERROR reading {wav_file}: {e}")

    manifest_path = os.path.join(data_dir, "manifest.jsonl")
    with open(manifest_path, 'w') as f:
        f.write('\n'.join(manifest_lines))

    print(f"\nRebuilt manifest: {manifest_path} ({len(manifest_lines)} samples)")


def main():
    parser = argparse.ArgumentParser(description="Dataset fix and augmentation")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Data directory (default: backend/data)")
    parser.add_argument("--action", type=str, required=True,
                        choices=["validate", "augment", "rebuild"],
                        help="Action to perform")
    parser.add_argument("--factor", type=int, default=2,
                        help="Augmentation factor (for augment action)")
    parser.add_argument("--sample_rate", type=int, default=16000,
                        help="Sample rate (for rebuild action)")
    args = parser.parse_args()

    data_dir = args.data_dir or os.path.join(os.path.dirname(__file__), "..", "data")

    if args.action == "validate":
        validate_manifest(data_dir)
    elif args.action == "augment":
        augment_dataset(data_dir, augment_factor=args.factor)
    elif args.action == "rebuild":
        rebuild_manifest(data_dir, sample_rate=args.sample_rate)


if __name__ == "__main__":
    main()
