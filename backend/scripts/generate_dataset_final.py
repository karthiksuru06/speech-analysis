"""
Final Dataset Generation Script
Production-quality dataset generator with data validation, audio quality checks,
train/val/test splits, and comprehensive statistics.

Usage:
    python scripts/generate_dataset_final.py --output_dir data --num_speakers 5 --split
"""

import os
import sys
import json
import asyncio
import struct
import argparse
import random
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.generate_dataset import EDGE_VOICES, TRAINING_SENTENCES, generate_audio

# Additional sentences for extended coverage
EXTENDED_SENTENCES = [
    # Compound and complex structures
    "After finishing the report, she submitted it to her manager and left the office.",
    "The scientist discovered a new element while conducting experiments in the laboratory.",
    "Despite the heavy traffic, we managed to arrive at the airport on time.",
    "The team celebrated their victory with a dinner at the best restaurant in town.",
    "He promised to call back later but forgot about it completely.",
    # Conversational
    "Could you please pass me the salt and pepper?",
    "I was wondering if you could help me with this problem.",
    "Let me know when you are ready to leave.",
    "Do you have any suggestions for improving this design?",
    "I completely agree with your point of view on this matter.",
    # Technical vocabulary
    "The neural network achieved state of the art performance on the benchmark.",
    "Gradient descent optimization minimizes the loss function iteratively.",
    "The recurrent architecture captures long range temporal dependencies.",
    "Batch normalization stabilizes the training of deep neural networks.",
    "Data augmentation techniques help prevent overfitting on small datasets.",
    # Narrative passages
    "Once upon a time, there lived a wise old owl in the ancient oak tree.",
    "The detective examined the evidence carefully before drawing any conclusions.",
    "The ship sailed across the vast ocean under a sky full of stars.",
    "The artist spent months perfecting every detail of the masterpiece.",
    "The explorer charted unknown territories deep in the tropical rainforest.",
    # Instructional
    "First, preheat the oven to three hundred and fifty degrees.",
    "Next, mix the flour and sugar together in a large bowl.",
    "Then, add the eggs one at a time while stirring continuously.",
    "Finally, pour the batter into the pan and bake for thirty minutes.",
    "Allow the cake to cool before applying the frosting on top.",
    # Emotional range
    "What a wonderful surprise, I never expected to see you here!",
    "I regret to inform you that the position has been filled.",
    "This has been the most amazing day of my entire life.",
    "I am deeply concerned about the environmental impact of this project.",
    "We are thrilled to announce the launch of our new product line.",
]


def validate_audio(wav_path, min_duration=0.3, max_duration=30.0, sample_rate=16000):
    """Validate a generated audio file."""
    if not os.path.exists(wav_path):
        return False, "File does not exist"

    file_size = os.path.getsize(wav_path)
    if file_size < 100:
        return False, f"File too small ({file_size} bytes)"

    try:
        with open(wav_path, 'rb') as f:
            riff = f.read(4)
            if riff != b'RIFF':
                return False, "Not a valid WAV file"
            f.read(4)
            wave = f.read(4)
            if wave != b'WAVE':
                return False, "Not a valid WAV file"

        data_size = file_size - 44
        num_samples = data_size // 2
        duration = num_samples / sample_rate

        if duration < min_duration:
            return False, f"Too short ({duration:.2f}s)"
        if duration > max_duration:
            return False, f"Too long ({duration:.2f}s)"

        return True, f"OK ({duration:.2f}s)"
    except Exception as e:
        return False, f"Validation error: {e}"


def create_splits(manifest_lines, train_ratio=0.85, val_ratio=0.10, test_ratio=0.05):
    """Split manifest lines into train/val/test sets."""
    random.shuffle(manifest_lines)
    total = len(manifest_lines)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    return {
        "train": manifest_lines[:train_end],
        "val": manifest_lines[train_end:val_end],
        "test": manifest_lines[val_end:],
    }


def compute_statistics(manifest_lines):
    """Compute dataset statistics."""
    durations = []
    word_counts = []
    char_counts = []
    speakers = set()

    for line in manifest_lines:
        entry = json.loads(line)
        durations.append(entry["duration"])
        text = entry["text"]
        word_counts.append(len(text.split()))
        char_counts.append(len(text))
        if "speaker_id" in entry:
            speakers.add(entry["speaker_id"])

    return {
        "num_samples": len(manifest_lines),
        "num_speakers": len(speakers) if speakers else 1,
        "total_duration_sec": round(sum(durations), 1),
        "total_duration_min": round(sum(durations) / 60, 1),
        "avg_duration_sec": round(np.mean(durations), 2),
        "min_duration_sec": round(min(durations), 2),
        "max_duration_sec": round(max(durations), 2),
        "avg_words_per_sample": round(np.mean(word_counts), 1),
        "avg_chars_per_sample": round(np.mean(char_counts), 1),
        "total_words": sum(word_counts),
    }


async def main():
    parser = argparse.ArgumentParser(description="Final dataset generation with validation and splits")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory (default: backend/data)")
    parser.add_argument("--num_speakers", type=int, default=3,
                        help="Number of speakers (1-10)")
    parser.add_argument("--sample_rate", type=int, default=16000,
                        help="Audio sample rate")
    parser.add_argument("--split", action="store_true",
                        help="Create train/val/test splits")
    parser.add_argument("--extended", action="store_true",
                        help="Include extended sentence set")
    parser.add_argument("--validate", action="store_true", default=True,
                        help="Validate generated audio files")
    args = parser.parse_args()

    data_dir = args.output_dir or os.path.join(os.path.dirname(__file__), "..", "data")
    wavs_dir = os.path.join(data_dir, "wavs")
    os.makedirs(wavs_dir, exist_ok=True)

    num_speakers = min(max(args.num_speakers, 1), len(EDGE_VOICES))
    voices = EDGE_VOICES[:num_speakers]

    sentences = list(TRAINING_SENTENCES)
    if args.extended:
        sentences.extend(EXTENDED_SENTENCES)

    total = num_speakers * len(sentences)
    print("=" * 60)
    print("  FINAL DATASET GENERATION")
    print("=" * 60)
    print(f"  Speakers:     {num_speakers}")
    print(f"  Sentences:    {len(sentences)} per speaker")
    print(f"  Total:        {total} samples")
    print(f"  Sample rate:  {args.sample_rate} Hz")
    print(f"  Output:       {data_dir}")
    print(f"  Splits:       {'Yes' if args.split else 'No'}")
    print(f"  Extended:     {'Yes' if args.extended else 'No'}")
    print("=" * 60)

    manifest_lines = []
    metadata_lines = []
    failed = 0
    validated = 0

    for spk_idx, voice in enumerate(voices):
        print(f"\n--- Speaker {spk_idx} ({voice}) ---")

        for i, text in enumerate(sentences):
            global_idx = spk_idx * len(sentences) + i
            wav_id = f"TRAIN_S{spk_idx:02d}_{i:04d}"
            wav_path = os.path.join(wavs_dir, f"{wav_id}.wav")

            try:
                duration = await generate_audio(text, voice, wav_path, args.sample_rate)
                if not duration:
                    failed += 1
                    continue

                if args.validate:
                    is_valid, msg = validate_audio(wav_path, sample_rate=args.sample_rate)
                    if not is_valid:
                        print(f"  INVALID [{wav_id}]: {msg}")
                        failed += 1
                        os.remove(wav_path)
                        continue
                    validated += 1

                manifest_lines.append(json.dumps({
                    "audio_path": os.path.abspath(wav_path),
                    "text": text.lower().strip(),
                    "duration": round(duration, 3),
                    "speaker_id": spk_idx,
                }))

                normalized = text.lower().strip()
                metadata_lines.append(f"{wav_id}|{text}|{normalized}")

                if (global_idx + 1) % 25 == 0 or global_idx == 0:
                    print(f"  [{global_idx+1}/{total}] {duration:.1f}s - {text[:50]}")

            except Exception as e:
                print(f"  [{global_idx+1}/{total}] ERROR: {e}")
                failed += 1

    # Write main manifest
    manifest_path = os.path.join(data_dir, "manifest.jsonl")
    with open(manifest_path, 'w') as f:
        f.write('\n'.join(manifest_lines))

    # Write TTS metadata
    metadata_path = os.path.join(data_dir, "metadata.csv")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(metadata_lines))

    # Create splits if requested
    if args.split and len(manifest_lines) > 10:
        splits = create_splits(list(manifest_lines))
        for split_name, split_lines in splits.items():
            split_path = os.path.join(data_dir, f"manifest_{split_name}.jsonl")
            with open(split_path, 'w') as f:
                f.write('\n'.join(split_lines))
            print(f"  {split_name}: {len(split_lines)} samples -> {split_path}")

    # Compute and save statistics
    stats = compute_statistics(manifest_lines)
    stats_path = os.path.join(data_dir, "dataset_stats.json")
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)

    # Print summary
    print("\n" + "=" * 60)
    print("  GENERATION COMPLETE")
    print("=" * 60)
    print(f"  Successful:   {len(manifest_lines)}")
    print(f"  Failed:       {failed}")
    print(f"  Validated:    {validated}")
    print(f"  Duration:     {stats['total_duration_min']} min")
    print(f"  Avg sample:   {stats['avg_duration_sec']}s")
    print(f"  Total words:  {stats['total_words']}")
    print(f"\n  Manifest:     {manifest_path}")
    print(f"  Metadata:     {metadata_path}")
    print(f"  Statistics:   {stats_path}")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
