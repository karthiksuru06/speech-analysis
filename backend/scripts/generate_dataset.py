"""
Dataset Generation Script
Generates synthetic training data for STT and TTS models using Edge-TTS.
Supports multiple speakers, creates both STT (JSONL manifest) and TTS (LJSpeech metadata) formats.

Usage:
    python scripts/generate_dataset.py --output_dir data --num_speakers 3 --sample_rate 16000
"""

import os
import sys
import json
import asyncio
import struct
import argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Available Edge-TTS voices for multi-speaker data
EDGE_VOICES = [
    "en-US-AriaNeural",
    "en-US-JennyNeural",
    "en-US-GuyNeural",
    "en-US-AvaNeural",
    "en-US-ChristopherNeural",
    "en-US-AndrewNeural",
    "en-US-AnaNeural",
    "en-US-BrianNeural",
    "en-US-EricNeural",
    "en-US-MichelleNeural",
]

# Training sentences with diverse phoneme and prosody coverage
TRAINING_SENTENCES = [
    # Greetings and common phrases
    "Hello, how are you today?",
    "Good morning, welcome to our presentation.",
    "Thank you for listening to this demonstration.",
    "Please open the door and come inside the house.",
    "I would like to order a cup of coffee please.",
    # Pangrams and phoneme-rich sentences
    "The quick brown fox jumps over the lazy dog.",
    "She sells seashells by the seashore.",
    "How much wood would a woodchuck chuck?",
    "The rain in Spain stays mainly in the plain.",
    "Peter Piper picked a peck of pickled peppers.",
    # Technical / domain-specific
    "Speech synthesis converts text into natural sounding audio.",
    "Deep learning models can generate human like speech.",
    "Attention mechanisms help the model focus on relevant input.",
    "Python is a versatile programming language.",
    "Convolutional neural networks extract local features from data.",
    # Literature and famous quotes
    "To be or not to be, that is the question.",
    "All that glitters is not gold.",
    "A journey of a thousand miles begins with a single step.",
    "It was the best of times, it was the worst of times.",
    "The only thing we have to fear is fear itself.",
    "I think, therefore I am.",
    "One small step for man, one giant leap for mankind.",
    "I have a dream that one day this nation will rise up.",
    "Ask not what your country can do for you.",
    "That which does not kill us makes us stronger.",
    # Everyday descriptions
    "The cat sat on the mat and looked around the room.",
    "She walked through the park on a sunny afternoon.",
    "He drove the car to the store to buy some groceries.",
    "The children played in the garden until sunset.",
    "We should meet at the restaurant at seven o clock.",
    "The train arrives at the station every morning.",
    "The music was playing softly in the background.",
    "The sun rose slowly over the distant mountains.",
    "The dog barked loudly when the stranger approached.",
    "I enjoy listening to classical music in the evening.",
    # Questions and exclamations
    "Can you help me find my way to the nearest hospital?",
    "What time does the meeting start tomorrow morning?",
    "How did you solve that difficult problem so quickly?",
    "Where should we go for dinner this evening?",
    "Why is the sky blue on clear days?",
    # Numbers and dates
    "The conference is scheduled for March fifteen.",
    "There are three hundred and sixty five days in a year.",
    "The temperature today is seventy two degrees.",
    # Emotions and prosody variation
    "I am so happy to see you after all these years!",
    "Unfortunately, the flight has been cancelled due to weather.",
    "This is absolutely incredible news, congratulations!",
    "I am sorry but we cannot accept your application.",
    # Complex sentences
    "The professor who taught physics last semester retired yesterday.",
    "Although it was raining heavily, they decided to go for a walk.",
    "If you finish your homework early, we can go to the movies.",
    "The book that she recommended turned out to be fascinating.",
    # More everyday
    "The flowers in the garden are blooming beautifully.",
    "He picked up the phone and called his mother.",
    "The airplane landed safely at the airport.",
    "The river flows gently through the green valley.",
    "We ate dinner at a wonderful Italian restaurant.",
    "The stars were shining brightly in the night sky.",
    "The old man sat on the bench reading his newspaper.",
    "She smiled warmly and welcomed everyone to the party.",
    "The snow covered the entire city overnight.",
    "The market was crowded with people buying fresh produce.",
    "The sunset painted the sky in shades of orange and pink.",
    "The library was quiet and peaceful in the afternoon.",
    "The cake was decorated with chocolate and strawberries.",
    "The waves crashed against the rocky shore.",
    "He painted a beautiful landscape on the canvas.",
    "The orchestra played a magnificent symphony.",
    "The lighthouse guided the ships safely to shore.",
    "The eagle soared high above the mountain peaks.",
    "The spring flowers bloomed after the long cold winter.",
    "The rainbow appeared after the afternoon rain shower.",
    # Proverbs
    "Knowledge is power.",
    "Practice makes perfect.",
    "Time flies when you are having fun.",
    "Every cloud has a silver lining.",
    "Actions speak louder than words.",
    "Better late than never.",
    "The early bird catches the worm.",
    "Where there is a will there is a way.",
    "The pen is mightier than the sword.",
    "Fortune favors the bold.",
    "Necessity is the mother of invention.",
    "A picture is worth a thousand words.",
    # Short and medium
    "This is a test of the text to speech system.",
    "The weather is beautiful outside.",
    "In the beginning was the word.",
    "Two wrongs do not make a right.",
    "When in Rome do as the Romans do.",
    # Additional variety
    "The fire crackled warmly in the fireplace.",
    "The city lights sparkled in the distance.",
    "He whispered softly so no one else could hear.",
    "We arrived just in time for the show to begin.",
    "The bridge stretched across the wide river below.",
    "The farmer harvested wheat from his golden fields.",
    "The kitten curled up on the warm blanket.",
    "The classroom was filled with eager young students.",
    "She baked fresh bread and the house smelled wonderful.",
    "The lake was perfectly still and reflected the mountains.",
]


async def generate_audio(text, voice, output_path, sample_rate=16000):
    """Synthesize one sentence to a WAV file using Edge-TTS."""
    import edge_tts

    communicate = edge_tts.Communicate(text, voice)
    audio_bytes = b""
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_bytes += chunk["data"]

    if not audio_bytes:
        return None

    import io
    import librosa

    audio, sr = librosa.load(io.BytesIO(audio_bytes), sr=sample_rate, mono=True)
    audio = audio.astype(np.float32)

    # Normalize
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak * 0.9

    # Write WAV
    audio_int16 = (audio * 32767).astype(np.int16)
    with open(output_path, 'wb') as f:
        data_size = len(audio_int16) * 2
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

    duration = len(audio) / sample_rate
    return duration


async def main():
    parser = argparse.ArgumentParser(description="Generate synthetic training data")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory (default: backend/data)")
    parser.add_argument("--num_speakers", type=int, default=3,
                        help="Number of speakers to generate (1-10)")
    parser.add_argument("--sample_rate", type=int, default=16000,
                        help="Audio sample rate")
    parser.add_argument("--max_sentences", type=int, default=0,
                        help="Max sentences per speaker (0 = all)")
    args = parser.parse_args()

    data_dir = args.output_dir or os.path.join(os.path.dirname(__file__), "..", "data")
    wavs_dir = os.path.join(data_dir, "wavs")
    os.makedirs(wavs_dir, exist_ok=True)

    num_speakers = min(max(args.num_speakers, 1), len(EDGE_VOICES))
    voices = EDGE_VOICES[:num_speakers]
    sentences = TRAINING_SENTENCES
    if args.max_sentences > 0:
        sentences = sentences[:args.max_sentences]

    print(f"Generating dataset with {num_speakers} speaker(s), {len(sentences)} sentences each")
    print(f"Total samples: {num_speakers * len(sentences)}")
    print(f"Output directory: {data_dir}")
    print(f"Sample rate: {args.sample_rate} Hz\n")

    manifest_lines = []
    metadata_lines = []
    failed = 0
    total = num_speakers * len(sentences)

    for spk_idx, voice in enumerate(voices):
        print(f"\nSpeaker {spk_idx} ({voice}):")
        for i, text in enumerate(sentences):
            global_idx = spk_idx * len(sentences) + i
            wav_id = f"TRAIN_S{spk_idx:02d}_{i:04d}"
            wav_path = os.path.join(wavs_dir, f"{wav_id}.wav")

            try:
                duration = await generate_audio(text, voice, wav_path, args.sample_rate)
                if not duration:
                    print(f"  [{global_idx+1}/{total}] SKIP (no audio): {text[:50]}")
                    failed += 1
                    continue

                # STT manifest entry (JSONL)
                manifest_lines.append(json.dumps({
                    "audio_path": os.path.abspath(wav_path),
                    "text": text.lower().strip(),
                    "duration": round(duration, 3),
                    "speaker_id": spk_idx,
                }))

                # TTS metadata (LJSpeech format: id|text|normalized_text)
                normalized = text.lower().strip()
                metadata_lines.append(f"{wav_id}|{text}|{normalized}")

                if (global_idx + 1) % 20 == 0 or global_idx == 0:
                    print(f"  [{global_idx+1}/{total}] {duration:.1f}s - {text[:50]}")

            except Exception as e:
                print(f"  [{global_idx+1}/{total}] ERROR: {e}")
                failed += 1

    # Write STT manifest
    manifest_path = os.path.join(data_dir, "manifest.jsonl")
    with open(manifest_path, 'w') as f:
        f.write('\n'.join(manifest_lines))
    print(f"\nSTT manifest: {manifest_path} ({len(manifest_lines)} samples)")

    # Write TTS metadata
    metadata_path = os.path.join(data_dir, "metadata.csv")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(metadata_lines))
    print(f"TTS metadata: {metadata_path} ({len(metadata_lines)} samples)")

    # Summary
    total_duration = sum(json.loads(line)['duration'] for line in manifest_lines)
    print(f"\nDone! Generated {len(manifest_lines)} samples ({failed} failed)")
    print(f"Total audio duration: {total_duration:.1f}s ({total_duration/60:.1f} min)")
    print(f"Speakers: {num_speakers}")
    print(f"Data directory: {data_dir}")


if __name__ == "__main__":
    asyncio.run(main())
