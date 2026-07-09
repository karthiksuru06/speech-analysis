"""Generate synthetic training data for STT and TTS models using Edge-TTS."""

import os
import sys
import json
import asyncio
import struct
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

# Training sentences with good phoneme coverage
TRAINING_SENTENCES = [
    "Hello, how are you today?",
    "The quick brown fox jumps over the lazy dog.",
    "Good morning, welcome to our presentation.",
    "Speech synthesis converts text into natural sounding audio.",
    "Deep learning models can generate human like speech.",
    "This is a test of the text to speech system.",
    "The weather is beautiful outside.",
    "Python is a versatile programming language.",
    "Thank you for listening to this demonstration.",
    "Attention mechanisms help the model focus on relevant input.",
    "She sells seashells by the seashore.",
    "How much wood would a woodchuck chuck?",
    "The rain in Spain stays mainly in the plain.",
    "To be or not to be, that is the question.",
    "All that glitters is not gold.",
    "A journey of a thousand miles begins with a single step.",
    "Knowledge is power.",
    "Practice makes perfect.",
    "Time flies when you are having fun.",
    "Every cloud has a silver lining.",
    "Actions speak louder than words.",
    "Better late than never.",
    "The early bird catches the worm.",
    "Where there is a will there is a way.",
    "Two wrongs do not make a right.",
    "When in Rome do as the Romans do.",
    "The pen is mightier than the sword.",
    "Fortune favors the bold.",
    "Necessity is the mother of invention.",
    "A picture is worth a thousand words.",
    "It was the best of times, it was the worst of times.",
    "The only thing we have to fear is fear itself.",
    "I think, therefore I am.",
    "That which does not kill us makes us stronger.",
    "In the beginning was the word.",
    "Ask not what your country can do for you.",
    "One small step for man, one giant leap for mankind.",
    "I have a dream that one day this nation will rise up.",
    "The cat sat on the mat and looked around the room.",
    "Please open the door and come inside the house.",
    "I would like to order a cup of coffee please.",
    "The book was very interesting and I read it twice.",
    "She walked through the park on a sunny afternoon.",
    "He drove the car to the store to buy some groceries.",
    "The children played in the garden until sunset.",
    "We should meet at the restaurant at seven o clock.",
    "The train arrives at the station every morning.",
    "They decided to go on a vacation to the mountains.",
    "The music was playing softly in the background.",
    "Can you help me find my way to the nearest hospital?",
    "The teacher explained the lesson to the students.",
    "I need to finish this project by next Friday.",
    "The flowers in the garden are blooming beautifully.",
    "He picked up the phone and called his mother.",
    "The airplane landed safely at the airport.",
    "She put on her coat and went outside into the cold.",
    "The river flows gently through the green valley.",
    "We ate dinner at a wonderful Italian restaurant.",
    "The stars were shining brightly in the night sky.",
    "He ran as fast as he could to catch the bus.",
    "The old man sat on the bench reading his newspaper.",
    "She smiled warmly and welcomed everyone to the party.",
    "The dog barked loudly when the stranger approached.",
    "I enjoy listening to classical music in the evening.",
    "The sun rose slowly over the distant mountains.",
    "They built a beautiful house near the lake.",
    "The wind was blowing strongly from the north.",
    "She carefully wrapped the gift in colorful paper.",
    "The baby laughed happily when she saw her mother.",
    "He opened the window to let in some fresh air.",
    "The doctor advised her to take the medicine twice daily.",
    "We watched a great movie at the cinema last night.",
    "The road was long and winding through the forest.",
    "She placed the flowers carefully in the glass vase.",
    "The clock on the wall struck twelve at midnight.",
    "He studied hard for the exam and passed with honors.",
    "The birds sang cheerfully in the trees every morning.",
    "I love spending time with my family on weekends.",
    "The snow covered the entire city overnight.",
    "She danced gracefully across the stage.",
    "The market was crowded with people buying fresh produce.",
    "He fixed the broken chair with some glue and nails.",
    "The sunset painted the sky in shades of orange and pink.",
    "We planted several trees in the backyard this spring.",
    "The professor gave an inspiring lecture on physics.",
    "She poured a glass of water and drank it slowly.",
    "The library was quiet and peaceful in the afternoon.",
    "He tied his shoes and walked out the front door.",
    "The cake was decorated with chocolate and strawberries.",
    "We enjoyed a relaxing day at the beach.",
    "The computer screen flickered and then turned off.",
    "She wrote a letter to her best friend.",
    "The mountain trail was steep but the view was worth it.",
    "He washed the dishes after dinner every night.",
    "The autumn leaves fell gently to the ground.",
    "I am learning to play the guitar this year.",
    "The fire crackled warmly in the fireplace.",
    "She picked up her bag and headed for the door.",
    "The city lights sparkled in the distance.",
    "He whispered softly so no one else could hear.",
    "We arrived just in time for the show to begin.",
    "The waves crashed against the rocky shore.",
    "She turned the page and continued reading the novel.",
    "The bus stopped at every corner along the route.",
    "He painted a beautiful landscape on the canvas.",
    "The meeting was scheduled for three in the afternoon.",
    "She folded the laundry and put it away neatly.",
    "The garden was full of colorful butterflies.",
    "I walked through the forest and enjoyed the silence.",
    "The bridge stretched across the wide river below.",
    "He counted the money carefully before making a deposit.",
    "The restaurant served the best pasta in town.",
    "She closed her eyes and listened to the rain.",
    "The stadium was packed with cheering fans.",
    "He locked the door behind him as he left the house.",
    "The sky turned dark as the storm clouds gathered.",
    "We took a long walk along the sandy beach.",
    "She adjusted the mirror and checked her reflection.",
    "The farmer harvested wheat from his golden fields.",
    "He stirred the soup gently on the stove.",
    "The festival brought the whole community together.",
    "She gazed at the stars through her telescope.",
    "The kitten curled up on the warm blanket.",
    "He crossed the street carefully at the crosswalk.",
    "The orchestra played a magnificent symphony.",
    "She arranged the books neatly on the shelf.",
    "The lighthouse guided the ships safely to shore.",
    "He jogged through the park every morning at sunrise.",
    "The classroom was filled with eager young students.",
    "She baked fresh bread and the house smelled wonderful.",
    "The lake was perfectly still and reflected the mountains.",
    "He repaired the roof before the winter season.",
    "The train whistled as it approached the station.",
    "She picked apples from the tree in the orchard.",
    "The moonlight illuminated the quiet country road.",
    "He turned off the lights and went to bed early.",
    "The children sang songs around the campfire.",
    "She watered the plants on the balcony every morning.",
    "The office was busy with phones ringing constantly.",
    "He packed his suitcase for the weekend trip.",
    "The harbor was filled with colorful fishing boats.",
    "She read bedtime stories to her children every night.",
    "The eagle soared high above the mountain peaks.",
    "He swept the floor and mopped the kitchen.",
    "The spring flowers bloomed after the long cold winter.",
    "She answered the phone on the very first ring.",
    "The taxi driver knew every shortcut in the city.",
    "He carved a wooden figure with great skill and patience.",
    "The rainbow appeared after the afternoon rain shower.",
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
        return False

    # Convert MP3 to WAV via librosa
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
        f.write(struct.pack('<H', 1))      # PCM
        f.write(struct.pack('<H', 1))      # Mono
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
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    wavs_dir = os.path.join(data_dir, "wavs")
    os.makedirs(wavs_dir, exist_ok=True)

    voice = "en-US-AriaNeural"
    sample_rate = 16000
    sentences = TRAINING_SENTENCES

    print(f"Generating {len(sentences)} training samples using Edge-TTS ({voice})...")
    print(f"Output directory: {data_dir}")

    manifest_lines = []
    metadata_lines = []
    failed = 0

    for i, text in enumerate(sentences):
        wav_id = f"TRAIN_{i:04d}"
        wav_path = os.path.join(wavs_dir, f"{wav_id}.wav")

        try:
            duration = await generate_audio(text, voice, wav_path, sample_rate)
            if not duration:
                print(f"  [{i+1}/{len(sentences)}] SKIP (no audio): {text[:50]}")
                failed += 1
                continue

            # STT manifest (JSONL)
            manifest_lines.append(json.dumps({
                "audio_path": wav_path,
                "text": text.lower().strip(),
                "duration": round(duration, 3),
            }))

            # TTS metadata (LJSpeech format: id|text|normalized_text)
            normalized = text.lower().strip()
            metadata_lines.append(f"{wav_id}|{text}|{normalized}")

            if (i + 1) % 10 == 0 or i == 0:
                print(f"  [{i+1}/{len(sentences)}] {duration:.1f}s - {text[:50]}")

        except Exception as e:
            print(f"  [{i+1}/{len(sentences)}] ERROR: {e}")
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

    print(f"\nDone! Generated {len(manifest_lines)} samples ({failed} failed)")
    print(f"Data directory: {data_dir}")

    # Summary stats
    total_duration = 0
    for line in manifest_lines:
        d = json.loads(line)
        total_duration += d['duration']
    print(f"Total audio duration: {total_duration:.1f}s ({total_duration/60:.1f} min)")


if __name__ == "__main__":
    asyncio.run(main())
