
import asyncio
import websockets
import json
import base64
import numpy as np
import sys
import argparse

# Generate a sine wave as dummy audio
def generate_sine_wave(duration_sec, sample_rate=16000, frequency=440.0):
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), False)
    audio = np.sin(frequency * 2 * np.pi * t)
    return audio.astype(np.float32)

async def test_stt_websocket(uri):
    print(f"Connecting to {uri}...")
    try:
        async with websockets.connect(uri) as websocket:
            print("Connected.")
            
            # 1. Generate dummy audio (3 seconds of silence + tone)
            # Use silence mostly, maybe a blip to see if it triggers anything or at least doesn't crash
            # Actually, let's just send silence to test the protocol.
            audio_data = generate_sine_wave(3.0) 
            
            # 2. Split into chunks mimicking the frontend behavior (4096 samples)
            chunk_size = 4096
            total_chunks = len(audio_data) // chunk_size
            
            print(f"Sending {len(audio_data)} samples in {total_chunks} chunks...")

            for i in range(total_chunks):
                chunk = audio_data[i * chunk_size : (i + 1) * chunk_size]
                
                # Encode as base64 float32
                audio_bytes = chunk.tobytes()
                base64_audio = base64.b64encode(audio_bytes).decode('utf-8')
                
                msg = {
                    "audio": base64_audio
                }
                await websocket.send(json.dumps(msg))
                
                # Wait for response shortly
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=0.1)
                    print(f"Received: {response}")
                except asyncio.TimeoutError:
                    pass # Expected, not every chunk returns text
                
                # pacing
                await asyncio.sleep(chunk_size / 16000)

            # 3. Stop
            print("Sending stop...")
            await websocket.send(json.dumps({"action": "stop"}))
            
            # Look for final result
            while True:
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=2.0)
                    print(f"Final Receive: {response}")
                    data = json.loads(response)
                    if data.get("is_final"):
                        break
                except asyncio.TimeoutError:
                    print("Timeout waiting for final response.")
                    break
                    
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    uri = "ws://localhost:8000/api/stt/stream"
    asyncio.run(test_stt_websocket(uri))
