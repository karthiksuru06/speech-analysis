"""Simple Whisper Speech-to-Text Web App"""
import os
import whisper
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import base64
import json
import tempfile
import uvicorn

app = FastAPI(title="Simple Whisper STT")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Whisper model
print("Loading Whisper model...")
model = whisper.load_model("base")  # Use base model for speed
print("Model loaded!")


@app.get("/")
async def get_home():
    """Serve the web interface"""
    return HTMLResponse(HTML_CONTENT)


@app.get("/health")
async def health_check():
    return {"status": "healthy", "model": "whisper-base"}


@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket):
    """WebSocket endpoint for real-time transcription"""
    await websocket.accept()
    audio_buffer = []

    try:
        while True:
            # Receive audio data
            data = await websocket.receive_text()
            message = json.loads(data)

            if "audio" in message:
                # Decode base64 audio
                audio_bytes = base64.b64decode(message["audio"])
                audio_chunk = np.frombuffer(audio_bytes, dtype=np.float32)
                audio_buffer.append(audio_chunk)

                # Process when we have enough audio (~ 2 seconds at 16kHz)
                total_samples = sum(len(c) for c in audio_buffer)
                if total_samples >= 32000:  # ~2 seconds at 16kHz
                    combined = np.concatenate(audio_buffer)

                    # Transcribe using Whisper
                    result = model.transcribe(combined, language="en", fp16=False)
                    text = result["text"].strip()

                    if text:
                        await websocket.send_json({
                            "text": text,
                            "is_final": False
                        })

                    # Keep last 0.5 seconds for overlap
                    audio_buffer = [combined[-8000:]]

            elif message.get("action") == "stop":
                # Process remaining audio
                if audio_buffer:
                    combined = np.concatenate(audio_buffer)
                    result = model.transcribe(combined, language="en", fp16=False)
                    text = result["text"].strip()

                    if text:
                        await websocket.send_json({
                            "text": text,
                            "is_final": True
                        })
                audio_buffer = []
                break

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"Error: {e}")
        try:
            await websocket.send_json({"error": str(e)})
        except:
            pass


@app.post("/upload")
async def upload_audio(file: UploadFile = File(...)):
    """Upload audio file for transcription"""
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        # Transcribe with Whisper
        result = model.transcribe(tmp_path, language="en")

        # Clean up
        os.unlink(tmp_path)

        return {
            "text": result["text"],
            "segments": [
                {
                    "text": seg["text"],
                    "start": seg["start"],
                    "end": seg["end"]
                }
                for seg in result["segments"]
            ]
        }
    except Exception as e:
        return {"error": str(e)}


# HTML content for the web interface
HTML_CONTENT = """
<!DOCTYPE html>
<html>
<head>
    <title>Whisper Speech-to-Text</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 800px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            padding: 40px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
        }
        h1 { color: #333; margin-bottom: 10px; }
        .subtitle { color: #666; margin-bottom: 30px; }
        .btn {
            padding: 15px 30px;
            border: none;
            border-radius: 10px;
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            margin: 5px;
            transition: all 0.3s;
        }
        .btn-primary {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }
        .btn-primary:hover:not(:disabled) {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        }
        .btn-danger { background: #ef4444; color: white; }
        .btn:disabled { opacity: 0.5; cursor: not-allowed; }
        .status {
            padding: 12px 20px;
            border-radius: 8px;
            margin: 20px 0;
            font-weight: 500;
        }
        .status.recording { background: #fef3c7; color: #92400e; }
        .status.connected { background: #d1fae5; color: #065f46; }
        .status.error { background: #fee2e2; color: #991b1b; }
        .transcript {
            background: #f9fafb;
            border: 2px solid #e5e7eb;
            border-radius: 12px;
            padding: 20px;
            min-height: 200px;
            margin-top: 20px;
            line-height: 1.8;
            font-size: 16px;
            color: #1f2937;
        }
        .transcript.empty { color: #9ca3af; font-style: italic; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎙️ Whisper Speech-to-Text</h1>
        <p class="subtitle">Real-time speech transcription with OpenAI Whisper</p>

        <div id="status" class="status">Ready to start</div>

        <div>
            <button id="startBtn" class="btn btn-primary" onclick="start()">Start Recording</button>
            <button id="stopBtn" class="btn btn-danger" onclick="stop()" disabled>Stop Recording</button>
            <button class="btn" onclick="clear()">Clear</button>
        </div>

        <div id="transcript" class="transcript empty">Your transcription will appear here...</div>
    </div>

    <script>
        let ws = null;
        let audioContext = null;
        let processor = null;
        let stream = null;

        function updateStatus(msg, className) {
            const status = document.getElementById('status');
            status.textContent = msg;
            status.className = 'status ' + className;
        }

        async function start() {
            try {
                // Request microphone access
                stream = await navigator.mediaDevices.getUserMedia({ audio: true });

                // Connect WebSocket
                const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
                ws = new WebSocket(`${protocol}//${window.location.host}/ws/transcribe`);

                ws.onopen = () => {
                    updateStatus('🔴 Recording...', 'recording');
                    startAudioProcessing();
                };

                ws.onmessage = (event) => {
                    const data = JSON.parse(event.data);
                    if (data.text) {
                        const transcript = document.getElementById('transcript');
                        transcript.className = 'transcript';
                        transcript.textContent += ' ' + data.text;
                        transcript.scrollTop = transcript.scrollHeight;
                    }
                };

                ws.onerror = () => {
                    updateStatus('❌ Connection error', 'error');
                };

                document.getElementById('startBtn').disabled = true;
                document.getElementById('stopBtn').disabled = false;
            } catch (err) {
                updateStatus('❌ Microphone access denied', 'error');
                console.error(err);
            }
        }

        function startAudioProcessing() {
            audioContext = new AudioContext({ sampleRate: 16000 });
            const source = audioContext.createMediaStreamSource(stream);
            processor = audioContext.createScriptProcessor(4096, 1, 1);

            processor.onaudioprocess = (e) => {
                if (ws && ws.readyState === WebSocket.OPEN) {
                    const audioData = e.inputBuffer.getChannelData(0);
                    const base64 = arrayToBase64(audioData);
                    ws.send(JSON.stringify({ audio: base64 }));
                }
            };

            source.connect(processor);
            processor.connect(audioContext.destination);
        }

        function arrayToBase64(float32Array) {
            const bytes = new Uint8Array(float32Array.buffer);
            let binary = '';
            for (let i = 0; i < bytes.length; i++) {
                binary += String.fromCharCode(bytes[i]);
            }
            return btoa(binary);
        }

        function stop() {
            if (ws) {
                ws.send(JSON.stringify({ action: 'stop' }));
                ws.close();
            }
            if (processor) processor.disconnect();
            if (audioContext) audioContext.close();
            if (stream) stream.getTracks().forEach(t => t.stop());

            updateStatus('✅ Recording stopped', 'connected');
            document.getElementById('startBtn').disabled = false;
            document.getElementById('stopBtn').disabled = true;
        }

        function clearTranscript() {
            const transcript = document.getElementById('transcript');
            transcript.textContent = 'Your transcription will appear here...';
            transcript.className = 'transcript empty';
        }
    </script>
</body>
</html>
"""

if __name__ == "__main__":
    print("\n" + "="*50)
    print(" Simple Whisper Speech-to-Text Server")
    print("="*50)
    print("\nServer will start at: http://localhost:8000")
    print("Open this URL in your browser to use the app\n")
    print("Press Ctrl+C to stop the server\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)
