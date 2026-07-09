# Speech Analysis Project

A real-time speech-to-text and text-to-speech application using open-source AI models.

## Features

### Speech-to-Text (STT)
- **Real-time transcription** from microphone with live audio visualization
- **File upload** support (WAV, MP3, FLAC, OGG)
- **Word-level confidence scores** highlighting low-confidence predictions
- **Export options**: Plain text, SRT, VTT subtitles
- Powered by **OpenAI Whisper** (open source)

### Text-to-Speech (TTS)
- **Multiple neural voices** (10 different speakers)
- **Speed and pitch control**
- **Streaming synthesis** for long texts
- **File conversion** (TXT, PDF, DOCX to audio)
- Powered by **Microsoft Edge TTS** (free, open source)

## Technologies Used

### Backend
- **FastAPI** - High-performance web framework
- **PyTorch** - Deep learning framework
- **OpenAI Whisper** - State-of-the-art speech recognition
- **Edge-TTS** - Microsoft neural text-to-speech
- **WebSockets** - Real-time audio streaming

### Frontend
- **React** + **TypeScript** - Modern UI framework
- **Vite** - Fast build tool
- **TailwindCSS** - Utility-first styling
- **Web Audio API** - Audio processing and visualization

## Quick Start

### Prerequisites
- Python 3.8 or higher
- Node.js 16 or higher
- npm or yarn

### Installation

1. **Clone or navigate to the project folder**
   ```bash
   cd "speech analysis project"
   ```

2. **Run the setup script**
   ```bash
   setup.bat
   ```
   This will:
   - Create Python virtual environment
   - Install all Python dependencies
   - Install all frontend dependencies
   - Create necessary directories

### Running the Application

#### Option 1: Start Both Servers Together
```bash
start_all.bat
```

#### Option 2: Start Separately
```bash
# Terminal 1 - Backend
start_backend.bat

# Terminal 2 - Frontend
start_frontend.bat
```

3. **Open your browser**
   ```
   http://localhost:5173
   ```

## Usage Guide

### Real-Time Transcription (STT Active)
1. Click the microphone button
2. Allow microphone access
3. Start speaking - transcript appears in real-time
4. Click again to stop
5. Download or copy the transcript

### Upload Audio File (STT Passive)
1. Upload an audio file (WAV, MP3, FLAC, OGG)
2. Choose output format (JSON, TXT, SRT, VTT)
3. Optionally enable beam search for better accuracy
4. Download the results

### Text to Speech (TTS Active)
1. Type or paste text
2. Select a voice from 10 available speakers
3. Adjust speed (0.5x - 2.0x) and pitch
4. Click "Synthesize" or use streaming mode
5. Play or download the audio

### Document to Audio (TTS File)
1. Upload a text document (TXT, PDF, DOCX)
2. Select a voice
3. System processes and creates audio
4. Download as ZIP with audio sections

## API Documentation

Once the backend is running, visit:
```
http://localhost:8000/docs
```

## Troubleshooting

### Backend Issues

**"Module not found" errors:**
```bash
cd backend
call venv\Scripts\activate.bat
pip install -r requirements.txt
```

**CUDA/GPU errors:**
The app runs on CPU by default. GPU support requires CUDA-compatible PyTorch installation.

**Port 8000 already in use:**
Stop other services using port 8000 or edit `backend/app/config.py` to change the port.

### Frontend Issues

**"npm install" fails:**
```bash
cd frontend
npm cache clean --force
npm install
```

**Port 5173 already in use:**
Edit `frontend/vite.config.ts` and change the port.

### Audio Issues

**Microphone not working:**
- Check browser permissions
- Try HTTPS (some browsers require secure context)
- Ensure microphone is not in use by other apps

**No audio playback:**
- Check browser audio permissions
- Verify system volume settings

## Configuration

### Backend Settings
Edit `backend/app/config.py`:
- Change server port
- Adjust model settings
- Configure upload limits
- Set CORS origins

### Frontend Settings
Edit `frontend/src/services/api.ts`:
- Change API base URL
- Adjust timeout settings

## Dependencies

### Python (Backend)
- torch - Deep learning framework
- fastapi - Web framework
- uvicorn - ASGI server
- openai-whisper - Speech recognition
- edge-tts - Text-to-speech
- librosa - Audio processing
- soundfile - Audio I/O

### JavaScript (Frontend)
- react - UI framework
- vite - Build tool
- axios - HTTP client
- tailwindcss - CSS framework
- lucide-react - Icons

## Performance Tips

1. **Use streaming mode** for long texts in TTS
2. **Enable beam search** for higher STT accuracy (slower)
3. **Upload small audio chunks** for faster processing
4. **Use Chrome/Edge** for best Web Audio API support

## License

This project uses open-source components:
- OpenAI Whisper (MIT License)
- Microsoft Edge TTS (Free to use)
- FastAPI (MIT License)
- React (MIT License)

## Support

For issues or questions:
1. Check the troubleshooting section
2. Review API docs at `/docs`
3. Check console logs for errors

## Architecture

```
speech-analysis-project/
├── backend/               # FastAPI server
│   ├── app/
│   │   ├── api/          # API endpoints
│   │   ├── models/       # Deep learning models
│   │   ├── services/     # Business logic
│   │   └── main.py       # Application entry
│   ├── checkpoints/      # Model weights
│   └── requirements.txt  # Python dependencies
│
├── frontend/             # React application
│   ├── src/
│   │   ├── components/   # UI components
│   │   ├── hooks/        # Custom React hooks
│   │   ├── services/     # API clients
│   │   └── App.tsx       # Main component
│   └── package.json      # Node dependencies
│
└── setup.bat            # Setup script
```

## Development

### Backend Development
```bash
cd backend
call venv\Scripts\activate.bat
python -m uvicorn app.main:app --reload
```

### Frontend Development
```bash
cd frontend
npm run dev
```

### Building for Production
```bash
# Frontend
cd frontend
npm run build

# Deploy the 'dist' folder with your backend
```

## Contributing

Contributions are welcome! Please ensure:
- Code follows existing style
- All features are tested
- Documentation is updated

---

**Made with ❤️ using Open Source AI**
