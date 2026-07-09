# Quick Start Guide

## Step-by-Step Instructions

### 1. Install Prerequisites

#### Python 3.8+
Download from: https://www.python.org/downloads/
- During installation, check "Add Python to PATH"

#### Node.js 16+
Download from: https://nodejs.org/
- Use the LTS (Long Term Support) version

### 2. Setup the Project

Open Command Prompt in the project folder and run:

```bash
setup.bat
```

This will take 5-10 minutes and will:
- Create a Python virtual environment
- Download and install AI models
- Install all dependencies

### 3. Test the Installation

```bash
test_installation.bat
```

If all tests pass, you're ready!

### 4. Start the Application

```bash
start_all.bat
```

This opens two windows:
- **Backend Server** (port 8000)
- **Frontend Server** (port 5173)

### 5. Use the Application

Open your browser and go to:
```
http://localhost:5173
```

## Features to Try

### 🎤 Real-Time Transcription
1. Click "STT Active" in the sidebar
2. Click the microphone button
3. Allow microphone access
4. Start speaking!

### 📁 Upload Audio File
1. Click "STT Passive"
2. Upload an audio file
3. Get instant transcription

### 🔊 Text to Speech
1. Click "TTS Active"
2. Type some text
3. Choose a voice
4. Click "Synthesize"

### 📄 Document to Audio
1. Click "TTS File"
2. Upload a text document
3. Download audio files

## Troubleshooting

### "Python not found"
- Reinstall Python and check "Add to PATH"
- Restart your command prompt

### "Node not found"
- Reinstall Node.js
- Restart your command prompt

### Backend won't start
```bash
cd backend
call venv\Scripts\activate.bat
pip install --upgrade pip
pip install -r requirements.txt
```

### Frontend won't start
```bash
cd frontend
npm install
```

### Microphone not working
- Check browser permissions (should show a popup)
- Try using Chrome or Edge browser
- Make sure no other app is using the microphone

### First run is slow
- The Whisper model downloads on first use (~140MB)
- Subsequent runs will be much faster

## System Requirements

**Minimum:**
- Windows 10/11
- 4GB RAM
- 2GB free disk space
- Internet connection (for initial setup)

**Recommended:**
- 8GB+ RAM
- SSD for faster model loading
- Modern CPU (faster transcription)

## What's Happening Behind the Scenes?

1. **Backend (Python)**: Runs AI models for speech processing
2. **Frontend (React)**: Provides the web interface
3. **Whisper Model**: Converts speech to text
4. **Edge TTS**: Converts text to speech

## Next Steps

- Read the full [README.md](README.md) for advanced features
- Check API documentation at http://localhost:8000/docs
- Experiment with different voices and settings

## Need Help?

1. Check the [README.md](README.md) Troubleshooting section
2. Look at console output for error messages
3. Ensure both servers are running

---

**Enjoy using your Speech Analysis System! 🎉**
