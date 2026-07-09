"""Simple test to verify core functionality."""

import sys
print("Python version:", sys.version)

try:
    import torch
    print("✓ PyTorch installed:", torch.__version__)
except ImportError as e:
    print("✗ PyTorch not installed:", e)
    sys.exit(1)

try:
    import fastapi
    print("✓ FastAPI installed:", fastapi.__version__)
except ImportError as e:
    print("✗ FastAPI not installed:", e)
    sys.exit(1)

try:
    import whisper
    print("✓ Whisper installed")
except ImportError as e:
    print("✗ Whisper not installed:", e)
    sys.exit(1)

try:
    import edge_tts
    print("✓ Edge-TTS installed")
except ImportError as e:
    print("✗ Edge-TTS not installed:", e)
    sys.exit(1)

print("\n" + "="*50)
print("All core dependencies are installed!")
print("="*50)
print("\nYou can now start the backend server with:")
print("  python -m uvicorn app.main:app --reload")
