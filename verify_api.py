
import requests
import time
import sys

BASE_URL = "http://localhost:8000"

def check_endpoint(method, path, data=None, files=None, expected_status=200):
    url = f"{BASE_URL}{path}"
    print(f"Checking {method} {url}...")
    try:
        if method == "GET":
            response = requests.get(url, timeout=5)
        elif method == "POST":
            response = requests.post(url, data=data, files=files, timeout=30)
        else:
            print(f"Unsupported method {method}")
            return False

        if response.status_code == expected_status:
            print(f"✅ SUCCESS: {response.status_code}")
            return True
        else:
            print(f"❌ FAILED: Received {response.status_code}, expected {expected_status}")
            print(f"   Response: {response.text[:200]}")
            return False
    except Exception as e:
        print(f"❌ ERROR: {e}")
        return False

def main():
    print("Starting API Verification...")
    
    # Wait for service availability
    for i in range(5):
        if check_endpoint("GET", "/api/health"):
            break
        print("Waiting for backend...")
        time.sleep(2)
    else:
        print("Backend not reachable. Exiting.")
        return

    # 1. List Speakers
    check_endpoint("GET", "/api/tts/speakers")

    # 2. Synthesize TTS (non-streaming)
    check_endpoint("POST", "/api/tts/synthesize", data={
        "text": "Hello world",
        "speed": 1.0,
        "pitch": 1.0,
        "speaker_id": 0,
        "stream": False
    })

    # 3. Check STT Upload (dummy file)
    # create a dummy wav file
    dummy_wav = b'RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x44\xac\x00\x00\x88\x58\x01\x00\x02\x00\x10\x00data\x00\x00\x00\x00'
    files = {'file': ('test.wav', dummy_wav, 'audio/wav')}
    # Expect 200 or 500 (if model fails on empty audio), but at least reachable
    # Using async_mode=False to get immediate response
    check_endpoint("POST", "/api/stt/upload?async_mode=False", files=files) 

    print("\nVerification Complete.")

if __name__ == "__main__":
    main()
