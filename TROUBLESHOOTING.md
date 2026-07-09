# Troubleshooting Guide

## Common Issues and Solutions

### Installation Issues

#### "Python is not recognized"
**Problem:** Python not in PATH

**Solution:**
1. Uninstall Python
2. Reinstall from https://www.python.org/downloads/
3. **Check "Add Python to PATH"** during installation
4. Restart command prompt

#### "Node is not recognized"
**Problem:** Node.js not in PATH

**Solution:**
1. Install Node.js from https://nodejs.org/
2. Use the LTS version
3. Restart command prompt

#### "pip install fails"
**Problem:** Network issues or conflicts

**Solution:**
```bash
cd backend
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip cache purge
pip install -r requirements.txt
```

#### "npm install fails"
**Problem:** Network or cache issues

**Solution:**
```bash
cd frontend
npm cache clean --force
npm install
```

### Backend Issues

#### Backend won't start
**Error:** `ModuleNotFoundError` or import errors

**Solution:**
```bash
# Run the fix script
fix_common_issues.bat
# Choose option 1 (Fix Python dependencies)
```

Or manually:
```bash
cd backend
call venv\Scripts\activate.bat
pip install -r requirements.txt
```

#### "Port 8000 already in use"
**Problem:** Another application using port 8000

**Solution 1 - Kill the process:**
```bash
netstat -ano | findstr :8000
taskkill /PID <PID_NUMBER> /F
```

**Solution 2 - Change the port:**
Edit `backend/app/config.py`:
```python
port: int = 8001  # Change from 8000
```

#### "CUDA error" or GPU warnings
**Problem:** GPU/CUDA issues

**Solution:** The app works fine on CPU! These are just warnings.
If you want to use GPU, install CUDA toolkit from NVIDIA.

#### Whisper model download fails
**Problem:** Network issues or firewall

**Solution:**
1. Check your internet connection
2. Disable VPN temporarily
3. Check firewall settings
4. The model will retry automatically

### Frontend Issues

#### Frontend won't start
**Error:** `npm` command fails

**Solution:**
```bash
cd frontend
npm cache clean --force
rm -rf node_modules
rm package-lock.json
npm install
```

#### "Port 5173 already in use"
**Problem:** Another Vite server running

**Solution:**
```bash
# Kill the process or change port
# Edit vite.config.ts:
server: {
  port: 5174,  // Change from 5173
}
```

#### Blank page in browser
**Problem:** Backend not running or CORS issue

**Solution:**
1. Make sure backend is running (http://localhost:8000/docs should work)
2. Check browser console for errors (F12)
3. Try clearing browser cache

### Audio Issues

#### Microphone not working
**Problem:** Browser permissions

**Solution:**
1. Click the microphone icon in address bar
2. Allow microphone access
3. Try in Chrome or Edge (best compatibility)
4. Check Windows microphone permissions

#### No audio playback
**Problem:** Browser audio blocked

**Solution:**
1. Click the speaker icon in browser tab
2. Check system volume
3. Try another browser

#### Choppy or poor quality audio
**Problem:** System performance

**Solution:**
1. Close other applications
2. Use Chrome or Edge browser
3. Try shorter text for TTS
4. Use streaming mode for long texts

### WebSocket Issues

#### Live transcription disconnects
**Problem:** WebSocket connection drops

**Solution:**
1. Check if backend is still running
2. Restart both frontend and backend
3. Check firewall/antivirus settings
4. Try disabling browser extensions

#### "WebSocket connection failed"
**Error:** Connection refused

**Solution:**
```bash
# Make sure backend is running first
start_backend.bat

# Wait for "Application startup complete"
# Then start frontend
start_frontend.bat
```

### Model Loading Issues

#### "Model not found" or loading errors
**Problem:** Whisper model not downloaded

**Solution:**
The model downloads automatically on first use.
Wait for the download to complete (~140MB).

Check logs in backend window for progress.

#### Slow first-time startup
**Problem:** Model downloading

**Solution:**
This is normal! The Whisper model is downloaded on first use.
- Size: ~140MB
- Time: Depends on your internet speed
- Subsequent runs will be instant

### Performance Issues

#### Slow transcription
**Possible causes:**
- Large audio files
- System resources

**Solutions:**
1. Split large files into smaller chunks
2. Close other applications
3. Use smaller Whisper model (edit code)
4. For real-time, speak in shorter bursts

#### High CPU usage
**Problem:** Normal for AI processing

**Solution:**
This is expected. AI models use CPU intensively.
- Close other heavy applications
- Consider using GPU (requires CUDA)

### Network Issues

#### "Connection refused" or timeout
**Problem:** Backend not accessible

**Solution:**
1. Check backend is running: http://localhost:8000/docs
2. Check firewall settings
3. Disable VPN temporarily
4. Check antivirus isn't blocking

#### CORS errors in browser console
**Problem:** Frontend-backend communication blocked

**Solution:**
Usually auto-configured. If issues persist:
1. Check both servers are running
2. Use the proxy configuration (already in vite.config.ts)
3. Clear browser cache

## Diagnostic Tools

### Run diagnostics
```bash
diagnose.bat
```
This checks:
- Python installation
- Node.js installation
- Virtual environment
- Dependencies
- Port availability

### Check logs
**Backend logs:** Look at the terminal running `start_backend.bat`
**Frontend logs:** Look at browser console (F12)

### Test installation
```bash
test_installation.bat
```

### Fix common issues
```bash
fix_common_issues.bat
```

## Getting Help

### Before asking for help:
1. Run `diagnose.bat`
2. Check both server logs
3. Check browser console (F12)
4. Try `fix_common_issues.bat`

### Include in your report:
- Error messages (exact text)
- Steps to reproduce
- Output of `diagnose.bat`
- Browser and OS version
- Screenshots if applicable

## System Requirements

### Minimum:
- Windows 10/11
- Python 3.8+
- Node.js 16+
- 4GB RAM
- 2GB free disk space

### Recommended:
- 8GB RAM
- SSD storage
- Modern CPU (Intel i5/AMD Ryzen 5 or better)
- Stable internet connection

## Clean Reinstall

If all else fails, clean reinstall:

```bash
# 1. Remove virtual environment
rmdir /s /q backend\venv

# 2. Remove frontend dependencies
cd frontend
rmdir /s /q node_modules
del package-lock.json
cd ..

# 3. Reinstall everything
INSTALL.bat
```

## Still Having Issues?

1. Check README.md for detailed documentation
2. Review QUICKSTART.md for step-by-step guide
3. Check API docs at http://localhost:8000/docs
4. Look at console output carefully

## Tips for Success

1. **Use Chrome or Edge** - Best WebRTC support
2. **Run as regular user** - Don't need admin rights
3. **Stable internet** - For initial model download
4. **Be patient** - First run downloads models
5. **Check logs** - Error messages are helpful

---

**Most issues are solved by:**
- Running `fix_common_issues.bat`
- Ensuring both servers are running
- Checking firewall/antivirus
- Using supported browsers
