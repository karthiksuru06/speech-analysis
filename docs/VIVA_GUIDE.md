# 🎓 Viva Guide: Speech Analysis Project

This guide is designed to help you answer questions during your project viva or presentation. It covers the technical architecture, design decisions, and potential questions examiners might ask.

---

## 1. Project Overview
**Q: What is this project?**
**A:** This is a full-stack web application for Speech-to-Text (STT) and Text-to-Speech (TTS) analysis. It allows users to upload audio for transcription, stream audio in real-time for immediate text output, and convert text back into speech using custom AI models.

**Q: specific problem does it solve?**
**A:** It addresses the need for an accessible, self-hosted interface for speech processing that doesn't rely on expensive third-party APIs. It demonstrates how to integrate heavy AI computation into a responsive web application.

---

## 2. Technical Architecture Explaination

**Q: Explain your system architecture.**
**A:** The system follows a **microservices-based architecture** running on Docker containers:
1.  **Frontend (React/Vite)**: The user interface where users interact. It communicates with the backend via HTTP and WebSockets.
2.  **Backend (FastAPI)**: The main API server. It handles incoming requests, manages real-time WebSocket connections, and dispatches heavy tasks.
3.  **Task Queue (Celery)**: Handles long-running jobs (like transcribing a 1-hour audio file) asynchronously so the server doesn't freeze.
4.  **Message Broker (Redis)**: Acts as the middleman passing messages between the Backend and Celery workers.

**Q: Why did you choose FastAPI over Flask or Django?**
**A:** FastAPI is modern, high-performance, and natively supports asynchronous operations (`async/await`), which is crucial for handling multiple real-time audio streams simultaneously. It also automatically generates documentation.

**Q: Why use Docker?**
**A:** Docker ensures consistency. It packages the application with all its dependencies (Python libraries, Node.js modules, system tools like FFmpeg), so it runs exactly the same on my machine as it would on any other server, avoiding "it works on my machine" issues.

---

## 3. Deep Dive: Key Components

### The "Brain" (Backend/App)
-   **`api/`**: Contains the "Routes". For example, `stt.py` handles requests to `/api/stt/upload`.
-   **`services/`**: The detailed logic. `stt_service.py` loads the AI model and processes the audio array.
-   **`models/`**: Defines the neural network architecture (e.g., Transformer or LSTM layers) used for the actual recognition.

### Asynchronous Processing
**Q: What happens when I upload a large file?**
**A:** 
1. The file is uploaded to the backend.
2. The backend saves it and creates a "Task" ID.
3. This task is sent to **Redis**.
4. A **Celery Worker** picks up the task from Redis and starts processing it in the background.
5. The user can poll the status endpoint to see when it's done.

---

## 4. Common Viva Questions

**Q: How do you handle real-time audio?**
**A:** We use **WebSockets**. Unlike standard HTTP requests which open and close, WebSockets keep a persistent connection open, allowing us to send streams of audio chunks continuously and receive text back instantly.

**Q: functional challenges did you face?**
**A:** Managing environment dependencies for AI libraries (like PyTorch) was difficult, which is why I used Docker. Another challenge was handling large audio files without timing out the browser, which I solved using Celery for background processing.

**Q: How would you scale this?**
**A:** Because it's containerized, we could deploy this to a cloud platform (like AWS ECS or Kubernetes) and simply spin up more **Celery Worker** containers to handle more concurrent transcription jobs.

---

## 5. Future Improvements
-   Add user authentication (Login/Signup).
-   Support more languages for STT/TTS.
-   Implement GPU acceleration for faster processing.
