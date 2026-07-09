# 🎙️ Speech Analysis Project (STT-TTS System)

A comprehensive Speech-to-Text (STT) and Text-to-Speech (TTS) application built with a modern tech stack. This project features real-time audio processing, asynchronous task handling, and a responsive frontend interface.

## 🚀 Key Features

- **Speech-to-Text (STT)**: Convert spoken audio into text with high accuracy.
  - Supports real-time streaming via WebSocket.
  - Initial batch processing for file uploads.
- **Text-to-Speech (TTS)**: Synthesize natural-sounding speech from text input.
- **Custom AI Models**: Integration points for custom deep learning models.
- **Asynchronous Processing**: Uses Celery and Redis to handle heavy computation tasks in the background without blocking the user interface.
- **Dockerized Environment**: Fully containerized for consistent deployment across any system.

## 🛠️ Technology Stack

### Backend
- **FastAPI**: High-performance Python web framework for building APIs.
- **Python 3.10**: Core programming language.
- **Celery**: Distributed task queue for handling long-running AI tasks.
- **Redis**: In-memory data structure store, used as a message broker and result backend.
- **NumPy / PyTorch**: For numerical computation and AI model inference.

### Frontend
- **React**: Library for building user interfaces.
- **TypeScript**: Adds static typing to JavaScript for better code quality.
- **Vite**: Next-generation frontend tooling for fast builds.
- **Tailwind CSS**: Utility-first CSS framework for rapid and responsive UI design.

### Infrastructure
- **Docker & Docker Compose**: Containerization and orchestration.

## 📦 Project Structure Overview

```
project-root/
├── backend/                # Python FastAPI Backend
│   ├── app/
│   │   ├── api/           # API Route Controllers (Endpoints)
│   │   ├── models/        # AI Model Architectures
│   │   ├── services/      # Business Logic & Helpers
│   │   ├── training/      # Scripts for training models
│   │   ├── main.py        # Application Entry Point
│   │   └── config.py      # Configuration Settings
│   ├── Dockerfile         # Backend Container Instructions
│   └── requirements.txt   # Python Dependencies
├── frontend/               # React Frontend
│   ├── src/
│   │   ├── components/    # Reusable UI Blocks
│   │   ├── hooks/         # Custom React Hooks
│   │   └── services/      # API Consumption Logic
│   └── Dockerfile         # Frontend Container Instructions
└── docker-compose.yml      # Orchestration Config for all services
```

## ⚡ Quick Start Guide

### Prerequisites
- **Docker Desktop** installed and running.

### Running the Application

1. Open your terminal in the project root.
2. Run the following command to build and start all services:
   ```bash
   docker compose up --build
   ```
3. Wait for the containers to start. You will see logs indicating the backend and frontend are running.

### Accessing the Application
- **Frontend UI**: [http://localhost:5173](http://localhost:5173)
- **Backend API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Health Check**: [http://localhost:8000/api/health](http://localhost:8000/api/health)

## 🛑 Stopping the Application

To stop all running services, press `Ctrl+C` in the terminal, or run:
```bash
docker compose down
```
