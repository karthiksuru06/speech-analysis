# 🤝 Client Handover & Beginner's Guide

Welcome! This document acts as a complete manual for understanding, running, and maintaining the **Speech Analysis Project**. Even if you are not technical, this guide will help you manage the application.

---

## 🟢 Part 1: How to Run the Project

You do not need to install complex software manually. We use a tool called **Docker** that bundles everything together.

### Step 1: Install Docker
Ensure you have **Docker Desktop** installed on your computer. If not, download and install it from [docker.com](https://www.docker.com/products/docker-desktop/).

### Step 2: Start the App
1.  Open your computer's terminal (Command Prompt or PowerShell).
2.  Navigate to the project folder.
3.  Run this single command:
    ```bash
    docker compose up --build
    ```
4.  Wait a few minutes. You will see lines of text scrolling. Once it stops moving rapidly and says "Server running", it is ready.

### Step 3: Open in Browser
-   Go to: **[http://localhost:5173](http://localhost:5173)** to see the application.

---

## 📂 Part 2: "What is this folder?" (Explained Simply)

Here is a map of the connection project files, explained in plain English.

### 📁 Root Directory
-   **`docker-compose.yml`**: The "Master Recipe". It tells Docker how to run the Website, the API, and the Database together.
-   **`.env`**: The "Settings File". Contains passwords and configuration keys (like database URLs). **Keep this secret.**

### 📁 `backend/` (The Engine)
This is where the actual logic happens (Python code).
-   **`Dockerfile`**: Instructions for building the backend engine.
-   **`requirements.txt`**: A shopping list of all Python libraries the project needs.
-   **`app/`**: The main code folder.
    -   **`main.py`**: The "Front Door" of the backend. It starts the server.
    -   **`api/`**: The "Receptionists". They receive commands from the website (e.g., "Transcribe this").
    -   **`models/`**: The "Brains". This folder contains the code for the AI that actually understands speech.
    -   **`services/`**: The "Workers". These files do the heavy lifting, like formatting data or talking to the database.
    -   **`training/`**: The "Gym". Scripts used to teach (train) the AI models how to understand speech.

### 📁 `frontend/` (The Face)
This is what you see in the browser (React code).
-   **`src/`**: Source code folder.
    -   **`App.tsx`**: The main container for the website.
    -   **`components/`**: Building blocks. Think of these like LEGO pieces (e.g., a "Button", a "Microphone Icon", a "Text Box").
    -   **`hooks/`**: Helper tools that give components special powers (like listening to a mouse click).
    -   **`pages/`**: Full screen layous (e.g., the Home Page, the About Page).

---

## 🔧 Part 3: Troubleshooting

**Problem: "The site won't load!"**
-   **Fix**: Check your terminal. Is Docker still running? If not, run `docker compose up` again.

**Problem: "Port 8000 is already in use"**
-   **Fix**: You might have another program running on that port. Open Docker Desktop and make sure to delete any old containers related to this project before restarting.

**Problem: "Upload failed"**
-   **Fix**: Restart the application. Sometimes the background worker needs a reset if it gets stuck on a very large file.

---

## 📝 Part 4: For the Developer taking over

If you are a developer receiving this code:
1.  **Frameworks**: We use FastAPI (Python) and React (Vite).
2.  **State**: Backend is stateless. Ephemeral data goes to Redis.
3.  **Deploy**: Can be deployed to any VPS with Docker support. Ensure port 80 (Frontend) and 8000 (Backend) are exposed or proxied via Nginx.
