# 🎙️ V-ROOM – AI Voice Assistant

> **An intelligent desktop voice assistant built with Python, FastAPI, Groq LLMs, speech recognition, browser automation, persistent memory, screen vision, and a live web dashboard.**

---

## ✨ Overview

V-ROOM is a modular AI voice assistant inspired by the concept of a personal desktop companion. It understands natural language, routes requests to the appropriate AI model, plans tasks, executes actions, remembers information, analyzes the current screen, and communicates with a live dashboard through WebSockets.

Unlike a simple command-based assistant, V-ROOM is designed with separate AI components (Planner, Router, Executor, Memory and Vision) so that it can be extended easily.

---

# 🚀 Features

## 🎤 Voice Recognition
- Wake word based interaction
- Continuous microphone listening
- Natural language commands
- SpeechRecognition based input

## 🔊 Text-to-Speech
- Natural spoken responses
- Voice feedback after every action
- Toggleable voice output

## 🧠 AI Model Router
Automatically selects the most suitable Groq model depending on the task.

Examples:
- Coding → Large reasoning model
- Quick commands → Fast model
- Vision → Vision model
- General chat → Balanced model

## 📋 AI Task Planner
Converts natural language into structured actions.

Example:

User:
Open YouTube and search AI agents

Planner:

1. Open browser
2. Navigate to YouTube
3. Search AI agents

## ⚙️ AI Executor
Executes the generated plan safely.

Supports:
- Browser
- Memory
- Vision
- Chat
- System commands

## 💾 Persistent Memory
Supports:
- Remember information
- Recall memories
- Forget memories
- List memories
- JSON-based persistent storage

Examples:

Remember my meeting is tomorrow.

What do you remember?

Forget my meeting.

## 👁️ Vision System

Capture current screen.

Features:
- Screenshot capture
- Screen description
- OCR-style text extraction through Vision LLM
- Screen summarization
- Question answering about the current screen

Examples:

Describe my screen

Read the text on my screen

What is open currently?

## 🌐 Browser Automation

Supports:
- Open Chrome
- Open Google
- Open Gmail
- Open GitHub
- Open YouTube
- Open ChatGPT
- Search Google
- Search YouTube
- Search inside ChatGPT

## 💬 AI Conversation

Powered using Groq API.

Supports:
- General conversation
- Coding help
- Explanations
- Brainstorming
- Creative writing
- Problem solving

## 📡 FastAPI Backend

Backend provides:
- REST endpoints
- WebSocket server
- Voice bridge
- AI status
- Health checks

## 🌍 Live Dashboard

Displays:
- User transcript
- AI response
- Current state
- Selected model
- Planner status
- Executor status
- Memory status
- Vision status

---

# 🏗️ Architecture

```text
Microphone
     │
     ▼
Speech Recognition
     │
     ▼
Voice Agent
     │
     ▼
Task Planner
     │
     ▼
Model Router
     │
     ▼
Agent Executor
 ┌────┼──────────────┐
 ▼    ▼              ▼
Browser Memory     Vision
      │
      ▼
 Groq API
      │
      ▼
FastAPI Backend
      │
      ▼
WebSocket
      │
      ▼
HTML Dashboard
```

---

# 🛠️ Tech Stack

- Python 3.11+
- FastAPI
- Uvicorn
- Groq API
- SpeechRecognition
- PyAudio
- pyttsx3
- PyAutoGUI
- WebSockets
- HTML
- CSS
- JavaScript

---

# 📂 Main Modules

- `room_agent.py` – Main AI voice agent
- `backend.py` – FastAPI backend & WebSocket bridge
- `planner.py` – Task planner
- `router.py` – AI model router
- `executor.py` – Task executor
- `memory.py` – Persistent memory
- `vision.py` – Screen understanding
- `index.html` – Live dashboard

---

# ⚙️ Installation

## 1. Clone

```bash
git clone https://github.com/YOUR_USERNAME/V-ROOM.git
cd V-ROOM
```

## 2. Install

```bash
pip install -r requirements.txt
```

## 3. Set Groq API Key

Windows

```cmd
set GROQ_API_KEY=YOUR_GROQ_API_KEY
```

Linux/macOS

```bash
export GROQ_API_KEY=YOUR_GROQ_API_KEY
```

## 4. Run Backend

```bash
python backend.py
```

Open the dashboard in your browser and connect.

---

# 🎙️ Example Voice Commands

### Browser
- Open Chrome
- Open Gmail
- Open GitHub
- Open YouTube
- Search Python tutorials

### Memory
- Remember I have an exam tomorrow
- What do you remember?
- Forget my exam

### Vision
- Describe my screen
- Read the text on my screen
- Summarize my screen

### Chat
- Explain recursion
- Write a Python function
- Compare C++ and Python

### System
- Room
- Shambles

---

# 📌 Current Capabilities

- Voice-controlled desktop assistant
- Modular AI architecture
- Dynamic model routing
- Task planning
- Browser automation
- Persistent memory
- Screen understanding
- Live dashboard
- Natural language conversations

---

# 🔮 Future Improvements

- File explorer automation
- Email automation
- Calendar integration
- Plugin system
- Local vector memory
- Smart home integration
- Multi-agent collaboration

---

# 👨‍💻 Developer

**Tanmay Raj**

B.Tech, Civil Engineering  
National Institute of Technology Silchar

Built as a hackathon project to explore modular AI assistants using Groq, FastAPI and Python.

---

## License

MIT License
