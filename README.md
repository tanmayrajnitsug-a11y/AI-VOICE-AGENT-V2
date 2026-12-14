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

# 🆕 What's New (v3)

- **Working models again** – Groq retired the old Llama models; V-ROOM now uses Qwen 3.8 (fast chat + vision) and GPT-OSS-120B (coding / reasoning).
- **Whisper speech recognition** with Google as a fallback, and a vocabulary hint for the wake word.
- **Streaming replies** – V-ROOM starts speaking the first sentence while the rest is still being generated.
- **Waits for you to finish** – longer end-of-speech pause and a fixed mic threshold so it doesn't cut you off.
- **"Shambles" shuts everything down** – agent, backend and dashboard.
- **Open any installed app by name** – everything in the Start menu (incl. Store apps), with nicknames like "vs code".
- **Window control by name** – switch to, close, minimize, maximize, list open windows.
- **Click anything by name** – "click the subscribe button" uses Windows UI Automation (exact, ~0.4 s), falling back to a grid-based vision lookup.
- **Desktop automation** – type, press keys, scroll, copy/paste, tabs, volume, media keys.
- **New dashboard** – glassmorphism HUD in Jarvis colours with an animated arc-reactor core, text command box and auto-reconnect.
- **Safer backend** – listens on localhost only and rejects WebSocket connections from other websites.

---

# 📂 Main Modules

- `room_agent.py` – Main voice agent (listen → plan → act → speak)
- `backend.py` – FastAPI backend, WebSocket bridge, serves the dashboard
- `config.py` – Every setting in one place (models, voice, timings, port)
- `llm.py` – Groq client: chat, streaming, vision, Whisper, text-to-speech
- `speech.py` – Microphone input and voice output
- `planner.py` – Turns a command into steps
- `router.py` – Picks the model for each conversation
- `executor.py` – Runs the steps
- `tools.py` – Browser, automation, vision, memory and system tools
- `desktop.py` – Installed-app launcher, window control, click-by-name
- `memory.py` – Persistent memory
- `index.html` – Live dashboard

---

# ⚙️ Installation (Windows)

## 1. Clone

```bash
git clone https://github.com/tanmayrajnitsug-a11y/AI-VOICE-AGENT-V2.git
cd AI-VOICE-AGENT-V2
```

## 2. Install

```bash
pip install -r requirements.txt
```

## 3. Add your Groq API key

Copy `.env.example` to `.env` and put your key in it (get one free at https://console.groq.com/keys).
`.env` is git-ignored, so the key never gets committed.

Optional: for the natural Orpheus voice, accept its terms once in the
[Groq playground](https://console.groq.com/playground?model=canopylabs%2Forpheus-v1-english); otherwise the Windows voice is used.

## 4. Run

Double-click `start_vroom.bat`, or:

```bash
python backend.py
```

Then open http://localhost:5000. Say **"room"**, then your command.

---

# 🎙️ Example Voice Commands

### Browser
- Open YouTube / Gmail / GitHub
- Open YouTube and search lofi beats
- Play arijit singh songs
- Ask ChatGPT how black holes work
- Search Python tutorials

### Apps & Windows
- Open VS Code / Open Word / Open Calculator
- Switch to Chrome
- Minimize Spotify / Maximize VS Code
- Close Notepad
- What windows are open?

### Click & Control
- Click the subscribe button
- Press the sign in button
- Double click settings
- Type hello world / Press control c
- Scroll down / Volume up / New tab / Go back

### Memory
- Remember my exam is on Friday
- What do you remember?
- Forget my exam

### Vision
- What's on my screen?
- Read the text on my screen
- Take a screenshot

### Chat
- Explain recursion
- Write a Python function
- Compare C++ and Python

### System
- Room – wake up
- What time is it?
- Shambles – shut V-ROOM down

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
- Launching apps and controlling windows by name
- Clicking on-screen buttons and links by name

---

# 🔮 Future Improvements

- Multi-step screen tasks (look → decide → act loop)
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
