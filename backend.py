"""
V-ROOM Backend Bridge
=====================
Connects the VoiceAgent to the frontend via WebSocket.

Install deps:
    pip install fastapi uvicorn websockets groq

Run:
    export GROQ_API_KEY="your_groq_api_key_here"
    python backend.py
Then open index.html and click CONNECT.
"""

import asyncio
import json
import os
import threading
from typing import Set

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq

# Import your voice agent
from room_agent import VoiceAgent

# ── FastAPI app ──────────────────────────────────────────────────────────────
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Connected WebSocket clients ──────────────────────────────────────────────
connected_clients: Set[WebSocket] = set()

# Store the main event loop so background threads can post to it
_main_loop: asyncio.AbstractEventLoop | None = None


async def broadcast(msg: dict):
    """Send a message to all connected frontend clients."""
    dead = set()
    for ws in connected_clients:
        try:
            await ws.send_text(json.dumps(msg))
        except Exception:
            dead.add(ws)
    connected_clients -= dead


def broadcast_sync(msg: dict):
    """Thread-safe broadcast from the voice agent thread."""
    if _main_loop is None:
        return  # server not ready yet, silently skip
    asyncio.run_coroutine_threadsafe(broadcast(msg), _main_loop)
    
    
def send_routing_info(info):
    broadcast_sync({
        "type": "routing",
        **info
    })


def send_planner_status(status):
    broadcast_sync({
        "type": "planner",
        "status": status
    })


def send_executor_status(status):
    broadcast_sync({
        "type": "executor",
        "status": status
    })


def send_memory_status(status):
    broadcast_sync({
        "type": "memory",
        "status": status
    })


def send_vision_status(status):
    broadcast_sync({
        "type": "vision",
        "status": status
    })    


# ── Patched VoiceAgent ───────────────────────────────────────────────────────
class BridgedVoiceAgent(VoiceAgent):
    """Extends VoiceAgent to push transcript + state to the frontend."""

    def speak(self, text: str) -> None:
        # Push to frontend first
        broadcast_sync({"type": "agent", "text": text})
        # Then speak normally
        super().speak(text)
        
    def broadcast_ai_status(self):
     """Broadcast current AI status to frontend."""

     routing = getattr(self, "last_routing_info", {})

     if routing:
            send_routing_info({
                "model": routing.get("model", "--"),
                "task_type": routing.get("task_type", "--"),
                "confidence": routing.get("confidence", 0),
                "reason": routing.get("reason", "--"),
                "keywords": routing.get("matched_keywords", []),
                "estimated_latency": routing.get("estimated_latency", "--")
            })

            send_planner_status(
                getattr(self, "planner_status", "Idle")
            )

            send_executor_status(
                getattr(self, "executor_status", "Idle")
            )

            send_memory_status(
                getattr(self, "memory_status", "Ready")
            )

            send_vision_status(
                getattr(self, "vision_status", "Ready")
            )    


    def listen(self, timeout: int = 6, phrase_time_limit: int = 8) -> str:
        broadcast_sync({"type": "state", "state": "listening"})
        try:
            result = super().listen(timeout=timeout, phrase_time_limit=phrase_time_limit)
            if result:
                broadcast_sync({"type": "you", "text": result})
            broadcast_sync({"type": "state", "state": "processing"})
            return result
        except Exception as e:
            broadcast_sync({"type": "state", "state": "room_active"})
            raise e

    def handle_command(self, command: str) -> bool:
        cleaned = command.strip().lower()

        # Exit
        if cleaned in self.EXIT_WORDS:
            result = super().handle_command(command)
            broadcast_sync({"type": "state", "state": "collapsed"})
            return result

        # Activate Room
        if not self.room_active and cleaned == self.TRIGGER_WORD:
            result = super().handle_command(command)
            broadcast_sync({"type": "state", "state": "room_active"})
            return result

        # Normal commands
        result = super().handle_command(command)

        self.broadcast_ai_status()

        if self.room_active:
            broadcast_sync({"type": "state", "state": "room_active"})

        return result


# ── Agent instance + thread ──────────────────────────────────────────────────
agent = BridgedVoiceAgent()
agent_thread = None


def run_agent():
    agent.run()


def start_agent():
    global agent_thread
    if agent_thread is None or not agent_thread.is_alive():
        agent_thread = threading.Thread(target=run_agent, daemon=True)
        agent_thread.start()


# ── Capture event loop on startup ────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    global _main_loop
    _main_loop = asyncio.get_running_loop()


# ── HTTP endpoints ────────────────────────────────────────────────────────────
@app.get("/status")
async def status():
    """Health check — also verifies Groq is reachable."""
    groq_ok = False
    api_key = os.environ.get("GROQ_API_KEY", "")
    
    if not api_key:
        # Try to pull key if it's stored directly inside the class object
        api_key = getattr(agent, "GROQ_API_KEY", "")

    if api_key:
        try:
            # FIXED: Changed the plain key text call to reference the parsed api_key variable
            client = Groq(api_key=api_key)
            # Cheap call: list available models instead of running a full completion
            client.models.list()
            groq_ok = True
        except Exception as e:
            print(f"Status check Groq error: {e}")
            groq_ok = False

    return {"status": "ok", "groq_ok": groq_ok, "room_active": agent.room_active}


@app.get("/start")
async def start():
    """Start the voice agent loop in background thread."""
    start_agent()
    return {"started": True}


# ── WebSocket endpoint ────────────────────────────────────────────────────────
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    connected_clients.add(websocket)

    # Auto-start agent when first client connects
    start_agent()

    # Send current state
    await websocket.send_text(json.dumps({
        "type": "state",
        "state": "room_active" if agent.room_active else "idle"
    }))

    try:
        while True:
            data = await websocket.receive_text()
            msg = json.loads(data)

            # Frontend can request a manual listen trigger
            if msg.get("action") == "trigger_listen":
                await websocket.send_text(json.dumps({
                    "type": "agent",
                    "text": "Manual trigger received — agent is already listening via mic."
                }))

    except WebSocketDisconnect:
        connected_clients.discard(websocket)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("V-ROOM Backend starting on http://localhost:5000")
    print("Open index.html in your browser and click CONNECT")
    uvicorn.run(app, host="0.0.0.0", port=5000, log_level="warning")