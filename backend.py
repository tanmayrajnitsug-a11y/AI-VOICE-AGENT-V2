"""
V-ROOM backend: runs the voice agent and streams its activity to the web UI.

    python backend.py      → then open http://localhost:5000
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

import config
from llm import llm
from room_agent import VoiceAgent, setup_logging

log = logging.getLogger("vroom.backend")

ALLOWED_ORIGINS = {
    "null",  # index.html opened straight from disk
    f"http://localhost:{config.PORT}",
    f"http://127.0.0.1:{config.PORT}",
}


class Hub:
    """Fan-out of agent events to every connected browser tab (thread-safe)."""

    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()
        self.loop: asyncio.AbstractEventLoop | None = None

    def publish(self, kind: str, **data: Any) -> None:
        """Called from any thread (agent, speech)."""
        if self.loop is None or not self.clients:
            return
        message = json.dumps({"type": kind, **data}, default=str)
        asyncio.run_coroutine_threadsafe(self._broadcast(message), self.loop)

    async def _broadcast(self, message: str) -> None:
        dead: list[WebSocket] = []
        for ws in list(self.clients):
            try:
                await ws.send_text(message)
            except Exception:  # noqa: BLE001
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)


hub = Hub()
agent = VoiceAgent(emit=hub.publish)
_server: uvicorn.Server | None = None


def _run_agent() -> None:
    """Run the voice agent; when it stops (e.g. "shambles"), stop the whole backend too."""
    try:
        agent.run()
    finally:
        log.info("Agent stopped — shutting down the backend.")
        time.sleep(0.5)  # let the final "shutdown" state reach the UI
        if _server is not None:
            _server.should_exit = True
        else:  # started some other way (e.g. `uvicorn backend:app`)
            os._exit(0)
_groq_cache: dict[str, float | bool] = {"ok": False, "checked": 0.0}


def groq_ok() -> bool:
    """Groq health, cached for a minute so the UI can poll freely."""
    if time.monotonic() - float(_groq_cache["checked"]) > 60:
        _groq_cache["ok"] = llm.ping()
        _groq_cache["checked"] = time.monotonic()
    return bool(_groq_cache["ok"])


@asynccontextmanager
async def lifespan(_app: FastAPI):
    hub.loop = asyncio.get_running_loop()
    thread = threading.Thread(target=_run_agent, name="voice-agent", daemon=True)
    thread.start()
    log.info("V-ROOM ready → http://localhost:%s", config.PORT)
    yield
    agent.stop()


app = FastAPI(title="V-ROOM", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(ALLOWED_ORIGINS),
    allow_methods=["GET"],
    allow_headers=["*"],
)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(config.UI_FILE)


@app.get("/status")
async def status() -> JSONResponse:
    ok = await asyncio.to_thread(groq_ok)
    return JSONResponse({"status": "ok", "groq_ok": ok, **agent.snapshot()})


@app.get("/memories")
async def memories() -> JSONResponse:
    return JSONResponse({"memories": agent.memory.list_memories()})


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    # Block other websites from driving your desktop through this socket.
    origin = ws.headers.get("origin", "null")
    if origin not in ALLOWED_ORIGINS:
        log.warning("Rejected WebSocket from origin %s", origin)
        await ws.close(code=1008)
        return

    await ws.accept()
    hub.clients.add(ws)
    await ws.send_text(json.dumps({"type": "hello", **agent.snapshot()}, default=str))
    try:
        while True:
            try:
                msg = json.loads(await ws.receive_text())
            except json.JSONDecodeError:
                continue
            action = msg.get("action")
            if action == "command":
                agent.submit_text(str(msg.get("text", ""))[:2000])
            elif action == "trigger_listen":
                if agent.mic_ok:
                    agent.request_listen()
                else:
                    await ws.send_text(json.dumps({"type": "agent", "id": 0, "final": True,
                                                   "text": "No microphone detected — type your command instead."}))
            elif action == "ping":
                await ws.send_text(json.dumps({"type": "pong"}))
    except WebSocketDisconnect:
        pass
    finally:
        hub.clients.discard(ws)


if __name__ == "__main__":
    setup_logging()
    print(f"V-ROOM backend → http://localhost:{config.PORT}")
    _server = uvicorn.Server(uvicorn.Config(app, host=config.HOST, port=config.PORT, log_level="warning"))
    _server.run()
