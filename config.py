"""
V-ROOM configuration — every tunable setting lives here.

Edit values in this file instead of hunting through the code.
Any value can also be overridden with an environment variable of the same name.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    """Read KEY=value lines from a local .env file into the environment (no extra package needed)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, value = line.split("=", 1)
            os.environ.setdefault(name.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(Path(__file__).resolve().parent / ".env")


def _env(name: str, default: str) -> str:
    return os.environ.get(name, "").strip() or default


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name, "").strip().lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "on"}


# ── Paths ────────────────────────────────────────────────────────────────────
# Works both from source and from a PyInstaller build.
BASE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
DATA_DIR = Path(__file__).resolve().parent
MEMORY_FILE = DATA_DIR / "memory" / "memory.json"
LOG_FILE = DATA_DIR / "vroom.log"
ROOM_SOUND_FILE = BASE_DIR / "room_sound.wav"
UI_FILE = BASE_DIR / "index.html"

# ── Groq ─────────────────────────────────────────────────────────────────────
GROQ_API_KEY = _env("GROQ_API_KEY", "")  # set in .env (see .env.example)
GROQ_TIMEOUT_SECONDS = 25.0
GROQ_MAX_RETRIES = 2

# Models (checked against Groq's live model list, Dec 2026).
FAST_MODEL = _env("VROOM_FAST_MODEL", "qwen/qwen3.8-27b")          # quick chat, very low latency
SMART_MODEL = _env("VROOM_SMART_MODEL", "openai/gpt-oss-120b")     # coding / reasoning / creative
VISION_MODEL = _env("VROOM_VISION_MODEL", "qwen/qwen3.8-27b")      # screen analysis
STT_MODEL = _env("VROOM_STT_MODEL", "whisper-large-v3-turbo")      # speech-to-text
TTS_MODEL = _env("VROOM_TTS_MODEL", "canopylabs/orpheus-v1-english")
TTS_VOICE = _env("VROOM_TTS_VOICE", "troy")

# ── Voice ────────────────────────────────────────────────────────────────────
# "groq"  = natural Orpheus voice (needs the model's terms accepted once on console.groq.com),
#           falls back to the Windows voice automatically.
# "local" = Windows / system voice only (offline, instant).
TTS_ENGINE = _env("VROOM_TTS_ENGINE", "groq")
LOCAL_TTS_RATE = 175
# "whisper" = Groq Whisper (accurate), falls back to Google automatically.
# "google"  = free Google recognizer.
STT_ENGINE = _env("VROOM_STT_ENGINE", "whisper")
STT_LANGUAGE = "en"
LISTEN_TIMEOUT = 6           # seconds to wait for speech to start
PHRASE_TIME_LIMIT = 30       # max seconds of a single phrase
PAUSE_THRESHOLD = 1.3        # silence (s) that means you have finished talking — raise if it still cuts you off
CALIBRATION_SECONDS = 1.5    # one-time ambient noise calibration at startup
POST_SPEECH_DELAY = 0.4      # wait after V-ROOM finishes talking before the mic opens (avoids hearing its own echo)

# ── Room behaviour ───────────────────────────────────────────────────────────
TRIGGER_WORDS = ("room", "hey room", "v room", "vroom")
# Words speech recognition often hears instead of "room" — accepted only when said on their own.
WAKE_SOUNDALIKES = ("zoom", "rooms", "broom", "groom", "rum", "rome", "ruhm", "v-room", "boom")
EXIT_WORDS = ("shambles", "shamble", "exit", "quit", "close room", "goodbye room")
PLAY_ROOM_SOUND = _env_bool("VROOM_ROOM_SOUND", False)
ASSISTANT_NAME = "V-ROOM"
HISTORY_TURNS = 8            # user+assistant pairs kept as chat context

# ── Backend ──────────────────────────────────────────────────────────────────
HOST = "127.0.0.1"           # local machine only
PORT = int(_env("VROOM_PORT", "5000"))
