import json
import os
import platform
import shutil
import subprocess
import time
import urllib.parse
import webbrowser
from pathlib import Path
import sys
from groq import Groq

import pyautogui
import pyttsx3
import speech_recognition as sr

from executor import AgentExecutor, ToolName
from memory import MemoryManager
from planner import TaskPlan, TaskPlanner, TaskType
from router import ModelRouter
from vision import VisionManager


def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = Path(".").absolute()
    return Path(base_path) / relative_path


try:
    import winsound
except ImportError:
    winsound = None


class VoiceAgent:
    # NOTE: It is best practice to load this from an environment variable.
    # e.g., os.environ.get("GROQ_API_KEY", "your_fallback_key")
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
    MODEL = "llama-3.1-8b-instant"

    APP_URLS = {
        "chrome": "https://www.google.com",
        "google": "https://www.google.com",
        "youtube": "https://www.youtube.com",
        "chatgpt": "https://chat.openai.com",
        "chat gpt": "https://chat.openai.com",
    }

    TRIGGER_WORD = "room"
    EXIT_WORDS = {"shambles", "shamble", "exit", "quit", "close room"}
    ROOM_SOUND_FILE = resource_path("room_sound.wav")

    def __init__(self) -> None:
        self.recognizer = sr.Recognizer()
        self.voice_enabled = True
        self.room_active = False
        self.current_app = ""
        self.conversation_history: list[dict[str, str]] = []
        self.router = ModelRouter()
        self.memory = MemoryManager()
        self.vision = VisionManager()
        self.planner = TaskPlanner()
        self.executor = AgentExecutor()
        self.last_routing_info: dict[str, object] = {}
        self.executor.register_tool(ToolName.BROWSER, self._execute_browser_action)
        self.executor.register_tool(ToolName.MEMORY, self._execute_memory_action)
        self.executor.register_tool(ToolName.VISION, self._execute_vision_action)
        self.executor.register_tool(ToolName.CHAT, self._execute_chat_action)
        self.executor.register_tool(ToolName.SYSTEM, self._execute_system_action)
        
        # FIXED: Corrected the API attribute reference here to point to GROQ_API_KEY
        self._groq_client = Groq(api_key=self.GROQ_API_KEY) if self.GROQ_API_KEY else None

    # ------------------------------------------------------------------
    # TTS
    # ------------------------------------------------------------------

    def _make_engine(self):
        """Create a fresh pyttsx3 engine each time to avoid Windows reuse bug."""
        engine = pyttsx3.init()
        voices = engine.getProperty("voices")
        if voices:
            engine.setProperty("voice", voices[0].id)
        engine.setProperty("rate", 150)
        engine.setProperty("volume", 1.0)
        return engine

    def _speak_with_system_tts(self, text: str) -> bool:
        system = platform.system().lower()
        try:
            if system == "windows":
                safe_text = text.replace("'", "''")
                ps_script = (
                    "Add-Type -AssemblyName System.Speech; "
                    "$speak = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                    f"$speak.Speak('{safe_text}')"
                )
                subprocess.run(
                    ["powershell", "-Command", ps_script], check=False)
                return True
            if system == "darwin" and shutil.which("say"):
                subprocess.run(["say", text], check=False)
                return True
            if shutil.which("spd-say"):
                subprocess.run(["spd-say", text], check=False)
                return True
            if shutil.which("espeak"):
                subprocess.run(["espeak", text], check=False)
                return True
        except Exception as exc:
            print(f"Virtual-Room (system tts error): {exc}")
        return False

    def speak(self, text: str) -> None:
        print(f"Virtual-Room: {text}")
        if not self.voice_enabled:
            return
        try:
            engine = self._make_engine()
            engine.say(text)
            engine.runAndWait()
            engine.stop()
        except Exception as exc:
            print(f"Virtual-Room (pyttsx3 voice error): {exc}")
            if not self._speak_with_system_tts(text):
                self.voice_enabled = False
                print("Virtual-Room (voice disabled): no working TTS backend found.")

    # ------------------------------------------------------------------
    # Microphone
    # ------------------------------------------------------------------

    def listen(self, timeout: int = 6, phrase_time_limit: int = 8) -> str:
        try:
            with sr.Microphone() as source:
                print("Listening...")
                self.recognizer.adjust_for_ambient_noise(source, duration=1.5)
                self.recognizer.energy_threshold = 400
                self.recognizer.dynamic_energy_threshold = False
                audio = self.recognizer.listen(
                    source, timeout=timeout, phrase_time_limit=phrase_time_limit,
                )
        except OSError:
            self.speak("No microphone found. Please connect a microphone.")
            return ""

        text = self.recognizer.recognize_google(audio)
        command = text.strip().lower()
        print(f"You: {command}")
        return command

    # ------------------------------------------------------------------
    # Sound effect
    # ------------------------------------------------------------------

    def play_room_sound(self) -> None:
        if not self.ROOM_SOUND_FILE.exists():
            return
        try:
            if winsound:
                winsound.PlaySound(str(self.ROOM_SOUND_FILE),
                                   winsound.SND_FILENAME)
                return
            if shutil.which("afplay"):
                subprocess.run(
                    ["afplay", str(self.ROOM_SOUND_FILE)], check=False)
                return
            if shutil.which("aplay"):
                subprocess.run(
                    ["aplay", str(self.ROOM_SOUND_FILE)], check=False)
                return
            if shutil.which("paplay"):
                subprocess.run(
                    ["paplay", str(self.ROOM_SOUND_FILE)], check=False)
        except Exception as exc:
            print(f"Room sound error: {exc}")

    # ------------------------------------------------------------------
    # Groq
    # ------------------------------------------------------------------

    def _call_groq(self, prompt: str, system_prompt: str, timeout: int = 20, model: str | None = None) -> str | None:
        if self._groq_client is None:
            print("Groq call error: no API key configured (set GROQ_API_KEY env var).")
            self.speak("I could not reach Groq. The API key is not configured.")
            return None
        try:
            response = self._groq_client.chat.completions.create(
                model=model or self.MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=1024,
                temperature=0.7,
            )
            return response.choices[0].message.content.strip()
        except Exception as exc:
            print(f"Groq call error: {exc}")
            self.speak("I could not reach Groq. Check your API key or internet.")
            return None

    # ------------------------------------------------------------------
    # Intent parsing
    # ------------------------------------------------------------------

    def _quick_intent(self, command: str) -> dict | None:
        if command in {"open chrome", "open google"}:
            return {"action": "open", "app": "chrome", "query": ""}
        if command == "open youtube":
            return {"action": "open", "app": "youtube", "query": ""}
        if command in {"open chatgpt", "open chat gpt"}:
            return {"action": "open", "app": "chatgpt", "query": ""}
        if command.startswith("search "):
            return {"action": "search", "app": "", "query": command[7:].strip()}
        if command.startswith("search on youtube "):
            return {"action": "open_and_search", "app": "youtube", "query": command[18:].strip()}
        if command.startswith("open youtube and search "):
            return {"action": "open_and_search", "app": "youtube", "query": command[24:].strip()}
        if command.startswith("open chat gpt and search "):
            return {"action": "open_and_search", "app": "chatgpt", "query": command[25:].strip()}
        if command.startswith("open chatgpt and search "):
            return {"action": "open_and_search", "app": "chatgpt", "query": command[24:].strip()}
        return None

    def get_intent(self, command: str) -> dict[str, str]:
        quick = self._quick_intent(command)
        if quick:
            return quick

        intent_system_prompt = (
            "You are a strict intent classifier for a voice assistant. "
            "Return ONLY valid JSON with keys: action, app, query. "
            "Allowed action values: open, search, open_and_search, chat. "
            "RULES: "
            "1. action=open ONLY when user explicitly says 'open [app]'. "
            "2. action=search ONLY when user explicitly says 'search for X' or 'search X'. "
            "3. action=open_and_search ONLY when user says 'open [app] and search X'. "
            "4. action=chat for EVERYTHING else — greetings, questions, conversations, weather, news, opinions, advice. "
            "IMPORTANT: Casual questions like 'how are you', 'what is X', 'tell me about X', "
            "'how's the weather' are ALL action=chat. Never search unless the word 'search' is explicitly spoken. "
            "No markdown, no extra text, no explanation. Only JSON."
        )
        parser_prompt = (
            f"Classify this voice command: '{command}'\n"
            "Remember: only use action=search if the user literally said the word 'search'.\n"
            "Everything else is action=chat.\n"
            "Return JSON only."
        )

        raw = self._call_groq(parser_prompt, intent_system_prompt, timeout=8)
        if not raw:
            return {"action": "chat"}

        try:
            parsed = json.loads(raw)
            action = parsed.get("action", "chat")
            if action not in {"open", "search", "open_and_search", "chat"}:
                return {"action": "chat"}
            return {
                "action": action,
                "app": str(parsed.get("app", "")).strip().lower(),
                "query": str(parsed.get("query", "")).strip(),
            }
        except json.JSONDecodeError:
            return {"action": "chat"}

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------

    def generate_chat_response(self, user_text: str, model: str | None = None) -> str:
        self.conversation_history.append(
            {"role": "user", "content": user_text})
        self.conversation_history = self.conversation_history[-6:]

        history_text = "\n".join(
            f"{m['role']}: {m['content']}" for m in self.conversation_history
        )
        chat_system_prompt = (
            "You are V-ROOM, an AI voice assistant like Jarvis from Iron Man. "
            "You are sharp, witty, intelligent, and slightly personality-driven. "
            "You speak in short punchy sentences — this is voice output, not text. "
            "Never use bullet points, numbering, or markdown. "
            "Never say 'As an AI' or 'I cannot'. "
            "Answer directly and confidently. Max 2-3 sentences unless asked to elaborate. "
            "You have memory of this conversation and refer to it naturally."
        )
        prompt = f"Conversation:\n{history_text}\nassistant:"
        reply = self._call_groq(prompt, chat_system_prompt, timeout=20, model=model)
        if not reply:
            return "I am unable to respond right now."

        self.conversation_history.append(
            {"role": "assistant", "content": reply})
        self.conversation_history = self.conversation_history[-6:]
        return reply

    # ------------------------------------------------------------------
    # Browser & in-tab search
    # ------------------------------------------------------------------

    def open_in_browser(self, app: str = "", query: str = "") -> bool:
        target_app = (app or self.current_app or "chrome").lower()

        if query:
            if target_app == "youtube":
                url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(query)}"
            else:
                url = f"https://www.google.com/search?q={urllib.parse.quote_plus(query)}"
        else:
            url = self.APP_URLS.get(target_app, "")
            if not url:
                url = f"https://www.google.com/search?q={urllib.parse.quote_plus(target_app)}"

        try:
            opened = webbrowser.open(url, new=2, autoraise=True)
            self.current_app = target_app
            return bool(opened)
        except Exception as exc:
            print(f"Browser open error: {exc}")
            self.speak("Browser could not be opened.")
            return False

    def search_in_current_youtube_tab(self, query: str) -> None:
        """
        Uses YouTube's '/' keyboard shortcut to focus the search bar,
        clears it, types the query, and hits Enter — all in the same tab.
        """
        try:
            time.sleep(0.8)
            sw, sh = pyautogui.size()
            pyautogui.click(sw // 2, sh // 2)
            time.sleep(0.4)

            pyautogui.press('/')       # YouTube shortcut: focus search bar
            time.sleep(0.5)

            pyautogui.hotkey('ctrl', 'a')
            time.sleep(0.2)
            pyautogui.press('delete')
            time.sleep(0.2)

            pyautogui.write(query, interval=0.05)
            time.sleep(0.3)
            pyautogui.press('enter')
            print(f"Searched '{query}' in current YouTube tab.")

        except Exception as exc:
            print(f"YouTube in-tab search error: {exc}")
            self.speak("Could not search in tab. Opening new tab instead.")
            self.open_in_browser(app="youtube", query=query)

    def search_in_current_chatgpt_tab(self, query: str) -> None:
        """
        Clicks ChatGPT's message input box at the bottom of the screen,
        clears it, types the query, and presses Enter to send.
        """
        try:
            time.sleep(0.8)
            sw, sh = pyautogui.size()

            # ChatGPT's input box sits near the bottom-center of the page
            pyautogui.click(sw // 2, int(sh * 0.88))
            time.sleep(0.5)

            pyautogui.hotkey('ctrl', 'a')
            time.sleep(0.2)
            pyautogui.press('delete')
            time.sleep(0.2)

            pyautogui.write(query, interval=0.05)
            time.sleep(0.3)
            pyautogui.press('enter')
            print(f"Sent '{query}' to current ChatGPT tab.")

        except Exception as exc:
            print(f"ChatGPT in-tab search error: {exc}")
            self.speak(
                "Could not type in ChatGPT tab. Opening new tab instead.")
            self.open_in_browser(app="chatgpt", query=query)

    def search_in_current_tab(self, query: str) -> None:
        """Routes to the correct in-tab search based on current app."""
        if self.current_app in {"chatgpt", "chat gpt"}:
            self.search_in_current_chatgpt_tab(query)
        elif self.current_app == "youtube":
            self.search_in_current_youtube_tab(query)
        else:
            self.open_in_browser(query=query)

    # ------------------------------------------------------------------
    # Planner / router / executor integration
    # ------------------------------------------------------------------

    def _store_routing_info(self, model: str) -> None:
        decision = self.router.get_decision()
        self.last_routing_info = {
            "model": model,
            "task_type": decision.task_type,
            "reason": decision.reason,
            "confidence": decision.confidence,
            "temperature": decision.temperature,
            "max_tokens": decision.max_tokens,
            "estimated_latency": decision.estimated_latency,
            "matched_keywords": decision.matched_keywords,
        }

    def _planner_needs_chat_fallback(self, plan: TaskPlan) -> bool:
        return (
            plan.task_type == TaskType.CHAT
            and plan.reason.startswith("No planner keywords matched")
        )

    def _plan_needs_llm_response(self, plan: TaskPlan) -> bool:
        return plan.task_type in {
            TaskType.CHAT,
            TaskType.CODING,
        } or any(
            action.action_name in {"chat_response", "generate_code_response"}
            for action in plan.actions
        )

    def _execute_browser_action(self, action) -> object:
        app = str(action.parameters.get("app", "")).strip().lower()
        query = str(action.parameters.get("query", "")).strip()

        if action.action_name == "prepare_search_query":
            return {"query": query}

        if action.action_name == "execute_search" or action.action_name.startswith("search_"):
            if not query:
                return {"message": "No search query provided."}

            if self.current_app in {"youtube", "chatgpt", "chat gpt"}:
                self.search_in_current_tab(query)
            else:
                self.open_in_browser(app=app, query=query)
            return {"message": f"Searched {query}.", "query": query}

        if action.action_name.startswith("navigate_"):
            target = app or action.action_name.removeprefix("navigate_").replace("_", " ")
            self.open_in_browser(app=target)
            return {"message": f"Opened {target}.", "app": target}

        self.open_in_browser(app=app or "chrome")
        return {"message": f"Opened {app or 'chrome'}.", "app": app or "chrome"}

    def _execute_memory_action(self, action) -> str:
        if action.action_name == "save_memory":
            text = str(action.parameters.get("text", "")).strip()
            if text.lower().startswith(("what do you remember", "what's in memory", "what is in memory")):
                return self.memory.recall()
            return self.memory.remember(text)
        if action.action_name == "forget_memory":
            return self.memory.forget(str(action.parameters.get("text", "")))
        if action.action_name == "recall_memory":
            query = str(action.parameters.get("query", "")).strip()
            return self.memory.recall(query or None)
        return "Memory action completed."

    def _execute_vision_action(self, action) -> str:
        if action.action_name == "capture_screen":
            return self.vision.capture_screen()
        if action.action_name == "analyze_screen":
            return self.vision.analyze_screen(action.parameters.get("prompt"))
        return "Vision action completed."

    def _execute_chat_action(self, action) -> dict[str, str]:
        return {"message": str(action.parameters.get("message", "")).strip()}

    def _execute_system_action(self, action) -> dict[str, object]:
        if action.action_name == "exit_room":
            return {"exit_requested": True, "message": "Room collapsed. Goodbye!"}
        if action.action_name == "system_status":
            return {"message": "Systems are online."}
        return {"message": "System action acknowledged."}

    def _format_execution_response(
        self,
        plan: TaskPlan,
        execution,
        original_command: str,
        selected_model: str,
    ) -> str:
        if self._plan_needs_llm_response(plan):
            return self.generate_chat_response(original_command, model=selected_model)

        successful_outputs = [
            result.output for result in execution.results
            if result.success and result.output
        ]

        for output in reversed(successful_outputs):
            if isinstance(output, str):
                return output
            if isinstance(output, dict):
                message = output.get("message") or output.get("response")
                if message:
                    return str(message)

        if execution.success:
            return "Done."

        failed = next((result for result in execution.results if not result.success), None)
        if failed and failed.error:
            return f"I could not complete that. {failed.error}"
        return "I could not complete that."

    def _execution_requested_exit(self, execution) -> bool:
        for result in execution.results:
            output = result.output
            if isinstance(output, dict) and output.get("exit_requested"):
                return True
        return False

    def _execute_planned_command(self, command: str) -> bool:
        plan = self.planner.plan(command)
        selected_model = self.router.select_model(command)
        self._store_routing_info(selected_model)

        if self._planner_needs_chat_fallback(plan):
            self.speak(self.generate_chat_response(command, model=selected_model))
            return True

        execution = self.executor.execute(plan)
        response = self._format_execution_response(
            plan,
            execution,
            command,
            selected_model,
        )
        self.speak(response)
        return not self._execution_requested_exit(execution)

    # ------------------------------------------------------------------
    # Execute intent
    # ------------------------------------------------------------------

    def execute_intent(self, intent: dict[str, str], original_command: str) -> None:
        action = intent.get("action", "chat")
        app = intent.get("app", "")
        query = intent.get("query", "")

        if action == "open":
            target = app or "chrome"
            spoken_target = "chat gpt" if target in {
                "chatgpt", "chat gpt"} else target
            self.speak(f"Opening {spoken_target}, got it.")
            if not self.open_in_browser(app=target):
                self.speak("I could not open the browser link.")
            return

        if action == "search":
            if not query:
                self.speak("What should I search?")
                try:
                    query = self.listen(timeout=7, phrase_time_limit=8)
                except Exception:
                    self.speak("I did not catch that.")
                    return

            if self.current_app in {"youtube", "chatgpt", "chat gpt"}:
                app_name = "YouTube" if self.current_app == "youtube" else "ChatGPT"
                self.speak(f"Searching {query} on {app_name}, got it.")
                self.search_in_current_tab(query)
            else:
                self.speak(f"Searching {query}, got it.")
                if not self.open_in_browser(query=query):
                    self.speak("I could not open search results.")
            return

        if action == "open_and_search":
            target = app or "chrome"
            spoken_target = "chat gpt" if target in {
                "chatgpt", "chat gpt"} else target

            # If target app is already open — search in same tab directly
            already_open = (
                (target == "youtube" and self.current_app == "youtube") or
                (target in {"chatgpt", "chat gpt"}
                 and self.current_app in {"chatgpt", "chat gpt"})
            )

            if already_open:
                self.speak(f"Searching {query} on {spoken_target}, got it.")
                self.search_in_current_tab(query)
                return

            # Otherwise open the app first, wait for it to load, then search in tab
            self.speak(f"Opening {spoken_target}, got it.")
            if not self.open_in_browser(app=target):
                self.speak("I could not open the browser link.")
                return

            if query:
                self.speak(f"Searching {query}, got it.")
                time.sleep(3)  # wait for page to fully load
                self.search_in_current_tab(query)
            return

        # Default: chat
        response = self.generate_chat_response(original_command)
        self.speak(response)

    # ------------------------------------------------------------------
    # Command handler
    # ------------------------------------------------------------------

    def handle_command(self, command: str) -> bool:
        cleaned = command.strip().lower()

        if cleaned in self.EXIT_WORDS:
            self.speak("Room collapsed. Goodbye!")
            return False

        if not self.room_active:
            if cleaned == self.TRIGGER_WORD:
                # REMOVED: play_room_sound() has been commented out to stop the sound effect
                # self.play_room_sound() 
                self.speak("Room established.")
                self.speak(
                    "Welcome to the virtual room. What do you want to do today?")
                self.room_active = True
            else:
                self.speak("Say room to establish the room first.")
            return True

        return self._execute_planned_command(cleaned)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        print("ROOM Agent Started")
        self.speak("Say room to establish the room.")
        self.speak("Voice and text responses are active.")

        while True:
            try:
                command = self.listen()
                if not command:
                    continue
                if not self.handle_command(command):
                    break
            except sr.WaitTimeoutError:
                continue
            except sr.UnknownValueError:
                self.speak("I did not catch that.")
            except sr.RequestError:
                self.speak("Speech recognition service is unavailable.")
            except KeyboardInterrupt:
                self.speak("Room collapsed.")
                break
            except Exception as exc:
                print(f"Unexpected error: {exc}")
                self.speak("An unexpected error occurred.")


if __name__ == "__main__":
    VoiceAgent().run()
