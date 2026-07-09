from __future__ import annotations

import base64
import logging
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import pyautogui
from groq import Groq


@dataclass(frozen=True)
class VisionConfig:
    """Configuration for screen analysis."""

    model: str = "llama-3.2-90b-vision-preview"
    provider: str = "groq"
    api_key_env: str = "GROQ_API_KEY"   
    temperature: float = 0.2
    max_tokens: int = 1024
    screenshot_format: str = "png"
    temp_dir_name: str = "vroom_screenshots"


@dataclass(frozen=True)
class Screenshot:
    """Metadata for a captured screenshot."""

    path: Path
    created_at: str
    image_format: str


class VisionProvider(Protocol):
    """Provider interface for current and future vision models."""

    def analyze_image(self, image_path: Path, prompt: str) -> str:
        """Analyze an image and return the provider response."""


class GroqVisionProvider:
    """Groq implementation of the vision provider interface."""

    def __init__(self, config: VisionConfig) -> None:
        self.config = config
        self.logger = logging.getLogger(f"{__name__}.GroqVisionProvider")
        api_key = os.environ.get(config.api_key_env, "").strip()
        self.client = Groq(api_key=api_key) if api_key else None

    def analyze_image(self, image_path: Path, prompt: str) -> str:
        """Send an image and prompt to a Groq vision model."""
        if self.client is None:
            return "Groq API key is not configured. Set GROQ_API_KEY first."

        try:
            image_data_url = ImageEncoder.to_data_url(image_path)
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": image_data_url},
                            },
                        ],
                    }
                ],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            content = response.choices[0].message.content
            return str(content or "").strip() or "No vision response was returned."
        except Exception as exc:
            self.logger.exception("Groq vision request failed.")
            return f"Vision analysis failed: {exc}"


class ScreenshotCapture:
    """Captures and stores screenshots for V-ROOM vision analysis."""

    def __init__(self, config: VisionConfig) -> None:
        self.config = config
        self.logger = logging.getLogger(f"{__name__}.ScreenshotCapture")
        self.temp_dir = Path(tempfile.gettempdir()) / config.temp_dir_name
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    def capture(self) -> Screenshot:
        """Capture the current screen and save it into the temp directory."""
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        image_path = self.temp_dir / f"screen_{timestamp}.{self.config.screenshot_format}"

        try:
            image = pyautogui.screenshot()
            image.save(image_path)
        except Exception:
            self.logger.exception("Screenshot capture failed.")
            raise

        return Screenshot(
            path=image_path,
            created_at=datetime.now(timezone.utc).isoformat(),
            image_format=self.config.screenshot_format,
        )


class ImageEncoder:
    """Image encoding helpers for vision providers."""

    MIME_TYPES = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }

    @classmethod
    def to_data_url(cls, image_path: Path) -> str:
        """Encode an image file as a base64 data URL."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        mime_type = cls.MIME_TYPES.get(path.suffix.lower(), "image/png")
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime_type};base64,{encoded}"


class VisionManager:
    """
    High-level screen vision manager for V-ROOM.

    The manager separates screenshot capture, image encoding, and provider
    calls so OpenAI, Gemini, or other providers can be added without changing
    the public API.
    """

    def __init__(
        self,
        model: str = "llama-3.2-90b-vision-preview",
        provider: VisionProvider | None = None,
        config: VisionConfig | None = None,
    ) -> None:
        self.config = config or VisionConfig(model=model)
        self.logger = logging.getLogger(f"{__name__}.VisionManager")
        self.capture_service = ScreenshotCapture(self.config)
        self.provider = provider or GroqVisionProvider(self.config)
        self.last_screenshot: Screenshot | None = None

    def capture_screen(self) -> str:
        """
        Capture the current screen and return the screenshot path.

        The screenshot is saved in the operating system temp directory.
        """
        screenshot = self.capture_service.capture()
        self.last_screenshot = screenshot
        return str(screenshot.path)

    def save_screenshot(self) -> str:
        """
        Capture and save a screenshot, returning the saved image path.

        This is an alias-friendly public method for callers that prefer a
        save-oriented name.
        """
        return self.capture_screen()

    def analyze_screen(self, prompt: str | None = None) -> str:
        """
        Capture the screen, send it to the configured vision provider, and
        return the AI response.
        """
        final_prompt = self._clean_prompt(prompt) or "Analyze the current screen."

        try:
            screenshot_path = Path(self.capture_screen())
            return self.provider.analyze_image(screenshot_path, final_prompt)
        except Exception as exc:
            self.logger.exception("Screen analysis failed.")
            return f"Screen analysis failed: {exc}"

    def describe_screen(self) -> str:
        """Describe everything visible on the current screen."""
        return self.analyze_screen("Describe everything visible on the screen.")

    def read_text(self) -> str:
        """Extract every visible text item from the current screen."""
        return self.analyze_screen("Extract every visible text from this screen.")

    def summarize_screen(self) -> str:
        """Summarize the current screen."""
        return self.analyze_screen("Summarize the current screen.")

    def answer_question(self, question: str) -> str:
        """Answer a user question about the current screen."""
        cleaned_question = self._clean_prompt(question)
        if not cleaned_question:
            return "Please ask a question about the screen."
        return self.analyze_screen(cleaned_question)

    @staticmethod
    def _clean_prompt(prompt: str | None) -> str:
        return " ".join(str(prompt or "").strip().split())
