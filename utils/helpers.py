"""
utils/helpers.py — Shared utility functions and classes
"""

import os
import re
import json
import time
import uuid
import random
import logging
import datetime
import traceback
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from functools import wraps
from tenacity import retry, stop_after_attempt, wait_exponential

import numpy as np
from groq import Groq

from config import CONFIG

# ── Logging ───────────────────────────────────────────────────
logging.basicConfig(
    level=logging.DEBUG if CONFIG.debug_mode else logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ai_career_coach")


# ── Seed Fixing ───────────────────────────────────────────────
def fix_seeds(seed: int = CONFIG.random_seed) -> None:
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


# ── Timer ─────────────────────────────────────────────────────
class Timer:
    """Context manager for timing code blocks."""

    def __init__(self, label: str = ""):
        self.label   = label
        self.elapsed = 0.0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self.start
        if self.label:
            print(f"⏱️  {self.label}: {self.elapsed:.3f}s")


# ── Groq LLM Wrapper ──────────────────────────────────────────
class GroqLLM:
    """
    Thread-safe Groq API wrapper with retry logic,
    fast/slow model selection, and JSON output support.
    """

    def __init__(self, api_key: str = None, model: str = None):
        self.api_key    = api_key or CONFIG.groq_api_key
        self.model      = model or CONFIG.primary_llm_model
        self.fast_model = CONFIG.fast_llm_model
        self._client: Optional[Groq] = None

    @property
    def client(self) -> Groq:
        if self._client is None:
            self._client = Groq(api_key=self.api_key)
        return self._client

    def is_available(self) -> bool:
        return bool(self.api_key and self.api_key != "gsk_your_key_here")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10)
    )
    def generate(
        self,
        prompt: str,
        system_prompt: str = "You are an expert AI Career Coach.",
        temperature: float = None,
        max_tokens: int = None,
        model: str = None,
        messages: List[Dict] = None,
    ) -> str:
        """Generate a response from Groq LLM with retry."""
        if not self.is_available():
            return "[Groq API key not configured. Please set GROQ_API_KEY in .env]"

        if messages is None:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": prompt},
            ]

        response = self.client.chat.completions.create(
            model=model or self.model,
            messages=messages,
            temperature=temperature or CONFIG.llm_temperature,
            max_tokens=max_tokens or CONFIG.llm_max_tokens,
            top_p=0.9,
        )
        return response.choices[0].message.content

    def generate_fast(
        self,
        prompt: str,
        system_prompt: str = "You are a helpful AI assistant.",
        max_tokens: int = 512,
    ) -> str:
        """Quick generation using the smaller, faster model."""
        return self.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            model=self.fast_model,
        )

    def generate_json(
        self,
        prompt: str,
        system_prompt: str = None,
        max_tokens: int = 2048,
    ) -> Dict:
        """Generate and parse JSON output."""
        sys = (
            (system_prompt or "You are a helpful assistant.")
            + " Always respond with valid JSON only. No markdown, no explanation."
        )
        raw = self.generate(prompt, sys, max_tokens=max_tokens)
        raw = re.sub(r"```json\s*|```\s*", "", raw).strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            logger.error(f"JSON parse error: {e}\nRaw: {raw[:200]}")
            return {"error": str(e), "raw": raw}


# ── Conversation Manager ───────────────────────────────────────
class ConversationManager:
    """
    Per-session conversation memory with resume/JD context.
    Stores state in memory (not database) for single-server deployments.
    """

    def __init__(self, max_history: int = 20):
        self.max_history = max_history
        self.messages:    List[Dict] = []
        self.resume_text: Optional[str] = None
        self.jd_text:     Optional[str] = None
        self.resume_data: Optional[Dict] = None
        self.ats_score:   Optional[float] = None
        self.skill_gaps:  Optional[Dict] = None
        self.session_id:  str = str(uuid.uuid4())[:8]
        self.created_at:  datetime.datetime = datetime.datetime.now()

    def add_message(self, role: str, content: str) -> None:
        self.messages.append({
            "role": role, "content": content,
            "timestamp": datetime.datetime.now().isoformat(),
        })
        if len(self.messages) > self.max_history:
            self.messages = self.messages[:1] + self.messages[-(self.max_history - 1):]

    def get_history_for_llm(self) -> List[Dict]:
        return [{"role": m["role"], "content": m["content"]} for m in self.messages]

    def clear(self) -> None:
        self.messages = []

    def get_context_summary(self) -> str:
        parts = []
        if self.resume_text:
            parts.append(f"Resume uploaded ({len(self.resume_text)} chars)")
        if self.jd_text:
            parts.append(f"JD uploaded ({len(self.jd_text)} chars)")
        if self.ats_score is not None:
            parts.append(f"ATS score: {self.ats_score:.1f}/100")
        return " | ".join(parts) if parts else "No context loaded yet"


# ── Text Utilities ─────────────────────────────────────────────
def clean_text(text: str) -> str:
    # Preserve newlines but collapse multiple horizontal whitespaces, and remove non-ASCII characters
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(lines).strip()


def truncate_text(text: str, max_chars: int = 3000) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n... [truncated, {len(text) - max_chars} chars omitted]"


def safe_json_loads(text: str) -> Dict:
    text = re.sub(r"```json\s*|```\s*", "", text).strip()
    try:
        return json.loads(text)
    except Exception:
        return {}


def format_number(n: float, prefix: str = "", suffix: str = "") -> str:
    return f"{prefix}{n:,.0f}{suffix}"


# ── Lazy singleton for global LLM instance ────────────────────
_groq_llm_instance: Optional[GroqLLM] = None


def get_llm() -> GroqLLM:
    """Return the global GroqLLM singleton (lazy init)."""
    global _groq_llm_instance
    if _groq_llm_instance is None:
        _groq_llm_instance = GroqLLM()
    return _groq_llm_instance
