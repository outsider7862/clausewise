"""Thin wrapper over the Groq and Gemini free-tier APIs.

One interface: ``LLMClient(role).complete(prompt, system, json_mode, temperature)``.

* Disk cache (JSONL) keyed by sha256(provider, model, system, prompt, params), so a re-run costs
  no quota and evaluations are reproducible.
* Client-side rate limiting plus exponential backoff with jitter on 429/5xx.
* ``batch()`` is resumable: finished items are served from the cache, so a crash or a daily-quota
  stop can simply be re-run.
* Roles use different model families to reduce self-preference bias (teacher = Groq,
  judge = Gemini by default). The model ID is returned with every completion so callers can log it.

Plain ``requests`` is used instead of vendor SDKs: both providers expose stable HTTP APIs
(Groq is OpenAI-compatible), and this avoids SDK version drift on Colab.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import requests
import yaml

from common.logging import get_logger
from common.paths import REPO_ROOT, subdir

log = get_logger("llm_client")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


@dataclass
class Completion:
    text: str
    provider: str
    model: str
    cached: bool


class QuotaExhausted(RuntimeError):
    """Raised when a provider reports a daily quota that backoff cannot fix."""


def _load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else REPO_ROOT / "configs" / "llm.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _get_secret(name: str) -> str:
    """Env var first (local .env or exported), then Colab Secrets."""
    try:
        from dotenv import load_dotenv
        load_dotenv(REPO_ROOT / ".env")
    except ImportError:
        pass
    val = os.environ.get(name)
    if val:
        return val
    try:
        from google.colab import userdata  # type: ignore
        return userdata.get(name)
    except Exception:
        raise RuntimeError(f"{name} is not set (env var or Colab Secret)")


class _RateLimiter:
    def __init__(self, per_minute: int):
        self.min_interval = 60.0 / max(per_minute, 1)
        self._last = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            delta = time.monotonic() - self._last
            if delta < self.min_interval:
                time.sleep(self.min_interval - delta)
            self._last = time.monotonic()


class LLMClient:
    def __init__(self, role: str, config_path: str | Path | None = None, model: str | None = None):
        cfg = _load_config(config_path)
        if role not in cfg:
            raise KeyError(f"unknown role {role!r}; expected one of teacher/judge")
        self.role = role
        self.provider: str = cfg[role]["provider"]
        self.model: str = model or cfg[role]["model"]  # `model` overrides the config (e.g. a second Groq model with its own daily quota)
        self.reasoning_effort: str | None = cfg[role].get("reasoning_effort")
        if self.model == "TBD":
            raise RuntimeError(f"configs/llm.yaml: model for role {role!r} is still TBD")
        self.default_temperature: float = cfg[role].get("temperature", 0.0)
        self.max_retries: int = cfg.get("max_retries", 6)
        self._limiter = _RateLimiter(cfg["rate_limits"][self.provider])
        self._cache_path = subdir(cfg.get("cache_dir", "llm_cache")) / f"{self.provider}.jsonl"
        self._cache: dict[str, str] = self._load_cache()
        self._cache_lock = threading.Lock()

    # ------------------------------------------------------------------ cache
    def _load_cache(self) -> dict[str, str]:
        cache: dict[str, str] = {}
        if self._cache_path.exists():
            for line in self._cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    cache[rec["key"]] = rec["text"]
        return cache

    def _key(self, prompt: str, system: str | None, json_mode: bool, temperature: float) -> str:
        blob = json.dumps(
            [self.provider, self.model, system, prompt, json_mode, temperature], ensure_ascii=False
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cache_put(self, key: str, text: str) -> None:
        with self._cache_lock:
            self._cache[key] = text
            with self._cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "model": self.model, "text": text}, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())  # the cache lives on a network mount (Drive): write each answer through so a lost session cannot lose quota

    # ------------------------------------------------------------------- calls
    def complete(
        self,
        prompt: str,
        system: str | None = None,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> Completion:
        temperature = self.default_temperature if temperature is None else temperature
        key = self._key(prompt, system, json_mode, temperature)
        if key in self._cache:
            return Completion(self._cache[key], self.provider, self.model, cached=True)

        for attempt in range(self.max_retries + 1):
            self._limiter.wait()
            try:
                text = self._call(prompt, system, json_mode, temperature)
                self._cache_put(key, text)
                return Completion(text, self.provider, self.model, cached=False)
            except _Retryable as e:
                if attempt == self.max_retries:
                    raise RuntimeError(f"{self.provider} failed after retries: {e}") from e
                delay = min(60.0, 2.0 ** attempt) + random.random()
                log.warning("retryable error (%s); sleeping %.1fs", e, delay)
                time.sleep(delay)
        raise AssertionError("unreachable")

    def batch(
        self,
        items: Iterable[dict],
        build_prompt: Callable[[dict], str],
        system: str | None = None,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> Iterable[tuple[dict, Completion]]:
        """Yield (item, completion). Resumable thanks to the disk cache."""
        for item in items:
            yield item, self.complete(build_prompt(item), system, json_mode, temperature)

    def _call(self, prompt: str, system: str | None, json_mode: bool, temperature: float) -> str:
        try:
            if self.provider == "groq":
                return self._call_groq(prompt, system, json_mode, temperature)
            if self.provider == "gemini":
                return self._call_gemini(prompt, system, json_mode, temperature)
        except (requests.Timeout, requests.ConnectionError) as e:  # slow "thinking" replies and dropped connections are transient
            raise _Retryable(f"{type(e).__name__}") from e
        raise ValueError(f"unknown provider {self.provider}")

    def _call_groq(self, prompt, system, json_mode, temperature) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        body = {"model": self.model, "messages": messages, "temperature": temperature}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.reasoning_effort and self.model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = self.reasoning_effort  # fewer hidden reasoning tokens -> less quota per call
        r = requests.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {_get_secret('GROQ_API_KEY')}"},
            json=body,
            timeout=120,
        )
        _raise_for_status(r)
        return r.json()["choices"][0]["message"]["content"]

    def _call_gemini(self, prompt, system, json_mode, temperature) -> str:
        body: dict = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if json_mode:
            body["generationConfig"]["responseMimeType"] = "application/json"
        r = requests.post(
            GEMINI_URL.format(model=self.model),
            headers={"x-goog-api-key": _get_secret("GEMINI_API_KEY")},
            json=body,
            timeout=120,
        )
        _raise_for_status(r)
        data = r.json()
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError) as e:
            raise _Retryable(f"empty/blocked Gemini response: {str(data)[:200]}") from e


class _Retryable(Exception):
    pass


def _raise_for_status(r: requests.Response) -> None:
    if r.status_code == 429 or r.status_code >= 500:
        low = r.text.lower()
        if "per day" in low or "perday" in low or "daily" in low:  # Gemini quota ids read "...PerDay..."
            raise QuotaExhausted(r.text[:300])
        raise _Retryable(f"HTTP {r.status_code}")
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")


def list_models(provider: str) -> list[str]:
    """Print-friendly list of model IDs the key can currently use (the authoritative source for configs/llm.yaml)."""
    if provider == "groq":
        r = requests.get("https://api.groq.com/openai/v1/models",
                         headers={"Authorization": f"Bearer {_get_secret('GROQ_API_KEY')}"}, timeout=60)
        _raise_for_status(r)
        return sorted(m["id"] for m in r.json()["data"])
    if provider == "gemini":
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
                         headers={"x-goog-api-key": _get_secret("GEMINI_API_KEY")}, timeout=60)
        _raise_for_status(r)
        return sorted(m["name"].removeprefix("models/") for m in r.json()["models"]
                      if "generateContent" in m.get("supportedGenerationMethods", []))
    raise ValueError(provider)


if __name__ == "__main__":  # python -m common.llm_client groq|gemini  -> lists usable model IDs
    import sys
    for mid in list_models(sys.argv[1]):
        print(mid)
