#!/usr/bin/env python3
"""
llm_router.py — Universal 3-Provider Free-Tier LLM Router
(Google AI Studio Gemini -> Groq Free -> OpenRouter Free)

Each provider walks strictly from MOST ADVANCED -> LEAST ADVANCED active
free-tier models (Dec 2026), falling back immediately on quota/rate/server/404 errors.

Zero extra SDK dependencies: uses standard `requests` against official REST endpoints.
No credit card required on any of the 3 providers.

GitHub Secrets / Env Vars:
    GEMINI_API_KEY       Google AI Studio free tier
    GROQ_API_KEY         Groq Console free tier (https://api.groq.com/openai/v1/chat/completions)
    OPENROUTER_API_KEY   OpenRouter free tier (https://openrouter.ai/api/v1/chat/completions)

Optional Overrides (comma-separated, most advanced -> least advanced):
    LLM_PROVIDER_ORDER = "gemini,groq,openrouter"
    GEMINI_MODELS      = "gemini-4-hydrogen,gemini-3.8-flash,gemini-3.6-flash,gemini-3-flash-preview,gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-2.5-flash-lite"
    GROQ_MODELS        = "openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b"
    GROQ_VISION_MODEL  = "qwen/qwen3.8-27b"
    OPENROUTER_MODELS  = "z-ai/glm-5.3:free,nvidia/nemotron-3-ultra-550b-a55b:free,nvidia/nemotron-3.5-super-vl:free,google/gemma-4-31b-it:free,google/gemma-4-26b-a4b-it:free,nvidia/nemotron-3.5-lightning:free,openrouter/free"
    LLM_SHADOW_TTL_DAYS = "3"
    LLM_MAX_TOKENS      = "2048"

Note: Audio/video inputs remain Gemini-only.
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time
from typing import Any

try:
    import requests
except ImportError:
    requests = None

DEFAULT_GEMINI_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
]
DEFAULT_GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
]
DEFAULT_GROQ_VISION_MODELS = [
    "qwen/qwen3.8-27b",
]
DEFAULT_OPENROUTER_MODELS = [
    "z-ai/glm-5.3:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3.5-lightning:free",
    "openrouter/free",
]
DEFAULT_OPENROUTER_VISION_MODELS = [
    "nvidia/nemotron-3.5-super-vl:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "openrouter/free",
]


def _parse_models(env_list: str, defaults: list[str], legacy_keys: tuple[str, ...] = ()) -> list[str]:
    raw = os.environ.get(env_list, "").strip()
    if raw:
        return list(dict.fromkeys(m.strip() for m in raw.split(",") if m.strip()))
    items: list[str] = []
    for k in legacy_keys:
        v = os.environ.get(k, "").strip()
        if v:
            items.append(v)
    items.extend(defaults)
    return list(dict.fromkeys(items))


GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_MODELS = _parse_models("GEMINI_MODELS", DEFAULT_GEMINI_MODELS, ("GEMINI_MODEL", "GEMINI_FALLBACK_MODEL"))
GEMINI_MODEL = GEMINI_MODELS[0]
GEMINI_FALLBACK_MODEL = GEMINI_MODELS[-1]

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS = _parse_models("GROQ_MODELS", DEFAULT_GROQ_MODELS, ("GROQ_MODEL", "GROQ_FALLBACK_MODEL"))
GROQ_MODEL = GROQ_MODELS[0]
GROQ_FALLBACK_MODEL = GROQ_MODELS[-1]
GROQ_VISION_MODEL = os.environ.get("GROQ_VISION_MODEL", DEFAULT_GROQ_VISION_MODELS[0])

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS = _parse_models("OPENROUTER_MODELS", DEFAULT_OPENROUTER_MODELS, ("OPENROUTER_MODEL", "OPENROUTER_FALLBACK_MODEL"))
OPENROUTER_MODEL = OPENROUTER_MODELS[0]
OPENROUTER_FALLBACK_MODEL = OPENROUTER_MODELS[-1]

LLM_PROVIDER_ORDER = [
    p.strip().lower()
    for p in os.environ.get("LLM_PROVIDER_ORDER", "gemini,groq,openrouter").split(",")
    if p.strip()
]
LLM_SHADOW_TTL_DAYS = int(os.environ.get("LLM_SHADOW_TTL_DAYS", "3"))
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "2048"))

_RETRYABLE = (429, 500, 502, 503, 504)
_USAGE: dict[str, int] = {}


def get_usage_stats() -> dict[str, int]:
    return dict(_USAGE)


def _bump(key: str) -> None:
    _USAGE[key] = _USAGE.get(key, 0) + 1


def _strip_json_fences(text: str) -> str:
    t = (text or "").strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    return t


def _encode_image_b64(image_bytes: bytes) -> str:
    return base64.b64encode(image_bytes).decode("ascii")


def _call_gemini(
    prompt: str,
    *,
    json_mode: bool = False,
    temperature: float = 0.0,
    timeout: int = 30,
    image_bytes: bytes | None = None,
    image_mime: str = "image/png",
    max_tokens: int | None = None,
) -> tuple[str | None, str | None]:
    key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not key or requests is None:
        return None, None

    parts: list[dict[str, Any]] = [{"text": prompt}]
    if image_bytes:
        parts.append({"inlineData": {"mimeType": image_mime, "data": _encode_image_b64(image_bytes)}})

    gen_cfg: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_tokens or LLM_MAX_TOKENS,
    }
    if json_mode:
        gen_cfg["responseMimeType"] = "application/json"

    for model in GEMINI_MODELS:
        try:
            resp = requests.post(
                f"{GEMINI_BASE}/{model}:generateContent",
                headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                json={"contents": [{"parts": parts}], "generationConfig": gen_cfg},
                timeout=timeout,
            )
            if resp.status_code == 404:
                _bump(f"gemini:{model}:not_found")
                continue
            if resp.status_code in _RETRYABLE:
                _bump(f"gemini:{model}:retryable_{resp.status_code}")
                time.sleep(1.0)
                continue
            resp.raise_for_status()
            text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            if text:
                _bump(f"gemini:{model}:ok")
                return text, f"gemini/{model}"
        except Exception as e:
            _bump(f"gemini:{model}:err")
            print(f"[LLM_ROUTER][GEMINI] {model} error: {e}")
            continue
    return None, None


def _call_openai_compat(
    provider: str,
    prompt: str,
    *,
    json_mode: bool = False,
    temperature: float = 0.0,
    timeout: int = 30,
    image_bytes: bytes | None = None,
    image_mime: str = "image/png",
    max_tokens: int | None = None,
    schema: dict[str, Any] | None = None,
) -> tuple[str | None, str | None]:
    if requests is None:
        return None, None

    extra_headers: dict[str, str] = {}
    if provider == "groq":
        url, key_env = GROQ_URL, "GROQ_API_KEY"
        candidates = [GROQ_VISION_MODEL] if image_bytes else GROQ_MODELS
    elif provider == "openrouter":
        url, key_env = OPENROUTER_URL, "OPENROUTER_API_KEY"
        # Strictly free-only (:free or openrouter/free) so requests never incur charges.
        candidates = DEFAULT_OPENROUTER_VISION_MODELS if image_bytes else OPENROUTER_MODELS
        extra_headers["X-Title"] = "Free-LLM-Router"
    else:
        return None, None

    key = (os.environ.get(key_env) or "").strip()
    if not key:
        return None, None

    sys_msg = "Reply strictly with valid JSON." if (json_mode or schema) else "Be concise, rigorous, and accurate."
    if schema:
        sys_msg += " Match this JSON schema: " + json.dumps(schema)

    if image_bytes:
        data_uri = f"data:{image_mime};base64,{_encode_image_b64(image_bytes)}"
        user_content: Any = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": data_uri}},
        ]
    else:
        user_content = prompt

    payload: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_content},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens or LLM_MAX_TOKENS,
    }
    if json_mode or schema:
        payload["response_format"] = {"type": "json_object"}

    for model in dict.fromkeys(candidates):
        if provider == "openrouter" and model != "openrouter/free" and not model.endswith(":free"):
            print(f"[LLM_ROUTER][OPENROUTER] Refusing non-free model {model!r}; forcing openrouter/free")
            model = "openrouter/free"
        payload_m = dict(payload, model=model)
        try:
            resp = requests.post(
                url,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", **extra_headers},
                json=payload_m,
                timeout=timeout,
            )
            if resp.status_code == 404:
                _bump(f"{provider}:{model}:not_found")
                continue
            if resp.status_code in _RETRYABLE:
                _bump(f"{provider}:{model}:retryable_{resp.status_code}")
                time.sleep(1.0)
                continue
            resp.raise_for_status()
            data = resp.json()
            text = (data["choices"][0]["message"]["content"] or "").strip()
            actual_model = data.get("model") or model
            if text:
                _bump(f"{provider}:{actual_model}:ok")
                return text, f"{provider}/{actual_model}"
        except Exception as e:
            _bump(f"{provider}:{model}:err")
            print(f"[LLM_ROUTER][{provider.upper()}] {model} error: {e}")
            continue
    return None, None


def generate_text(
    prompt: str,
    *,
    json_mode: bool = False,
    temperature: float = 0.0,
    timeout: int = 30,
    image_bytes: bytes | None = None,
    image_mime: str = "image/png",
    max_tokens: int | None = None,
    schema: dict[str, Any] | None = None,
    provider_order: list[str] | None = None,
    return_meta: bool = False,
) -> Any:
    """
    Rotate across LLM_PROVIDER_ORDER (default: gemini -> groq -> openrouter),
    trying each provider's models from MOST ADVANCED -> LEAST ADVANCED.
    """
    order = provider_order or LLM_PROVIDER_ORDER
    for prov in order:
        p = prov.strip().lower()
        if p == "gemini":
            txt, used = _call_gemini(
                prompt,
                json_mode=json_mode or bool(schema),
                temperature=temperature,
                timeout=timeout,
                image_bytes=image_bytes,
                image_mime=image_mime,
                max_tokens=max_tokens,
            )
        elif p in ("groq", "openrouter"):
            txt, used = _call_openai_compat(
                p,
                prompt,
                json_mode=json_mode,
                temperature=temperature,
                timeout=timeout,
                image_bytes=image_bytes,
                image_mime=image_mime,
                max_tokens=max_tokens,
                schema=schema,
            )
        else:
            continue
        if txt is not None:
            return (txt, used) if return_meta else txt
    return (None, None) if return_meta else None


def generate_json(
    prompt: str,
    *,
    temperature: float = 0.0,
    timeout: int = 30,
    image_bytes: bytes | None = None,
    image_mime: str = "image/png",
    schema: dict[str, Any] | None = None,
    provider_order: list[str] | None = None,
) -> tuple[dict[str, Any] | list[Any] | None, str | None]:
    raw, used = generate_text(
        prompt,
        json_mode=True,
        temperature=temperature,
        timeout=timeout,
        image_bytes=image_bytes,
        image_mime=image_mime,
        schema=schema,
        provider_order=provider_order,
        return_meta=True,
    )
    if not raw:
        return None, used
    try:
        return json.loads(_strip_json_fences(raw)), used
    except Exception as e:
        print(f"[LLM_ROUTER] JSON parse failed from {used}: {e}")
        return None, used


def _selftest() -> None:
    assert _strip_json_fences('```json\n{"ok": true}\n```') == '{"ok": true}'
    assert set(LLM_PROVIDER_ORDER).issubset({"gemini", "groq", "openrouter"})
    assert all(m == "openrouter/free" or m.endswith(":free") for m in OPENROUTER_MODELS)
    assert GEMINI_MODELS[0] == "gemini-4-hydrogen"
    assert "llama-3.3-70b-versatile" not in GROQ_MODELS
    print("[LLM_ROUTER] selftest PASSED:", {
        "order": LLM_PROVIDER_ORDER,
        "gemini": GEMINI_MODELS,
        "groq": GROQ_MODELS,
        "openrouter": OPENROUTER_MODELS,
        "shadow_ttl_days": LLM_SHADOW_TTL_DAYS,
    })


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        print("Usage: python llm_router.py --selftest")
