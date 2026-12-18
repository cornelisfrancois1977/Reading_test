#!/usr/bin/env python3
"""
llm_router.py — Universal Multi-Provider LLM Router (Gemini -> Mistral 5 -> DeepSeek)
Zero extra SDK dependencies: uses standard `requests` against official REST endpoints.

Built-in defaults (override via env vars or GitHub Actions Secrets):
    GEMINI_API_KEY, MISTRAL_API_KEY, DEEPSEEK_API_KEY
    LLM_PROVIDER_ORDER       = "gemini,mistral,deepseek"
    GEMINI_MODEL             = "gemini-3.8-flash"
    GEMINI_FALLBACK_MODEL    = "gemini-3.5-flash-lite"
    MISTRAL_MODEL            = "mistral-5-nano"
    MISTRAL_FALLBACK_MODEL   = "mistral-5-flash"
    DEEPSEEK_MODEL           = "deepseek-flash"
    DEEPSEEK_FALLBACK_MODEL  = "deepseek-v4-pro"
    LLM_SHADOW_TTL_DAYS      = "3"
    LLM_MAX_TOKENS           = "2048"

Note: Audio/video inputs remain Gemini-only (Mistral 5 Nano/Flash accept text+image only).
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

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_FALLBACK_MODEL = os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")

MISTRAL_URL = "https://api.mistral.ai/v1/chat/completions"
MISTRAL_MODEL = os.environ.get("MISTRAL_MODEL", "mistral-5-nano")
MISTRAL_FALLBACK_MODEL = os.environ.get("MISTRAL_FALLBACK_MODEL", "mistral-5-flash")

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
DEEPSEEK_FALLBACK_MODEL = os.environ.get("DEEPSEEK_FALLBACK_MODEL", "deepseek-v4-pro")

LLM_PROVIDER_ORDER = [
    p.strip().lower()
    for p in os.environ.get("LLM_PROVIDER_ORDER", "gemini,mistral,deepseek").split(",")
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

    for model in dict.fromkeys([GEMINI_MODEL, GEMINI_FALLBACK_MODEL]):
        try:
            resp = requests.post(
                f"{GEMINI_BASE}/{model}:generateContent",
                headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                json={"contents": [{"parts": parts}], "generationConfig": gen_cfg},
                timeout=timeout,
            )
            if resp.status_code in _RETRYABLE:
                _bump(f"gemini:{model}:retryable_{resp.status_code}")
                time.sleep(1.5)
                continue
            resp.raise_for_status()
            data = resp.json()
            text = (
                data["candidates"][0]["content"]["parts"][0]["text"]
            ).strip()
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

    if provider == "mistral":
        url, key_env, primary, fallback = MISTRAL_URL, "MISTRAL_API_KEY", MISTRAL_MODEL, MISTRAL_FALLBACK_MODEL
    elif provider == "deepseek":
        if image_bytes:
            # Skip DeepSeek for image inputs; Mistral 5 and Gemini handle vision natively.
            return None, None
        url, key_env, primary, fallback = DEEPSEEK_URL, "DEEPSEEK_API_KEY", DEEPSEEK_MODEL, DEEPSEEK_FALLBACK_MODEL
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

    for model in dict.fromkeys([primary, fallback]):
        payload_m = dict(payload, model=model)
        if provider == "deepseek" and model == "deepseek-flash":
            payload_m["reasoning_effort"] = os.environ.get("DEEPSEEK_REASONING_EFFORT", "none")
        try:
            resp = requests.post(
                url,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=payload_m,
                timeout=timeout,
            )
            if resp.status_code in _RETRYABLE:
                _bump(f"{provider}:{model}:retryable_{resp.status_code}")
                time.sleep(1.5)
                continue
            resp.raise_for_status()
            text = (resp.json()["choices"][0]["message"]["content"] or "").strip()
            if text:
                _bump(f"{provider}:{model}:ok")
                return text, f"{provider}/{model}"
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
    Rotate across LLM_PROVIDER_ORDER until one succeeds.
    Returns `str | None`, or `(str | None, provider_model | None)` when return_meta=True.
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
        elif p in ("mistral", "deepseek"):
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
    """Convenience helper returning (parsed_json_or_none, provider_model_used)."""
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
    assert "gemini" in LLM_PROVIDER_ORDER or "mistral" in LLM_PROVIDER_ORDER or "deepseek" in LLM_PROVIDER_ORDER
    assert _strip_json_fences('```json\n{"ok": true}\n```') == '{"ok": true}'
    assert MISTRAL_MODEL == "mistral-5-nano" or os.environ.get("MISTRAL_MODEL")
    assert DEEPSEEK_MODEL == "deepseek-flash" or os.environ.get("DEEPSEEK_MODEL")
    assert DEEPSEEK_MODEL not in ("deepseek-chat", "deepseek-reasoner")
    assert GEMINI_MODEL not in ("gemini-2.5-flash", "gemini-2.0-flash")
    print("[LLM_ROUTER] selftest PASSED:", {
        "order": LLM_PROVIDER_ORDER,
        "gemini": [GEMINI_MODEL, GEMINI_FALLBACK_MODEL],
        "mistral": [MISTRAL_MODEL, MISTRAL_FALLBACK_MODEL],
        "deepseek": [DEEPSEEK_MODEL, DEEPSEEK_FALLBACK_MODEL],
        "shadow_ttl_days": LLM_SHADOW_TTL_DAYS,
    })


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        print("Usage: python llm_router.py --selftest")
