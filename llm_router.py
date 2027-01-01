#!/usr/bin/env python3
"""
llm_router.py — Universal 3-Provider LLM Router (Gemini -> Groq -> OpenRouter Free)
Zero extra SDK dependencies: uses standard `requests` against official REST endpoints.

Built-in defaults (override via env vars or GitHub Actions Secrets):
    GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY
    LLM_PROVIDER_ORDER       = "gemini,groq,openrouter"
    GEMINI_MODEL             = "gemini-3.5-flash-lite"
    GEMINI_FALLBACK_MODEL    = "gemini-2.5-flash-lite"
    GROQ_MODEL               = "openai/gpt-oss-120b"
    GROQ_FALLBACK_MODEL      = "openai/gpt-oss-20b"
    GROQ_VISION_MODEL        = "qwen/qwen3.6-27b"
    OPENROUTER_MODEL         = "openrouter/free"
    LLM_SHADOW_TTL_DAYS      = "3"
    LLM_MAX_TOKENS           = "2048"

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

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_FALLBACK_MODEL = os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash-lite")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_FALLBACK_MODEL = os.environ.get("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")
GROQ_VISION_MODEL = os.environ.get("GROQ_VISION_MODEL", "qwen/qwen3.6-27b")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "openrouter/free")
OPENROUTER_FALLBACK_MODEL = os.environ.get("OPENROUTER_FALLBACK_MODEL", "openrouter/free")

LLM_PROVIDER_ORDER = [
    p.strip().lower()
    for p in os.environ.get("LLM_PROVIDER_ORDER", "gemini,groq,openrouter").split(",")
    if p.strip()
]
def _env_int(name: str, default: int, minimum: int = 1) -> int:
    try:
        return max(minimum, int(os.environ.get(name, str(default))))
    except (TypeError, ValueError):
        return max(minimum, default)


LLM_SHADOW_TTL_DAYS = _env_int("LLM_SHADOW_TTL_DAYS", 3, minimum=0)
LLM_MAX_TOKENS = _env_int("LLM_MAX_TOKENS", 2048, minimum=64)

_RETRYABLE = (429, 500, 502, 503, 504)
_USAGE: dict[str, int] = {}


def _retry_delay(resp: Any, default: float = 1.5, cap: float = 10.0) -> float:
    raw = getattr(resp, "headers", {}).get("Retry-After") if resp is not None else None
    if raw is not None:
        try:
            return min(cap, max(0.0, float(raw)))
        except (TypeError, ValueError):
            pass
    return min(cap, default)


def _extract_gemini_text(data: Any) -> str:
    if not isinstance(data, dict):
        return ""
    cands = data.get("candidates")
    if not isinstance(cands, list) or not cands:
        return ""
    parts = (cands[0].get("content") or {}).get("parts") if isinstance(cands[0], dict) else None
    if not isinstance(parts, list) or not parts:
        return ""
    texts = [p.get("text", "") for p in parts if isinstance(p, dict) and isinstance(p.get("text"), str)]
    return "\n".join(texts).strip()


def _extract_openai_text(data: Any) -> str:
    if not isinstance(data, dict):
        return ""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    return content.strip() if isinstance(content, str) else ""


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
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    elif "```json" in t:
        start = t.find("```json") + 7
        end = t.find("```", start)
        if end > start:
            t = t[start:end].strip()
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

    timeout = max(1, int(timeout))
    gen_cfg: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max(1, int(max_tokens or LLM_MAX_TOKENS)),
    }
    body: dict[str, Any] = {"contents": [{"parts": parts}], "generationConfig": gen_cfg}
    if json_mode:
        gen_cfg["responseMimeType"] = "application/json"
        body["systemInstruction"] = {
            "parts": [{"text": "Reply strictly with valid JSON. No markdown fences or extra commentary."}]
        }

    for model in dict.fromkeys([GEMINI_MODEL, GEMINI_FALLBACK_MODEL]):
        try:
            resp = requests.post(
                f"{GEMINI_BASE}/{model}:generateContent",
                headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                json=body,
                timeout=timeout,
            )
            if resp.status_code in _RETRYABLE:
                _bump(f"gemini:{model}:retryable_{resp.status_code}")
                time.sleep(_retry_delay(resp))
                continue
            resp.raise_for_status()
            text = _extract_gemini_text(resp.json())
            if text:
                _bump(f"gemini:{model}:ok")
                return text, f"gemini/{model}"
            _bump(f"gemini:{model}:empty")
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
        candidates = [GROQ_VISION_MODEL] if image_bytes else [GROQ_MODEL, GROQ_FALLBACK_MODEL]
    elif provider == "openrouter":
        url, key_env = OPENROUTER_URL, "OPENROUTER_API_KEY"
        candidates = [OPENROUTER_MODEL, OPENROUTER_FALLBACK_MODEL]
        extra_headers["X-Title"] = "LLM-Router"
    else:
        return None, None

    key = (os.environ.get(key_env) or "").strip()
    if not key:
        return None, None

    sys_msg = (
        "Reply strictly with valid JSON. No markdown fences or extra commentary."
        if (json_mode or schema)
        else "Be concise, rigorous, and accurate."
    )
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

    timeout = max(1, int(timeout))
    payload: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_content},
        ],
        "temperature": temperature,
        "max_tokens": max(1, int(max_tokens or LLM_MAX_TOKENS)),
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
            if resp.status_code in _RETRYABLE:
                _bump(f"{provider}:{model}:retryable_{resp.status_code}")
                time.sleep(_retry_delay(resp))
                continue
            resp.raise_for_status()
            data = resp.json()
            text = _extract_openai_text(data)
            actual_model = (data.get("model") if isinstance(data, dict) else None) or model
            if text:
                _bump(f"{provider}:{actual_model}:ok")
                return text, f"{provider}/{actual_model}"
            _bump(f"{provider}:{model}:empty")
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
    """Rotate across providers until one returns valid parsed JSON."""
    order = provider_order or LLM_PROVIDER_ORDER
    last_used: str | None = None
    for prov in order:
        raw, used = generate_text(
            prompt,
            json_mode=True,
            temperature=temperature,
            timeout=timeout,
            image_bytes=image_bytes,
            image_mime=image_mime,
            schema=schema,
            provider_order=[prov],
            return_meta=True,
        )
        if not raw:
            continue
        last_used = used
        try:
            return json.loads(_strip_json_fences(raw)), used
        except Exception as e:
            print(f"[LLM_ROUTER] JSON parse failed from {used}, trying next provider: {e}")
            continue
    return None, last_used


def _selftest() -> None:
    assert set(LLM_PROVIDER_ORDER).issubset({"gemini", "groq", "openrouter"})
    assert _strip_json_fences('```json\n{"ok": true}\n```') == '{"ok": true}'
    assert _strip_json_fences('Here:\n```json\n{"ok": 1}\n```\ndone') == '{"ok": 1}'
    assert _extract_gemini_text({"candidates": []}) == ""
    assert _extract_openai_text({"choices": []}) == ""
    assert OPENROUTER_MODEL == "openrouter/free" or OPENROUTER_MODEL.endswith(":free")
    assert GROQ_MODEL not in ("llama-3.3-70b-versatile", "llama-3.1-8b-instant")
    print("[LLM_ROUTER] selftest PASSED:", {
        "order": LLM_PROVIDER_ORDER,
        "gemini": [GEMINI_MODEL, GEMINI_FALLBACK_MODEL],
        "groq": [GROQ_MODEL, GROQ_FALLBACK_MODEL, GROQ_VISION_MODEL],
        "openrouter": [OPENROUTER_MODEL],
        "shadow_ttl_days": LLM_SHADOW_TTL_DAYS,
    })


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        print("Usage: python llm_router.py --selftest")
