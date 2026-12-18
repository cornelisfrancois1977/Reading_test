#!/usr/bin/env python3
"""
llm_router.py — Cross-Provider Zero-Wait Free-Tier LLM Router
(Gemini + Groq + OpenRouter Free, interleaved across ALL 3 companies)

Key behaviors:
  - NO sleep / wait on failover: switches immediately on 429, 404, 5xx, timeout, or error.
  - In-process cooldown cache: skips recently failed/rate-limited models in 0 ms for the rest
    of the cycle (404 -> 1h, 429 -> 2m, 5xx/network -> 30s).
  - Task-aware routing:
      task="reasoning"  -> MOST ADVANCED -> LEAST ADVANCED across all 3 companies (default for
                           reflection, audit, strategy, coding, patching, post-mortem, synthesis).
      task="basic"      -> LEAST ADVANCED -> MOST ADVANCED across all 3 companies (saves top-tier
                           quota for reflection; ideal for repetitive extraction, labels, formatting).
      task="auto"       -> chooses "basic" or "reasoning" based on prompt complexity / task hints.
  - Strictly free-only: OpenRouter refuses any model other than `:free` or `openrouter/free`.
  - Zero extra SDK dependencies: plain `requests` against official REST endpoints.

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
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Cross-provider ranking: MOST ADVANCED -> LEAST ADVANCED across all 3 companies (Dec 2026 free tier).
REASONING_LADDER: list[tuple[str, str]] = [
    ("gemini", "gemini-4-hydrogen"),
    ("openrouter", "z-ai/glm-5.3:free"),
    ("openrouter", "nvidia/nemotron-3-ultra-550b-a55b:free"),
    ("gemini", "gemini-3.8-flash"),
    ("groq", "openai/gpt-oss-120b"),
    ("openrouter", "nvidia/nemotron-3.5-super-vl:free"),
    ("gemini", "gemini-3.6-flash"),
    ("groq", "qwen/qwen3.8-27b"),
    ("openrouter", "google/gemma-4-31b-it:free"),
    ("openrouter", "google/gemma-4-26b-a4b-it:free"),
    ("gemini", "gemini-3-flash-preview"),
    ("gemini", "gemini-3.5-flash-lite"),
    ("groq", "openai/gpt-oss-20b"),
    ("openrouter", "nvidia/nemotron-3.5-lightning:free"),
    ("gemini", "gemini-3.1-flash-lite"),
    ("gemini", "gemini-2.5-flash-lite"),
    ("openrouter", "openrouter/free"),
]

# Basic / repetitive tasks: LEAST ADVANCED -> MOST ADVANCED (preserves top models for reflection).
BASIC_LADDER: list[tuple[str, str]] = [
    ("gemini", "gemini-2.5-flash-lite"),
    ("gemini", "gemini-3.1-flash-lite"),
    ("groq", "openai/gpt-oss-20b"),
    ("openrouter", "nvidia/nemotron-3.5-lightning:free"),
    ("gemini", "gemini-3.5-flash-lite"),
    ("gemini", "gemini-3-flash-preview"),
    ("openrouter", "google/gemma-4-26b-a4b-it:free"),
    ("groq", "qwen/qwen3.8-27b"),
    ("openrouter", "google/gemma-4-31b-it:free"),
    ("gemini", "gemini-3.6-flash"),
    ("groq", "openai/gpt-oss-120b"),
    ("gemini", "gemini-3.8-flash"),
    ("openrouter", "nvidia/nemotron-3.5-super-vl:free"),
    ("openrouter", "nvidia/nemotron-3-ultra-550b-a55b:free"),
    ("openrouter", "z-ai/glm-5.3:free"),
    ("gemini", "gemini-4-hydrogen"),
    ("openrouter", "openrouter/free"),
]

VISION_LADDER: list[tuple[str, str]] = [
    ("gemini", "gemini-4-hydrogen"),
    ("gemini", "gemini-3.8-flash"),
    ("openrouter", "nvidia/nemotron-3.5-super-vl:free"),
    ("groq", "qwen/qwen3.8-27b"),
    ("openrouter", "google/gemma-4-31b-it:free"),
    ("gemini", "gemini-3.6-flash"),
    ("openrouter", "google/gemma-4-26b-a4b-it:free"),
    ("gemini", "gemini-3.5-flash-lite"),
    ("gemini", "gemini-3.1-flash-lite"),
    ("openrouter", "openrouter/free"),
]

_REASONING_HINTS = (
    "reason", "reflect", "reflexion", "analyz", "analys", "audit", "veto", "post-mortem",
    "postmortem", "strategy", "thesis", "hypothesis", "critique", "review", "patch", "fix",
    "debug", "root cause", "plan", "design", "compare", "trade-off", "probability", "forecast",
    "estimate", "arbitrage", "portfolio", "tax", "risk", "rebalance", "advisor", "draft",
    "réflexion", "analyse", "stratégie", "bilan", "correction", "audit",
)
_BASIC_HINTS = (
    "extract", "parse", "format", "convert", "classify", "categorize", "label", "tag",
    "translate", "traduire", "normalize", "clean text", "headline", "title only", "one-line",
    "yes or no", "true or false", "json only", "summarize briefly",
)

LLM_DEFAULT_TASK = os.environ.get("LLM_DEFAULT_TASK", "reasoning").strip().lower()
LLM_SHADOW_TTL_DAYS = int(os.environ.get("LLM_SHADOW_TTL_DAYS", "3"))
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "2048"))

_RETRYABLE = (429, 500, 502, 503, 504)
_USAGE: dict[str, int] = {}
_SKIP_UNTIL: dict[str, float] = {}


def get_usage_stats() -> dict[str, int]:
    return dict(_USAGE)


def _bump(key: str) -> None:
    _USAGE[key] = _USAGE.get(key, 0) + 1


def _cooldown(provider: str, model: str, seconds: float) -> None:
    _SKIP_UNTIL[f"{provider}/{model}"] = time.monotonic() + seconds


def _is_cooling_down(provider: str, model: str) -> bool:
    until = _SKIP_UNTIL.get(f"{provider}/{model}", 0.0)
    return time.monotonic() < until


def _provider_key(provider: str) -> str:
    if provider == "gemini":
        return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if provider == "groq":
        return (os.environ.get("GROQ_API_KEY") or "").strip()
    if provider == "openrouter":
        return (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    return ""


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


def classify_task(prompt: str, task: str | None = None, *, has_image: bool = False) -> str:
    t = (task or LLM_DEFAULT_TASK or "auto").strip().lower()
    if t in ("reasoning", "reflexion", "reflection", "complex", "hard", "deep"):
        return "reasoning"
    if t in ("basic", "simple", "fast", "lite", "repetitive", "cheap"):
        return "basic"
    if has_image:
        return "reasoning"
    low = (prompt or "").lower()
    if any(h in low for h in _REASONING_HINTS):
        return "reasoning"
    if len(prompt or "") < 600 and any(h in low for h in _BASIC_HINTS):
        return "basic"
    return "reasoning"


def get_ladder(
    task: str | None = None,
    prompt: str = "",
    *,
    has_image: bool = False,
    provider_order: list[str] | None = None,
) -> list[tuple[str, str]]:
    if has_image:
        ladder = list(VISION_LADDER)
    else:
        kind = classify_task(prompt, task, has_image=has_image)
        ladder = list(BASIC_LADDER if kind == "basic" else REASONING_LADDER)
    if provider_order:
        allowed = {p.strip().lower() for p in provider_order if p.strip()}
        ladder = [pair for pair in ladder if pair[0] in allowed]
    return ladder


def _call_one_gemini(
    model: str,
    key: str,
    prompt: str,
    *,
    json_mode: bool,
    temperature: float,
    timeout: int,
    image_bytes: bytes | None,
    image_mime: str,
    max_tokens: int | None,
) -> str | None:
    parts: list[dict[str, Any]] = [{"text": prompt}]
    if image_bytes:
        parts.append({"inlineData": {"mimeType": image_mime, "data": _encode_image_b64(image_bytes)}})

    gen_cfg: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_tokens or LLM_MAX_TOKENS,
    }
    if json_mode:
        gen_cfg["responseMimeType"] = "application/json"

    try:
        resp = requests.post(
            f"{GEMINI_BASE}/{model}:generateContent",
            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
            json={"contents": [{"parts": parts}], "generationConfig": gen_cfg},
            timeout=timeout,
        )
        if resp.status_code == 404:
            _cooldown("gemini", model, 3600)
            _bump(f"gemini:{model}:404")
            return None
        if resp.status_code == 429:
            _cooldown("gemini", model, 120)
            _bump(f"gemini:{model}:429")
            return None
        if resp.status_code in _RETRYABLE:
            _cooldown("gemini", model, 30)
            _bump(f"gemini:{model}:http_{resp.status_code}")
            return None
        resp.raise_for_status()
        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        if text:
            _bump(f"gemini:{model}:ok")
            return text
    except Exception as e:
        _cooldown("gemini", model, 30)
        _bump(f"gemini:{model}:err")
        print(f"[LLM_ROUTER][GEMINI] {model} skip: {e}")
    return None


def _call_one_openai_compat(
    provider: str,
    model: str,
    key: str,
    prompt: str,
    *,
    json_mode: bool,
    temperature: float,
    timeout: int,
    image_bytes: bytes | None,
    image_mime: str,
    max_tokens: int | None,
    schema: dict[str, Any] | None,
) -> tuple[str | None, str]:
    if provider == "groq":
        url = GROQ_URL
        extra_headers: dict[str, str] = {}
    elif provider == "openrouter":
        url = OPENROUTER_URL
        extra_headers = {"X-Title": "Free-LLM-Router"}
        if model != "openrouter/free" and not model.endswith(":free"):
            model = "openrouter/free"
    else:
        return None, model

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
        "model": model,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_content},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens or LLM_MAX_TOKENS,
    }
    if json_mode or schema:
        payload["response_format"] = {"type": "json_object"}

    try:
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", **extra_headers},
            json=payload,
            timeout=timeout,
        )
        if resp.status_code == 404:
            _cooldown(provider, model, 3600)
            _bump(f"{provider}:{model}:404")
            return None, model
        if resp.status_code == 429:
            _cooldown(provider, model, 120)
            _bump(f"{provider}:{model}:429")
            return None, model
        if resp.status_code in _RETRYABLE:
            _cooldown(provider, model, 30)
            _bump(f"{provider}:{model}:http_{resp.status_code}")
            return None, model
        resp.raise_for_status()
        data = resp.json()
        text = (data["choices"][0]["message"]["content"] or "").strip()
        actual = data.get("model") or model
        if text:
            _bump(f"{provider}:{actual}:ok")
            return text, actual
    except Exception as e:
        _cooldown(provider, model, 30)
        _bump(f"{provider}:{model}:err")
        print(f"[LLM_ROUTER][{provider.upper()}] {model} skip: {e}")
    return None, model


def generate_text(
    prompt: str,
    *,
    task: str | None = None,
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
    Zero-wait cross-provider rotation across Gemini, Groq, and OpenRouter Free.
      - task="reasoning" (default): MOST ADVANCED -> LEAST ADVANCED across all 3 companies.
      - task="basic": LEAST ADVANCED -> MOST ADVANCED across all 3 companies.
      - task="auto": auto-classifies prompt into basic vs reasoning.
    """
    if requests is None:
        return (None, None) if return_meta else None

    ladder = get_ladder(task=task, prompt=prompt, has_image=bool(image_bytes), provider_order=provider_order)
    for provider, model in ladder:
        key = _provider_key(provider)
        if not key or _is_cooling_down(provider, model):
            continue
        if provider == "gemini":
            txt = _call_one_gemini(
                model,
                key,
                prompt,
                json_mode=json_mode or bool(schema),
                temperature=temperature,
                timeout=timeout,
                image_bytes=image_bytes,
                image_mime=image_mime,
                max_tokens=max_tokens,
            )
            used = f"gemini/{model}"
        else:
            txt, actual = _call_one_openai_compat(
                provider,
                model,
                key,
                prompt,
                json_mode=json_mode,
                temperature=temperature,
                timeout=timeout,
                image_bytes=image_bytes,
                image_mime=image_mime,
                max_tokens=max_tokens,
                schema=schema,
            )
            used = f"{provider}/{actual}"
        if txt is not None:
            return (txt, used) if return_meta else txt
    return (None, None) if return_meta else None


def generate_json(
    prompt: str,
    *,
    task: str | None = None,
    temperature: float = 0.0,
    timeout: int = 30,
    image_bytes: bytes | None = None,
    image_mime: str = "image/png",
    schema: dict[str, Any] | None = None,
    provider_order: list[str] | None = None,
) -> tuple[dict[str, Any] | list[Any] | None, str | None]:
    raw, used = generate_text(
        prompt,
        task=task,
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
    for p, m in REASONING_LADDER + BASIC_LADDER + VISION_LADDER:
        assert p in ("gemini", "groq", "openrouter")
        if p == "openrouter":
            assert m == "openrouter/free" or m.endswith(":free"), f"Non-free OpenRouter model: {m}"
    # Verify cross-provider interleaving at the top of REASONING_LADDER
    assert REASONING_LADDER[0] == ("gemini", "gemini-4-hydrogen")
    assert REASONING_LADDER[1][0] == "openrouter"
    assert REASONING_LADDER[4][0] == "groq"
    # Verify BASIC_LADDER starts with least-advanced models
    assert BASIC_LADDER[0] == ("gemini", "gemini-2.5-flash-lite")
    assert classify_task("Extract ticker symbol", task="auto") == "basic"
    assert classify_task("Analyze market risk and audit this bet", task="auto") == "reasoning"
    # Verify zero-wait cooldown works
    _cooldown("gemini", "gemini-4-hydrogen", 60)
    assert _is_cooling_down("gemini", "gemini-4-hydrogen")
    _SKIP_UNTIL.clear()
    print("[LLM_ROUTER] selftest PASSED:", {
        "reasoning_top5": [f"{p}/{m}" for p, m in REASONING_LADDER[:5]],
        "basic_top5": [f"{p}/{m}" for p, m in BASIC_LADDER[:5]],
        "total_models": len(REASONING_LADDER),
        "zero_wait_cooldown": True,
    })


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        print("Usage: python llm_router.py --selftest")
