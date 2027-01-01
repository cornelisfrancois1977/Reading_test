#!/usr/bin/env python3
"""
llm_router.py — Future-Proof Cross-Provider Zero-Wait Free-Tier LLM Router
(Google AI Studio Gemini + Groq Free + OpenRouter Free)

Features:
  - NO sleep / wait on failover: switches immediately on 429, 404, 5xx, timeout, or error.
  - In-process cooldown cache: skips recently failed/rate-limited models in 0 ms
    (404 -> 1h, 429 -> 2m, 5xx/network -> 30s).
  - Auto-discovers newly released free models once per run (optional; disable with
    LLM_AUTO_DISCOVER=0) so future Gemini 4/5+, Groq, and OpenRouter `:free` models are
    picked up automatically without editing code.
  - Optional GitHub Variable overrides (comma-separated, prepended to the top):
      GEMINI_EXTRA_MODELS, GROQ_EXTRA_MODELS, OPENROUTER_EXTRA_MODELS
  - Task-aware routing:
      task="reasoning" (default): MOST ADVANCED -> LEAST ADVANCED across all 3 companies.
      task="basic"              : LEAST ADVANCED -> MOST ADVANCED across all 3 companies.
      task="auto"               : auto-classifies prompt into basic vs reasoning.
  - Strictly free-only: OpenRouter refuses any model other than `:free` or `openrouter/free`
    (unless pricing.prompt == "0" and pricing.completion == "0" from live discovery).
  - Zero extra SDK dependencies: plain `requests` against official REST endpoints.

Note: Audio/video inputs remain Gemini-only.
"""
from __future__ import annotations

import base64
import json
import os
import re
import sys
import time
from typing import Any

try:
    import requests
except ImportError:
    requests = None

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Cross-provider baseline: MOST ADVANCED -> LEAST ADVANCED (Dec 2026 free tier).
# Gemini starts at 3.5+ (no 2.5, no 3.0 preview, no 3.1).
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
    ("gemini", "gemini-3.5-flash-lite"),
    ("groq", "openai/gpt-oss-20b"),
    ("openrouter", "nvidia/nemotron-3.5-lightning:free"),
    ("openrouter", "openrouter/free"),
]

# Basic / repetitive tasks: LEAST ADVANCED -> MOST ADVANCED (preserves top models for reflection).
BASIC_LADDER: list[tuple[str, str]] = [
    ("gemini", "gemini-3.5-flash-lite"),
    ("groq", "openai/gpt-oss-20b"),
    ("openrouter", "nvidia/nemotron-3.5-lightning:free"),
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
    ("openrouter", "openrouter/free"),
]

_REASONING_HINTS = (
    "reason", "reflect", "reflexion", "analyz", "analys", "audit", "veto", "post-mortem",
    "postmortem", "strategy", "thesis", "hypothesis", "critique", "review", "patch", "fix",
    "debug", "root cause", "plan", "design", "compare", "trade-off", "probability", "forecast",
    "estimate", "arbitrage", "portfolio", "tax", "risk", "rebalance", "advisor", "draft",
    "réflexion", "analyse", "stratégie", "bilan", "correction",
)
_BASIC_HINTS = (
    "extract", "parse", "format", "convert", "classify", "categorize", "label", "tag",
    "translate", "traduire", "normalize", "clean text", "headline", "title only", "one-line",
    "yes or no", "true or false", "json only", "summarize briefly",
)
_SKIP_MODEL_SUBSTRINGS = (
    "whisper", "tts", "audio", "transcribe", "embed", "rerank", "guard", "safety",
    "image", "nano-banana", "veo", "lyria", "omni", "live", "moderation", "robotics", "toolcall", "tool-call", "tool_call",
)

LLM_DEFAULT_TASK = os.environ.get("LLM_DEFAULT_TASK", "reasoning").strip().lower()
LLM_AUTO_DISCOVER = os.environ.get("LLM_AUTO_DISCOVER", "1").strip() not in ("0", "false", "no")
LLM_SHADOW_TTL_DAYS = int(os.environ.get("LLM_SHADOW_TTL_DAYS", "3"))
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "2048"))

_RETRYABLE = (429, 500, 502, 503, 504)
_USAGE: dict[str, int] = {}
_SKIP_UNTIL: dict[str, float] = {}
_DISCOVERED: bool = False
_DISCOVERED_EXTRAS: list[tuple[str, str]] = []


def get_usage_stats() -> dict[str, int]:
    return dict(_USAGE)


def _bump(key: str) -> None:
    _USAGE[key] = _USAGE.get(key, 0) + 1


def _cooldown(provider: str, model: str, seconds: float) -> None:
    _SKIP_UNTIL[f"{provider}/{model}"] = time.monotonic() + seconds


def _is_cooling_down(provider: str, model: str) -> bool:
    return time.monotonic() < _SKIP_UNTIL.get(f"{provider}/{model}", 0.0)


def _provider_key(provider: str) -> str:
    if provider == "gemini":
        return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if provider == "groq":
        return (os.environ.get("GROQ_API_KEY") or "").strip()
    if provider == "openrouter":
        return (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    return ""


def _gemini_version_key(model_id: str) -> tuple[float, int]:
    m = re.match(r"^gemini-(\d+(?:\.\d+)?)", model_id.lower())
    ver = float(m.group(1)) if m else 0.0
    # Prefer standard/pro/hydrogen/flash over flash-lite at the same version
    tier = 0 if "lite" in model_id else 1 if "flash" in model_id else 2
    return (ver, tier)


def _parse_extra_env() -> list[tuple[str, str]]:
    extras: list[tuple[str, str]] = []
    for prov, env_name in (
        ("gemini", "GEMINI_EXTRA_MODELS"),
        ("groq", "GROQ_EXTRA_MODELS"),
        ("openrouter", "OPENROUTER_EXTRA_MODELS"),
    ):
        raw = os.environ.get(env_name, "").strip()
        for m in raw.split(","):
            mid = m.strip()
            if not mid:
                continue
            if prov == "openrouter" and mid != "openrouter/free" and not mid.endswith(":free"):
                continue
            extras.append((prov, mid))
    return extras


def _discover_future_free_models() -> list[tuple[str, str]]:
    """
    Best-effort live discovery (once per process, 5s timeout) so newly launched free
    models (e.g., Gemini 4.x/5+, new Groq open models, new OpenRouter `:free` models)
    are automatically prepended ahead of older fallbacks without code edits.
    """
    global _DISCOVERED, _DISCOVERED_EXTRAS
    if _DISCOVERED:
        return list(_DISCOVERED_EXTRAS)
    _DISCOVERED = True
    if not LLM_AUTO_DISCOVER or requests is None:
        return []

    known = set(REASONING_LADDER)
    found: list[tuple[str, str]] = []

    gkey = _provider_key("gemini")
    if gkey:
        try:
            r = requests.get(GEMINI_BASE, headers={"x-goog-api-key": gkey}, timeout=5)
            if r.ok:
                candidates = []
                for item in r.json().get("models", []):
                    name = (item.get("name") or "").replace("models/", "")
                    methods = item.get("supportedGenerationMethods") or []
                    if "generateContent" not in methods:
                        continue
                    low = name.lower()
                    if not low.startswith("gemini-"):
                        continue
                    if any(s in low for s in _SKIP_MODEL_SUBSTRINGS):
                        continue
                    ver, _ = _gemini_version_key(name)
                    if ver >= 3.5 and ("gemini", name) not in known:
                        candidates.append(name)
                candidates.sort(key=_gemini_version_key, reverse=True)
                for name in candidates[:4]:
                    found.append(("gemini", name))
        except Exception:
            pass

    qkey = _provider_key("groq")
    if qkey:
        try:
            r = requests.get(GROQ_MODELS_URL, headers={"Authorization": f"Bearer {qkey}", "User-Agent": "Mozilla/5.0 (compatible; llm-router/1.0)"}, timeout=5)
            if r.ok:
                groq_new = []
                for item in r.json().get("data", []):
                    mid = (item.get("id") or "").strip()
                    low = mid.lower()
                    if not mid or any(s in low for s in _SKIP_MODEL_SUBSTRINGS):
                        continue
                    if any(x in low for x in ("compound", "orpheus", "playai", "distil", "tool-use")):
                        continue
                    if ("groq", mid) not in known:
                        groq_new.append((item.get("created") or 0, mid))
                groq_new.sort(reverse=True)
                for _, mid in groq_new[:2]:
                    found.append(("groq", mid))
        except Exception:
            pass

    okey = _provider_key("openrouter")
    if okey:
        try:
            r = requests.get(OPENROUTER_MODELS_URL, headers={"Authorization": f"Bearer {okey}"}, timeout=5)
            if r.ok:
                free_new = []
                for item in r.json().get("data", []):
                    mid = (item.get("id") or "").strip()
                    pricing = item.get("pricing") or {}
                    is_free = mid.endswith(":free") or (
                        str(pricing.get("prompt", "")) == "0" and str(pricing.get("completion", "")) == "0"
                    )
                    if not is_free or mid == "openrouter/free":
                        continue
                    if any(s in mid.lower() for s in _SKIP_MODEL_SUBSTRINGS):
                        continue
                    if ("openrouter", mid) not in known:
                        free_new.append((item.get("created") or 0, mid))
                free_new.sort(reverse=True)
                for _, mid in free_new[:4]:
                    found.append(("openrouter", mid))
        except Exception:
            pass

    _DISCOVERED_EXTRAS = list(dict.fromkeys(found))
    if _DISCOVERED_EXTRAS:
        print(f"[LLM_ROUTER] Auto-discovered new free models: {_DISCOVERED_EXTRAS}")
    return list(_DISCOVERED_EXTRAS)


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
    explicit_extras = _parse_extra_env()
    discovered_extras = _discover_future_free_models() if not has_image else []
    if has_image:
        ladder = list(VISION_LADDER)
    else:
        kind = classify_task(prompt, task, has_image=has_image)
        if kind == "basic":
            ladder = list(dict.fromkeys(list(BASIC_LADDER) + explicit_extras + discovered_extras))
        else:
            # Explicit env overrides go at the very top; auto-discovered models act as safe fallbacks
            ladder = list(dict.fromkeys(explicit_extras + list(REASONING_LADDER) + discovered_extras))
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
        cd = 3600 if isinstance(e, requests.exceptions.Timeout) else 30
        _cooldown("gemini", model, cd)
        _bump(f"gemini:{model}:err")
        print(f"[LLM_ROUTER][GEMINI] {model} skip (cooldown {cd}s): {e}")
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
        extra_headers = {
            "HTTP-Referer": "https://github.com/cornelisfrancois1977",
            "X-Title": "Free-LLM-Router",
        }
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

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (compatible; llm-router/1.0)",
        **extra_headers,
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code == 400 and "response_format" in payload:
            payload_no_rf = {k: v for k, v in payload.items() if k != "response_format"}
            resp = requests.post(url, headers=headers, json=payload_no_rf, timeout=timeout)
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
        if not resp.ok:
            body = (resp.text or "").replace("\n", " ")[:220]
            low_body = body.lower()
            if resp.status_code in (401, 403):
                cd = 300
            elif "non-empty 'tools' array" in low_body or "toolcall" in low_body:
                cd = 3600
            else:
                cd = 30
            _cooldown(provider, model, cd)
            _bump(f"{provider}:{model}:http_{resp.status_code}")
            print(f"[LLM_ROUTER][{provider.upper()}] {model} HTTP {resp.status_code}: {body}")
            return None, model
        data = resp.json()
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        text = (msg.get("content") or "").strip()
        if not text:
            # Some free reasoning models emit text inside reasoning/reasoning_content when hitting token limits
            alt = (msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
            if alt and "{" in alt and "}" in alt:
                text = alt
        actual = data.get("model") or model
        if text:
            _bump(f"{provider}:{actual}:ok")
            return text, actual
        _bump(f"{provider}:{model}:empty")
        print(f"[LLM_ROUTER][{provider.upper()}] {model} empty content")
    except Exception as e:
        cd = 3600 if isinstance(e, requests.exceptions.Timeout) else 30
        _cooldown(provider, model, cd)
        _bump(f"{provider}:{model}:err")
        print(f"[LLM_ROUTER][{provider.upper()}] {model} skip (cooldown {cd}s): {e}")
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
    """Rotate across providers until one returns valid parsed JSON."""
    order = provider_order or list(globals().get("LLM_PROVIDER_ORDER", ["gemini", "groq", "openrouter"]))
    seen: set[str] = set()
    providers = [p for p in order if not (p in seen or seen.add(p))]
    last_used: str | None = None
    for prov in providers:
        raw, used = generate_text(
            prompt,
            task=task,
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
    assert _strip_json_fences('```json\n{"ok": true}\n```') == '{"ok": true}'
    for p, m in REASONING_LADDER + BASIC_LADDER + VISION_LADDER:
        assert p in ("gemini", "groq", "openrouter")
        if p == "gemini":
            assert _gemini_version_key(m)[0] >= 3.5, f"Gemini < 3.5 found: {m}"
        if p == "openrouter":
            assert m == "openrouter/free" or m.endswith(":free"), f"Non-free OpenRouter model: {m}"
    assert BASIC_LADDER[0] == ("gemini", "gemini-3.5-flash-lite")
    assert _gemini_version_key("gemini-5.0-pro") > _gemini_version_key("gemini-4-hydrogen")
    assert classify_task("Extract ticker symbol", task="auto") == "basic"
    assert classify_task("Analyze market risk and audit this bet", task="auto") == "reasoning"
    _cooldown("gemini", "gemini-4-hydrogen", 60)
    assert _is_cooling_down("gemini", "gemini-4-hydrogen")
    _SKIP_UNTIL.clear()
    print("[LLM_ROUTER] selftest PASSED:", {
        "reasoning_top5": [f"{p}/{m}" for p, m in REASONING_LADDER[:5]],
        "basic_top4": [f"{p}/{m}" for p, m in BASIC_LADDER[:4]],
        "total_models": len(REASONING_LADDER),
        "auto_discover": LLM_AUTO_DISCOVER,
    })


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        print("Usage: python llm_router.py --selftest")
