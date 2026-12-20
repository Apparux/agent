#!/usr/bin/env python3
"""
Pure-stdlib AI-assisted upstream sync helper for GitHub Actions.

Supports automatic discovery and seamless switching across 4 protocols from a single base URL
(with or without /v1 or /v1beta):
  1. Anthropic Messages (native):    POST {v1}/messages
  2. OpenAI Chat Completions:        POST {v1}/chat/completions
  3. OpenAI Responses API:           POST {v1}/responses
  4. Gemini Native generateContent:  POST {v1beta}/models/{model}:generateContent

Subcommands:
  - check-config       Validate AI env vars and preview auto-selected model(s) (never prints secrets)
  - resolve-conflicts  Resolve unmerged git files (lockfiles deterministically, code via LLM)
  - repair             Analyze failed verification/CI logs and apply targeted fixes via LLM
  - bump-version       Compute next monotonic SemVer >= upstream, update manifests/locks/notes
"""

from __future__ import annotations

import argparse
import datetime
import fnmatch
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

PROTECTED_PATTERNS = (
    ".github/workflows/sync-upstream.yml",
    ".github/scripts/*",
    ".github/sync-policy.json",
)

UNMERGED_CODES = {"DD", "AU", "UD", "UA", "DU", "AA", "UU"}

ALL_PROTOCOLS = ("anthropic", "openai_chat", "openai_responses", "gemini")

# Only used if AI_MODEL=auto and the endpoint disables GET /models
EMERGENCY_FALLBACK_MODELS = {
    "auto": ["claude-sonnet-4-6", "gpt-5.4", "gpt-4.1", "gemini-2.5-pro", "deepseek-chat"],
    "anthropic": ["claude-sonnet-4-6", "claude-sonnet-4-5", "claude-3-7-sonnet-latest"],
    "openai_chat": ["gpt-5.4", "gpt-4.1", "gpt-4o", "deepseek-chat"],
    "openai_responses": ["gpt-5.4", "gpt-5.4-codex", "gpt-4.1"],
    "gemini": ["gemini-2.5-pro", "gemini-2.5-flash"],
}

NON_CHAT_MODEL_RE = re.compile(
    r"(?:^|[-_/.:])("
    r"embed|embedding|bge|rerank|moderation|whisper|tts|audio|realtime|transcribe|diarize|"
    r"dall-?e|image|imagen|flux|midjourney|mj|ideogram|cogview|wanx|kolors|sdxl|stable-diffusion|"
    r"sora|veo|kling|vidu|jimeng|runway|luma|pika|minimax-video|"
    r"suno|udio|lyria|cosyvoice|paraformer|fish-speech|"
    r"search-preview|deep-research|computer-use|banana|"
    r"davinci|babbage|curie|ada|text-moderation|text-search|code-search|"
    r"aqa|gecko|bisheng|ocr"
    r")(?:$|[-_/.:\d])",
    re.I,
)

LOW_TIER_HINT_RE = re.compile(
    r"(?:^|[-_/.:])(mini|nano|lite|haiku|small|tiny|micro|instant|free|8b|7b|4b|3b|2b|1b|0\.5b)(?:$|[-_/.:])",
    re.I,
)

FULL_FILE_MAX_LINES = 1000
FULL_FILE_MAX_BYTES = 65_000
CLUSTER_MERGE_GAP = 140
CLUSTER_CONTEXT_LINES = 80
MAX_AUTO_CANDIDATES = 6

# In-process caches during a single run
_RESOLVED_MODEL_CHAIN: list[str] | None = None
_ACTIVE_PAIR: tuple[str, str] | None = None  # (model, protocol) that succeeded
_UNSUPPORTED_PROTOCOLS: set[str] = set()     # protocols that returned 404/405/501 on this endpoint
_DISCOVERY_PROTOCOL_HINT: str | None = None


def log(msg: str) -> None:
    print(f"[ai-sync] {msg}", file=sys.stderr, flush=True)


def run(
    cmd: list[str],
    *,
    check: bool = True,
    capture: bool = True,
    cwd: Path | None = None,
    text: bool = True,
) -> subprocess.CompletedProcess[Any]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        check=check,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        text=text,
    )


def git(*args: str, check: bool = True, cwd: Path | None = None) -> str:
    res = run(["git", *args], check=check, cwd=cwd)
    return res.stdout if isinstance(res.stdout, str) else ""


def load_policy(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def is_protected_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return any(fnmatch.fnmatch(norm, pat) for pat in PROTECTED_PATTERNS)


def safe_repo_path(repo_root: Path, rel_path: str) -> Path | None:
    norm = rel_path.strip().replace("\\", "/")
    if not norm or norm.startswith("/") or ".." in Path(norm).parts:
        return None
    target = (repo_root / norm).resolve()
    root_resolved = repo_root.resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError:
        return None
    return target


# ---------------------------------------------------------------------------
# 4-Protocol URL Normalization (works with or without /v1 or /v1beta)
# ---------------------------------------------------------------------------


def parse_api_endpoints(base_url: str, api_key: str = "") -> dict[str, Any]:
    """Derive canonical endpoints for all 4 protocols from any user-supplied base URL.

    Handles bare domains (`https://relay.example.com`), versioned URLs (`/v1`, `/v1beta`,
    `/api/v1`), or full endpoint URLs (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`,
    `/v1beta/models/...:generateContent`).
    """
    raw = base_url.strip().rstrip("/")
    url_hint: str | None = None

    if not raw:
        # Infer official provider from API key prefix if no base URL is given
        if api_key.startswith("sk-ant-"):
            raw = "https://api.anthropic.com/v1"
            url_hint = "anthropic"
        elif api_key.startswith("AIza"):
            raw = "https://generativelanguage.googleapis.com/v1beta"
            url_hint = "gemini"
        else:
            raw = "https://api.openai.com/v1"
            url_hint = "openai_chat"
    else:
        low_raw = raw.lower()
        if low_raw.endswith("/chat/completions"):
            url_hint = "openai_chat"
            raw = raw[: -len("/chat/completions")]
        elif low_raw.endswith("/responses"):
            url_hint = "openai_responses"
            raw = raw[: -len("/responses")]
        elif low_raw.endswith("/messages"):
            url_hint = "anthropic"
            raw = raw[: -len("/messages")]
        elif ":generatecontent" in low_raw:
            url_hint = "gemini"
            idx = low_raw.find("/models/")
            if idx != -1:
                raw = raw[:idx]
        elif low_raw.endswith("/models"):
            raw = raw[: -len("/models")]

        raw = raw.rstrip("/")
        parsed_hint = urllib.parse.urlparse(raw)
        host = (parsed_hint.hostname or "").lower()
        path_low = parsed_hint.path.lower().rstrip("/")
        if url_hint is None:
            if "anthropic.com" in host:
                url_hint = "anthropic"
            elif "googleapis.com" in host or path_low.endswith("/v1beta") or path_low.endswith("/v1alpha"):
                url_hint = "gemini"

    parsed = urllib.parse.urlparse(raw)
    path = parsed.path.rstrip("/")

    # Detect whether path ends with /v1beta, /v1alpha, or /vN (e.g. /v1, /api/v1, /v4)
    m_beta = re.search(r"(/v\d+(?:beta|alpha))$", path, re.I)
    m_ver = re.search(r"(/v\d+)$", path, re.I)

    if m_beta:
        ver_suffix = m_beta.group(1)
        root_path = path[: -len(ver_suffix)]
        root_no_ver = urllib.parse.urlunparse(parsed._replace(path=root_path, query="", fragment="")).rstrip("/")
        v1_base = f"{root_no_ver}/v1"
        gemini_base = urllib.parse.urlunparse(parsed._replace(path=path, query="", fragment="")).rstrip("/")
    elif m_ver:
        ver_suffix = m_ver.group(1)
        root_path = path[: -len(ver_suffix)]
        root_no_ver = urllib.parse.urlunparse(parsed._replace(path=root_path, query="", fragment="")).rstrip("/")
        v1_base = urllib.parse.urlunparse(parsed._replace(path=path, query="", fragment="")).rstrip("/")
        gemini_base = f"{root_no_ver}/v1beta"
    else:
        root_no_ver = urllib.parse.urlunparse(parsed._replace(path=path, query="", fragment="")).rstrip("/")
        v1_base = f"{root_no_ver}/v1"
        gemini_base = f"{root_no_ver}/v1beta"

    return {
        "root_no_ver": root_no_ver,
        "v1_base": v1_base,
        "gemini_base": gemini_base,
        "url_hint": url_hint,
        "openai_chat_url": f"{v1_base}/chat/completions",
        "openai_responses_url": f"{v1_base}/responses",
        "anthropic_url": f"{v1_base}/messages",
        "openai_models_url": f"{v1_base}/models",
        "anthropic_models_url": f"{v1_base}/models?limit=100",
        "gemini_models_url": f"{gemini_base}/models?pageSize=200",
        "bare_models_url": f"{root_no_ver}/models",
    }


def gemini_generate_url(base_url: str, model: str, api_key: str = "") -> str:
    ep = parse_api_endpoints(base_url, api_key)
    model_path = model if model.startswith("models/") else f"models/{model}"
    return f"{ep['gemini_base']}/{model_path}:generateContent"


def get_ai_config() -> dict[str, Any]:
    raw_provider = (os.environ.get("AI_PROVIDER") or "auto").strip().lower()
    provider_aliases = {
        "": "auto",
        "auto": "auto",
        "openai": "openai_chat",
        "openai-chat": "openai_chat",
        "openai_chat": "openai_chat",
        "chat": "openai_chat",
        "openai-compatible": "openai_chat",
        "openai_compatible": "openai_chat",
        "deepseek": "openai_chat",
        "openrouter": "openai_chat",
        "responses": "openai_responses",
        "openai-responses": "openai_responses",
        "openai_responses": "openai_responses",
        "codex": "openai_responses",
        "anthropic": "anthropic",
        "claude": "anthropic",
        "messages": "anthropic",
        "gemini": "gemini",
        "google": "gemini",
    }
    if raw_provider not in provider_aliases:
        raise ValueError(
            f"Unsupported AI_PROVIDER={raw_provider!r}; expected auto, anthropic, openai_chat, openai_responses, or gemini"
        )
    provider = provider_aliases[raw_provider]

    api_key = (os.environ.get("AI_API_KEY") or "").strip()
    base_url = (os.environ.get("AI_BASE_URL") or "").strip()
    model_spec = (os.environ.get("AI_MODEL") or "auto").strip()
    prefer_raw = (os.environ.get("AI_MODEL_PREFER") or "").strip()
    timeout = int((os.environ.get("AI_TIMEOUT") or "300").strip())
    temp_raw = (os.environ.get("AI_TEMPERATURE") or "0.1").strip()
    temperature: float | None = float(temp_raw) if temp_raw else None

    return {
        "provider": provider,
        "api_key": api_key,
        "base_url": base_url,
        "model_spec": model_spec,
        "prefer": [p.strip().lower() for p in prefer_raw.split(",") if p.strip()],
        "timeout": timeout,
        "temperature": temperature,
    }


def _http_get_json(url: str, headers: dict[str, str], timeout: int) -> Any:
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def _http_post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


# ---------------------------------------------------------------------------
# Auto Model Discovery & Ranking
# ---------------------------------------------------------------------------


def _parse_created_ts(entry: dict[str, Any]) -> int:
    created = entry.get("created")
    if isinstance(created, (int, float)) and created > 0:
        return int(created)
    created_at = entry.get("created_at")
    if isinstance(created_at, str) and created_at:
        try:
            iso = created_at.replace("Z", "+00:00")
            return int(datetime.datetime.fromisoformat(iso).timestamp())
        except ValueError:
            pass
    return 0


def _extract_model_date(model_id: str) -> int:
    m = re.search(r"(20\d{2})[-_]?([01]\d)[-_]?([0-3]\d)", model_id)
    if m:
        return int(f"{m.group(1)}{m.group(2)}{m.group(3)}")
    return 0


def _extract_model_version(model_id: str) -> tuple[int, int, int]:
    name = model_id.lower().split("/")[-1]
    cleaned = re.sub(r"20\d{2}[-_]?\d{2}[-_]?\d{2}", " ", name)
    cleaned = re.sub(r"\b\d+(?:\.\d+)?[bm]\b", " ", cleaned)
    cleaned = re.sub(r"\b(?:128k|200k|256k|1m|32k|16k|8k)\b", " ", cleaned)

    patterns = [
        r"claude-(?:(?:opus|sonnet|haiku)-)?(\d+)(?:[.-](\d+))?(?:[.-](\d+))?",
        r"gpt-(\d+)(?:\.(\d+))?(?:\.(\d+))?",
        r"\bo(\d+)(?:\.(\d+))?",
        r"gemini-(\d+)(?:\.(\d+))?(?:\.(\d+))?",
        r"deepseek-[vr](\d+)(?:\.(\d+))?(?:\.(\d+))?",
        r"(?:qwen|glm|kimi-k|llama|mistral|grok)[-]?(\d+)(?:\.(\d+))?(?:\.(\d+))?",
    ]
    for pat in patterns:
        m = re.search(pat, cleaned)
        if m:
            maj = int(m.group(1))
            min_v = int(m.group(2)) if m.lastindex and m.lastindex >= 2 and m.group(2) else 0
            pat_v = int(m.group(3)) if m.lastindex and m.lastindex >= 3 and m.group(3) else 0
            if maj <= 50 and min_v <= 50 and pat_v <= 50:
                return (maj, min_v, pat_v)

    m = re.search(r"(\d+)(?:\.(\d+))?", cleaned)
    if m:
        maj = int(m.group(1))
        min_v = int(m.group(2)) if m.group(2) else 0
        if maj <= 50 and min_v <= 50:
            return (maj, min_v, 0)
    return (0, 0, 0)


def _model_family(model_id: str) -> str:
    low = model_id.lower()
    if "claude" in low:
        return "claude"
    if re.search(r"(?:^|[-_/])(gpt-|o[1-9]\b|o[1-9]-|chatgpt|codex)", low):
        return "openai"
    if "gemini" in low:
        return "gemini"
    if "deepseek" in low:
        return "deepseek"
    if "qwen" in low:
        return "qwen"
    if "glm" in low:
        return "glm"
    if "kimi" in low:
        return "kimi"
    if "grok" in low:
        return "grok"
    return "other"


def is_eligible_chat_model(model_id: str) -> bool:
    low = model_id.lower().strip()
    if not low:
        return False
    if NON_CHAT_MODEL_RE.search(low):
        return False
    if low.endswith("-instruct") and low.startswith("gpt-3.5"):
        return False
    if low.endswith(":online"):
        return False
    return True


def score_model_for_coding(
    model_id: str,
    created_ts: int,
    prefer_keywords: list[str],
) -> tuple[int, int, tuple[int, int, int], int, int, int, int]:
    low = model_id.lower()
    name = low.split("/")[-1]
    family = _model_family(low)
    ver = _extract_model_version(low)
    date_num = _extract_model_date(low)
    is_low_tier = bool(LOW_TIER_HINT_RE.search(name))
    is_alias = 1 if date_num == 0 and "preview" not in name and "exp" not in name else 0

    pref_score = 0
    if prefer_keywords:
        for idx, kw in enumerate(prefer_keywords):
            if kw in low:
                pref_score = 100 - idx
                break

    tier = 40
    if family == "claude":
        if "opus" in name or "sonnet" in name:
            tier = 100 if ver >= (4, 0, 0) else 85
        elif "haiku" in name:
            tier = 62
        else:
            tier = 75
    elif family == "openai":
        if "codex" in name:
            tier = 72 if is_low_tier else 101
        elif "gpt-" in name:
            if ver >= (5, 0, 0):
                tier = 70 if is_low_tier else 100
            elif ver >= (4, 1, 0):
                tier = 66 if is_low_tier else 90
            elif "4o" in name:
                tier = 64 if is_low_tier else 84
            else:
                tier = 55
        elif re.search(r"(?:^|[-_/])o([3-9])", name):
            tier = 74 if is_low_tier else 96
        else:
            tier = 70
    elif family == "gemini":
        if "pro" in name:
            tier = 98 if ver >= (2, 5, 0) else 82
        elif "flash" in name:
            tier = 64 if is_low_tier else 84
        else:
            tier = 76
    elif family == "deepseek":
        if "reasoner" in name or "r2" in name or "r1" in name:
            tier = 94
        elif ver >= (3, 0, 0) or "chat" in name or "coder" in name:
            tier = 92
        else:
            tier = 75
    elif family in {"qwen", "glm", "kimi", "grok"}:
        if "coder" in name or "max" in name or "plus" in name or ver >= (3, 0, 0):
            tier = 84
        else:
            tier = 68
    else:
        if "coder" in name or "code" in name:
            tier = 72
        elif is_low_tier:
            tier = 30

    stability = 2
    if ":free" in low or "-free" in low:
        stability = 0
    elif any(tok in name for tok in ("preview", "exp", "beta", "alpha", "nightly")):
        stability = 1

    return (pref_score, tier, ver, stability, is_alias, date_num, created_ts)


def rank_discovered_models(
    entries: list[dict[str, Any]],
    prefer_keywords: list[str],
    max_candidates: int = MAX_AUTO_CANDIDATES,
) -> list[str]:
    scored: list[tuple[tuple[Any, ...], str, str]] = []
    seen: set[str] = set()
    for entry in entries:
        mid = str(entry.get("id") or "").strip()
        if not mid or mid in seen:
            continue
        seen.add(mid)
        if not is_eligible_chat_model(mid):
            continue
        created_ts = _parse_created_ts(entry)
        score = score_model_for_coding(mid, created_ts, prefer_keywords)
        scored.append((score, _model_family(mid), mid))

    if not scored:
        return []

    scored.sort(key=lambda item: (item[0], -len(item[2])), reverse=True)

    selected: list[str] = []
    family_counts: dict[str, int] = {}

    for _score, fam, mid in scored:
        if len(selected) >= max_candidates:
            break
        if family_counts.get(fam, 0) < 2:
            selected.append(mid)
            family_counts[fam] = family_counts.get(fam, 0) + 1

    if len(selected) < max_candidates:
        for _score, _fam, mid in scored:
            if len(selected) >= max_candidates:
                break
            if mid not in selected:
                selected.append(mid)

    return selected


def _parse_models_payload(data: Any, *, is_gemini: bool = False) -> list[dict[str, Any]]:
    if is_gemini and isinstance(data, dict) and isinstance(data.get("models"), list):
        out: list[dict[str, Any]] = []
        for item in data["models"]:
            if not isinstance(item, dict):
                continue
            methods = item.get("supportedGenerationMethods")
            if isinstance(methods, list) and "generateContent" not in methods:
                continue
            name = str(item.get("name") or "")
            if name.startswith("models/"):
                name = name[len("models/") :]
            if name:
                out.append({"id": name})
        return out

    raw_list = data.get("data", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    if not raw_list and isinstance(data, dict) and isinstance(data.get("models"), list):
        return _parse_models_payload(data, is_gemini=True)
    return [item for item in raw_list if isinstance(item, dict) and item.get("id")]


def fetch_available_models(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Try model discovery across protocols automatically (with or without /v1)."""
    global _DISCOVERY_PROTOCOL_HINT
    api_key = cfg["api_key"]
    timeout = min(cfg["timeout"], 25)
    ep = parse_api_endpoints(cfg["base_url"], api_key)
    provider = cfg["provider"]
    hint = ep["url_hint"]

    bearer_headers = {
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "apparux-auto-sync/1.0",
    }
    anthropic_headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "User-Agent": "apparux-auto-sync/1.0",
    }
    gemini_headers = {
        "x-goog-api-key": api_key,
        "User-Agent": "apparux-auto-sync/1.0",
    }

    attempts: list[tuple[str, str, dict[str, str], bool]] = []
    openai_probe = ("openai_chat", ep["openai_models_url"], bearer_headers, False)
    anthropic_probe = ("anthropic", ep["anthropic_models_url"], anthropic_headers, False)
    gemini_probe = ("gemini", ep["gemini_models_url"], gemini_headers, True)
    gemini_bearer_probe = ("gemini", ep["gemini_models_url"], bearer_headers, True)
    bare_probe = ("openai_chat", ep["bare_models_url"], bearer_headers, False)

    if provider == "anthropic" or (provider == "auto" and hint == "anthropic"):
        attempts = [anthropic_probe, openai_probe, gemini_probe, bare_probe]
    elif provider == "gemini" or (provider == "auto" and hint == "gemini"):
        attempts = [gemini_probe, gemini_bearer_probe, openai_probe, anthropic_probe]
    else:
        attempts = [openai_probe, anthropic_probe, gemini_probe, gemini_bearer_probe, bare_probe]

    seen_calls: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
    last_err: Exception | None = None
    for proto_hint, url, headers, is_gem in attempts:
        key = (url, tuple(sorted(headers.items())))
        if key in seen_calls:
            continue
        seen_calls.add(key)
        try:
            data = _http_get_json(url, headers, timeout)
            models = _parse_models_payload(data, is_gemini=is_gem)
            if models:
                _DISCOVERY_PROTOCOL_HINT = proto_hint
                return models
        except Exception as e:
            last_err = e
            continue

    if last_err:
        raise last_err
    return []


def resolve_model_chain(cfg: dict[str, Any], *, force_refresh: bool = False) -> list[str]:
    global _RESOLVED_MODEL_CHAIN
    if _RESOLVED_MODEL_CHAIN is not None and not force_refresh:
        return _RESOLVED_MODEL_CHAIN

    spec = cfg["model_spec"]
    prefer = list(cfg["prefer"])
    provider = cfg["provider"]

    is_auto = not spec or spec.lower() == "auto" or spec.lower().startswith("auto:")
    if not is_auto:
        chain = [m.strip() for m in spec.split(",") if m.strip()]
        _RESOLVED_MODEL_CHAIN = chain
        return chain

    if spec.lower().startswith("auto:"):
        extra = [k.strip().lower() for k in spec[5:].split(",") if k.strip()]
        prefer = extra + [k for k in prefer if k not in extra]

    if not cfg["api_key"]:
        _RESOLVED_MODEL_CHAIN = list(EMERGENCY_FALLBACK_MODELS[provider])
        return _RESOLVED_MODEL_CHAIN

    try:
        entries = fetch_available_models(cfg)
        ranked = rank_discovered_models(entries, prefer, max_candidates=MAX_AUTO_CANDIDATES)
        if ranked:
            log(f"Auto-discovered {len(entries)} model(s) -> candidate chain: {ranked}")
            _RESOLVED_MODEL_CHAIN = ranked
            return ranked
        log(f"Model discovery returned {len(entries)} entries but none matched chat criteria; using fallback list.")
    except Exception as e:
        log(f"Model auto-discovery failed ({e}); falling back to emergency defaults.")

    _RESOLVED_MODEL_CHAIN = list(EMERGENCY_FALLBACK_MODELS[provider])
    return _RESOLVED_MODEL_CHAIN


def protocols_for_model(cfg: dict[str, Any], model: str) -> list[str]:
    """Return ordered list of protocols to try for a given model."""
    provider = cfg["provider"]
    ep = parse_api_endpoints(cfg["base_url"], cfg["api_key"])
    url_hint = ep["url_hint"]
    low = model.lower()
    family = _model_family(low)

    # Native optimal protocol order per model family
    if family == "claude":
        order = ["anthropic", "openai_chat", "openai_responses"]
    elif family == "gemini":
        order = ["gemini", "openai_chat", "openai_responses"]
    elif "codex" in low or re.search(r"gpt-5(?:\.\d+)?-pro\b", low):
        order = ["openai_responses", "openai_chat"]
    else:
        order = ["openai_chat", "openai_responses", "anthropic"]

    # If user explicitly pasted a specific endpoint path (/messages, /responses, etc.) or host, prioritize it
    if url_hint and url_hint in ALL_PROTOCOLS:
        order = [url_hint] + [p for p in order if p != url_hint]

    # If user explicitly pinned AI_PROVIDER (not auto), keep it #1 (still allow OpenAI Chat <-> Responses fallback)
    if provider != "auto":
        if provider == "openai_chat":
            order = ["openai_chat", "openai_responses"]
        elif provider == "openai_responses":
            order = ["openai_responses", "openai_chat"]
        else:
            order = [provider] + [p for p in order if p != provider]
    else:
        # Ensure all 4 protocols are reachable as fallback in pure auto mode
        for p in ALL_PROTOCOLS:
            if p not in order:
                order.append(p)
        # Skip protocols already proven 404/405/501 (route not enabled on this relay)
        filtered = [p for p in order if p not in _UNSUPPORTED_PROTOCOLS]
        if filtered:
            order = filtered

    return order


# ---------------------------------------------------------------------------
# 4-Protocol LLM Execution with Auto-Switching & Fallback
# ---------------------------------------------------------------------------


def _extract_responses_text(data: dict[str, Any]) -> str:
    direct = data.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct
    chunks: list[str] = []
    for item in data.get("output", []):
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            for part in item.get("content", []):
                if isinstance(part, dict) and part.get("type") in {"output_text", "text"}:
                    t = part.get("text")
                    if isinstance(t, str):
                        chunks.append(t)
        elif isinstance(item.get("text"), str):
            chunks.append(item["text"])
    return "".join(chunks)


def _extract_gemini_text(data: dict[str, Any]) -> str:
    candidates = data.get("candidates") or []
    if not candidates:
        return ""
    parts = (candidates[0].get("content") or {}).get("parts") or []
    # Skip Gemini thinking parts (`"thought": true`) so only the final answer is returned
    non_thought = [
        p.get("text", "")
        for p in parts
        if isinstance(p, dict) and isinstance(p.get("text"), str) and not p.get("thought")
    ]
    if non_thought:
        return "".join(non_thought)
    return "".join(p.get("text", "") for p in parts if isinstance(p, dict) and isinstance(p.get("text"), str))


class ProtocolCallError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None, route_unsupported: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.route_unsupported = route_unsupported


def _call_model_via_protocol(
    cfg: dict[str, Any],
    model: str,
    protocol: str,
    system_prompt: str,
    user_prompt: str,
) -> str:
    api_key: str = cfg["api_key"]
    timeout: int = cfg["timeout"]
    temperature: float | None = cfg["temperature"]
    ep = parse_api_endpoints(cfg["base_url"], api_key)

    omit_temperature = False
    use_bearer_fallback = False
    anthropic_max_tokens = 16384
    last_err: ProtocolCallError | None = None

    for attempt in range(1, 4):
        try:
            if protocol == "openai_chat":
                url = ep["openai_chat_url"]
                headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "apparux-auto-sync/1.0",
                }
                payload: dict[str, Any] = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                if temperature is not None and not omit_temperature:
                    payload["temperature"] = temperature
                data = _http_post_json(url, headers, payload, timeout)
                choice = data["choices"][0]
                msg = choice.get("message", {})
                content = msg.get("content")
                if isinstance(content, list):
                    content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
                if not isinstance(content, str) or not content.strip():
                    raise ProtocolCallError(f"Empty openai_chat response from {model!r}")
                return content

            if protocol == "openai_responses":
                url = ep["openai_responses_url"]
                headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "apparux-auto-sync/1.0",
                }
                payload = {
                    "model": model,
                    "instructions": system_prompt,
                    "input": user_prompt,
                }
                if temperature is not None and not omit_temperature:
                    payload["temperature"] = temperature
                data = _http_post_json(url, headers, payload, timeout)
                content = _extract_responses_text(data)
                if not content.strip():
                    raise ProtocolCallError(f"Empty openai_responses response from {model!r}")
                return content

            if protocol == "anthropic":
                url = ep["anthropic_url"]
                headers = {
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                    "User-Agent": "apparux-auto-sync/1.0",
                }
                if use_bearer_fallback:
                    headers["Authorization"] = f"Bearer {api_key}"
                    headers["x-api-key"] = api_key
                else:
                    headers["x-api-key"] = api_key
                payload = {
                    "model": model,
                    "max_tokens": anthropic_max_tokens,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                }
                if temperature is not None and not omit_temperature:
                    payload["temperature"] = temperature
                data = _http_post_json(url, headers, payload, timeout)
                blocks = data.get("content", [])
                content = "".join(
                    b.get("text", "")
                    for b in blocks
                    if isinstance(b, dict) and b.get("type") == "text"
                )
                if not content.strip():
                    raise ProtocolCallError(f"Empty anthropic response from {model!r}")
                return content

            if protocol == "gemini":
                url = gemini_generate_url(cfg["base_url"], model, api_key)
                headers = {
                    "Content-Type": "application/json",
                    "User-Agent": "apparux-auto-sync/1.0",
                }
                if use_bearer_fallback:
                    headers["Authorization"] = f"Bearer {api_key}"
                    headers["x-goog-api-key"] = api_key
                else:
                    headers["x-goog-api-key"] = api_key
                gen_cfg: dict[str, Any] = {}
                if temperature is not None and not omit_temperature:
                    gen_cfg["temperature"] = temperature
                payload = {
                    "system_instruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                }
                if gen_cfg:
                    payload["generationConfig"] = gen_cfg
                data = _http_post_json(url, headers, payload, timeout)
                content = _extract_gemini_text(data)
                if not content.strip():
                    raise ProtocolCallError(f"Empty gemini response from {model!r}")
                return content

            raise ProtocolCallError(f"Unknown protocol: {protocol!r}")

        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:600]
            except Exception:
                pass
            low_err = err_body.lower()

            # Parameter self-adaptation on the same protocol/model
            if e.code == 400 and not omit_temperature and "temperature" in low_err:
                log(f"({model}, {protocol}) rejected temperature; retrying without temperature")
                omit_temperature = True
                continue
            if e.code == 400 and protocol == "anthropic" and anthropic_max_tokens > 8192 and "max_tokens" in low_err:
                log(f"({model}, {protocol}) rejected max_tokens={anthropic_max_tokens}; retrying with 8192")
                anthropic_max_tokens = 8192
                continue
            # Custom relays sometimes require Bearer auth on Anthropic/Gemini native routes
            if e.code in {401, 403} and protocol in {"anthropic", "gemini"} and not use_bearer_fallback:
                log(f"({model}, {protocol}) returned HTTP {e.code}; retrying with Bearer + native auth header")
                use_bearer_fallback = True
                continue

            route_dead = e.code in {405, 501} or (
                e.code == 404
                and any(tok in low_err for tok in ("not found", "404 page", "unknown path", "invalid url", "cannot post"))
                and "model" not in low_err
            )
            last_err = ProtocolCallError(
                f"({model}, {protocol}) HTTP {e.code}: {err_body}",
                status_code=e.code,
                route_unsupported=route_dead,
            )
            if e.code in {400, 401, 403, 404, 405, 501}:
                raise last_err from None
            if e.code in {429, 500, 502, 503, 504} and attempt < 2:
                log(f"({model}, {protocol}) transient HTTP {e.code}, retrying in 5s...")
                time.sleep(5)
                continue
            raise last_err from None

        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, IndexError) as e:
            last_err = ProtocolCallError(f"({model}, {protocol}) call error: {e}")
            if attempt < 2:
                time.sleep(5)
                continue
            raise last_err from None

    raise last_err or ProtocolCallError(f"({model}, {protocol}) failed")


def call_llm(system_prompt: str, user_prompt: str) -> str:
    global _ACTIVE_PAIR, _RESOLVED_MODEL_CHAIN
    cfg = get_ai_config()
    if not cfg["api_key"]:
        raise RuntimeError("AI_API_KEY secret is not configured")

    # Fast path: reuse proven working (model, protocol) pair first
    errors: list[str] = []
    if _ACTIVE_PAIR is not None:
        m, p = _ACTIVE_PAIR
        try:
            return _call_model_via_protocol(cfg, m, p, system_prompt, user_prompt)
        except ProtocolCallError as e:
            errors.append(str(e))
            log(f"Cached ({m!r}, {p}) failed ({e}); probing alternatives...")
            _ACTIVE_PAIR = None

    chain = list(resolve_model_chain(cfg))
    for model in chain:
        protos = protocols_for_model(cfg, model)
        for proto in protos:
            try:
                result = _call_model_via_protocol(cfg, model, proto, system_prompt, user_prompt)
                _ACTIVE_PAIR = (model, proto)
                if _RESOLVED_MODEL_CHAIN is not None and model in _RESOLVED_MODEL_CHAIN and _RESOLVED_MODEL_CHAIN[0] != model:
                    _RESOLVED_MODEL_CHAIN.remove(model)
                    _RESOLVED_MODEL_CHAIN.insert(0, model)
                log(f"Active AI route locked: model={model!r} protocol={proto!r}")
                return result
            except ProtocolCallError as e:
                errors.append(str(e))
                if e.route_unsupported:
                    _UNSUPPORTED_PROTOCOLS.add(proto)
                    log(f"Protocol {proto!r} route appears disabled on this endpoint; switching protocol...")
                else:
                    log(f"Attempt ({model!r}, {proto}) failed ({e}); trying next...")

    raise RuntimeError("All candidate models/protocols failed:\n" + "\n".join(f"- {err}" for err in errors[:12]))


# ---------------------------------------------------------------------------
# Output parsing & validation
# ---------------------------------------------------------------------------


def extract_tagged_block(text: str, tag: str) -> str | None:
    open_tag = f"<{tag}>"
    close_tag = f"</{tag}>"
    start = text.find(open_tag)
    end = text.rfind(close_tag)
    if start != -1 and end != -1 and end > start:
        inner = text[start + len(open_tag) : end]
        if inner.startswith("\r\n"):
            inner = inner[2:]
        elif inner.startswith("\n"):
            inner = inner[1:]
        if inner.endswith("\r\n"):
            inner = inner[:-2]
        elif inner.endswith("\n"):
            inner = inner[:-1]
        return inner
    return None


def strip_single_markdown_fence(text: str) -> str | None:
    stripped = text.strip()
    m = re.match(r"^```[^\n]*\n(.*)\n```$", stripped, re.S)
    if m:
        return m.group(1)
    return None


def has_conflict_markers(content: str, path: str) -> bool:
    if re.search(r"^(<{7}(?: |$)|>{7}(?: |$)|\|{7}(?: |$))", content, re.M):
        return True
    if not path.lower().endswith(".md"):
        if re.search(r"^={7}$", content, re.M):
            return True
    return False


def validate_file_content(path: str, content: str, *, allow_empty: bool = False) -> str | None:
    if not allow_empty and not content.strip():
        return "Resolved file is empty"
    if has_conflict_markers(content, path):
        return "Output still contains Git conflict markers"
    lower = path.lower()
    if lower.endswith(".json"):
        try:
            json.loads(content)
        except json.JSONDecodeError as e:
            return f"Invalid JSON: {e}"
    if lower.endswith(".toml") and tomllib is not None:
        try:
            tomllib.loads(content)
        except Exception as e:
            return f"Invalid TOML: {e}"
    return None


# ---------------------------------------------------------------------------
# Conflict detection & resolution
# ---------------------------------------------------------------------------


def list_unmerged_files() -> list[tuple[str, str]]:
    res = run(["git", "status", "--porcelain=v1", "-z"], check=True)
    raw = res.stdout
    entries: list[tuple[str, str]] = []
    parts = raw.split("\0")
    i = 0
    while i < len(parts):
        entry = parts[i]
        i += 1
        if not entry or len(entry) < 4:
            continue
        code = entry[:2]
        path = entry[3:]
        if code[0] in {"R", "C"} or code[1] in {"R", "C"}:
            i += 1
        if code in UNMERGED_CODES:
            entries.append((code, path))
    return entries


def git_show_stage(stage: int, path: str) -> bytes | None:
    res = subprocess.run(
        ["git", "show", f":{stage}:{path}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if res.returncode != 0:
        return None
    return res.stdout


def is_binary_bytes(data: bytes | None) -> bool:
    if not data:
        return False
    return b"\x00" in data[:8192]


def find_conflict_clusters(lines: list[str]) -> list[tuple[int, int]]:
    blocks: list[tuple[int, int]] = []
    start: int | None = None
    for idx, line in enumerate(lines):
        if line.startswith("<<<<<<<") and start is None:
            start = idx
        elif line.startswith(">>>>>>>") and start is not None:
            blocks.append((start, idx))
            start = None
    if not blocks:
        return []
    merged: list[tuple[int, int]] = [blocks[0]]
    for s, e in blocks[1:]:
        prev_s, prev_e = merged[-1]
        if s - prev_e <= CLUSTER_MERGE_GAP:
            merged[-1] = (prev_s, e)
        else:
            merged.append((s, e))
    return merged


def build_conflict_system_prompt(policy: dict[str, Any], upstream_log: str, all_conflicts: list[str]) -> str:
    invariants = "\n".join(f"- {item}" for item in policy.get("fork_context", []))
    files_list = "\n".join(f"- {f}" for f in all_conflicts)
    return f"""You are a senior software engineer performing a git merge of upstream `{policy['upstream_repo']}` into fork `{policy['repo_name']}`.

Your #1 goal is a clean, semantically correct merge that preserves BOTH:
1. All new features, bug fixes, dependency upgrades, and security patches from upstream (`upstream/main`).
2. ALL fork customizations, branding, signing keys, repository URLs, tests, and custom features in HEAD (`{policy['repo_name']}`).

CRITICAL FORK INVARIANTS (MUST NEVER BE LOST OR OVERWRITTEN):
{invariants}

Upstream commits being merged:
```
{upstream_log}
```

All conflicted files in this merge:
{files_list}

Rules:
- NEVER leave any Git conflict markers (`<<<<<<<`, `|||||||`, `=======`, `>>>>>>>`).
- Preserve exact indentation, formatting, imports, types, and trailing style.
- For version fields in `Cargo.toml`, `package.json`, or `theme.json`, keep the fork's current version (a subsequent release step will bump it automatically) and keep the fork's repository/url fields.
- Keep upstream dependency upgrades in `Cargo.toml` / `package.json` while keeping any extra fork dependencies.
- Keep both upstream tests and fork tests where compatible.
"""


def resolve_large_file_by_clusters(
    path: str,
    diff3_text: str,
    system_prompt: str,
) -> str:
    ends_with_nl = diff3_text.endswith("\n")
    lines = diff3_text.splitlines()
    clusters = find_conflict_clusters(lines)
    if not clusters:
        return diff3_text

    log(f"  Large file ({len(lines)} lines, {len(clusters)} conflict cluster(s)) -> resolving per cluster")

    for idx in range(len(clusters) - 1, -1, -1):
        c_start, c_end = clusters[idx]
        prev_end = clusters[idx - 1][1] + 1 if idx > 0 else 0
        next_start = clusters[idx + 1][0] if idx + 1 < len(clusters) else len(lines)

        ctx_before_start = max(prev_end, c_start - CLUSTER_CONTEXT_LINES)
        ctx_after_end = min(next_start, c_end + 1 + CLUSTER_CONTEXT_LINES)

        before_txt = "\n".join(lines[ctx_before_start:c_start])
        region_txt = "\n".join(lines[c_start : c_end + 1])
        after_txt = "\n".join(lines[c_end + 1 : ctx_after_end])

        base_prompt = (
            f"File: `{path}` (conflict cluster {idx + 1}/{len(clusters)}, lines {c_start + 1}-{c_end + 1} of {len(lines)})\n\n"
            "Below is read-only surrounding context and the exact diff3 conflict region (`<<<<<<<` = fork HEAD, `|||||||` = base, `=======` / `>>>>>>>` = upstream).\n"
            "Output ONLY the resolved replacement for `<conflict_region>` wrapped inside `<resolved_region>` and `</resolved_region>`.\n"
            "Do NOT repeat lines from `<context_before>` or `<context_after>`.\n\n"
            f"<context_before>\n{before_txt}\n</context_before>\n\n"
            f"<conflict_region>\n{region_txt}\n</conflict_region>\n\n"
            f"<context_after>\n{after_txt}\n</context_after>\n"
        )

        prompt = base_prompt
        resolved_region: str | None = None
        for attempt in range(1, 3):
            raw = call_llm(system_prompt, prompt)
            extracted = extract_tagged_block(raw, "resolved_region")
            if extracted is None:
                extracted = strip_single_markdown_fence(raw)
            if extracted is None:
                err = "Response did not contain <resolved_region>...</resolved_region>"
            elif has_conflict_markers(extracted, path):
                err = "Resolved region still contains Git conflict markers"
            else:
                resolved_region = extracted
                break
            log(f"    Cluster {idx + 1} validation failed (attempt {attempt}/2): {err}")
            prompt = base_prompt + f"\nYour previous answer failed validation: {err}. Try again carefully and wrap ONLY the replacement lines in <resolved_region>...</resolved_region>."

        if resolved_region is None:
            raise RuntimeError(f"Failed to resolve cluster {idx + 1} in {path}")

        replacement_lines = resolved_region.splitlines() if resolved_region != "" else []
        lines[c_start : c_end + 1] = replacement_lines

    result = "\n".join(lines)
    if ends_with_nl:
        result += "\n"
    return result


def resolve_full_file(path: str, diff3_text: str, system_prompt: str) -> str:
    ends_with_nl = diff3_text.endswith("\n")
    base_prompt = (
        f"Resolve all merge conflicts in `{path}`.\n"
        "The file below uses git `diff3` conflict markers (`<<<<<<<` = fork HEAD, `|||||||` = common base, `=======` / `>>>>>>>` = upstream).\n"
        "Return the COMPLETE resolved file content wrapped strictly inside `<resolved_file>` and `</resolved_file>` tags.\n"
        "Do NOT omit unchanged parts of the file and do NOT add explanations inside the tags.\n\n"
        f"<conflicted_file>\n{diff3_text}\n</conflicted_file>\n"
    )
    prompt = base_prompt
    for attempt in range(1, 3):
        raw = call_llm(system_prompt, prompt)
        extracted = extract_tagged_block(raw, "resolved_file")
        if extracted is None:
            extracted = strip_single_markdown_fence(raw)
        if extracted is None:
            err = "Response did not contain <resolved_file>...</resolved_file>"
        else:
            if ends_with_nl and extracted and not extracted.endswith("\n"):
                extracted += "\n"
            err = validate_file_content(path, extracted)
            if err is None:
                return extracted
        log(f"  Validation failed for {path} (attempt {attempt}/2): {err}")
        prompt = (
            base_prompt
            + f"\nYour previous output failed validation ({err}). Fix it and return the complete valid file inside <resolved_file>...</resolved_file>."
        )
    raise RuntimeError(f"Failed to resolve full file {path} after 2 attempts")


def resolve_tree_conflict(code: str, path: str, system_prompt: str) -> tuple[str, str | None]:
    base_b = git_show_stage(1, path)
    ours_b = git_show_stage(2, path)
    theirs_b = git_show_stage(3, path)
    if any(is_binary_bytes(b) for b in (base_b, ours_b, theirs_b)):
        if ours_b is not None:
            return ("keep_ours_binary", None)
        return ("keep_theirs_binary", None)

    base_s = base_b.decode("utf-8", errors="replace") if base_b is not None else "<NOT PRESENT>"
    ours_s = ours_b.decode("utf-8", errors="replace") if ours_b is not None else "<DELETED / NOT PRESENT>"
    theirs_s = theirs_b.decode("utf-8", errors="replace") if theirs_b is not None else "<DELETED / NOT PRESENT>"

    prompt = (
        f"Tree/delete-modify conflict on `{path}` (git status `{code}`).\n"
        "Decide whether this file should be kept/merged or deleted in the fork.\n"
        "- If it should be deleted, output `<delete_file/>`.\n"
        "- If it should be kept or merged, output the complete file inside `<resolved_file>...</resolved_file>`.\n\n"
        f"<base_version>\n{base_s[:40_000]}\n</base_version>\n\n"
        f"<fork_head_version>\n{ours_s[:40_000]}\n</fork_head_version>\n\n"
        f"<upstream_version>\n{theirs_s[:40_000]}\n</upstream_version>\n"
    )
    raw = call_llm(system_prompt, prompt)
    if "<delete_file/>" in raw and "<resolved_file>" not in raw:
        return ("delete", None)
    extracted = extract_tagged_block(raw, "resolved_file") or strip_single_markdown_fence(raw)
    if extracted is None:
        raise RuntimeError(f"Could not parse tree-conflict resolution for {path}")
    if extracted and not extracted.endswith("\n"):
        extracted += "\n"
    err = validate_file_content(path, extracted)
    if err:
        raise RuntimeError(f"Invalid tree-conflict resolution for {path}: {err}")
    return ("write", extracted)


def cmd_resolve_conflicts(args: argparse.Namespace) -> int:
    repo_root = Path.cwd()
    policy = load_policy(Path(args.policy))
    unmerged = list_unmerged_files()
    if not unmerged:
        log("No unmerged files found.")
        return 0

    lockfiles = set(policy.get("lockfiles", []))
    keep_ours = list(policy.get("keep_ours_patterns", []))
    upstream_log = git("log", "--oneline", "-n", "40", f"{args.base_ref}..{args.upstream_ref}", check=False).strip()
    all_paths = [p for _, p in unmerged]
    log(f"Found {len(unmerged)} unmerged file(s): {', '.join(all_paths)}")

    ai_queue: list[tuple[str, str]] = []
    for code, path in unmerged:
        if code == "DD":
            log(f"Both deleted: {path} -> git rm")
            git("rm", "-f", "--", path)
            continue
        if path in lockfiles:
            log(f"Lockfile conflict: {path} -> selecting upstream/ours deterministically for native lock reconciliation")
            if git_show_stage(3, path) is not None:
                git("checkout", "--theirs", "--", path)
            elif git_show_stage(2, path) is not None:
                git("checkout", "--ours", "--", path)
            git("add", "--", path)
            continue
        if any(fnmatch.fnmatch(path, pat) for pat in keep_ours):
            log(f"Keep-ours policy file: {path} -> git checkout --ours")
            git("checkout", "--ours", "--", path)
            git("add", "--", path)
            continue
        ai_queue.append((code, path))

    if not ai_queue:
        log("All conflicts were resolved deterministically (no LLM needed).")
        return 0

    cfg = get_ai_config()
    if not cfg["api_key"]:
        log("ERROR: Real code conflicts require AI_API_KEY, which is not configured.")
        return 2

    chain = resolve_model_chain(cfg)
    log(f"Using AI provider={cfg['provider']} primary={chain[0]!r} (fallbacks={chain[1:]}) to resolve {len(ai_queue)} file(s)...")
    system_prompt = build_conflict_system_prompt(policy, upstream_log, [p for _, p in ai_queue])

    for code, path in ai_queue:
        log(f"Resolving [{code}] {path} ...")
        target = safe_repo_path(repo_root, path)
        if target is None:
            raise RuntimeError(f"Refusing unsafe path: {path}")

        if code in {"UU", "AA"}:
            if is_binary_bytes(git_show_stage(2, path)) or is_binary_bytes(git_show_stage(3, path)):
                log(f"  Binary conflict on {path} -> keeping fork (--ours)")
                git("checkout", "--ours", "--", path)
                git("add", "--", path)
                continue

            git("checkout", "--conflict=diff3", "--", path)
            diff3_text = target.read_text(encoding="utf-8", errors="replace")
            line_count = diff3_text.count("\n") + 1
            byte_count = len(diff3_text.encode("utf-8"))

            if line_count <= FULL_FILE_MAX_LINES and byte_count <= FULL_FILE_MAX_BYTES:
                resolved = resolve_full_file(path, diff3_text, system_prompt)
            else:
                resolved = resolve_large_file_by_clusters(path, diff3_text, system_prompt)
                err = validate_file_content(path, resolved)
                if err:
                    raise RuntimeError(f"Post-cluster validation failed for {path}: {err}")

            target.write_text(resolved, encoding="utf-8")
            git("add", "--", path)
            log(f"  Resolved and staged {path}")
        else:
            action, content = resolve_tree_conflict(code, path, system_prompt)
            if action == "delete":
                git("rm", "-f", "--", path)
                log(f"  Deleted {path}")
            elif action == "keep_ours_binary":
                git("checkout", "--ours", "--", path)
                git("add", "--", path)
                log(f"  Kept binary (ours) {path}")
            elif action == "keep_theirs_binary":
                git("checkout", "--theirs", "--", path)
                git("add", "--", path)
                log(f"  Kept binary (theirs) {path}")
            else:
                assert content is not None
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                git("add", "--", path)
                log(f"  Resolved tree conflict and staged {path}")

    remaining = list_unmerged_files()
    if remaining:
        log(f"ERROR: Remaining unmerged files: {remaining}")
        return 1
    log("All conflicts cleanly resolved and staged.")
    return 0


# ---------------------------------------------------------------------------
# Closed-loop CI / Fork-Guard AI Repair
# ---------------------------------------------------------------------------


def extract_referenced_files(
    log_text: str, repo_root: Path, search_subdirs: list[str] | None = None
) -> dict[str, list[int]]:
    refs: dict[str, list[int]] = {}
    subdirs = [s.strip("/") for s in (search_subdirs or []) if s.strip("/")]
    pattern = re.compile(
        r"(?:^|[\s'\"(\[])(?:\./)?([A-Za-z0-9_.\-/]+\.(?:tsx|jsx|mjs|cjs|json|toml|yaml|html|rs|ts|js|css|yml|sh))(?![A-Za-z0-9_])(?::(\d+)|\(([0-9]+),\d+\))?",
        re.M,
    )
    for m in pattern.finditer(log_text):
        raw_rel = m.group(1)
        line_str = m.group(2) or m.group(3)
        candidates = [raw_rel] + [f"{sub}/{raw_rel}" for sub in subdirs]
        for rel in candidates:
            target = safe_repo_path(repo_root, rel)
            if target and target.is_file() and not is_protected_path(rel):
                lines = refs.setdefault(rel, [])
                if line_str:
                    ln = int(line_str)
                    if ln not in lines:
                        lines.append(ln)
                break
    return refs


def format_file_for_repair(repo_root: Path, rel: str, focus_lines: list[int], max_chars: int) -> str:
    target = repo_root / rel
    text = target.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    if len(lines) <= 650 and len(text) <= max_chars:
        return f"<file path=\"{rel}\" mode=\"full\" total_lines=\"{len(lines)}\">\n{text}\n</file>"

    windows: list[tuple[int, int]] = []
    for ln in sorted(focus_lines):
        s = max(1, ln - 90)
        e = min(len(lines), ln + 90)
        if windows and s <= windows[-1][1] + 20:
            windows[-1] = (windows[-1][0], max(windows[-1][1], e))
        else:
            windows.append((s, e))
    if not windows:
        windows = [(1, min(len(lines), 160))]

    chunks: list[str] = []
    used = 0
    for s, e in windows:
        snippet = "\n".join(lines[s - 1 : e])
        if used + len(snippet) > max_chars:
            break
        chunks.append(f"--- lines {s}..{e} of {len(lines)} ---\n{snippet}")
        used += len(snippet)
    return f"<file path=\"{rel}\" mode=\"excerpt\" total_lines=\"{len(lines)}\">\n" + "\n\n".join(chunks) + "\n</file>"


def parse_repair_operations(response: str) -> tuple[list[tuple[str, str, str]], list[tuple[str, str]], str]:
    patches: list[tuple[str, str, str]] = []
    edits: list[tuple[str, str]] = []

    patch_re = re.compile(
        r'<patch\s+path="([^"]+)"\s*>\s*<search>\r?\n?(.*?)\r?\n?</search>\s*<replace>\r?\n?(.*?)\r?\n?</replace>\s*</patch>',
        re.S,
    )
    for m in patch_re.finditer(response):
        patches.append((m.group(1).strip(), m.group(2), m.group(3)))

    edit_re = re.compile(r'<edit\s+path="([^"]+)"\s*>\r?\n?(.*?)\r?\n?</edit>', re.S)
    for m in edit_re.finditer(response):
        edits.append((m.group(1).strip(), m.group(2)))

    summary = extract_tagged_block(response, "summary") or ""
    return patches, edits, summary.strip()


def cmd_repair(args: argparse.Namespace) -> int:
    repo_root = Path.cwd()
    policy = load_policy(Path(args.policy))
    cfg = get_ai_config()
    if not cfg["api_key"]:
        log("AI_API_KEY not configured; cannot run automated repair.")
        return 2

    log_raw = Path(args.log_file).read_text(encoding="utf-8", errors="replace")
    if len(log_raw) > 16_000:
        log_excerpt = log_raw[:3_000] + "\n\n... [middle truncated] ...\n\n" + log_raw[-13_000:]
    else:
        log_excerpt = log_raw

    refs = extract_referenced_files(log_raw, repo_root, policy.get("search_subdirs"))
    changed_in_merge = [
        p.strip()
        for p in git("diff", "--name-only", f"{args.base_ref}..HEAD", check=False).splitlines()
        if p.strip() and not is_protected_path(p.strip())
    ]

    ordered_files: list[str] = list(refs.keys())
    for p in changed_in_merge:
        if p not in refs and (repo_root / p).is_file():
            if p in set(policy.get("lockfiles", [])) or p.endswith((".png", ".jpg", ".svg", ".ico")):
                continue
            ordered_files.append(p)

    file_blocks: list[str] = []
    budget = 95_000
    for rel in ordered_files[:14]:
        if budget <= 4_000:
            break
        block = format_file_for_repair(repo_root, rel, refs.get(rel, []), min(budget, 28_000))
        file_blocks.append(block)
        budget -= len(block)

    invariants = "\n".join(f"- {item}" for item in policy.get("fork_context", []))
    system_prompt = f"""You are a senior software engineer fixing a verification failure after merging upstream `{policy['upstream_repo']}` into fork `{policy['repo_name']}`.

CRITICAL FORK INVARIANTS (MUST BE PRESERVED):
{invariants}

Strict rules:
- Fix the real root cause cleanly. NEVER delete/skip tests, weaken assertions, or disable lint/clippy rules to pass checks.
- NEVER modify `.github/workflows/sync-upstream.yml`, `.github/scripts/*`, or `.github/sync-policy.json`.
- Prefer targeted `<patch>` blocks with exact unique `<search>` text (especially for large files). Only use `<edit>` for full rewrites of small files (<= 650 lines).
- Output format (one or more blocks):

<summary>Brief 1-2 sentence explanation of fix</summary>

<patch path="relative/path/to/file">
<search>
exact existing lines verbatim
</search>
<replace>
replacement lines
</replace>
</patch>

OR for small files:
<edit path="relative/path/to/small_file">
complete new file content
</edit>
"""

    user_prompt = (
        f"Repair round {args.round}/{args.max_rounds}\n"
        f"Failed check: {args.check_name}\n\n"
        f"Files changed in this upstream merge:\n"
        + "\n".join(f"- {p}" for p in changed_in_merge[:60])
        + f"\n\n<failure_log>\n{log_excerpt}\n</failure_log>\n\n"
        + "\n\n".join(file_blocks)
    )

    chain = resolve_model_chain(cfg)
    log(f"Calling AI repair (round {args.round}/{args.max_rounds}, check={args.check_name}, provider={cfg['provider']}, primary={chain[0]!r})...")
    response = call_llm(system_prompt, user_prompt)
    patches, edits, summary = parse_repair_operations(response)
    if summary:
        log(f"AI repair summary: {summary}")

    if not patches and not edits:
        log("ERROR: AI repair response contained no <patch> or <edit> blocks.")
        return 1

    staged_contents: dict[str, str] = {}
    applied = 0

    for rel, search_str, replace_str in patches:
        if is_protected_path(rel):
            log(f"Refused protected path in <patch>: {rel}")
            continue
        target = safe_repo_path(repo_root, rel)
        if target is None or not target.is_file():
            log(f"Refused invalid/missing path in <patch>: {rel}")
            continue
        current = staged_contents.get(rel, target.read_text(encoding="utf-8", errors="replace"))
        count = current.count(search_str)
        if count != 1:
            log(f"Patch search text matched {count} time(s) in {rel}; skipping ambiguous/missing patch")
            continue
        updated = current.replace(search_str, replace_str, 1)
        err = validate_file_content(rel, updated)
        if err:
            log(f"Patch validation failed for {rel}: {err}")
            continue
        staged_contents[rel] = updated
        applied += 1

    for rel, new_content in edits:
        if is_protected_path(rel):
            log(f"Refused protected path in <edit>: {rel}")
            continue
        target = safe_repo_path(repo_root, rel)
        if target is None:
            log(f"Refused unsafe path in <edit>: {rel}")
            continue
        if new_content and not new_content.endswith("\n"):
            new_content += "\n"
        err = validate_file_content(rel, new_content)
        if err:
            log(f"Edit validation failed for {rel}: {err}")
            continue
        staged_contents[rel] = new_content
        applied += 1

    if applied == 0 or not staged_contents:
        log("ERROR: Zero valid repair edits could be applied.")
        return 1

    for rel, content in staged_contents.items():
        target = repo_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        git("add", "--", rel)
        log(f"Applied repair to {rel}")

    return 0


# ---------------------------------------------------------------------------
# Version bumping
# ---------------------------------------------------------------------------


def parse_semver(version: str) -> tuple[int, int, int]:
    m = re.match(r"^\s*v?(\d+)\.(\d+)\.(\d+)", version.strip())
    if not m:
        raise ValueError(f"Not a valid SemVer string: {version!r}")
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def read_cargo_version(text: str) -> str:
    in_package = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("["):
            in_package = s == "[package]"
            continue
        if in_package:
            m = re.match(r'^version\s*=\s*"([^"]+)"', s)
            if m:
                return m.group(1)
    raise ValueError("Could not find [package] version in Cargo.toml")


def replace_cargo_version(text: str, new_version: str) -> str:
    lines = text.splitlines(keepends=True)
    in_package = False
    replaced = False
    out: list[str] = []
    for line in lines:
        s = line.strip()
        if s.startswith("["):
            in_package = s == "[package]"
        elif in_package and not replaced:
            m = re.match(r'^(\s*version\s*=\s*)"[^"]+"(.*)$', line)
            if m:
                line = f'{m.group(1)}"{new_version}"{m.group(2)}'
                if not line.endswith("\n"):
                    line += "\n"
                replaced = True
        out.append(line)
    if not replaced:
        raise ValueError("Failed to replace [package] version in Cargo.toml")
    result = "".join(out)
    if tomllib is not None:
        tomllib.loads(result)
    return result


def existing_v_tags() -> set[str]:
    tags: set[str] = set()
    for line in git("tag", "-l", "v*", check=False).splitlines():
        t = line.strip()
        if t:
            tags.add(t)
    remote = git("ls-remote", "--tags", "origin", "refs/tags/v*", check=False)
    for line in remote.splitlines():
        parts = line.split("\t")
        if len(parts) == 2:
            ref = parts[1].removeprefix("refs/tags/").removesuffix("^{}")
            if ref:
                tags.add(ref)
    return tags


def compute_next_version(fork_ver: tuple[int, int, int], upstream_ver: tuple[int, int, int], taken_tags: set[str]) -> str:
    if upstream_ver > fork_ver:
        cand = upstream_ver
    else:
        cand = (fork_ver[0], fork_ver[1], fork_ver[2] + 1)
    while f"v{cand[0]}.{cand[1]}.{cand[2]}" in taken_tags:
        cand = (cand[0], cand[1], cand[2] + 1)
    return f"{cand[0]}.{cand[1]}.{cand[2]}"


def cmd_bump_version(args: argparse.Namespace) -> int:
    repo_root = Path.cwd()
    policy = load_policy(Path(args.policy))
    scheme = policy["version_scheme"]

    if scheme == "cargo":
        fork_raw = git("show", f"{args.base_ref}:Cargo.toml")
        up_raw = git("show", f"{args.upstream_ref}:Cargo.toml")
        fork_v = parse_semver(read_cargo_version(fork_raw))
        up_v = parse_semver(read_cargo_version(up_raw))
        new_ver = compute_next_version(fork_v, up_v, existing_v_tags())
        new_tag = f"v{new_ver}"

        cargo_path = repo_root / "Cargo.toml"
        cargo_path.write_text(replace_cargo_version(cargo_path.read_text(encoding="utf-8"), new_ver), encoding="utf-8")

        res = run(["cargo", "update", "--workspace", "--offline"], check=False)
        if res.returncode != 0:
            log("Offline cargo lock update fell back to online cargo update --workspace")
            run(["cargo", "update", "--workspace"], check=True)

        log(f"Bumped Cargo version: {fork_v} (upstream {up_v}) -> {new_ver}")

    elif scheme == "sao-theme":
        fork_pkg = json.loads(git("show", f"{args.base_ref}:package.json"))
        up_pkg = json.loads(git("show", f"{args.upstream_ref}:package.json"))
        fork_v = parse_semver(fork_pkg["version"])
        up_v = parse_semver(up_pkg["version"])
        new_ver = compute_next_version(fork_v, up_v, existing_v_tags())
        new_tag = f"v{new_ver}"

        for json_file in ("package.json", "theme.json"):
            p = repo_root / json_file
            data = json.loads(p.read_text(encoding="utf-8"))
            data["version"] = new_ver
            p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        lock_path = repo_root / "package-lock.json"
        if lock_path.is_file():
            lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
            lock_data["version"] = new_ver
            if isinstance(lock_data.get("packages"), dict) and isinstance(lock_data["packages"].get(""), dict):
                lock_data["packages"][""]["version"] = new_ver
            lock_path.write_text(json.dumps(lock_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        notes_dir = repo_root / ".github" / "release-notes"
        notes_dir.mkdir(parents=True, exist_ok=True)
        notes_path = notes_dir / f"{new_tag}.md"
        upstream_log = git("log", "--oneline", "-n", "30", f"{args.base_ref}..{args.upstream_ref}", check=False).strip()
        default_notes_path = repo_root / ".github" / "default-release-notes.md"
        default_body = default_notes_path.read_text(encoding="utf-8").strip() if default_notes_path.is_file() else ""
        notes_content = (
            f"# SAO Theme {new_tag}\n\n"
            f"自动同步上游 `{policy['upstream_repo']}` 最新改动并保留本 Fork 定制功能（三网回程、标签、V4/V6 徽标、端口带宽等）。\n\n"
            f"### 本次同步的上游提交\n"
            f"```text\n{upstream_log}\n```\n\n"
            f"{default_body}\n"
        )
        notes_path.write_text(notes_content, encoding="utf-8")
        log(f"Bumped SAO Theme version: {fork_v} (upstream {up_v}) -> {new_ver} (wrote {notes_path})")
    else:
        raise ValueError(f"Unknown version_scheme: {scheme!r}")

    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as fh:
            fh.write(f"new_version={new_ver}\n")
            fh.write(f"new_tag={new_tag}\n")

    print(json.dumps({"new_version": new_ver, "new_tag": new_tag}))
    return 0


def cmd_check_config(_args: argparse.Namespace) -> int:
    cfg = get_ai_config()
    has_key = bool(cfg["api_key"])
    ep = parse_api_endpoints(cfg["base_url"], cfg["api_key"])
    chain = resolve_model_chain(cfg, force_refresh=True) if has_key else []
    primary_protos = protocols_for_model(cfg, chain[0]) if chain else list(ALL_PROTOCOLS)
    info = {
        "provider": cfg["provider"],
        "model_spec": cfg["model_spec"],
        "prefer": cfg["prefer"],
        "custom_base_url": bool(cfg["base_url"]),
        "v1_base": ep["v1_base"],
        "gemini_base": ep["gemini_base"],
        "has_api_key": has_key,
        "resolved_chain": chain,
        "primary_protocol_order": primary_protos,
    }
    log(f"AI config: {json.dumps(info)}")
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as fh:
            fh.write(f"has_ai_key={'true' if has_key else 'false'}\n")
            fh.write(f"ai_provider={cfg['provider']}\n")
            fh.write(f"ai_model={chain[0] if chain else cfg['model_spec']}\n")
    print(json.dumps(info))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="AI-assisted upstream sync helper")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cfg = sub.add_parser("check-config")
    p_cfg.set_defaults(func=cmd_check_config)

    p_res = sub.add_parser("resolve-conflicts")
    p_res.add_argument("--policy", default=".github/sync-policy.json")
    p_res.add_argument("--base-ref", default="origin/main")
    p_res.add_argument("--upstream-ref", default="upstream/main")
    p_res.set_defaults(func=cmd_resolve_conflicts)

    p_rep = sub.add_parser("repair")
    p_rep.add_argument("--policy", default=".github/sync-policy.json")
    p_rep.add_argument("--check-name", required=True)
    p_rep.add_argument("--log-file", required=True)
    p_rep.add_argument("--round", type=int, required=True)
    p_rep.add_argument("--max-rounds", type=int, default=2)
    p_rep.add_argument("--base-ref", default="origin/main")
    p_rep.set_defaults(func=cmd_repair)

    p_bump = sub.add_parser("bump-version")
    p_bump.add_argument("--policy", default=".github/sync-policy.json")
    p_bump.add_argument("--base-ref", default="origin/main")
    p_bump.add_argument("--upstream-ref", default="upstream/main")
    p_bump.set_defaults(func=cmd_bump_version)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
