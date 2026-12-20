#!/usr/bin/env python3
"""
Pure-stdlib AI-assisted upstream sync helper for GitHub Actions.

Subcommands:
  - check-config       Validate AI env vars (never prints secrets)
  - resolve-conflicts  Resolve unmerged git files (lockfiles deterministically, code via LLM)
  - repair             Analyze failed verification/CI logs and apply targeted fixes via LLM
  - bump-version       Compute next monotonic SemVer >= upstream, update manifests/locks/notes
"""

from __future__ import annotations

import argparse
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

DEFAULT_MODELS = {
    "openai": "gpt-4.1",
    "anthropic": "claude-sonnet-4-5",
    "gemini": "gemini-2.5-pro",
}

FULL_FILE_MAX_LINES = 1000
FULL_FILE_MAX_BYTES = 65_000
CLUSTER_MERGE_GAP = 140
CLUSTER_CONTEXT_LINES = 80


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
# LLM client (OpenAI-compatible / Anthropic / Gemini)
# ---------------------------------------------------------------------------


def normalize_openai_url(base_url: str) -> str:
    raw = base_url.strip().rstrip("/")
    if not raw:
        return "https://api.openai.com/v1/chat/completions"
    if raw.endswith("/chat/completions"):
        return raw
    parsed = urllib.parse.urlparse(raw)
    if not parsed.path or parsed.path == "/":
        return f"{raw}/v1/chat/completions"
    return f"{raw}/chat/completions"


def normalize_anthropic_url(base_url: str) -> str:
    raw = base_url.strip().rstrip("/")
    if not raw:
        return "https://api.anthropic.com/v1/messages"
    if raw.endswith("/messages"):
        return raw
    parsed = urllib.parse.urlparse(raw)
    if not parsed.path or parsed.path == "/":
        return f"{raw}/v1/messages"
    return f"{raw}/messages"


def normalize_gemini_url(base_url: str, model: str) -> str:
    raw = base_url.strip().rstrip("/")
    if not raw:
        raw = "https://generativelanguage.googleapis.com/v1beta"
    if ":generateContent" in raw:
        return raw
    if not urllib.parse.urlparse(raw).path or urllib.parse.urlparse(raw).path == "/":
        raw = f"{raw}/v1beta"
    model_path = model if model.startswith("models/") else f"models/{model}"
    return f"{raw}/{model_path}:generateContent"


def get_ai_config() -> dict[str, Any]:
    provider = (os.environ.get("AI_PROVIDER") or "openai").strip().lower()
    if provider in {"openai-compatible", "openai_compatible", "deepseek", "openrouter"}:
        provider = "openai"
    if provider in {"claude"}:
        provider = "anthropic"
    if provider in {"google"}:
        provider = "gemini"
    if provider not in {"openai", "anthropic", "gemini"}:
        raise ValueError(f"Unsupported AI_PROVIDER={provider!r}; expected openai, anthropic, or gemini")

    api_key = (os.environ.get("AI_API_KEY") or "").strip()
    base_url = (os.environ.get("AI_BASE_URL") or "").strip()
    model = (os.environ.get("AI_MODEL") or DEFAULT_MODELS[provider]).strip()
    timeout = int((os.environ.get("AI_TIMEOUT") or "300").strip())
    temp_raw = (os.environ.get("AI_TEMPERATURE") or "0.1").strip()
    temperature: float | None = float(temp_raw) if temp_raw else None

    return {
        "provider": provider,
        "api_key": api_key,
        "base_url": base_url,
        "model": model,
        "timeout": timeout,
        "temperature": temperature,
    }


def _http_post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def call_llm(system_prompt: str, user_prompt: str) -> str:
    cfg = get_ai_config()
    if not cfg["api_key"]:
        raise RuntimeError("AI_API_KEY secret is not configured")

    provider: str = cfg["provider"]
    api_key: str = cfg["api_key"]
    model: str = cfg["model"]
    timeout: int = cfg["timeout"]
    temperature: float | None = cfg["temperature"]

    omit_temperature = False
    last_err: Exception | None = None

    for attempt in range(1, 4):
        try:
            if provider == "openai":
                url = normalize_openai_url(cfg["base_url"])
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
                    content = "".join(
                        part.get("text", "") for part in content if isinstance(part, dict)
                    )
                if not isinstance(content, str) or not content.strip():
                    raise RuntimeError(f"Empty response from OpenAI-compatible API (finish_reason={choice.get('finish_reason')})")
                return content

            if provider == "anthropic":
                url = normalize_anthropic_url(cfg["base_url"])
                headers = {
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                    "User-Agent": "apparux-auto-sync/1.0",
                }
                payload = {
                    "model": model,
                    "max_tokens": 16384,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                }
                if temperature is not None and not omit_temperature:
                    payload["temperature"] = temperature
                data = _http_post_json(url, headers, payload, timeout)
                blocks = data.get("content", [])
                text_parts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
                content = "".join(text_parts)
                if not content.strip():
                    raise RuntimeError("Empty response from Anthropic API")
                return content

            # gemini
            url = normalize_gemini_url(cfg["base_url"], model)
            headers = {
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
                "User-Agent": "apparux-auto-sync/1.0",
            }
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
            parts = data["candidates"][0]["content"]["parts"]
            content = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
            if not content.strip():
                raise RuntimeError("Empty response from Gemini API")
            return content

        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:800]
            except Exception:
                pass
            # Reasoning models (e.g. o1/o3/gpt-5) may reject custom temperature
            if e.code == 400 and not omit_temperature and "temperature" in err_body.lower():
                log("Model rejected temperature parameter; retrying without temperature")
                omit_temperature = True
                continue
            last_err = RuntimeError(f"LLM HTTP {e.code}: {err_body}")
            if e.code in {429, 500, 502, 503, 504} and attempt < 3:
                wait = 5 * (2 ** (attempt - 1))
                log(f"Transient LLM HTTP {e.code}, retrying in {wait}s (attempt {attempt}/3)...")
                time.sleep(wait)
                continue
            raise last_err from None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, IndexError) as e:
            last_err = RuntimeError(f"LLM call error: {e}")
            if attempt < 3:
                wait = 5 * (2 ** (attempt - 1))
                log(f"Transient LLM error ({e}), retrying in {wait}s (attempt {attempt}/3)...")
                time.sleep(wait)
                continue
            raise last_err from None

    raise last_err or RuntimeError("LLM call failed")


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
        # Renamed/copied entries carry an extra NUL-terminated path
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
    """Return 0-based inclusive (start, end) line ranges for each conflict marker block,
    merged when separated by <= CLUSTER_MERGE_GAP lines."""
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

    # Resolve clusters from bottom to top so earlier line indices remain valid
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
    """Handle UD, DU, AU, UA conflicts. Returns ('delete', None) or ('write', content)."""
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

    log(f"Using AI provider={cfg['provider']} model={cfg['model']} to resolve {len(ai_queue)} file(s)...")
    system_prompt = build_conflict_system_prompt(policy, upstream_log, [p for _, p in ai_queue])

    for code, path in ai_queue:
        log(f"Resolving [{code}] {path} ...")
        target = safe_repo_path(repo_root, path)
        if target is None:
            raise RuntimeError(f"Refusing unsafe path: {path}")

        if code in {"UU", "AA"}:
            # Check for binary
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
    """Find repo-relative file paths and line numbers referenced in build/test logs."""
    refs: dict[str, list[int]] = {}
    subdirs = [s.strip("/") for s in (search_subdirs or []) if s.strip("/")]
    # Match patterns like src/foo.rs:123:4, web-admin/src/App.tsx(45,12), ./install-hub.sh:10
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

    # Large file: build merged context windows around error line numbers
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

    # Prioritize files directly referenced in the error log, then changed files
    ordered_files: list[str] = list(refs.keys())
    for p in changed_in_merge:
        if p not in refs and (repo_root / p).is_file():
            # Skip lockfiles and huge binary assets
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

    log(f"Calling AI repair (round {args.round}/{args.max_rounds}, check={args.check_name}, provider={cfg['provider']}, model={cfg['model']})...")
    response = call_llm(system_prompt, user_prompt)
    patches, edits, summary = parse_repair_operations(response)
    if summary:
        log(f"AI repair summary: {summary}")

    if not patches and not edits:
        log("ERROR: AI repair response contained no <patch> or <edit> blocks.")
        return 1

    # Stage proposed file updates in memory first so partial failures never corrupt disk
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
    # Also check remote tags if reachable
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

        # Refresh Cargo.lock for workspace crate version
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

        # Generate release notes file used by build-package.yml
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
    info = {
        "provider": cfg["provider"],
        "model": cfg["model"],
        "custom_base_url": bool(cfg["base_url"]),
        "has_api_key": has_key,
    }
    log(f"AI config: {json.dumps(info)}")
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as fh:
            fh.write(f"has_ai_key={'true' if has_key else 'false'}\n")
            fh.write(f"ai_provider={cfg['provider']}\n")
            fh.write(f"ai_model={cfg['model']}\n")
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
