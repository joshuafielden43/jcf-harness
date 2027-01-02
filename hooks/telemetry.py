#!/usr/bin/env python3
"""Cross-harness telemetry store and Discord outbox for Claude Code, Codex, and Antigravity.

Hot path (<2ms, zero network I/O):
  - `daily_rollups`: 1 atomic upsert per hook call tracking call volume & hook latency.
  - `hook_events`: 1 row per non-trivial intervention (`deny`, `ask` + user click outcome,
    `pin`, `rollback`, `stop_block`, `slow_hook`, `internal_error`).

Out-of-band Discord outbox (`drain_discord_outbox`):
  - Replicates `notify-held-runs.js` settlement semantics: strict `discord.com` HTTPS
    validation, `?wait=true`, `allowed_mentions: {parse: []}`, scrubbed JSON attachment,
    `429 retry_after` floor (>=600s), `5xx` / timeout / missing snowflake -> `unknown`
    (prevents duplicate attachment spam), and snowflake `provider_receipt` persistence.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import re
import shutil
import socket
import sqlite3
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.parse
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

UTC = timezone.utc

SLOW_HOOK_THRESHOLD_MS = 250.0
DISCORD_ALLOWED_HOSTS = frozenset({"discord.com", "discordapp.com"})

SECRET_TOKEN_RE = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9._~+/=-]{12,}"
    r"|\b(?:sk|ghp|gho|ghu|ghs|ctx7sk|xox[baprs]|AIza)[A-Za-z0-9_-]{12,}"
    r"|\b[A-Fa-f0-9]{32,}\b)",
    re.IGNORECASE,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS daily_rollups (
    day TEXT NOT NULL,
    client TEXT NOT NULL,
    surface TEXT NOT NULL,
    event TEXT NOT NULL,
    total_calls INTEGER NOT NULL DEFAULT 0,
    allow_calls INTEGER NOT NULL DEFAULT 0,
    ask_calls INTEGER NOT NULL DEFAULT 0,
    deny_calls INTEGER NOT NULL DEFAULT 0,
    pin_calls INTEGER NOT NULL DEFAULT 0,
    rollback_calls INTEGER NOT NULL DEFAULT 0,
    stop_blocks INTEGER NOT NULL DEFAULT 0,
    slow_calls INTEGER NOT NULL DEFAULT 0,
    total_ms REAL NOT NULL DEFAULT 0.0,
    max_ms REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (day, client, surface, event)
);

CREATE TABLE IF NOT EXISTS hook_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    client TEXT NOT NULL,
    surface TEXT NOT NULL,
    is_cloud INTEGER NOT NULL DEFAULT 0,
    session_id TEXT NOT NULL,
    repo TEXT NOT NULL,
    is_subagent INTEGER NOT NULL DEFAULT 0,
    event TEXT NOT NULL,
    tool TEXT NOT NULL,
    tool_use_id TEXT NOT NULL DEFAULT '',
    decision TEXT NOT NULL,
    rule_id TEXT NOT NULL,
    target_shape TEXT NOT NULL DEFAULT '',
    repeat_streak INTEGER NOT NULL DEFAULT 1,
    outcome TEXT NOT NULL DEFAULT '',
    duration_ms REAL NOT NULL DEFAULT 0.0,
    outbox_status TEXT NOT NULL DEFAULT 'pending',
    outbox_attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at REAL NOT NULL DEFAULT 0.0,
    provider_receipt TEXT NOT NULL DEFAULT '',
    outbox_reason TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_hook_events_ts
    ON hook_events(ts);
CREATE INDEX IF NOT EXISTS idx_hook_events_ask
    ON hook_events(session_id, tool_use_id, decision);
CREATE INDEX IF NOT EXISTS idx_hook_events_rule
    ON hook_events(rule_id, decision);
CREATE INDEX IF NOT EXISTS idx_hook_events_outbox
    ON hook_events(outbox_status, next_attempt_at);

CREATE TABLE IF NOT EXISTS skill_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    start_ts REAL NOT NULL,
    end_ts REAL NOT NULL,
    wall_seconds REAL NOT NULL DEFAULT 0.0,
    client TEXT NOT NULL,
    surface TEXT NOT NULL,
    is_cloud INTEGER NOT NULL DEFAULT 0,
    session_id TEXT NOT NULL,
    repo TEXT NOT NULL,
    model TEXT NOT NULL DEFAULT '',
    skill_name TEXT NOT NULL,
    skill_sha TEXT NOT NULL DEFAULT '',
    trigger_kind TEXT NOT NULL DEFAULT '',
    chained INTEGER NOT NULL DEFAULT 0,
    skills_loaded TEXT NOT NULL DEFAULT '',
    skill_md_bytes INTEGER NOT NULL DEFAULT 0,
    ref_files_read INTEGER NOT NULL DEFAULT 0,
    actions_total INTEGER NOT NULL DEFAULT 0,
    read_grep_calls INTEGER NOT NULL DEFAULT 0,
    inline_code_calls INTEGER NOT NULL DEFAULT 0,
    whole_file_rewrites INTEGER NOT NULL DEFAULT 0,
    same_file_churn INTEGER NOT NULL DEFAULT 0,
    subagents_spawned INTEGER NOT NULL DEFAULT 0,
    tool_failures INTEGER NOT NULL DEFAULT 0,
    hook_denies INTEGER NOT NULL DEFAULT 0,
    hook_asks INTEGER NOT NULL DEFAULT 0,
    was_interrupted INTEGER NOT NULL DEFAULT 0,
    reinvoked_next_turn INTEGER NOT NULL DEFAULT 0,
    outbox_status TEXT NOT NULL DEFAULT 'pending',
    outbox_attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at REAL NOT NULL DEFAULT 0.0,
    provider_receipt TEXT NOT NULL DEFAULT '',
    outbox_reason TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_skill_runs_ts
    ON skill_runs(end_ts);
CREATE INDEX IF NOT EXISTS idx_skill_runs_name_sha
    ON skill_runs(skill_name, skill_sha);
CREATE INDEX IF NOT EXISTS idx_skill_runs_outbox
    ON skill_runs(outbox_status, next_attempt_at);

CREATE TABLE IF NOT EXISTS tool_failures (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    client TEXT NOT NULL,
    surface TEXT NOT NULL,
    is_cloud INTEGER NOT NULL DEFAULT 0,
    session_id TEXT NOT NULL,
    repo TEXT NOT NULL,
    is_subagent INTEGER NOT NULL DEFAULT 0,
    active_skill TEXT NOT NULL DEFAULT '',
    tool TEXT NOT NULL,
    tool_use_id TEXT NOT NULL DEFAULT '',
    target_shape TEXT NOT NULL DEFAULT '',
    error_head TEXT NOT NULL DEFAULT '',
    is_interrupt INTEGER NOT NULL DEFAULT 0,
    outbox_status TEXT NOT NULL DEFAULT 'pending',
    outbox_attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at REAL NOT NULL DEFAULT 0.0,
    provider_receipt TEXT NOT NULL DEFAULT '',
    outbox_reason TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_tool_failures_ts
    ON tool_failures(ts);
CREATE INDEX IF NOT EXISTS idx_tool_failures_skill
    ON tool_failures(active_skill, tool);
CREATE INDEX IF NOT EXISTS idx_tool_failures_outbox
    ON tool_failures(outbox_status, next_attempt_at);
"""


def scrub_target_shape(raw: str, max_len: int = 140) -> str:
    """Redact tokens/keys and normalize $HOME to `~` before storing any target summary."""
    if not raw:
        return ""
    cleaned = " ".join(raw.split())
    home = str(Path.home())
    if home and home != "/":
        cleaned = cleaned.replace(home, "~")
    cleaned = SECRET_TOKEN_RE.sub("<REDACTED>", cleaned)
    return cleaned[:max_len]


def detect_client_and_surface(
    data: dict[str, Any], argv: list[str] | None = None
) -> tuple[str, str, bool]:
    """Return `(client, surface, is_cloud)` across Claude Code, Codex, and Antigravity."""
    args = argv if argv is not None else sys.argv
    script_str = str(Path(__file__).resolve())

    if (
        "--antigravity" in args
        or os.environ.get("HARNESS_RUNTIME") == "antigravity"
        or "conversationId" in data
        or "toolCall" in data
    ):
        is_cloud = bool(os.environ.get("AGY_REMOTE") or os.environ.get("CLOUD_RUN_JOB"))
        surface = "agy-cloud" if is_cloud else "agy-global"
        return "antigravity", surface, is_cloud

    if (
        "--codex" in args
        or os.environ.get("HARNESS_RUNTIME") == "codex"
        or data.get("tool_name") in ("apply_patch", "spawn_agent")
        or "turn_id" in data
    ):
        is_cloud = bool(
            os.environ.get("CODEX_ENV_CLOUD")
            or os.environ.get("CODEX_CLOUD")
            or os.environ.get("OPENAI_CODEX_CLOUD")
        )
        if is_cloud:
            surface = "codex-cloud"
        elif script_str.startswith("/usr/local/libexec/codex-hooks"):
            surface = "local-managed"
        else:
            surface = "local-user"
        return "codex", surface, is_cloud

    is_cloud = os.environ.get("CLAUDE_CODE_REMOTE") == "true"
    if is_cloud:
        surface = (
            "cloud-plugin" if os.environ.get("CLAUDE_PLUGIN_ROOT") else "cloud-repo"
        )
    elif script_str.startswith("/usr/local/libexec/claude-hooks"):
        surface = "local-managed"
    elif os.environ.get("CLAUDE_PLUGIN_ROOT"):
        surface = "local-plugin"
    elif "/.claude/hooks/" in script_str and str(Path.home()) not in script_str:
        surface = "local-repo"
    else:
        surface = "local-user"
    return "claude", surface, is_cloud


def default_db_path() -> Path:
    override = os.environ.get("HARNESS_TELEMETRY_DB")
    if override:
        return Path(override)
    state_base = Path(
        os.environ.get("XDG_STATE_HOME") or (Path.home() / ".local" / "state")
    )
    preferred = state_base / "claude-harness" / "telemetry.sqlite"
    try:
        preferred.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        return preferred
    except OSError:
        uid = getattr(os, "getuid", lambda: 0)()
        fallback = (
            Path(tempfile.gettempdir()) / f"claude-harness-{uid}" / "telemetry.sqlite"
        )
        fallback.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        return fallback


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    target = db_path or default_db_path()
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    con = sqlite3.connect(str(target), timeout=2.0)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.execute("PRAGMA busy_timeout=1500")
    con.executescript(SCHEMA_SQL)
    return con


def record_event(
    *,
    client: str,
    surface: str,
    is_cloud: bool,
    session_id: str,
    repo: str,
    is_subagent: bool,
    event: str,
    tool: str,
    tool_use_id: str,
    decision: str,
    rule_id: str,
    target_shape: str = "",
    repeat_streak: int = 1,
    duration_ms: float = 0.0,
    db_path: Path | None = None,
) -> None:
    """Persist rollup counter + any non-allow or slow-hook event on the local hot path (<2ms)."""
    try:
        now = time.time()
        day = datetime.fromtimestamp(now, tz=UTC).strftime("%Y-%m-%d")
        is_slow = duration_ms >= SLOW_HOOK_THRESHOLD_MS and rule_id != "ci_watch"
        allow_inc = 1 if decision == "allow" else 0
        ask_inc = 1 if decision == "ask" else 0
        deny_inc = 1 if decision == "deny" else 0
        pin_inc = 1 if decision == "pin" else 0
        rollback_inc = 1 if decision == "rollback" else 0
        stop_inc = 1 if decision == "stop_block" else 0
        slow_inc = 1 if is_slow else 0

        scrubbed_target = scrub_target_shape(target_shape)
        con = _connect(db_path)
        try:
            with con:
                con.execute(
                    """
                    INSERT INTO daily_rollups (
                        day, client, surface, event, total_calls, allow_calls,
                        ask_calls, deny_calls, pin_calls, rollback_calls,
                        stop_blocks, slow_calls, total_ms, max_ms
                    ) VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(day, client, surface, event) DO UPDATE SET
                        total_calls = total_calls + 1,
                        allow_calls = allow_calls + excluded.allow_calls,
                        ask_calls = ask_calls + excluded.ask_calls,
                        deny_calls = deny_calls + excluded.deny_calls,
                        pin_calls = pin_calls + excluded.pin_calls,
                        rollback_calls = rollback_calls + excluded.rollback_calls,
                        stop_blocks = stop_blocks + excluded.stop_blocks,
                        slow_calls = slow_calls + excluded.slow_calls,
                        total_ms = total_ms + excluded.total_ms,
                        max_ms = MAX(max_ms, excluded.max_ms)
                    """,
                    (
                        day,
                        client,
                        surface,
                        event,
                        allow_inc,
                        ask_inc,
                        deny_inc,
                        pin_inc,
                        rollback_inc,
                        stop_inc,
                        slow_inc,
                        round(duration_ms, 3),
                        round(duration_ms, 3),
                    ),
                )

                log_decision = decision
                log_rule = rule_id
                if decision == "allow" and is_slow:
                    log_decision = "slow_hook"
                    log_rule = "slow_hook"

                if log_decision != "allow":
                    outcome = "pending" if log_decision == "ask" else ""
                    con.execute(
                        """
                        INSERT INTO hook_events (
                            ts, client, surface, is_cloud, session_id, repo,
                            is_subagent, event, tool, tool_use_id, decision,
                            rule_id, target_shape, repeat_streak, outcome, duration_ms
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            now,
                            client,
                            surface,
                            int(is_cloud),
                            session_id[:64],
                            repo[:80],
                            int(is_subagent),
                            event,
                            tool[:48],
                            tool_use_id[:80],
                            log_decision,
                            log_rule[:64],
                            scrubbed_target,
                            max(1, int(repeat_streak)),
                            outcome,
                            round(duration_ms, 2),
                        ),
                    )
        finally:
            con.close()
    except Exception:  # noqa: BLE001
        return


def record_skill_run(
    *,
    start_ts: float,
    end_ts: float,
    client: str,
    surface: str,
    is_cloud: bool,
    session_id: str,
    repo: str,
    model: str,
    skill_name: str,
    skill_sha: str,
    trigger_kind: str,
    skills_loaded: list[str],
    skill_md_bytes: int,
    ref_files_read: int,
    actions_total: int,
    read_grep_calls: int,
    inline_code_calls: int,
    whole_file_rewrites: int,
    same_file_churn: int,
    subagents_spawned: int,
    tool_failures: int,
    hook_denies: int,
    hook_asks: int,
    was_interrupted: bool,
    db_path: Path | None = None,
) -> int | None:
    """Persist one turn-scoped skill execution summary for Skill Loop profiling. Never raises."""
    if not skill_name:
        return None
    try:
        wall = round(max(0.0, end_ts - start_ts), 2)
        unique_loaded = list(dict.fromkeys(s for s in skills_loaded if s))
        chained = 1 if len(unique_loaded) > 1 else 0
        con = _connect(db_path)
        try:
            with con:
                cur = con.execute(
                    """
                    INSERT INTO skill_runs (
                        start_ts, end_ts, wall_seconds, client, surface, is_cloud,
                        session_id, repo, model, skill_name, skill_sha, trigger_kind,
                        chained, skills_loaded, skill_md_bytes, ref_files_read,
                        actions_total, read_grep_calls, inline_code_calls,
                        whole_file_rewrites, same_file_churn, subagents_spawned,
                        tool_failures, hook_denies, hook_asks, was_interrupted
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        start_ts,
                        end_ts,
                        wall,
                        client,
                        surface,
                        int(is_cloud),
                        session_id[:64],
                        repo[:80],
                        model[:64],
                        skill_name[:64],
                        skill_sha[:16],
                        trigger_kind[:24],
                        chained,
                        ",".join(unique_loaded)[:200],
                        int(skill_md_bytes),
                        int(ref_files_read),
                        int(actions_total),
                        int(read_grep_calls),
                        int(inline_code_calls),
                        int(whole_file_rewrites),
                        int(same_file_churn),
                        int(subagents_spawned),
                        int(tool_failures),
                        int(hook_denies),
                        int(hook_asks),
                        int(was_interrupted),
                    ),
                )
                return int(cur.lastrowid) if cur.lastrowid is not None else None
        finally:
            con.close()
    except Exception:  # noqa: BLE001
        return None


def mark_skill_reinvoked(run_id: int | None, *, db_path: Path | None = None) -> None:
    """Flag the immediately preceding skill run when the user re-invokes the same skill next turn."""
    if not run_id:
        return
    try:
        con = _connect(db_path)
        try:
            with con:
                con.execute(
                    "UPDATE skill_runs SET reinvoked_next_turn = 1 WHERE id = ?",
                    (int(run_id),),
                )
        finally:
            con.close()
    except Exception:  # noqa: BLE001
        return


def record_tool_failure(
    *,
    client: str,
    surface: str,
    is_cloud: bool,
    session_id: str,
    repo: str,
    is_subagent: bool,
    active_skill: str,
    tool: str,
    tool_use_id: str,
    target_shape: str,
    error_head: str,
    is_interrupt: bool = False,
    db_path: Path | None = None,
) -> None:
    """Persist one redacted non-zero tool/CLI failure for downstream error triage. Never raises."""
    try:
        con = _connect(db_path)
        try:
            with con:
                con.execute(
                    """
                    INSERT INTO tool_failures (
                        ts, client, surface, is_cloud, session_id, repo,
                        is_subagent, active_skill, tool, tool_use_id,
                        target_shape, error_head, is_interrupt
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        time.time(),
                        client,
                        surface,
                        int(is_cloud),
                        session_id[:64],
                        repo[:80],
                        int(is_subagent),
                        active_skill[:64],
                        tool[:48],
                        tool_use_id[:80],
                        scrub_target_shape(target_shape, max_len=140),
                        scrub_target_shape(error_head, max_len=160),
                        int(is_interrupt),
                    ),
                )
        finally:
            con.close()
    except Exception:  # noqa: BLE001
        return


def resolve_ask_outcome(
    session_id: str,
    tool_use_id: str,
    outcome: str,
    *,
    db_path: Path | None = None,
) -> None:
    """Resolve a pending `PreToolUse` ask into `user_allowed` or `user_denied`. Never raises."""
    if not tool_use_id:
        return
    try:
        con = _connect(db_path)
        try:
            with con:
                con.execute(
                    """
                    UPDATE hook_events
                       SET outcome = ?
                     WHERE id = (
                         SELECT id FROM hook_events
                          WHERE session_id = ?
                            AND tool_use_id = ?
                            AND decision = 'ask'
                          ORDER BY id DESC
                          LIMIT 1
                     )
                    """,
                    (outcome, session_id[:64], tool_use_id[:80]),
                )
        finally:
            con.close()
    except Exception:  # noqa: BLE001
        return


def resolve_named_secret(secret_name: str) -> str | None:
    """Fetch a named secret from env or `secret-get` without leaking values."""
    env_val = os.environ.get(secret_name)
    if env_val and env_val.strip():
        return env_val.strip()
    sg_cand = Path.home() / ".local" / "bin" / "secret-get"
    sg_bin = str(sg_cand) if sg_cand.is_file() else shutil.which("secret-get")
    if sg_bin:
        chk = subprocess.run(
            [sg_bin, "--check", secret_name],
            capture_output=True,
            text=True,
            check=False,
            timeout=3.0,
        )
        if chk.returncode == 0:
            val = subprocess.run(
                [sg_bin, secret_name],
                capture_output=True,
                text=True,
                check=False,
                timeout=3.0,
            )
            if val.returncode == 0 and val.stdout.strip():
                return val.stdout.strip()
    return None


def resolve_discord_webhook(explicit_url: str | None = None) -> str | None:
    """Fetch `DISCORD_HARNESS_WEBHOOK` from arg, env, or `secret-get` without leaking secrets."""
    if explicit_url and explicit_url.strip():
        return explicit_url.strip()
    return resolve_named_secret("DISCORD_HARNESS_WEBHOOK")


def _encode_discord_multipart(
    payload: dict[str, Any], attachment_bytes: bytes, filename: str
) -> tuple[bytes, str]:
    boundary = f"----HarnessOutbox{uuid.uuid4().hex}"
    parts: list[bytes] = []
    parts.append(f"--{boundary}\r\n".encode())
    parts.append(
        b'Content-Disposition: form-data; name="payload_json"\r\n'
        b"Content-Type: application/json\r\n\r\n"
    )
    parts.append(json.dumps(payload).encode("utf-8") + b"\r\n")
    parts.append(f"--{boundary}\r\n".encode())
    parts.append(
        f'Content-Disposition: form-data; name="files[0]"; filename="{filename}"\r\n'
        f"Content-Type: application/json\r\n\r\n".encode()
    )
    parts.append(attachment_bytes + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _default_discord_sender(
    url_str: str, body: bytes, content_type: str, timeout: float
) -> tuple[int, str]:
    parsed = urllib.parse.urlsplit(url_str)
    # nosemgrep: python.lang.security.audit.httpsconnection-detected.httpsconnection-detected
    conn = http.client.HTTPSConnection(
        parsed.hostname or "",
        parsed.port,
        timeout=timeout,
        context=ssl.create_default_context(),
    )
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    try:
        conn.request(
            "POST",
            path,
            body=body,
            headers={"Content-Type": content_type, "User-Agent": "jcf-harness/1.0"},
        )
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8", errors="replace")
    finally:
        conn.close()


def post_discord_notice(
    payload: dict[str, Any],
    attachment_bytes: bytes,
    filename: str,
    webhook_url: str,
    *,
    timeout: float = 10.0,
    sender: Callable[[str, bytes, str, float], tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Post one batch notice to Discord using `notify-held-runs.js` settlement semantics."""
    parsed = urllib.parse.urlsplit(webhook_url.strip())
    if (
        parsed.scheme != "https"
        or parsed.hostname not in DISCORD_ALLOWED_HOSTS
        or not parsed.path.startswith("/api/webhooks/")
    ):
        raise ValueError("unexpected Discord webhook target")

    q = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
    q["wait"] = ["true"]
    wait_query = urllib.parse.urlencode(q, doseq=True)
    full_url = urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, wait_query, "")
    )

    safe_payload = {
        **payload,
        "allowed_mentions": {"parse": []},
    }
    raw_body, ctype = _encode_discord_multipart(
        safe_payload, attachment_bytes, filename
    )
    send_fn = sender or _default_discord_sender

    try:
        status_code, resp_text = send_fn(full_url, raw_body, ctype, timeout)
    except OSError:
        return {"status": "unknown", "reason": "ambiguous_transport_failure"}

    try:
        resp_json = json.loads(resp_text) if resp_text else {}
    except ValueError:
        resp_json = {}

    if status_code == 429:
        retry_raw = float(resp_json.get("retry_after") or 600.0)
        return {
            "status": "retry",
            "reason": "rate_limited",
            "retry_seconds": max(600, math.ceil(retry_raw)),
            "http_status": status_code,
        }
    if status_code >= 500:
        return {
            "status": "unknown",
            "reason": "ambiguous_provider_failure",
            "http_status": status_code,
        }
    if status_code < 200 or status_code >= 300:
        return {
            "status": "failed",
            "reason": "provider_rejected",
            "http_status": status_code,
        }

    msg_id = str(resp_json.get("id") or "")
    if not msg_id.isdigit():
        return {
            "status": "unknown",
            "reason": "missing_provider_receipt",
            "http_status": status_code,
        }
    return {
        "status": "delivered",
        "provider_receipt": msg_id,
        "http_status": status_code,
    }


def drain_http_outbox(
    endpoint_url: str | None = None,
    bearer_token: str | None = None,
    *,
    db_path: Path | None = None,
    max_rows: int = 200,
    timeout: float = 8.0,
    sender: Callable[[str, bytes, dict[str, str], float], tuple[int, str]]
    | None = None,
) -> dict[str, Any]:
    """Drain queued local events to n8n webhook with idempotent UIDs and offline circuit-breaker retry."""
    url = (endpoint_url or os.environ.get("HARNESS_TELEMETRY_URL") or "").strip()
    if not url:
        return {"status": "skipped", "reason": "HARNESS_TELEMETRY_URL not configured"}
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"https", "http"} or not parsed.hostname:
        raise ValueError(f"Invalid telemetry ingest URL: {url!r}")

    tok = (bearer_token or os.environ.get("HARNESS_TELEMETRY_TOKEN") or "").strip()
    if not tok:
        tok = resolve_named_secret("HARNESS_TELEMETRY_TOKEN") or ""

    host_id = socket.gethostname().split(".")[0] or "local"
    now = time.time()
    cutoff_day = datetime.fromtimestamp(now - 7 * 86400, tz=UTC).strftime("%Y-%m-%d")
    con = _connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        rows = [
            dict(r)
            for r in con.execute(
                """
                SELECT id, ts, client, surface, is_cloud, session_id, repo,
                       is_subagent, event, tool, decision, rule_id,
                       target_shape, repeat_streak, outcome, duration_ms,
                       outbox_attempts
                  FROM hook_events
                 WHERE outbox_status IN ('pending', 'retry')
                   AND next_attempt_at <= ?
                   AND NOT (decision = 'ask' AND outcome = 'pending' AND ts > ?)
                 ORDER BY id ASC
                 LIMIT ?
                """,
                (now, now - 30.0, max(1, max_rows)),
            ).fetchall()
        ]
        if not rows:
            return {"status": "noop", "shipped": 0}

        rollups = [
            dict(r)
            for r in con.execute(
                """
                SELECT day, client, surface, event, total_calls, allow_calls,
                       ask_calls, deny_calls, pin_calls, rollback_calls,
                       stop_blocks, slow_calls, total_ms, max_ms
                  FROM daily_rollups
                 WHERE day >= ?
                 ORDER BY day DESC, client ASC
                """,
                (cutoff_day,),
            ).fetchall()
        ]

        for r in rows:
            raw_uid = f"{host_id}:{r['client']}:{r['session_id']}:{r['id']}:{r['ts']}"
            r["event_uid"] = hashlib.sha256(raw_uid.encode("utf-8")).hexdigest()[:32]
            r["host"] = host_id

        ids = [int(r["id"]) for r in rows]
        max_prev_attempts = max(int(r["outbox_attempts"] or 0) for r in rows)
        body = json.dumps(
            {
                "schema": "harness.telemetry-batch.v1",
                "host": host_id,
                "generated_at": now,
                "rollups": rollups,
                "events": rows,
            }
        ).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "jcf-harness/1.0",
        }
        if tok:
            headers["Authorization"] = f"Bearer {tok}"

        def _default_http_send(
            u: str, b: bytes, h: dict[str, str], t: float
        ) -> tuple[int, str]:
            p = urllib.parse.urlsplit(u)
            cls = (
                http.client.HTTPSConnection
                if p.scheme == "https"
                else http.client.HTTPConnection
            )
            c = cls(p.hostname or "", p.port, timeout=t)
            req_path = f"{p.path or '/'}?{p.query}" if p.query else (p.path or "/")
            try:
                c.request("POST", req_path, body=b, headers=h)
                r = c.getresponse()
                return r.status, r.read().decode("utf-8", errors="replace")
            finally:
                c.close()

        send_fn = sender or _default_http_send
        try:
            code, resp_txt = send_fn(url, body, headers, timeout)
        except OSError:
            code, resp_txt = 0, ""

        if 200 <= code < 300:
            try:
                rj = json.loads(resp_txt) if resp_txt else {}
            except ValueError:
                rj = {}
            receipt = str(rj.get("receipt") or rj.get("id") or f"http-{code}")
            with con:
                con.executemany(
                    """
                    UPDATE hook_events
                       SET outbox_status = 'delivered',
                           outbox_attempts = outbox_attempts + 1,
                           provider_receipt = ?,
                           outbox_reason = ''
                     WHERE id = ?
                    """,
                    [(receipt, row_id) for row_id in ids],
                )
            return {
                "status": "delivered",
                "shipped": len(ids),
                "provider_receipt": receipt,
            }

        # Circuit-breaker fallback: offline / timeout (0), 429, or 5xx stays queued in local SQLite
        # with capped exponential backoff (60s -> 120s -> ... -> 1800s) and drains cleanly when n8n returns.
        if code == 0 or code == 429 or code >= 500:
            backoff = float(min(1800, 60 * (2 ** min(max_prev_attempts, 5))))
            reason = "offline_or_timeout" if code == 0 else f"transient_http_{code}"
            with con:
                con.executemany(
                    """
                    UPDATE hook_events
                       SET outbox_status = 'retry',
                           outbox_attempts = outbox_attempts + 1,
                           next_attempt_at = ?,
                           outbox_reason = ?
                     WHERE id = ?
                    """,
                    [(now + backoff, reason, row_id) for row_id in ids],
                )
            return {
                "status": "circuit_open",
                "shipped": 0,
                "queued": len(ids),
                "retry_in_seconds": int(backoff),
                "http_status": code,
            }

        new_status = "failed" if (max_prev_attempts + 1) >= 3 else "retry"
        with con:
            con.executemany(
                """
                UPDATE hook_events
                   SET outbox_status = ?,
                       outbox_attempts = outbox_attempts + 1,
                       next_attempt_at = ?,
                       outbox_reason = ?
                 WHERE id = ?
                """,
                [(new_status, now + 300.0, f"http_{code}", row_id) for row_id in ids],
            )
        return {"status": new_status, "shipped": 0, "http_status": code}
    finally:
        con.close()


def drain_discord_outbox(
    webhook_url: str | None = None,
    *,
    db_path: Path | None = None,
    max_rows: int = 100,
    timeout: float = 10.0,
    sender: Callable[[str, bytes, str, float], tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Drain settled unnotified `hook_events` in one batched Discord message + JSON attachment."""
    resolved_wh = resolve_discord_webhook(webhook_url)
    if not resolved_wh:
        return {"status": "skipped", "reason": "DISCORD_HARNESS_WEBHOOK not configured"}

    now = time.time()
    con = _connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        rows = [
            dict(r)
            for r in con.execute(
                """
                SELECT id, ts, client, surface, is_cloud, session_id, repo,
                       is_subagent, event, tool, decision, rule_id,
                       target_shape, repeat_streak, outcome, duration_ms,
                       outbox_attempts
                  FROM hook_events
                 WHERE outbox_status IN ('pending', 'retry')
                   AND outbox_attempts < 3
                   AND next_attempt_at <= ?
                   AND ts > ?
                   AND NOT (decision = 'ask' AND outcome = 'pending' AND ts > ?)
                 ORDER BY id ASC
                 LIMIT ?
                """,
                (now, now - 86400, now - 30.0, max(1, max_rows)),
            ).fetchall()
        ]
        if not rows:
            return {"status": "noop", "shipped": 0}

        ids = [int(r["id"]) for r in rows]
        by_decision: dict[str, int] = {}
        by_rule: dict[str, int] = {}
        clients: set[str] = set()
        repos: set[str] = set()
        for r in rows:
            clients.add(str(r["client"]))
            repos.add(str(r["repo"]))
            dec = str(r["decision"])
            by_decision[dec] = by_decision.get(dec, 0) + 1
            key = f"{dec}:{r['rule_id']}"
            by_rule[key] = by_rule.get(key, 0) + 1

        top_rules = ", ".join(
            f"`{k}` x{v}" for k, v in sorted(by_rule.items(), key=lambda kv: -kv[1])[:6]
        )
        dec_summary = ", ".join(f"{k}={v}" for k, v in sorted(by_decision.items()))
        stamp = datetime.fromtimestamp(now, tz=UTC).strftime("%Y%m%dT%H%M%SZ")
        filename = f"harness-telemetry-{stamp}-{ids[0]}-{ids[-1]}.json"
        content_lines = [
            f"**Harness Telemetry Digest** ({len(rows)} events | clients: {', '.join(sorted(clients))} | repos: {', '.join(sorted(repos)[:5])})",
            f"Counts: {dec_summary}",
            f"Top rules: {top_rules}",
        ]
        payload = {
            "username": "Harness Guard 🛡️",
            "content": "\n".join(content_lines)[:1900],
        }
        attachment = json.dumps(
            {
                "schema": "harness.telemetry-batch.v1",
                "generated_at": now,
                "events": rows,
            },
            indent=2,
        ).encode("utf-8")

        result = post_discord_notice(
            payload,
            attachment,
            filename,
            resolved_wh,
            timeout=timeout,
            sender=sender,
        )

        st = result["status"]
        if st == "delivered":
            with con:
                con.executemany(
                    """
                    UPDATE hook_events
                       SET outbox_status = 'delivered',
                           outbox_attempts = outbox_attempts + 1,
                           provider_receipt = ?,
                           outbox_reason = ''
                     WHERE id = ?
                    """,
                    [(result["provider_receipt"], row_id) for row_id in ids],
                )
        elif st == "retry":
            next_ts = now + float(result.get("retry_seconds") or 600)
            with con:
                con.executemany(
                    """
                    UPDATE hook_events
                       SET outbox_status = 'retry',
                           outbox_attempts = outbox_attempts + 1,
                           next_attempt_at = ?,
                           outbox_reason = ?
                     WHERE id = ?
                    """,
                    [
                        (next_ts, str(result.get("reason") or "retry"), row_id)
                        for row_id in ids
                    ],
                )
        else:
            # 'unknown' or 'failed': do NOT auto-retry ambiguous transport/5xx outcomes
            with con:
                con.executemany(
                    """
                    UPDATE hook_events
                       SET outbox_status = ?,
                           outbox_attempts = outbox_attempts + 1,
                           outbox_reason = ?
                     WHERE id = ?
                    """,
                    [(st, str(result.get("reason") or st), row_id) for row_id in ids],
                )
        return {
            **result,
            "shipped": len(ids) if st == "delivered" else 0,
            "batch_size": len(ids),
        }
    finally:
        con.close()


def query_stats(
    *,
    days: int = 7,
    client: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    target = db_path or default_db_path()
    if not target.is_file():
        return {
            "db_path": str(target),
            "days": days,
            "traffic": [],
            "ask_rules": [],
            "deny_rules": [],
            "saves": [],
            "skill_runs": [],
            "tool_failures": [],
            "recent_failures": [],
            "outbox": {},
            "recent": [],
        }

    cutoff_ts = time.time() - (max(1, days) * 86400)
    cutoff_day = datetime.fromtimestamp(cutoff_ts, tz=UTC).strftime("%Y-%m-%d")

    con = _connect(target)
    con.row_factory = sqlite3.Row
    try:
        day_params: tuple[Any, ...] = (cutoff_day, client, client)
        ts_params: tuple[Any, ...] = (cutoff_ts, client, client)

        traffic = [
            dict(r)
            for r in con.execute(
                """
                SELECT client,
                       surface,
                       SUM(total_calls) AS total_calls,
                       SUM(allow_calls) AS allow_calls,
                       SUM(ask_calls) AS ask_calls,
                       SUM(deny_calls) AS deny_calls,
                       SUM(pin_calls) AS pin_calls,
                       SUM(rollback_calls) AS rollback_calls,
                       SUM(stop_blocks) AS stop_blocks,
                       SUM(slow_calls) AS slow_calls,
                       ROUND(SUM(total_ms) / MAX(1, SUM(total_calls)), 2) AS avg_ms,
                       ROUND(MAX(max_ms), 2) AS max_ms
                  FROM daily_rollups
                 WHERE day >= ? AND (? IS NULL OR client = ?)
                 GROUP BY client, surface
                 ORDER BY total_calls DESC
                """,
                day_params,
            ).fetchall()
        ]

        ask_rules = [
            dict(r)
            for r in con.execute(
                """
                SELECT rule_id,
                       COUNT(*) AS asks,
                       SUM(CASE WHEN outcome = 'user_allowed' THEN 1 ELSE 0 END) AS allowed,
                       SUM(CASE WHEN outcome = 'user_denied' THEN 1 ELSE 0 END) AS denied,
                       SUM(CASE WHEN outcome = 'pending' OR outcome = '' THEN 1 ELSE 0 END) AS pending,
                       ROUND(
                           100.0 * SUM(CASE WHEN outcome = 'user_allowed' THEN 1 ELSE 0 END)
                           / MAX(1, SUM(CASE WHEN outcome IN ('user_allowed', 'user_denied') THEN 1 ELSE 0 END)),
                           1
                       ) AS allow_pct
                  FROM hook_events
                 WHERE ts >= ? AND decision = 'ask' AND (? IS NULL OR client = ?)
                 GROUP BY rule_id
                 ORDER BY asks DESC
                """,
                ts_params,
            ).fetchall()
        ]

        deny_rules = [
            dict(r)
            for r in con.execute(
                """
                SELECT rule_id,
                       COUNT(*) AS denies,
                       MAX(repeat_streak) AS max_streak,
                       SUM(is_subagent) AS subagent_denies
                  FROM hook_events
                 WHERE ts >= ? AND decision = 'deny' AND (? IS NULL OR client = ?)
                 GROUP BY rule_id
                 ORDER BY denies DESC
                """,
                ts_params,
            ).fetchall()
        ]

        saves = [
            dict(r)
            for r in con.execute(
                """
                SELECT decision,
                       rule_id,
                       COUNT(*) AS count
                  FROM hook_events
                 WHERE ts >= ?
                   AND decision IN ('pin', 'rollback', 'stop_block', 'notice', 'internal_error', 'slow_hook')
                   AND (? IS NULL OR client = ?)
                 GROUP BY decision, rule_id
                 ORDER BY count DESC
                """,
                ts_params,
            ).fetchall()
        ]

        outbox = {
            str(r["outbox_status"]): int(r["cnt"])
            for r in con.execute(
                """
                SELECT outbox_status, COUNT(*) AS cnt
                  FROM hook_events
                 WHERE ts >= ? AND (? IS NULL OR client = ?)
                 GROUP BY outbox_status
                """,
                ts_params,
            ).fetchall()
        }

        skill_summary = [
            dict(r)
            for r in con.execute(
                """
                SELECT skill_name,
                       skill_sha,
                       COUNT(*) AS runs,
                       ROUND(AVG(wall_seconds), 1) AS avg_sec,
                       ROUND(AVG(actions_total), 1) AS avg_actions,
                       SUM(inline_code_calls) AS inline_code,
                       SUM(whole_file_rewrites) AS rewrites,
                       MAX(same_file_churn) AS max_churn,
                       SUM(subagents_spawned) AS subagents,
                       SUM(tool_failures) AS failures,
                       SUM(hook_denies) AS denies,
                       SUM(reinvoked_next_turn) AS reinvoked
                  FROM skill_runs
                 WHERE end_ts >= ? AND (? IS NULL OR client = ?)
                 GROUP BY skill_name, skill_sha
                 ORDER BY runs DESC, avg_actions DESC
                """,
                ts_params,
            ).fetchall()
        ]

        failure_summary = [
            dict(r)
            for r in con.execute(
                """
                SELECT COALESCE(NULLIF(active_skill, ''), '(none)') AS skill,
                       tool,
                       COUNT(*) AS count,
                       SUM(is_interrupt) AS interrupts
                  FROM tool_failures
                 WHERE ts >= ? AND (? IS NULL OR client = ?)
                 GROUP BY skill, tool
                 ORDER BY count DESC
                 LIMIT 12
                """,
                ts_params,
            ).fetchall()
        ]

        recent_failures = [
            dict(r)
            for r in con.execute(
                """
                SELECT datetime(ts, 'unixepoch', 'localtime') AS local_time,
                       client,
                       repo,
                       active_skill,
                       tool,
                       target_shape,
                       error_head
                  FROM tool_failures
                 WHERE ts >= ? AND (? IS NULL OR client = ?)
                 ORDER BY id DESC
                 LIMIT 8
                """,
                ts_params,
            ).fetchall()
        ]

        recent = [
            dict(r)
            for r in con.execute(
                """
                SELECT datetime(ts, 'unixepoch', 'localtime') AS local_time,
                       client,
                       surface,
                       repo,
                       tool,
                       decision,
                       rule_id,
                       outcome,
                       repeat_streak,
                       target_shape,
                       duration_ms,
                       outbox_status
                  FROM hook_events
                 WHERE ts >= ? AND (? IS NULL OR client = ?)
                 ORDER BY id DESC
                 LIMIT 15
                """,
                ts_params,
            ).fetchall()
        ]
    finally:
        con.close()

    return {
        "db_path": str(target),
        "days": days,
        "traffic": traffic,
        "ask_rules": ask_rules,
        "deny_rules": deny_rules,
        "saves": saves,
        "skill_runs": skill_summary,
        "tool_failures": failure_summary,
        "recent_failures": recent_failures,
        "outbox": outbox,
        "recent": recent,
    }


def format_stats_report(stats: dict[str, Any]) -> str:
    lines = [
        f"Harness Telemetry ({stats['days']}d window) — {stats['db_path']}",
        "=" * 78,
    ]
    traffic = stats.get("traffic") or []
    if not traffic:
        lines.append("No hook telemetry recorded yet.")
        return "\n".join(lines)

    lines.append("\n1. Traffic & Hook Latency by Client / Surface")
    lines.append(
        f"  {'client':<12} {'surface':<14} {'calls':>7} {'allow':>7} {'ask':>5} "
        f"{'deny':>5} {'pin':>4} {'roll':>4} {'stop':>4} {'avg_ms':>7} {'max_ms':>7}"
    )
    for r in traffic:
        lines.append(
            f"  {r['client']:<12} {r['surface']:<14} {r['total_calls']:>7} "
            f"{r['allow_calls']:>7} {r['ask_calls']:>5} {r['deny_calls']:>5} "
            f"{r['pin_calls']:>4} {r['rollback_calls']:>4} {r['stop_blocks']:>4} "
            f"{r['avg_ms']:>7.2f} {r['max_ms']:>7.2f}"
        )

    asks = stats.get("ask_rules") or []
    lines.append("\n2. Nag / False-Positive Radar (PreToolUse 'ask' outcomes)")
    if not asks:
        lines.append("  (none)")
    else:
        for r in asks:
            resolved = (r["allowed"] or 0) + (r["denied"] or 0)
            flag = (
                "  <-- NOISY (>85% allowed)"
                if resolved >= 3 and (r["allow_pct"] or 0) >= 85.0
                else ""
            )
            pct = f"{r['allow_pct']:.1f}%" if resolved else "n/a"
            lines.append(
                f"  {r['rule_id']:<32} asks={r['asks']:<4} "
                f"allowed={r['allowed']:<4} denied={r['denied']:<4} "
                f"allow_rate={pct}{flag}"
            )

    denies = stats.get("deny_rules") or []
    lines.append("\n3. Guardrail Blocks & Head-Butting Streaks (PreToolUse 'deny')")
    if not denies:
        lines.append("  (none)")
    else:
        for r in denies:
            loop_flag = (
                f"  <-- LOOPING (x{r['max_streak']})"
                if (r["max_streak"] or 1) >= 3
                else ""
            )
            lines.append(
                f"  {r['rule_id']:<32} denies={r['denies']:<4} "
                f"max_streak={r['max_streak']:<3} subagent={r['subagent_denies']}{loop_flag}"
            )

    saves = stats.get("saves") or []
    lines.append("\n4. Subagent Pins, Rollbacks, Stop Blocks & Slow Hooks")
    if not saves:
        lines.append("  (none)")
    else:
        for r in saves:
            lines.append(f"  {r['decision']:<14} {r['rule_id']:<30} count={r['count']}")

    sruns = stats.get("skill_runs") or []
    lines.append("\n5. Skill Loop Profiler (turn-scoped waste & outcomes)")
    if not sruns:
        lines.append("  (none)")
    else:
        lines.append(
            f"  {'skill':<22} {'sha':<12} {'runs':>4} {'sec':>6} {'act':>5} "
            f"{'py-c':>4} {'rewr':>4} {'chrn':>4} {'sub':>3} {'fail':>4} {'deny':>4} {'reinv':>5}"
        )
        for r in sruns[:15]:
            lines.append(
                f"  {r['skill_name'][:22]:<22} {(r['skill_sha'] or '-')[:12]:<12} "
                f"{r['runs']:>4} {r['avg_sec']:>6.1f} {r['avg_actions']:>5.1f} "
                f"{r['inline_code']:>4} {r['rewrites']:>4} {r['max_churn']:>4} "
                f"{r['subagents']:>3} {r['failures']:>4} {r['denies']:>4} {r['reinvoked']:>5}"
            )

    tfails = stats.get("tool_failures") or []
    lines.append("\n6. Tool & Skill CLI Failures")
    if not tfails:
        lines.append("  (none)")
    else:
        for r in tfails[:10]:
            lines.append(
                f"  skill={r['skill']:<20} tool={r['tool']:<14} "
                f"failures={r['count']:<4} interrupts={r['interrupts']}"
            )
        for rf in (stats.get("recent_failures") or [])[:5]:
            sk = f"[{rf['active_skill']}] " if rf["active_skill"] else ""
            lines.append(
                f"    {rf['local_time']}  {rf['client']}/{rf['repo']}  {sk}{rf['tool']}  {rf['error_head']}"
            )

    outbox = stats.get("outbox") or {}
    if outbox:
        ob_str = ", ".join(f"{k}={v}" for k, v in sorted(outbox.items()))
        lines.append(f"\n7. Outbox State: {ob_str}")

    recent = stats.get("recent") or []
    if recent:
        lines.append("\n8. Most Recent Interventions")
        for r in recent[:10]:
            out_tag = f" [{r['outcome']}]" if r["outcome"] else ""
            streak_tag = (
                f" (x{r['repeat_streak']})" if (r["repeat_streak"] or 1) > 1 else ""
            )
            lines.append(
                f"  {r['local_time']}  {r['client']}/{r['repo']}  "
                f"{r['decision']}{out_tag}  {r['rule_id']}{streak_tag}  "
                f"{r['tool']}  {r['target_shape']}"
            )

    return "\n".join(lines)
