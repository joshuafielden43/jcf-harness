#!/usr/bin/env python3

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import acceptance_guard  # noqa: E402
import command_effects  # noqa: E402

COMPATIBILITY_MARKER = "JCF_MANAGED_INDEX_V1"

CODEX_ORCHESTRATION = frozenset({"list_agent_models", "list_agents"}) | frozenset(
    "collaboration" + action
    for action in ("spawn_agent", "list_agents", "send_message", "followup_task",
                   "interrupt_agent", "wait_agent")
)

FILE_EDIT_TOOLS = frozenset(
    {"Edit", "Write", "MultiEdit", "NotebookEdit", "apply_patch"}
)
READ_UI_TOOLS = frozenset(
    {
        "Read",
        "Glob",
        "Grep",
        "LS",
        "LSP",
        "ToolSearch",
        "TodoWrite",
        "TaskCreate",
        "TaskUpdate",
        "TaskList",
        "TaskGet",
        "TaskOutput",
        "TaskStop",
        "AskUserQuestion",
        "EnterPlanMode",
        "ExitPlanMode",
        "EnterWorktree",
        "ExitWorktree",
        "Skill",
        "skillsread",
        "skillslist",
        "Agent",
        "Task",
        "WebSearch",
        "WebFetch",
        "Monitor",
        "SendMessage",
        "CronList",
        "spawn_agent",
        "send_input",
        "wait",
        "close_agent",
        "update_plan",
        "request_user_input",
        "view_image",
        "update_focus",
        "update_steps",
        "manage_task",
        "schedule",
        "ask_question",
        "search_web",
        "search_marketplace",
        "list_plugin_accounts",
        "list_resources",
        "read_resource",
    }
)
MANAGED_SHELL_HOOKS = {
    Path("/usr/local/libexec/claude-hooks"),
    Path("/usr/local/libexec/codex-hooks"),
}

@dataclass(frozen=True)
class Decision:
    kind: str
    reason: str = ""


def _deny(reason: str, antigravity: bool = False) -> dict[str, Any]:
    return _encode_decision(
        Decision("deny", reason), antigravity=antigravity, codex=False
    )


def _encode_decision(
    decision: Decision, *, antigravity: bool, codex: bool
) -> dict[str, Any]:
    if decision.kind == "allow":
        return {}
    effective = "deny" if (decision.kind == "ask" and codex) else decision.kind
    if antigravity:
        return {"decision": effective, "reason": decision.reason}
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": effective,
            "permissionDecisionReason": decision.reason,
        }
    }


def _is_antigravity(data: dict[str, Any]) -> bool:
    return (
        "--antigravity" in sys.argv
        or os.environ.get("HARNESS_RUNTIME") == "antigravity"
        or "conversationId" in data
        or "toolCall" in data
    )


def _is_codex() -> bool:
    return "--codex" in sys.argv or os.environ.get("HARNESS_RUNTIME") == "codex"


def _normalise_antigravity(data: dict[str, Any]) -> dict[str, Any] | None:
    if str(data.get("hookEventName") or data.get("hook_event_name")) != "PreToolUse":
        return None
    tool_call = data.get("toolCall") or {}
    name = str(tool_call.get("name") or "")
    args = tool_call.get("args") if isinstance(tool_call.get("args"), dict) else {}
    workspace = data.get("workspacePaths") or []
    cwd = str(data.get("cwd") or (workspace[0] if workspace else os.getcwd()))
    if name == "run_command":
        tool_name = "Bash"
        tool_input: dict[str, Any] = dict(args)
        tool_input["command"] = str(args.get("CommandLine") or args.get("command") or "")
    elif name in {"edit_file", "replace_file_content", "multi_replace_file_content"}:
        tool_name = "Edit"
        tool_input = {
            "file_path": str(args.get("Path") or args.get("TargetFile") or "")
        }
    elif name in {"write_file", "write_to_file"}:
        tool_name = "Write"
        tool_input = {
            "file_path": str(args.get("Path") or args.get("TargetFile") or ""),
            "content": str(args.get("Content") or args.get("CodeContent") or ""),
        }
    elif name in {
        "read_file",
        "view_file",
        "find_by_name",
        "grep_search",
        "list_dir",
        "view_file_outline",
        "view_code_item",
    }:
        tool_name = "Read"
        tool_input = {"file_path": str(args.get("Path") or "")}
    elif name in {
        "invoke_subagent",
        "define_subagent",
        "manage_subagents",
        "send_message",
        "run_workflow",
        "swarm",
    }:
        tool_name = "Agent"
        tool_input = {"prompt": str(args.get("Prompt") or "")}
    elif name == "call_mcp_tool":
        server = str(args.get("ServerName") or "").strip()
        mcp_tool = str(args.get("ToolName") or "").strip()
        mcp_args = (
            args.get("Arguments") if isinstance(args.get("Arguments"), dict) else {}
        )
        tool_name = (
            f"mcp__{server}__{mcp_tool}" if server and mcp_tool else "mcp____invalid"
        )
        tool_input = dict(mcp_args)
    else:
        tool_name = name
        tool_input = dict(args)
    return {
        "cwd": cwd,
        "workspace_paths": [
            str(p) for p in workspace if isinstance(p, str) and p.strip()
        ]
        if isinstance(workspace, list)
        else [],
        "hook_event_name": "PreToolUse",
        "tool_name": tool_name,
        "tool_input": tool_input,
    }


def _apply_patch_paths(patch: str) -> list[str]:
    paths: list[str] = []
    for line in patch.splitlines():
        match = re.match(r"^\*\*\* (?:Add|Update|Delete) File: (.+)$", line)
        if match:
            paths.append(match.group(1).strip())
        move = re.match(r"^\*\*\* Move to: (.+)$", line)
        if move:
            paths.append(move.group(1).strip())
    return paths


CLOUD_PROJECT_ROOT = Path("/mnt/project-files")
CLOUD_ATTACH_ROOT = Path("/mnt/attach/project-files")


def _resolve_extra_scopes(
    normal: dict[str, Any], primary: command_effects.WorkspaceScope
) -> tuple[command_effects.WorkspaceScope, ...]:
    raw_roots = normal.get("workspace_paths") or normal.get("workspacePaths") or []
    if not isinstance(raw_roots, list):
        raw_roots = []
    seen = {primary.root.resolve(strict=False)}
    extras: list[command_effects.WorkspaceScope] = []
    # Keep the cloud mount a workspace boundary, never a temporary directory.
    # A symlink must not grant access to a different tree.
    for root in (CLOUD_PROJECT_ROOT, CLOUD_ATTACH_ROOT):
        if root not in seen and root.resolve(strict=False) == root:
            seen.add(root)
            extras.append(command_effects.WorkspaceScope(root=root))
    for item in raw_roots:
        if not isinstance(item, str) or not item.strip():
            continue
        candidate = Path(os.path.expanduser(item)).resolve(strict=False)
        if candidate == Path("/") or not candidate.is_dir():
            continue
        sc = command_effects.resolve_workspace_scope(candidate)
        root_res = sc.root.resolve(strict=False)
        if root_res not in seen:
            seen.add(root_res)
            extras.append(sc)
    return tuple(extras)


def _check_file_tool(
    tool: str,
    tool_input: dict[str, Any],
    cwd: Path,
    scope: command_effects.WorkspaceScope,
    extra_scopes: tuple[command_effects.WorkspaceScope, ...] = (),
) -> str | None:
    if tool == "apply_patch":
        raw_paths = _apply_patch_paths(
            str(
                tool_input.get("command")
                or tool_input.get("patch")
                or tool_input.get("input")
                or ""
            )
        )
        if not raw_paths:
            return "Blocked apply_patch with no resolvable file headers."
    else:
        raw = tool_input.get("file_path") or tool_input.get("notebook_path")
        raw_paths = [str(raw)] if raw else []
    if not raw_paths:
        return f"Blocked {tool} without a resolvable destination."
    all_scopes = (scope, *extra_scopes)
    for raw in raw_paths:
        target = Path(os.path.expanduser(raw))
        if not target.is_absolute():
            target = cwd / target
        target = target.resolve(strict=False)
        if command_effects.is_locked_harness_path(target):
            return f"Blocked write to installed guard or agent configuration: {target}."
        if any(
            command_effects.is_governance_path(
                target,
                sc.root,
                in_worktree=sc.is_worktree,
                scope=sc,
            )
            for sc in all_scopes
        ):
            return f"Blocked write to governance or hook configuration: {target}."
        if not any(
            command_effects.is_allowed_write_target(target, sc.root)
            for sc in all_scopes
        ):
            return f"Blocked write outside the active workspace: {target}."
    return None


def _ensure_commit_guard(repo: Path, *, register: bool) -> bool:
    """Refuse a missing, disabled or substituted acceptance gate."""
    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                              text=True, check=False)

    current = git("config", "--get-all", "hook.jcf-index.command")
    if current.returncode == 1 and register:
        command = shlex.join([sys.executable, "-I", "-B", str(HERE / "harness_guard.py"), "--check-index"])
        if git("-c", f"hook.jcf-index.command={command}", "-c",
               "hook.jcf-index.event=prepare-commit-msg", "hook", "list",
               "prepare-commit-msg").returncode:
            return False
        if git("config", "--local", "hook.jcf-index.command", command).returncode:
            return False
        if git("config", "--local", "hook.jcf-index.event", "prepare-commit-msg").returncode:
            return False
        current = git("config", "--get-all", "hook.jcf-index.command")
    if current.returncode or len(current.stdout.splitlines()) != 1:
        return False
    try:
        argv = shlex.split(current.stdout)
    except ValueError:
        return False
    guards = {str(folder / "harness_guard.py") for folder in (*MANAGED_SHELL_HOOKS, HERE)}
    if (len(argv) < 3 or argv[-2] not in guards or argv[-1] != "--check-index"
            or not Path(argv[-2]).is_file() or not Path(argv[0]).is_absolute()
            or any(arg not in ("-I", "-B", "-IB") for arg in argv[1:-2])
            or shlex.join(argv) != current.stdout.strip()):
        return False
    interpreter = Path(argv[0]).resolve()
    if not interpreter.is_file() or not os.access(interpreter, os.X_OK):
        return False
    trusted_interpreters = {
        Path(sys.executable).resolve(),
        Path("/Library/Developer/CommandLineTools/usr/bin/python3").resolve(),
    }
    if interpreter not in trusted_interpreters:
        if not (interpreter.is_relative_to("/opt/homebrew/Cellar")
                and interpreter.relative_to("/opt/homebrew/Cellar").parts[0].startswith("python@")
                and re.fullmatch(r"python3(?:[.]\d+)?", interpreter.name)):
            return False
    hooks = git("hook", "list", "prepare-commit-msg")
    return hooks.returncode == 0 and "jcf-index" in hooks.stdout.splitlines()


_SAFE_SANDBOX_PERMISSIONS = frozenset(
    {
        "",
        "use_default",
        "default",
        "workspace-write",
        "workspace_write",
        "read-only",
        "read_only",
    }
)
_UNSAFE_SANDBOX_MODES = frozenset(
    {
        "danger-full-access",
        "danger_full_access",
        "none",
        "off",
        "disabled",
        "bypass",
        "unrestricted",
    }
)


def _is_truthy_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() not in {"", "0", "false", "no", "off"}
    return bool(value)


def _sandbox_escalation_reason(
    tool_input: dict[str, Any], raw_event: dict[str, Any]
) -> str | None:
    for key in (
        "dangerouslyDisableSandbox",
        "BypassSandbox",
        "bypassSandbox",
        "bypass_sandbox",
        "with_escalated_permissions",
        "require_escalated",
        "escalated",
        "disable_sandbox",
        "disableSandbox",
        "no_sandbox",
        "noSandbox",
    ):
        if key in tool_input and _is_truthy_flag(tool_input.get(key)):
            return f"{key}={tool_input.get(key)!r}"
    for container in (tool_input, raw_event):
        if "sandbox_permissions" in container:
            raw_val = container.get("sandbox_permissions")
            val = str(raw_val or "").strip().lower()
            if val not in _SAFE_SANDBOX_PERMISSIONS:
                return f"sandbox_permissions={raw_val!r}"
    if "additional_permissions" in tool_input and _is_truthy_flag(
        tool_input.get("additional_permissions")
    ):
        return "additional_permissions"
    for key in ("sandbox", "sandbox_mode"):
        if key in tool_input:
            raw_val = tool_input.get(key)
            val = str(raw_val or "").strip().lower()
            if val in _UNSAFE_SANDBOX_MODES:
                return f"{key}={raw_val!r}"
    return None


def handle_event(data: dict[str, Any]) -> dict[str, Any]:
    agy = _is_antigravity(data)
    codex = _is_codex()
    if agy:
        normal = _normalise_antigravity(data)
        if normal is None:
            return {}
    else:
        normal = data
    if (
        str(normal.get("hook_event_name") or normal.get("hookEventName") or "")
        != "PreToolUse"
    ):
        return {}

    tool = str(normal.get("tool_name") or "")
    tool_input = (
        normal.get("tool_input") if isinstance(normal.get("tool_input"), dict) else {}
    )

    # Codex flattens its collaboration namespace. Do not trust an unknown suffix.
    if codex and tool in CODEX_ORCHESTRATION:
        return {}
    if tool in READ_UI_TOOLS:
        return {}

    if tool.startswith("mcp__"):
        return {}

    cwd = Path(str(normal.get("cwd") or os.getcwd())).resolve(strict=False)
    if tool == "Bash":
        scope = command_effects.resolve_workspace_scope(cwd)
        extra_scopes = _resolve_extra_scopes(normal, scope)
        command = str(tool_input.get("command") or "")
        # Recognize only the current client's native request. Check every
        # remaining flag independently, including mixed request/bypass inputs.
        if agy:
            keys = ("BypassSandbox", "bypassSandbox", "bypass_sandbox")
        elif codex:
            keys = ("sandbox_permissions",)
        else:
            keys = ("dangerouslyDisableSandbox",)
        request = False
        for source in (tool_input, data):
            fields = dict(source)
            for key in keys:
                value = fields.get(key)
                native = value == "require_escalated" if key == "sandbox_permissions" else value is True
                if native:
                    fields.pop(key)
                    request = True
            override = _sandbox_escalation_reason(fields, {})
            if override is not None:
                return _deny(f"Blocked sandbox override ({override}).", antigravity=agy)
        analysis = command_effects.analyze_command(command, cwd)
        reason = command_effects.check_analysis(
            analysis, scope.root, scope=scope, extra_scopes=extra_scopes
        )
        if reason:
            return _deny(reason, antigravity=agy)
        for repo in dict.fromkeys(e.target for e in analysis.effects if e.operation == "git_commit"):
            if repo is None or not _ensure_commit_guard(repo, register=not request):
                return _deny(f"Cannot verify the Git acceptance hook in {repo}.", antigravity=agy)
        if request and (agy or not codex):
            return _encode_decision(Decision("ask", "Approve this sandbox exception?"),
                                    antigravity=agy, codex=False)
        # Codex handles require_escalated through its own approval flow.
        return {}

    if tool in FILE_EDIT_TOOLS:
        scope = command_effects.resolve_workspace_scope(cwd)
        extra_scopes = _resolve_extra_scopes(normal, scope)
        reason = _check_file_tool(
            tool, tool_input, cwd, scope, extra_scopes=extra_scopes
        )
        if reason:
            return _deny(reason, antigravity=agy)
        return {}

    return _encode_decision(
        Decision("ask", f"Unlisted tool requires approval: {tool}."),
        antigravity=agy,
        codex=codex,
    )


def _source_evidence(code) -> dict[str, str | bool]:
    """Check the executing module against the file, including cached imports."""
    import hashlib

    path = Path(code.co_filename).resolve(strict=True)
    source = path.read_bytes()
    return {
        "path": str(path),
        "sha256": hashlib.sha256(source).hexdigest(),
        "matches_running_code": compile(source, code.co_filename, "exec", dont_inherit=True) == code,
    }


def main() -> None:
    if sys.argv[1:2] == ["--check-index"]:
        raise SystemExit(acceptance_guard.check_index())
    antigravity = "--antigravity" in sys.argv
    try:
        payload = json.load(sys.stdin)
        antigravity = antigravity or _is_antigravity(payload)
        output = handle_event(payload)
    except Exception as exc:
        message = f"Harness guard internal error ({type(exc).__name__}: {exc})."
        output = _deny(message, antigravity=antigravity)
    print(json.dumps(output or {}))


if __name__ == "__main__":
    if os.environ.get("JCF_VERIFY_HOOK_SOURCE") == "1":
        try:
            print(json.dumps({"hook": _source_evidence(sys._getframe().f_code),
                              "effects": _source_evidence(command_effects._loaded_code)}),
                  file=sys.stderr)
        except (AttributeError, OSError, SyntaxError, ValueError) as exc:
            print(f"Source verification unavailable: {exc}", file=sys.stderr)
    main()
