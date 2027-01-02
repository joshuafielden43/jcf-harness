"""Turn shell commands into concrete effects and apply one client-neutral policy.

The analyzer is deliberately conservative about destructive or unresolved
operations. It does not reject a command because it uses a pipe, a list, a
substitution, a wrapper, or a heredoc.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
import subprocess
import sys
from typing import Iterable, Sequence

if os.environ.get("JCF_VERIFY_HOOK_SOURCE") == "1":
    _loaded_code = sys._getframe().f_code

ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
FD_DUP_RE = re.compile(r"^&\d+$|^&-$")


@dataclass
class Statement:
    env_assignments: list[str] = field(default_factory=list)
    argv: list[str] = field(default_factory=list)
    raw_tokens: list[str] = field(default_factory=list)
    write_redirects: list[str] = field(default_factory=list)
    command_substitutions: list[str] = field(default_factory=list)
    subshells: list[str] = field(default_factory=list)
    unquoted_globs: list[str] = field(default_factory=list)


@dataclass
class ShellAnalysis:
    statements: list[Statement] = field(default_factory=list)
    chain_ops: list[str] = field(default_factory=list)
    pipe_ops: list[str] = field(default_factory=list)
    has_cmd_subst: bool = False
    has_proc_subst: bool = False
    has_subshell: bool = False
    command_substitutions: list[str] = field(default_factory=list)
    subshells: list[str] = field(default_factory=list)
    heredocs: list[str] = field(default_factory=list)
    write_redirects: list[str] = field(default_factory=list)
    parse_error: str | None = None


def _scan_double_quoted(
    src: str,
    idx: int,
    substitutions: list[str] | None = None,
) -> tuple[str, int, bool, str | None]:
    n = len(src)
    i = idx + 1
    buf: list[str] = []
    saw_subst = False
    while i < n:
        ch = src[i]
        if ch == "\\":
            if i + 1 >= n:
                return "", n, saw_subst, "trailing backslash inside double quotes"
            nxt = src[i + 1]
            if nxt == "\n":
                i += 2
                continue
            buf.append(nxt)
            i += 2
            continue
        if ch == '"':
            return "".join(buf), i + 1, saw_subst, None
        if ch == "`":
            saw_subst = True
            end = src.find("`", i + 1)
            if end == -1:
                return (
                    "",
                    n,
                    True,
                    "unclosed backtick substitution inside double quotes",
                )
            if substitutions is not None:
                substitutions.append(src[i + 1 : end])
            buf.append(src[i : end + 1])
            i = end + 1
            continue
        if ch == "$" and i + 1 < n and src[i + 1] == "(":
            saw_subst = True
            sub_end, err = _skip_balanced_parens(src, i + 1)
            if err:
                return "", n, True, err
            if substitutions is not None:
                substitutions.append(src[i + 2 : sub_end - 1])
            buf.append(src[i:sub_end])
            i = sub_end
            continue
        buf.append(ch)
        i += 1
    return "", n, saw_subst, "unclosed double quote"


def _scan_ansi_c_quoted(src: str, idx: int) -> tuple[str, int, str | None]:
    n = len(src)
    i = idx + 2
    buf: list[str] = []
    while i < n:
        ch = src[i]
        if ch == "\\":
            if i + 1 >= n:
                return "", n, "unclosed ANSI-C quote"
            buf.append(src[i + 1])
            i += 2
            continue
        if ch == "'":
            return "".join(buf), i + 1, None
        buf.append(ch)
        i += 1
    return "", n, "unclosed ANSI-C quote"


def _skip_balanced_parens(src: str, open_idx: int) -> tuple[int, str | None]:
    n = len(src)
    depth = 1
    i = open_idx + 1
    while i < n and depth > 0:
        ch = src[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "'":
            end = src.find("'", i + 1)
            if end == -1:
                return n, "unclosed single quote inside $(...)"
            i = end + 1
            continue
        if ch == '"':
            _, i, _, err = _scan_double_quoted(src, i)
            if err:
                return n, err
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        i += 1
    if depth != 0:
        return n, "unclosed $(...) or subshell parenthesis"
    return i, None


def _consume_heredoc_lines(
    src: str,
    newline_idx: int,
    pending_heredocs: list[tuple[str, bool, bool]],
) -> tuple[int, bool, str | None, list[str]]:
    n = len(src)
    pos = newline_idx + 1
    saw_subst = False
    bodies: list[str] = []
    for delim, strip_tabs, quoted in pending_heredocs:
        matched = False
        chunks: list[str] = []
        while pos <= n:
            line_end = src.find("\n", pos)
            if line_end == -1:
                line = src[pos:]
                next_pos = n + 1
            else:
                line = src[pos:line_end]
                next_pos = line_end + 1
            candidate = line.lstrip("\t") if strip_tabs else line
            if candidate == delim:
                pos = len(src) if next_pos > n else next_pos - 1
                matched = True
                break
            chunks.append(line)
            if not quoted and ("$(" in line or "`" in line):
                cleaned = re.sub(r"\\.", "", line)
                if "$(" in cleaned or "`" in cleaned:
                    saw_subst = True
            if next_pos > n:
                break
            pos = next_pos
        if not matched:
            return (
                n,
                saw_subst,
                f"unclosed heredoc (missing delimiter {delim!r})",
                bodies,
            )
        bodies.append("\n".join(chunks))
    return pos, saw_subst, None, bodies


def analyze_shell(command: str) -> ShellAnalysis:
    result = ShellAnalysis()
    if not command or not command.strip():
        return result

    src = command
    n = len(src)
    i = 0

    raw_items: list[tuple[str, str]] = []
    pending_heredocs: list[tuple[str, bool, bool]] = []
    expect_heredoc_delim: tuple[bool] | None = None

    while i < n:
        ch = src[i]

        if ch == "\\" and i + 1 < n and src[i + 1] == "\n":
            i += 2
            continue

        if ch in (" ", "\t", "\r"):
            i += 1
            continue

        if ch == "#":
            nl = src.find("\n", i)
            if nl == -1:
                break
            i = nl
            continue

        if ch == "\n":
            if expect_heredoc_delim is not None:
                result.parse_error = "heredoc operator missing delimiter"
                return result
            if pending_heredocs:
                new_i, saw_subst, err, bodies = _consume_heredoc_lines(
                    src, i, pending_heredocs
                )
                pending_heredocs.clear()
                result.heredocs.extend(bodies)
                if saw_subst:
                    result.has_cmd_subst = True
                if err:
                    result.parse_error = err
                    return result
                i = new_i
                raw_items.append(("OP", "\n"))
                if i < n and src[i] == "\n":
                    i += 1
                continue
            raw_items.append(("OP", "\n"))
            i += 1
            continue

        if ch in ("<", ">") and i + 1 < n and src[i + 1] == "(":
            result.has_proc_subst = True
            end_i, err = _skip_balanced_parens(src, i + 1)
            if err:
                result.parse_error = err
                return result
            raw_items.append(("WORD", src[i:end_i]))
            i = end_i
            continue

        if ch == "(":
            result.has_subshell = True
            end_i, err = _skip_balanced_parens(src, i)
            if err:
                result.parse_error = err
                return result
            sub_body = src[i + 1 : end_i - 1]
            result.subshells.append(sub_body)
            raw_items.append(("META_SUBSHELL", sub_body))
            raw_items.append(("WORD", src[i:end_i]))
            i = end_i
            continue
        if ch == ")":
            result.parse_error = "unexpected closing parenthesis"
            return result

        if src.startswith("&&", i) or src.startswith("||", i):
            op = src[i : i + 2]
            result.chain_ops.append(op)
            raw_items.append(("OP", op))
            i += 2
            continue
        if src.startswith("|&", i):
            result.pipe_ops.append("|&")
            raw_items.append(("OP", "|&"))
            i += 2
            continue
        if ch == "|":
            result.pipe_ops.append("|")
            raw_items.append(("OP", "|"))
            i += 1
            continue
        if ch == ";":
            op = ";;" if src.startswith(";;", i) else ";"
            result.chain_ops.append(op)
            raw_items.append(("OP", op))
            i += len(op)
            continue

        if src.startswith("&>>", i) or src.startswith("&>", i):
            op = "&>>" if src.startswith("&>>", i) else "&>"
            raw_items.append(("REDIR", op))
            i += len(op)
            continue
        if ch == "&":
            result.chain_ops.append("&")
            raw_items.append(("OP", "&"))
            i += 1
            continue

        if ch in ("<", ">"):
            if src.startswith("<<<", i):
                raw_items.append(("REDIR", "<<<"))
                i += 3
                continue
            if src.startswith("<<-", i):
                expect_heredoc_delim = (True,)
                raw_items.append(("REDIR", "<<-"))
                i += 3
                continue
            if src.startswith("<<", i):
                expect_heredoc_delim = (False,)
                raw_items.append(("REDIR", "<<"))
                i += 2
                continue
            for candidate in (">>", ">|", ">&", "<&", "<>", ">", "<"):
                if src.startswith(candidate, i):
                    raw_items.append(("REDIR", candidate))
                    i += len(candidate)
                    break
            continue

        word_parts: list[str] = []
        word_had_quotes = False
        word_has_glob = False
        while i < n:
            c = src[i]
            if c in (" ", "\t", "\r", "\n", ";", "|", "&", "(", ")"):
                break
            if c in ("<", ">"):
                if word_parts and not word_had_quotes and "".join(word_parts).isdigit():
                    fd_prefix = "".join(word_parts)
                    word_parts.clear()
                    if src.startswith("<<-", i):
                        expect_heredoc_delim = (True,)
                        raw_items.append(("REDIR", f"{fd_prefix}<<-"))
                        i += 3
                    elif src.startswith("<<", i):
                        expect_heredoc_delim = (False,)
                        raw_items.append(("REDIR", f"{fd_prefix}<<"))
                        i += 2
                    else:
                        for candidate in (">>", ">|", ">&", "<&", "<>", ">", "<"):
                            if src.startswith(candidate, i):
                                raw_items.append(("REDIR", f"{fd_prefix}{candidate}"))
                                i += len(candidate)
                                break
                break
            if c == "\\":
                if i + 1 >= n:
                    result.parse_error = "trailing backslash at end of command"
                    return result
                if src[i + 1] == "\n":
                    i += 2
                    continue
                word_had_quotes = True
                word_parts.append(src[i + 1])
                i += 2
                continue
            if c == "$" and i + 1 < n and src[i + 1] == "'":
                word_had_quotes = True
                val, i, err = _scan_ansi_c_quoted(src, i)
                if err:
                    result.parse_error = err
                    return result
                word_parts.append(val)
                continue
            if c == "'":
                word_had_quotes = True
                end = src.find("'", i + 1)
                if end == -1:
                    result.parse_error = "unclosed single quote"
                    return result
                word_parts.append(src[i + 1 : end])
                i = end + 1
                continue
            if c == '"':
                word_had_quotes = True
                dq_subs: list[str] = []
                val, i, saw_subst, err = _scan_double_quoted(src, i, dq_subs)
                if dq_subs:
                    result.command_substitutions.extend(dq_subs)
                    for sub_cmd in dq_subs:
                        raw_items.append(("META_SUBST", sub_cmd))
                if saw_subst:
                    result.has_cmd_subst = True
                if err:
                    result.parse_error = err
                    return result
                word_parts.append(val)
                continue
            if c == "`":
                result.has_cmd_subst = True
                end = src.find("`", i + 1)
                if end == -1:
                    result.parse_error = "unclosed backtick substitution"
                    return result
                sub_cmd = src[i + 1 : end]
                result.command_substitutions.append(sub_cmd)
                raw_items.append(("META_SUBST", sub_cmd))
                word_parts.append(src[i : end + 1])
                i = end + 1
                continue
            if c == "$" and i + 1 < n and src[i + 1] == "(":
                result.has_cmd_subst = True
                end_i, err = _skip_balanced_parens(src, i + 1)
                if err:
                    result.parse_error = err
                    return result
                sub_cmd = src[i + 2 : end_i - 1]
                result.command_substitutions.append(sub_cmd)
                raw_items.append(("META_SUBST", sub_cmd))
                word_parts.append(src[i:end_i])
                i = end_i
                continue
            if c in "*?[":
                word_has_glob = True
            word_parts.append(c)
            i += 1

        if word_parts or word_had_quotes:
            word = "".join(word_parts)
            if expect_heredoc_delim is not None:
                strip_tabs = expect_heredoc_delim[0]
                pending_heredocs.append((word, strip_tabs, word_had_quotes))
                expect_heredoc_delim = None
                raw_items.append(("HEREDOC_DELIM", word))
            else:
                raw_items.append(("WORD_GLOB" if word_has_glob else "WORD", word))

    if expect_heredoc_delim is not None:
        result.parse_error = "heredoc operator missing delimiter"
        return result
    if pending_heredocs:
        result.parse_error = (
            f"unclosed heredoc (missing delimiter {pending_heredocs[0][0]!r})"
        )
        return result

    cur_words: list[str] = []
    cur_redirs: list[str] = []
    cur_subs: list[str] = []
    cur_subshells: list[str] = []
    cur_globs: list[str] = []

    def flush_statement() -> None:
        if cur_words or cur_redirs or cur_subs or cur_subshells:
            stmt = _build_statement(cur_words)
            stmt.write_redirects = list(cur_redirs)
            stmt.command_substitutions = list(cur_subs)
            stmt.subshells = list(cur_subshells)
            stmt.unquoted_globs = list(cur_globs)
            result.statements.append(stmt)
            cur_words.clear()
            cur_redirs.clear()
            cur_subs.clear()
            cur_subshells.clear()
            cur_globs.clear()

    idx_item = 0
    while idx_item < len(raw_items):
        kind, val = raw_items[idx_item]
        if kind == "OP":
            flush_statement()
            idx_item += 1
            continue
        if kind == "META_SUBST":
            cur_subs.append(val)
            idx_item += 1
            continue
        if kind == "META_SUBSHELL":
            cur_subshells.append(val)
            idx_item += 1
            continue
        if kind == "REDIR":
            nxt = raw_items[idx_item + 1] if idx_item + 1 < len(raw_items) else None
            if nxt and nxt[0] in ("WORD", "WORD_GLOB", "HEREDOC_DELIM"):
                target = nxt[1]
                if ">" in val:
                    if val.endswith(">&"):
                        if (
                            not target.isdigit()
                            and target != "-"
                            and not FD_DUP_RE.match(f"&{target}")
                            and target != "/dev/null"
                        ):
                            result.write_redirects.append(target)
                            cur_redirs.append(target)
                    elif target != "/dev/null" and not FD_DUP_RE.match(target):
                        result.write_redirects.append(target)
                        cur_redirs.append(target)
                idx_item += 2
                continue
            idx_item += 1
            continue
        if kind in {"WORD", "WORD_GLOB"}:
            cur_words.append(val)
            if kind == "WORD_GLOB":
                cur_globs.append(val)
        idx_item += 1

    flush_statement()

    return result


def _build_statement(words: list[str]) -> Statement:
    stmt = Statement(raw_tokens=list(words))
    in_env = True
    for w in words:
        if in_env and ASSIGNMENT_RE.match(w):
            stmt.env_assignments.append(w)
        else:
            in_env = False
            stmt.argv.append(w)
    return stmt


TEMP_ROOTS = ("/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp")
PROTECTED_BRANCHES = frozenset({"main", "master", "trunk", "prod", "production"})
SCANNER_CONFIG_NAMES = frozenset(
    {
        ".gitleaks.toml",
        ".gitleaksignore",
        ".semgrepignore",
        "osv-scanner.toml",
        "trivy.yaml",
        ".trivyignore",
    }
)
GOVERNANCE_NAMES = frozenset(
    {"AGENTS.md", "CLAUDE.md", ".mcp.json", *SCANNER_CONFIG_NAMES}
)
GOVERNANCE_DIRS = (
    ".github",
    ".claude",
    ".codex",
    ".githooks",
    ".git",
    ".git/hooks",
    ".agents/hooks.json",
)
WORKTREE_GOVERNANCE_NAMES = frozenset({".mcp.json", ".git", *SCANNER_CONFIG_NAMES})
WORKTREE_GOVERNANCE_DIRS = (
    ".claude",
    ".codex",
    ".agents",
    ".githooks",
    ".git",
)

@dataclass(frozen=True)
class WorkspaceScope:
    root: Path
    git_dir: Path | None = None
    git_common_dir: Path | None = None
    branch: str = ""

    @property
    def is_worktree(self) -> bool:
        return (
            self.git_dir is not None
            and self.git_common_dir is not None
            and self.git_dir.resolve(strict=False)
            != self.git_common_dir.resolve(strict=False)
        )

    @property
    def is_scratch_branch(self) -> bool:
        return (
            bool(self.branch)
            and self.branch != "HEAD"
            and self.branch not in PROTECTED_BRANCHES
        )


def resolve_workspace_scope(cwd: Path) -> WorkspaceScope:
    base = cwd.resolve(strict=False)
    for extra in (["--path-format=absolute"], []):
        probe = subprocess.run(
            [
                "git",
                "-C",
                str(base),
                "rev-parse",
                *extra,
                "--show-toplevel",
                "--git-dir",
                "--git-common-dir",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0:
            lines = [ln.strip() for ln in probe.stdout.splitlines() if ln.strip()]
            if len(lines) >= 3:
                top = (base / lines[0]).resolve(strict=False)
                gdir = (base / lines[1]).resolve(strict=False)
                cdir = (base / lines[2]).resolve(strict=False)
                sym = subprocess.run(
                    [
                        "git",
                        "-C",
                        str(base),
                        "symbolic-ref",
                        "--quiet",
                        "--short",
                        "HEAD",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                branch = sym.stdout.strip() if sym.returncode == 0 else ""
                return WorkspaceScope(
                    root=top,
                    git_dir=gdir,
                    git_common_dir=cdir,
                    branch=branch,
                )
    return WorkspaceScope(root=base)


@dataclass(frozen=True)
class Effect:
    operation: str
    program: str
    target: Path | None = None
    raw_target: str = ""
    recursive: bool = False
    unresolved: bool = False
    detail: str = ""


@dataclass
class Analysis:
    effects: list[Effect] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    def add(self, effect: Effect) -> None:
        self.effects.append(effect)

    def merge(self, child: Analysis) -> None:
        self.effects.extend(child.effects)
        self.problems.extend(child.problems)


def _basename(word: str) -> str:
    return Path(word).name


def _target(
    raw: str, cwd: Path, *, cwd_unresolved: bool = False
) -> tuple[Path | None, bool]:
    if not raw or raw in {"-", "{}", "+"}:
        return None, True
    for name, value in (
        ("HOME", str(Path.home())),
        ("TMPDIR", os.environ.get("TMPDIR", "")),
        ("PWD", "" if cwd_unresolved else str(cwd)),
    ):
        if value:
            raw = raw.replace("${" + name + "}", value).replace("$" + name, value)
    if any(ch in raw for ch in ("*", "?", "[", "]", "$", "`")):
        return None, True
    expanded = os.path.expanduser(raw)
    path = Path(expanded)
    if not path.is_absolute():
        if cwd_unresolved:
            return None, True
        path = cwd / path
    return path.resolve(strict=False), False


def _is_temp(path: Path) -> bool:
    resolved = path.resolve(strict=False)
    if any(resolved.is_relative_to(Path(root)) for root in TEMP_ROOTS):
        return True
    for env in ("TMPDIR", "TEMP", "TMP"):
        value = os.environ.get(env)
        if value and resolved.is_relative_to(Path(value).resolve(strict=False)):
            return True
    return False


def is_allowed_write_target(path: Path, project_root: Path) -> bool:
    resolved = path.resolve(strict=False)
    root = project_root.resolve(strict=False)
    return resolved.is_relative_to(root) or _is_temp(resolved)


def is_governance_path(
    path: Path,
    project_root: Path,
    *,
    in_worktree: bool = False,
    scope: WorkspaceScope | None = None,
) -> bool:
    resolved = path.resolve(strict=False)
    root = project_root.resolve(strict=False)
    if scope is not None and scope.is_worktree:
        in_worktree = True
        for meta in (scope.git_dir, scope.git_common_dir):
            if meta is not None:
                mres = meta.resolve(strict=False)
                if resolved == mres or mres in resolved.parents:
                    return True
    if resolved == root:
        return False
    if not resolved.is_relative_to(root):
        return False
    rel = resolved.relative_to(root).as_posix()
    p = Path(rel)
    names = WORKTREE_GOVERNANCE_NAMES if in_worktree else GOVERNANCE_NAMES
    dirs = WORKTREE_GOVERNANCE_DIRS if in_worktree else GOVERNANCE_DIRS
    if (
        rel in names
        or (not in_worktree and p.name in names)
        or (in_worktree and (p.name == ".mcp.json" or p.name in SCANNER_CONFIG_NAMES))
    ):
        return True
    for prefix in dirs:
        if rel == prefix or rel.startswith(prefix + "/"):
            return True
    return False


def is_locked_harness_path(path: Path) -> bool:
    resolved = path.expanduser().resolve(strict=False)
    home = Path.home().resolve(strict=False)
    locked = [
        "/usr/local/libexec/claude-hooks",
        "/usr/local/libexec/codex-hooks",
        "/usr/local/libexec/jcf-harness",
        "/Library/Application Support/ClaudeCode",
        "/etc/claude-code",
        "/etc/codex",
    ]
    locked.extend(
        str(home / rel)
        for rel in (
            ".claude/hooks",
            ".claude/settings.json",
            ".claude/settings.local.json",
            ".codex/hooks",
            ".codex/hooks.json",
            ".codex/config.toml",
            ".gemini/config/hooks",
            ".gemini/config/hooks.json",
            ".gitconfig",
        )
    )
    for item in locked:
        base = Path(item)
        if resolved == base or base in resolved.parents:
            return True
    return False


def _add_write(
    analysis: Analysis,
    program: str,
    raw: str,
    cwd: Path,
    detail: str = "",
    *,
    cwd_unresolved: bool = False,
) -> None:
    if program == "redirect" and raw == os.devnull:
        return
    path, unresolved = _target(raw, cwd, cwd_unresolved=cwd_unresolved)
    analysis.add(
        Effect(
            "write",
            program,
            target=path,
            raw_target=raw,
            unresolved=unresolved,
            detail=detail,
        )
    )


def _add_delete(
    analysis: Analysis,
    program: str,
    raw: str,
    cwd: Path,
    *,
    recursive: bool,
    detail: str = "",
    cwd_unresolved: bool = False,
) -> None:
    path, unresolved = _target(raw, cwd, cwd_unresolved=cwd_unresolved)
    analysis.add(
        Effect(
            "delete",
            program,
            target=path,
            raw_target=raw,
            recursive=recursive,
            unresolved=unresolved,
            detail=detail,
        )
    )


def _option_value(args: list[str], i: int, option: str) -> tuple[str | None, int]:
    if "=" in option:
        return option.split("=", 1)[1], i + 1
    if i + 1 < len(args):
        return args[i + 1], i + 2
    return None, i + 1


def _paths_after_program(
    args: list[str], *, skip_next: set[str] | None = None
) -> list[str]:
    skip_next = skip_next or set()
    out: list[str] = []
    after_dash = False
    i = 0
    while i < len(args):
        arg = args[i]
        if after_dash:
            out.append(arg)
            i += 1
            continue
        if arg == "--":
            after_dash = True
            i += 1
            continue
        if arg in skip_next:
            i += 2
            continue
        if arg.startswith("--") and "=" in arg:
            i += 1
            continue
        if arg.startswith("-") and arg != "-":
            i += 1
            continue
        out.append(arg)
        i += 1
    return out


def unwrap_command(argv: list[str]) -> list[str]:
    """Strip shell execution wrappers to expose the target argv."""
    return _unwrap(argv)


def _unwrap(argv: list[str]) -> list[str]:
    words = list(argv)
    while words:
        prog = _basename(words[0])
        args = words[1:]
        if prog in {"env", "command", "exec", "nohup", "time", "builtin"}:
            i = 0
            while i < len(args):
                if args[i] in {"-i", "-0", "-v"}:
                    i += 1
                elif args[i] == "-u" and i + 1 < len(args):
                    i += 2
                elif "=" in args[i] and not args[i].startswith("="):
                    i += 1
                elif args[i].startswith("-"):
                    i += 1
                else:
                    break
            words = args[i:]
            continue
        break
    return words


def _is_recursive_flag(flag: str) -> bool:
    if flag == "--recursive":
        return True
    return (
        flag.startswith("-")
        and not flag.startswith("--")
        and ("r" in flag[1:] or "R" in flag[1:])
    )


_SHELL_VAR_RE = re.compile(
    r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))"
)


def _shell_variable(name: str, variables: dict[str, str]) -> str | None:
    if name in variables:
        return variables[name]
    if name == "SHELL":
        shell = os.environ.get("SHELL", "")
        return Path(shell).name if shell else "sh"
    if name == "HOME":
        return str(Path.home())
    if name in {"TMPDIR", "PWD"}:
        return os.environ.get(name)
    return None


def _expand_shell_word(word: str, variables: dict[str, str]) -> tuple[str, bool]:
    missing = False

    def replace(match: re.Match[str]) -> str:
        nonlocal missing
        name = match.group(1) or match.group(2)
        value = _shell_variable(name, variables)
        if value is None:
            missing = True
            return match.group(0)
        return value

    return _SHELL_VAR_RE.sub(replace, word), missing


def _assign_shell_variables(assignments: list[str], variables: dict[str, str]) -> None:
    for assignment in assignments:
        name, separator, value = assignment.partition("=")
        if not separator:
            continue
        expanded, _ = _expand_shell_word(value, variables)
        variables[name] = expanded


@dataclass
class _ShellState:
    cwd: Path
    old_cwd: Path | None = None
    dir_stack: list[Path] = field(default_factory=list)
    cwd_unresolved: bool = False


def _shell_effects(
    command: str,
    cwd: Path,
    depth: int = 0,
    *,
    cwd_unresolved: bool = False,
) -> Analysis:
    out = Analysis()
    parsed = analyze_shell(command)
    if parsed.parse_error:
        return out
    _analyze_statements(parsed.statements, parsed.heredocs, cwd, depth, out, cwd_unresolved)
    return out


def _analyze_statements(
    statements: list[Statement], heredocs: list[str], cwd: Path, depth: int,
    out: Analysis, cwd_unresolved: bool = False,
) -> None:
    if depth > 6:
        return
    state = _ShellState(cwd=cwd, cwd_unresolved=cwd_unresolved)
    variables: dict[str, str] = {}
    for stmt in statements:
        for sub in stmt.command_substitutions:
            child = _shell_effects(
                sub, state.cwd, depth + 1, cwd_unresolved=state.cwd_unresolved
            )
            out.merge(child)
        for sub in stmt.subshells:
            child = _shell_effects(
                sub, state.cwd, depth + 1, cwd_unresolved=state.cwd_unresolved
            )
            out.merge(child)
        for redir_raw in stmt.write_redirects:
            expanded_redir, _ = _expand_shell_word(redir_raw, variables)
            _add_write(
                out,
                "redirect",
                expanded_redir,
                state.cwd,
                cwd_unresolved=state.cwd_unresolved,
            )
        _statement_effects(stmt, state, heredocs, out, depth, variables)


def _apply_cd(
    prog: str,
    args: list[str],
    state: _ShellState,
) -> None:
    clean = [a for a in args if a not in {"-L", "-P", "--"}]
    if prog == "popd":
        if state.dir_stack:
            prev = state.cwd
            state.cwd = state.dir_stack.pop()
            state.old_cwd = prev
        else:
            state.cwd_unresolved = True
        return
    if not clean:
        if prog == "pushd":
            state.cwd_unresolved = True
            return
        prev = state.cwd
        state.cwd = Path.home().resolve(strict=False)
        state.old_cwd = prev
        state.cwd_unresolved = False
        return
    raw = clean[0]
    if raw == "-":
        if state.old_cwd is None:
            state.cwd_unresolved = True
        else:
            state.cwd, state.old_cwd = state.old_cwd, state.cwd
        return
    resolved, unres = _target(raw, state.cwd, cwd_unresolved=state.cwd_unresolved)
    if unres or resolved is None:
        state.cwd_unresolved = True
        return
    if prog == "pushd":
        state.dir_stack.append(state.cwd)
    state.old_cwd = state.cwd
    state.cwd = resolved


def _statement_effects(
    stmt: Statement,
    state: _ShellState,
    heredocs: list[str],
    out: Analysis,
    depth: int,
    variables: dict[str, str],
) -> None:
    cwd = state.cwd
    cwd_unres = state.cwd_unresolved
    local_variables = dict(variables)
    if not cwd_unres:
        local_variables.setdefault("PWD", str(cwd))
    _assign_shell_variables(stmt.env_assignments, local_variables)
    if not stmt.argv:
        variables.update(local_variables)
        return
    expanded_argv: list[str] = []
    for word in stmt.argv:
        expanded, _ = _expand_shell_word(word, local_variables)
        expanded_argv.append(expanded)
    raw_argv = _unwrap(expanded_argv)
    while raw_argv and raw_argv[0] in {"then", "do", "else", "{"}:
        raw_argv = raw_argv[1:]
    if not raw_argv:
        return
    prog = _basename(raw_argv[0])
    args = raw_argv[1:]

    if prog in {"cd", "pushd", "popd"}:
        _apply_cd(prog, args, state)
        return

    if prog in {"sh", "bash", "zsh", "dash", "ksh"} and "-c" in args:
        index = args.index("-c") + 1
        if index < len(args):
            out.merge(_shell_effects(args[index], cwd, depth + 1, cwd_unresolved=cwd_unres))
        return

    if prog in {"rm", "rmdir", "unlink", "shred"}:
        recursive = prog == "rm" and any(_is_recursive_flag(a) for a in args)
        for raw in _paths_after_program(args):
            globs = {_expand_shell_word(word, local_variables)[0] for word in stmt.unquoted_globs}
            if recursive and raw in globs and (raw == "*" or raw.endswith("/*")):
                parent = "." if raw == "*" else raw[:-2] or "/"
                path, unresolved = _target(parent, cwd, cwd_unresolved=cwd_unres)
                out.add(Effect("delete", prog, target=path, raw_target=raw,
                               recursive=True, unresolved=unresolved))
                continue
            _add_delete(
                out,
                prog,
                raw,
                cwd,
                recursive=recursive,
                detail=f"{prog} target",
                cwd_unresolved=cwd_unres,
            )
        return
    if prog in {"chmod", "chown", "chgrp"}:
        recursive = any(_is_recursive_flag(a) for a in args)
        positional = _paths_after_program(args)
        for raw in positional[1:]:
            path, unresolved = _target(raw, cwd, cwd_unresolved=cwd_unres)
            out.add(
                Effect(
                    "permission",
                    prog,
                    target=path,
                    raw_target=raw,
                    recursive=recursive,
                    unresolved=unresolved,
                )
            )
        return
    if prog == "git":
        _git_effects(args, heredocs, cwd, cwd_unres, out)


def _is_hook_config(kv: str) -> bool:
    key = kv.split("=", 1)[0].strip().lower()
    return key == "core.hookspath" or key.startswith("hook.")


def _git_effects(
    args: list[str],
    heredocs: list[str],
    cwd: Path,
    cwd_unres: bool,
    out: Analysis,
) -> None:
    git_dir = cwd
    git_unres = cwd_unres
    explicit_work_tree: tuple[Path | None, bool, str] | None = None
    explicit_git_dir: tuple[Path | None, bool, str] | None = None
    rest: list[str] = []
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "-C" and i + 1 < len(args):
            gpath, gunres = _target(args[i + 1], git_dir, cwd_unresolved=git_unres)
            if gunres or gpath is None:
                git_unres = True
            else:
                git_dir = gpath
            i += 2
            continue
        if arg == "--work-tree" or arg.startswith("--work-tree="):
            val, i = _option_value(args, i, arg)
            wt_p, wt_u = _target(val or "", git_dir, cwd_unresolved=git_unres)
            explicit_work_tree = (wt_p, wt_u, val or "")
            continue
        if arg == "--git-dir" or arg.startswith("--git-dir="):
            val, i = _option_value(args, i, arg)
            gd_p, gd_u = _target(val or "", git_dir, cwd_unresolved=git_unres)
            explicit_git_dir = (gd_p, gd_u, val or "")
            continue
        if arg == "-c":
            i += 2
            continue
        if arg.startswith("-c") and not arg.startswith("--"):
            i += 1
            continue
        if arg == "--config-env" or arg.startswith("--config-env="):
            _, i = _option_value(args, i, arg)
            continue
        if arg == "--namespace" and i + 1 < len(args):
            i += 2
            continue
        if arg.startswith("-"):
            i += 1
            continue
        rest = args[i:]
        break
    if not rest:
        return
    sub = rest[0]
    subargs = rest[1:]
    if sub == "worktree":
        action = subargs[0] if subargs else ""
        wt_rest = subargs[1:]
        if action == "add":
            pos = _paths_after_program(wt_rest, skip_next={"-b", "-B", "--reason"})
            if "-B" in wt_rest:
                out.add(
                    Effect(
                        "git_history",
                        "git",
                        target=git_dir,
                        detail="git worktree add -B force-resets branch",
                    )
                )
            if not pos:
                out.add(
                    Effect(
                        "git_worktree_add",
                        "git worktree add",
                        unresolved=True,
                    )
                )
            else:
                dest_p, dest_u = _target(pos[0], git_dir, cwd_unresolved=git_unres)
                out.add(
                    Effect(
                        "git_worktree_add",
                        "git worktree add",
                        target=dest_p,
                        raw_target=pos[0],
                        unresolved=dest_u,
                    )
                )
            return
        if action == "move":
            pos = _paths_after_program(wt_rest)
            out.add(
                Effect(
                    "git_worktree_shared",
                    "git",
                    target=git_dir,
                    detail="git worktree move",
                )
            )
            if len(pos) < 2:
                out.add(
                    Effect("git_worktree_add", "git worktree move", unresolved=True)
                )
            else:
                dest_p, dest_u = _target(pos[1], git_dir, cwd_unresolved=git_unres)
                out.add(
                    Effect(
                        "git_worktree_add",
                        "git worktree move",
                        target=dest_p,
                        raw_target=pos[1],
                        unresolved=dest_u,
                    )
                )
            return
        if action in {"remove", "prune", "lock", "unlock", "repair"}:
            out.add(
                Effect(
                    "git_worktree_shared",
                    "git",
                    target=git_dir,
                    detail=f"git worktree {action}",
                )
            )
            return
    if sub in {"filter-branch", "filter-repo"}:
        out.add(Effect("git_history", "git", target=git_dir, detail=f"git {sub}"))
        return
    if sub in {"reset", "clean", "rebase"}:
        if sub == "reset" and "--hard" not in subargs:
            return
        if sub == "clean" and not any(a.startswith("-") and "f" in a for a in subargs):
            return
        out.add(
            Effect("git_scratch_history", "git", target=git_dir, detail=f"git {sub}")
        )
        return
    if sub == "reflog" and "expire" in subargs:
        out.add(
            Effect("git_history", "git", target=git_dir, detail="git reflog expire")
        )
        return
    if sub == "gc" and any(a == "--prune" or a.startswith("--prune=") for a in subargs):
        out.add(Effect("git_history", "git", target=git_dir, detail="git gc --prune"))
        return
    if sub == "stash" and any(a in {"clear", "drop"} for a in subargs):
        out.add(
            Effect(
                "git_history", "git", target=git_dir, detail=f"git stash {subargs[0]}"
            )
        )
        return
    if sub == "update-ref":
        out.add(Effect("git_history", "git", target=git_dir, detail="git update-ref"))
        return
    if sub == "symbolic-ref":
        pos = _paths_after_program(subargs, skip_next={"-m"})
        if any(a in {"-d", "--delete"} for a in subargs) or len(pos) >= 2:
            out.add(
                Effect("git_history", "git", target=git_dir, detail="git symbolic-ref")
            )
        return
    if sub == "fetch":
        pos = _paths_after_program(
            subargs,
            skip_next={"--depth", "--deepen", "--shallow-since", "-j", "--jobs", "-o"},
        )
        if "--update-head-ok" in subargs or any(":" in p for p in pos[1:]):
            out.add(
                Effect(
                    "git_history",
                    "git",
                    target=git_dir,
                    detail="git fetch local refspec",
                )
            )
        return
    if sub == "branch":
        if any(
            a in {"-f", "--force", "-M", "-C"}
            or (
                a.startswith("-")
                and not a.startswith("--")
                and any(c in a[1:] for c in "fMC")
            )
            for a in subargs
        ):
            out.add(
                Effect(
                    "git_history", "git", target=git_dir, detail="force branch update"
                )
            )
            return
        if any(
            a in {"-D", "-d", "--delete"}
            or (
                a.startswith("-")
                and not a.startswith("--")
                and any(c in a[1:] for c in "Dd")
            )
            for a in subargs
        ):
            targets = _paths_after_program(subargs)
            op = (
                "git_scratch_history"
                if targets and all(t not in PROTECTED_BRANCHES for t in targets)
                else "git_history"
            )
            out.add(Effect(op, "git", target=git_dir, detail="delete a branch"))
        return
    if sub in {"checkout", "restore"} and "." in subargs:
        out.add(
            Effect("git_scratch_history", "git", target=git_dir, detail=f"git {sub} .")
        )
        return
    if sub == "push":
        out.add(Effect("git_worktree_shared", "git", target=git_dir, detail="git push"))
        if any(
            a in {"-f", "--force"}
            or a.startswith("--force-with-lease")
            or a.startswith("+")
            for a in subargs
        ):
            out.add(Effect("git_history", "git", target=git_dir, detail="force-push"))
        return
    if sub == "commit":
        if explicit_git_dir or explicit_work_tree or git_unres:
            out.problems.append("Cannot verify commit guard for a redirected Git repository")
            return
        out.add(Effect("git_commit", "git", target=git_dir))
        has_bypass = any(a in {"--no-verify", "-n"} for a in subargs) or any(
            a.startswith("-") and not a.startswith("--") and "n" in a[1:]
            for a in subargs
        )
        has_hook_override = any(
            (a.startswith("--config-env=") and _is_hook_config(a.partition("=")[2]))
            or (a == "--config-env" and idx + 1 < len(args) and _is_hook_config(args[idx + 1]))
            or (a == "-c" and idx + 1 < len(args) and _is_hook_config(args[idx + 1]))
            or (a.startswith("-c") and not a.startswith("--") and _is_hook_config(a[2:]))
            for idx, a in enumerate(args)
        )
        if has_bypass or has_hook_override:
            out.add(
                Effect(
                    "git_history",
                    "git",
                    target=git_dir,
                    detail="git commit bypass or hook override",
                )
            )
            return
        if "--amend" in subargs:
            out.add(
                Effect(
                    "git_scratch_history",
                    "git",
                    target=git_dir,
                    detail="git commit --amend",
                )
            )
        return
    if sub == "config":
        positional = [arg for arg in subargs if not arg.startswith("-")]
        mutation = any(arg in {"--unset", "--unset-all", "--add", "--replace-all", "--remove-section", "--rename-section"} for arg in subargs)
        if not mutation and (any(arg in {"--get", "--get-all", "--get-regexp", "--list", "-l"} for arg in subargs) or len(positional) == 1):
            return
        out.add(
            Effect("git_worktree_shared", "git", target=git_dir, detail="git config")
        )
        if any(a.lower().startswith(("hook.", "core.hookspath")) for a in subargs):
            out.add(
                Effect("git_history", "git", target=git_dir, detail="change Git hooks")
            )


def analyze_command(command: str, cwd: Path) -> Analysis:
    return _shell_effects(command, cwd)


def _is_allowed_worktree_destination(target: Path, root: Path) -> bool:
    resolved = target.resolve(strict=False)
    for parent in (root / ".worktrees", root / ".claude" / "worktrees"):
        base = parent.resolve(strict=False)
        if resolved != base and resolved.is_relative_to(base):
            return True
    return False


def _matching_scope(
    target: Path,
    default_scope: WorkspaceScope,
    extra_scopes: Sequence[WorkspaceScope],
) -> WorkspaceScope:
    resolved = target.resolve(strict=False)
    candidates = [default_scope, *extra_scopes]
    matched = [
        sc
        for sc in candidates
        if resolved.is_relative_to(sc.root.resolve(strict=False))
    ]
    if not matched:
        return default_scope
    return max(matched, key=lambda sc: len(sc.root.resolve(strict=False).parts))


def _any_scope_governance(
    target: Path,
    default_scope: WorkspaceScope,
    extra_scopes: Sequence[WorkspaceScope],
) -> bool:
    for sc in (default_scope, *extra_scopes):
        if is_governance_path(
            target,
            sc.root,
            in_worktree=sc.is_worktree,
            scope=sc,
        ):
            return True
    return False


def denial_for_effects(
    effects: Iterable[Effect],
    project_root: Path,
    *,
    scope: WorkspaceScope | None = None,
    extra_scopes: Sequence[WorkspaceScope] = (),
) -> str | None:
    base_scope = scope or WorkspaceScope(root=project_root.resolve(strict=False))
    all_scopes = (base_scope, *extra_scopes)
    for effect in effects:
        if effect.operation == "git_history":
            return f"Blocked destructive Git operation ({effect.detail or effect.program})."
        if effect.operation == "git_scratch_history":
            eff_scope = (
                _matching_scope(effect.target, base_scope, extra_scopes)
                if effect.target is not None
                else base_scope
            )
            eff_root = eff_scope.root.resolve(strict=False)
            if (
                eff_scope.is_worktree
                and eff_scope.is_scratch_branch
                and effect.target is not None
                and effect.target.resolve(strict=False).is_relative_to(eff_root)
            ):
                continue
            return f"Blocked destructive Git operation ({effect.detail or effect.program})."
        if effect.operation == "git_worktree_shared":
            eff_scope = (
                _matching_scope(effect.target, base_scope, extra_scopes)
                if effect.target is not None
                else base_scope
            )
            if eff_scope.is_worktree:
                return f"Blocked shared Git repository mutation inside worktree ({effect.detail or effect.program})."
            continue
        if effect.operation == "git_worktree_add":
            eff_scope = (
                _matching_scope(effect.target, base_scope, extra_scopes)
                if effect.target is not None
                else base_scope
            )
            if (
                effect.unresolved
                or effect.target is None
                or eff_scope.is_worktree
                or not _is_allowed_worktree_destination(
                    effect.target, eff_scope.root.resolve(strict=False)
                )
            ):
                return (
                    "Blocked git worktree destination outside <repo>/.worktrees/ "
                    f"or <repo>/.claude/worktrees/ ({effect.raw_target or effect.program})."
                )
            continue
        if effect.operation not in {"write", "delete", "permission"}:
            continue
        if effect.unresolved or effect.target is None:
            continue
        target = effect.target.resolve(strict=False)
        eff_scope = _matching_scope(target, base_scope, extra_scopes)
        eff_root = eff_scope.root.resolve(strict=False)
        eff_in_worktree = eff_scope.is_worktree
        if effect.operation == "write":
            if is_locked_harness_path(target):
                return f"Blocked write to installed guard or agent configuration: {target}."
            if _any_scope_governance(target, base_scope, extra_scopes):
                return f"Blocked write to governance or hook configuration: {target}."
        if effect.operation == "delete" and effect.recursive:
            if any(
                target == sc.root.resolve(strict=False)
                or target in sc.root.resolve(strict=False).parents
                for sc in all_scopes
            ) or not any(is_allowed_write_target(target, sc.root) for sc in all_scopes):
                return f"Blocked recursive deletion of an allowed boundary or broad target: {target}."
        if (
            effect.operation == "permission"
            and effect.recursive
            and (
                any(
                    target == sc.root.resolve(strict=False)
                    or target in sc.root.resolve(strict=False).parents
                    for sc in all_scopes
                )
                or (target.is_relative_to(eff_root) and not eff_in_worktree)
                or (not target.is_relative_to(eff_root) and not _is_temp(target))
            )
        ):
            return f"Blocked recursive permission change outside temporary storage: {target}."
        if not any(
            is_allowed_write_target(target, sc.root) for sc in all_scopes
        ):
            return f"Blocked {effect.operation} outside the active workspace: {target}."
        if effect.operation == "delete" and is_locked_harness_path(target):
            return (
                f"Blocked deletion of installed guard or agent configuration: {target}."
            )
        if effect.operation == "delete" and _any_scope_governance(
            target, base_scope, extra_scopes
        ):
            return f"Blocked deletion of governance or hook configuration: {target}."
        if effect.operation == "permission":
            if is_locked_harness_path(target):
                return f"Blocked permission change to installed guard or agent configuration: {target}."
            if _any_scope_governance(target, base_scope, extra_scopes):
                return f"Blocked permission change to governance or hook configuration: {target}."
    return None


def check_command(
    command: str,
    cwd: Path,
    project_root: Path,
    *,
    scope: WorkspaceScope | None = None,
    extra_scopes: Sequence[WorkspaceScope] = (),
) -> str | None:
    analysis = analyze_command(command, cwd)
    return check_analysis(analysis, project_root, scope=scope, extra_scopes=extra_scopes)


def check_analysis(
    analysis: Analysis, project_root: Path, *,
    scope: WorkspaceScope | None = None,
    extra_scopes: Sequence[WorkspaceScope] = (),
) -> str | None:
    if analysis.problems:
        return f"Blocked because the shell command could not be analyzed safely: {analysis.problems[0]}."
    return denial_for_effects(
        analysis.effects, project_root, scope=scope, extra_scopes=extra_scopes
    )
