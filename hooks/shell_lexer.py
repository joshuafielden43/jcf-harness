#!/usr/bin/env python3
"""Quote-, escape-, comment-, and heredoc-aware POSIX/Bash structural analyzer.

Zero external dependencies; runs identically on macOS and Linux (cloud VMs).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re

ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
FD_DUP_RE = re.compile(r"^&\d+$|^&-$")


@dataclass
class Statement:
    env_assignments: list[str] = field(default_factory=list)
    argv: list[str] = field(default_factory=list)
    raw_tokens: list[str] = field(default_factory=list)


@dataclass
class ShellAnalysis:
    statements: list[Statement] = field(default_factory=list)
    chain_ops: list[str] = field(default_factory=list)
    pipe_ops: list[str] = field(default_factory=list)
    has_cmd_subst: bool = False
    has_proc_subst: bool = False
    has_subshell: bool = False
    write_redirects: list[str] = field(default_factory=list)
    parse_error: str | None = None


def _scan_double_quoted(src: str, idx: int) -> tuple[str, int, bool, str | None]:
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
            buf.append(src[i : end + 1])
            i = end + 1
            continue
        if ch == "$" and i + 1 < n and src[i + 1] == "(":
            saw_subst = True
            sub_end, err = _skip_balanced_parens(src, i + 1)
            if err:
                return "", n, True, err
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
) -> tuple[int, bool, str | None]:
    n = len(src)
    pos = newline_idx + 1
    saw_subst = False
    for delim, strip_tabs, quoted in pending_heredocs:
        matched = False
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
            if not quoted and ("$(" in line or "`" in line):
                cleaned = re.sub(r"\\.", "", line)
                if "$(" in cleaned or "`" in cleaned:
                    saw_subst = True
            if next_pos > n:
                break
            pos = next_pos
        if not matched:
            return n, saw_subst, f"unclosed heredoc (missing delimiter {delim!r})"
    return pos, saw_subst, None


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
                new_i, saw_subst, err = _consume_heredoc_lines(src, i, pending_heredocs)
                pending_heredocs.clear()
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
                val, i, saw_subst, err = _scan_double_quoted(src, i)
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
                word_parts.append(src[i : end + 1])
                i = end + 1
                continue
            if c == "$" and i + 1 < n and src[i + 1] == "(":
                result.has_cmd_subst = True
                end_i, err = _skip_balanced_parens(src, i + 1)
                if err:
                    result.parse_error = err
                    return result
                word_parts.append(src[i:end_i])
                i = end_i
                continue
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
                raw_items.append(("WORD", word))

    if expect_heredoc_delim is not None:
        result.parse_error = "heredoc operator missing delimiter"
        return result
    if pending_heredocs:
        result.parse_error = (
            f"unclosed heredoc (missing delimiter {pending_heredocs[0][0]!r})"
        )
        return result

    cur_words: list[str] = []
    idx_item = 0
    while idx_item < len(raw_items):
        kind, val = raw_items[idx_item]
        if kind == "OP":
            if cur_words:
                result.statements.append(_build_statement(cur_words))
                cur_words = []
            idx_item += 1
            continue
        if kind == "REDIR":
            nxt = raw_items[idx_item + 1] if idx_item + 1 < len(raw_items) else None
            if nxt and nxt[0] in ("WORD", "HEREDOC_DELIM"):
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
                    elif target != "/dev/null" and not FD_DUP_RE.match(target):
                        result.write_redirects.append(target)
                idx_item += 2
                continue
            idx_item += 1
            continue
        if kind == "WORD":
            cur_words.append(val)
        idx_item += 1

    if cur_words:
        result.statements.append(_build_statement(cur_words))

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
