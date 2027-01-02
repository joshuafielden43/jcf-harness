"""Protect existing acceptance assets from silent agent edits."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

APPROVALS_DIR = Path("/usr/local/libexec/claude-hooks/acceptance-approvals")
MANAGED_INSTALLER = APPROVALS_DIR.parent / "install.py"


def _installer_path() -> Path:
    for candidate in (
        MANAGED_INSTALLER,
        Path(__file__).resolve().with_name("install.py"),
    ):
        if candidate.is_file():
            return candidate
    return MANAGED_INSTALLER


def _approval_command(repo: Path | None = None, *, worktree: bool = False) -> str:
    parts = [
        "sudo",
        "python3",
        shlex.quote(str(_installer_path())),
        "--approve-acceptance",
    ]
    if repo is not None:
        parts.append(shlex.quote(str(repo)))
    if worktree:
        parts.append("--worktree")
    return " ".join(parts)


APPROVAL_COMMAND = _approval_command()


@dataclass(frozen=True)
class Change:
    path: str
    old_sha: str | None
    new_sha: str | None
    status: str

    def serialise(self) -> dict[str, str | None]:
        return {"old": self.old_sha, "new": self.new_sha, "status": self.status}


def _git(
    repo: Path,
    *args: str,
    text: bool = True,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=text,
        check=False,
        env=env,
    )


def _head(repo: Path) -> str | None:
    result = _git(repo, "rev-parse", "--verify", "--quiet", "HEAD")
    if result.returncode == 0:
        return result.stdout.strip()
    if result.returncode == 1:
        branch = _git(repo, "symbolic-ref", "--quiet", "HEAD")
        if branch.returncode == 0:
            ref = _git(repo, "show-ref", "--verify", "--quiet", branch.stdout.strip())
            if ref.returncode == 1:
                return None
    raise ValueError("Git could not resolve HEAD")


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


def is_control_acceptance_path(rel: str) -> bool:
    """True for pytest, scanner-config, and verification control files gated even when newly added."""
    path = Path(rel)
    parts_lower = [part.lower() for part in path.parts]
    name = path.name.lower()
    if (
        name in {"conftest.py", "pytest.ini", "tox.ini", ".coveragerc"}
        or name in SCANNER_CONFIG_NAMES
    ):
        return True
    if "tools" in parts_lower and name.startswith(("verify", "verification")):
        return True
    return False


def is_acceptance_path(rel: str) -> bool:
    """True for an existing acceptance asset path.

    New files are allowed regardless: this function is only consulted for paths
    that exist in the base commit.
    """
    path = Path(rel)
    parts = path.parts
    lower = rel.lower()
    name = path.name.lower()
    if any(
        part.lower()
        in {
            "tests",
            "test",
            "fixtures",
            "__snapshots__",
            "snapshots",
            "golden",
            "corpus",
        }
        for part in parts
    ):
        return True
    if name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py":
        return True
    if name in {"pytest.ini", "tox.ini", ".coveragerc"} or name in SCANNER_CONFIG_NAMES:
        return True
    if name.startswith("expected") and name.endswith(
        (".json", ".yaml", ".yml", ".txt")
    ):
        return True
    if name.endswith((".snap", ".snapshot")) or ".expected." in name:
        return True
    if "tools" in parts and path.name.startswith(("verify", "verification")):
        return True
    if lower.startswith("tools/verify") or lower.startswith("tools/verification"):
        return True
    return False


def _sha(blob: bytes | None) -> str | None:
    return hashlib.sha256(blob).hexdigest() if blob is not None else None


def _git_blob(repo: Path, rev: str, rel: str) -> bytes:
    result = _git(repo, "show", f"{rev}:{rel}", text=False)
    if result.returncode != 0:
        raise ValueError(f"Git could not read the base version of {rel!r}")
    return result.stdout


def _index_blob(
    repo: Path, rel: str, env: dict[str, str] | None = None
) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(repo), "show", f":{rel}"],
        capture_output=True,
        check=False,
        env=env,
    )
    if result.returncode != 0:
        raise ValueError(f"Git could not read the selected index version of {rel!r}")
    return result.stdout


def _worktree_blob(repo: Path, rel: str) -> bytes | None:
    path = repo / rel
    if path.is_symlink():
        return os.readlink(path).encode("utf-8", errors="surrogateescape")
    if not path.is_file():
        return None
    return path.read_bytes()


def _diff_entries(
    repo: Path,
    *,
    cached: bool = True,
    base: str | None = None,
    env: dict[str, str] | None = None,
) -> list[tuple[str, str]]:
    """Return (status, path) pairs for staged (cached) or working-tree changes."""
    args = (
        ["diff", "--cached", "--no-renames", "--name-status", "-z"]
        if cached
        else ["diff", "--no-renames", "--name-status", "-z"]
    )
    if cached and base is not None:
        args.append(base)
    result = _git(repo, *args, "--", env=env)
    if result.returncode != 0:
        raise ValueError("Git could not inspect acceptance changes")
    fields = result.stdout.split("\0")
    out: list[tuple[str, str]] = []
    i = 0
    while i < len(fields) - 1:
        status = fields[i]
        i += 1
        if not status:
            continue
        if status[:1] in {"R", "C"} and i + 1 < len(fields):
            old, new = fields[i], fields[i + 1]
            out.extend([(status + "old", old), (status, new)])
            i += 2
        elif i < len(fields):
            out.append((status, fields[i]))
            i += 1
    return out


def changes(
    repo: Path,
    base: str | None = None,
    *,
    env: dict[str, str] | None = None,
) -> list[Change]:
    """Return changed, previously protected acceptance paths in the index."""
    base = base or _head(repo)
    if base is None:
        return []
    out: list[Change] = []
    for status, rel in _diff_entries(repo, cached=True, base=base, env=env):
        original = rel
        if status.endswith("old"):
            # A rename out of a protected path is a protected deletion.
            original = rel
        if not is_acceptance_path(original):
            continue
        old = None if status == "A" else _sha(_git_blob(repo, base, original))
        if old is None and not is_control_acceptance_path(original):
            continue
        new_rel = rel
        if status.endswith("old") or status == "D":
            new = None
        else:
            new = _sha(_index_blob(repo, new_rel, env=env))
        if old != new:
            out.append(Change(original, old, new, status))
    # Rename old-side and new-side may produce duplicate old path; keep one.
    dedup: dict[str, Change] = {}
    for change in out:
        previous = dedup.get(change.path)
        if previous is None or change.status != "old":
            dedup[change.path] = change
    return sorted(dedup.values(), key=lambda c: c.path)


def worktree_changes(
    repo: Path,
    base: str | None = None,
    *,
    env: dict[str, str] | None = None,
) -> list[Change]:
    """Return protected changes as `git commit -a` would commit them."""
    base = base or _head(repo)
    if base is None:
        return []
    staged_entries = _diff_entries(repo, cached=True, base=base, env=env)
    unstaged_entries = _diff_entries(repo, cached=False, env=env)
    unstaged_by_path: dict[str, str] = {
        rel: status for status, rel in unstaged_entries if not status.endswith("old")
    }
    out: list[Change] = []
    seen_new_paths: set[str] = set()
    for status, rel in staged_entries:
        if not status.endswith("old"):
            seen_new_paths.add(rel)
        if not is_acceptance_path(rel):
            continue
        old = None if status == "A" else _sha(_git_blob(repo, base, rel))
        if old is None and not is_control_acceptance_path(rel):
            continue
        if status.endswith("old") or status == "D":
            new = None
            eff_status = status
        else:
            w_status = unstaged_by_path.get(rel)
            if w_status is None:
                new = _sha(_index_blob(repo, rel, env=env))
                eff_status = status
            elif w_status == "D":
                new = None
                eff_status = "D"
            else:
                new = _sha(_worktree_blob(repo, rel))
                eff_status = status
        if old != new:
            out.append(Change(rel, old, new, eff_status))

    for status, rel in unstaged_entries:
        if status.endswith("old") or rel in seen_new_paths:
            continue
        if not is_acceptance_path(rel):
            continue
        old = None if status == "A" else _sha(_git_blob(repo, base, rel))
        if old is None and not is_control_acceptance_path(rel):
            continue
        new = None if status == "D" else _sha(_worktree_blob(repo, rel))
        if old != new:
            out.append(Change(rel, old, new, status))

    dedup: dict[str, Change] = {}
    for change in out:
        previous = dedup.get(change.path)
        if previous is None or change.status != "old":
            dedup[change.path] = change
    return sorted(dedup.values(), key=lambda c: c.path)


def approval_file(repo: Path, base: str, directory: Path | None = None) -> Path:
    directory = directory or APPROVALS_DIR
    repo_key = hashlib.sha256(str(repo.resolve()).encode()).hexdigest()
    return directory / repo_key / f"{base}.json"


def _load_approval(
    repo: Path,
    base: str,
    directory: Path | None,
    *,
    require_root_owner: bool,
) -> dict[str, dict[str, str | None]] | None:
    directory = directory or APPROVALS_DIR
    path = approval_file(repo, base, directory)
    try:
        if require_root_owner and directory == APPROVALS_DIR:
            if path.stat().st_uid != 0:
                return None
            parent = path.parent
            if parent.stat().st_uid != 0:
                return None
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if raw.get("repo") != str(repo.resolve()) or raw.get("base") != base:
        return None
    files = raw.get("files")
    if not isinstance(files, dict):
        return None
    return files


def missing_approval_reason(
    repo: Path,
    *,
    directory: Path | None = None,
    require_root_owner: bool = True,
    base: str | None = None,
) -> str | None:
    directory = directory or APPROVALS_DIR
    base = base or _head(repo)
    if base is None:
        return None
    changed = changes(repo, base)
    if not changed:
        return None
    expected = {c.path: c.serialise() for c in changed}
    approved = _load_approval(
        repo, base, directory, require_root_owner=require_root_owner
    )
    if approved == expected:
        return None
    if "GIT_INDEX_FILE" in os.environ:
        persistent_env = {k: v for k, v in os.environ.items() if k != "GIT_INDEX_FILE"}
        persistent = {
            c.path: c.serialise() for c in changes(repo, base, env=persistent_env)
        }
    else:
        persistent = expected
    uses_worktree = persistent != expected
    names = ", ".join(c.path for c in changed[:6])
    more = "" if len(changed) <= 6 else f" and {len(changed) - 6} more"
    cmd = _approval_command(repo, worktree=uses_worktree)
    if approved is not None:
        detail = (
            " (commit includes unstaged working-tree edits; existing approval matches the older staged index)"
            if uses_worktree and approved == persistent
            else " (commit includes unstaged working-tree edits)"
            if uses_worktree
            else ""
        )
        return (
            f"Protected acceptance files changed since existing approval{detail}: "
            f"{names}{more}. Run in Terminal: {cmd}"
        )
    detail = " (commit includes unstaged working-tree edits)" if uses_worktree else ""
    return (
        f"Protected acceptance files changed without owner approval{detail}: "
        f"{names}{more}. Run in Terminal: {cmd}"
    )


def approve(
    repo: Path,
    directory: Path | None = None,
    *,
    include_worktree: bool = False,
) -> str:
    """Record the exact acceptance changes for the current base commit."""
    repo = repo.resolve()
    directory = directory or APPROVALS_DIR
    base = _head(repo)
    if base is None:
        return "Repository has no commit to approve against."
    staged = changes(repo, base)
    working = worktree_changes(repo, base)
    if include_worktree:
        changed = working
        source_label = "working-tree"
        if not changed:
            return "No protected acceptance changes are staged or modified in the working tree."
    elif staged:
        changed = staged
        source_label = "staged"
    elif working:
        changed = working
        source_label = "working-tree"
    else:
        return "No protected acceptance changes are staged."
    directory.mkdir(parents=True, exist_ok=True)
    target = approval_file(repo, base, directory)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "repo": str(repo),
        "base": base,
        "files": {c.path: c.serialise() for c in changed},
    }
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    target.chmod(0o644)
    try:
        os.chown(target.parent, 0, 0)
        os.chown(target, 0, 0)
    except PermissionError:
        if directory.resolve() == APPROVALS_DIR.resolve():
            raise
    lines = [f"Approved {len(changed)} {source_label} acceptance change(s) for {repo}."]
    for change in changed:
        lines.append(
            f"  {change.status:>3}  {change.path}  {change.new_sha or '(deleted)'}"
        )
    lines.append(f"Approval record: {target}")
    if not include_worktree and staged:
        staged_map = {c.path: c.serialise() for c in staged}
        working_map = {c.path: c.serialise() for c in working}
        if working_map != staged_map:
            diff_paths = sorted(
                p
                for p in set(staged_map) | set(working_map)
                if staged_map.get(p) != working_map.get(p)
            )
            names = ", ".join(diff_paths[:6])
            more = "" if len(diff_paths) <= 6 else f" and {len(diff_paths) - 6} more"
            lines.append(
                f"Warning: unstaged working-tree edits also exist for: {names}{more}. "
                "This approval matches the staged index only (plain git commit). "
                f"For git commit -a, re-run: {_approval_command(repo, worktree=True)}"
            )
    return "\n".join(lines)


def check_index(
    repo: Path | None = None,
    *,
    approvals_dir: Path | None = None,
    require_root_owner: bool = True,
) -> int:
    """Entry point for Git's prepare-commit-msg hook."""
    repo = (repo or Path.cwd()).resolve()
    try:
        reason = missing_approval_reason(
            repo,
            directory=approvals_dir,
            require_root_owner=require_root_owner,
        )
    except (OSError, ValueError) as exc:
        reason = f"Acceptance inspection failed: {exc}."
    if reason:
        print(reason, file=sys.stderr)
        return 1
    return 0
