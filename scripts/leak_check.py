#!/usr/bin/env python3
"""Scan a repository for accidental home paths, credentials, and optional custom patterns.

Generic rules run out of the box. Supply private hostnames, usernames, or
project terms at runtime via ``--patterns-file`` pointing to a file outside the
repository (one regex per line, ``#`` comments ignored).

Usage:
  python3 scripts/leak_check.py [path]
  python3 scripts/leak_check.py [path] --patterns-file /path/to/local-patterns.txt
  python3 scripts/leak_check.py --selftest

Exits 0 when clean, 1 when any rule matches.
"""
from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "node_modules", ".venv", "venv", "dist", "build", "scratch", "target", "bin"}
SKIP_FILES = {"leak_check.py", "test_leak_check.py"}

GENERIC_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("macos_home_path", re.compile(r"/Users/[A-Za-z0-9._-]+/")),
    ("linux_home_path", re.compile(r"/home/[A-Za-z0-9._-]+/")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b")),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("sshpass_literal", re.compile(r"\bsshpass\s+-p\b", re.IGNORECASE)),
]


def load_custom_rules(patterns_file: Path | None) -> list[tuple[str, re.Pattern[str]]]:
    if patterns_file is None:
        return []
    rules: list[tuple[str, re.Pattern[str]]] = []
    for raw in patterns_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        rules.append((f"custom_{len(rules) + 1}", re.compile(line, re.IGNORECASE)))
    return rules


def scan_path(
    root: Path,
    *,
    extra_rules: list[tuple[str, re.Pattern[str]]] | None = None,
    skip_self: bool = True,
) -> list[dict[str, object]]:
    rules = list(GENERIC_RULES) + list(extra_rules or ())
    hits: list[dict[str, object]] = []
    if root.is_file():
        files = [root]
    else:
        files = []
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            rel_parts = p.relative_to(root).parts
            if any(part in SKIP_DIRS for part in rel_parts):
                continue
            if skip_self and p.name in SKIP_FILES:
                continue
            files.append(p)

    for file_path in files:
        try:
            text = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for rule_name, pattern in rules:
                if pattern.search(line):
                    hits.append({
                        "file": str(file_path),
                        "line": lineno,
                        "rule": rule_name,
                        "excerpt": line.strip()[:120],
                    })
    return hits


def selftest() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "leaky.txt"
        bad.write_text(
            "\n".join([
                "home = /" + "Users" + "/alice/work",
                "token = ghp_" + "A" * 24,
                "cmd = ssh" + "pass -p hunter2 ssh host",
                "internal = INTERNAL_SENTINEL_WORD",
            ]) + "\n",
            encoding="utf-8",
        )
        patterns = Path(tmp) / "patterns.txt"
        patterns.write_text("# local only\nINTERNAL_SENTINEL_WORD\n", encoding="utf-8")
        hits = scan_path(Path(tmp), extra_rules=load_custom_rules(patterns), skip_self=False)
        rules_hit = {h["rule"] for h in hits}
        expected = {"macos_home_path", "github_token", "sshpass_literal", "custom_1"}
        missing = expected - rules_hit
        if missing:
            print(f"SELFTEST FAILED: missing rules {sorted(missing)}", file=sys.stderr)
            return 1
        print(f"SELFTEST PASSED: caught {len(hits)} planted leak(s) across {sorted(rules_hit)}")
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?", default=".", help="Directory or file to scan.")
    parser.add_argument("--patterns-file", type=Path, help="Optional local file of extra regex patterns (one per line).")
    parser.add_argument("--include-self", action="store_true", help="Also scan leak_check.py and test_leak_check.py.")
    parser.add_argument("--selftest", action="store_true", help="Verify scanner catches planted leaks.")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()

    extra = load_custom_rules(args.patterns_file)
    hits = scan_path(Path(args.path).resolve(), extra_rules=extra, skip_self=not args.include_self)
    if hits:
        print(f"LEAK CHECK FAILED: {len(hits)} hit(s) found")
        for h in hits:
            print(f"  {h['file']}:{h['line']} [{h['rule']}] {h['excerpt']}")
        return 1
    print(f"LEAK CHECK CLEAN: 0 hits in {args.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
