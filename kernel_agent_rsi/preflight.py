"""AST-only static compliance and sandbox preflight.

Inspects candidate source files without importing or executing them.
"""
from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PreflightPolicy:
    """Declarative static policy enforced against candidate Python ASTs."""

    banned_imports: tuple[str, ...] = ("re", "subprocess", "urllib", "socket")
    banned_attrs: tuple[str, ...] = ("TL_DEVICE_COMPILE_FLAGS",)
    banned_private_attrs: bool = True
    banned_dotted_attrs: tuple[str, ...] = ("torch.device",)
    forbid_classes: bool = False
    banned_calls: tuple[str, ...] = ("T.import_source", "T.call_extern")
    banned_substrings: tuple[str, ...] = ()
    allow_private_attr_names: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def from_json(cls, path: str | Path) -> PreflightPolicy:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            banned_imports=tuple(data.get("banned_imports", cls.banned_imports)),
            banned_attrs=tuple(data.get("banned_attrs", cls.banned_attrs)),
            banned_private_attrs=bool(data.get("banned_private_attrs", cls.banned_private_attrs)),
            banned_dotted_attrs=tuple(data.get("banned_dotted_attrs", cls.banned_dotted_attrs)),
            forbid_classes=bool(data.get("forbid_classes", cls.forbid_classes)),
            banned_calls=tuple(data.get("banned_calls", cls.banned_calls)),
            banned_substrings=tuple(data.get("banned_substrings", cls.banned_substrings)),
            allow_private_attr_names=tuple(data.get("allow_private_attr_names", ())),
        )


@dataclass(frozen=True)
class PreflightIssue:
    line: int
    rule: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {"line": self.line, "rule": self.rule, "message": self.message}


def _dotted_name(node: ast.AST) -> str | None:
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def inspect_source(path: str | Path, policy: PreflightPolicy | None = None) -> list[PreflightIssue]:
    """Parse ``path`` as AST and report policy violations without executing it."""
    pol = policy or PreflightPolicy()
    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        return [PreflightIssue(line=0, rule="io_error", message=str(exc))]
    try:
        tree = ast.parse(text, filename=str(file_path))
    except SyntaxError as exc:
        return [PreflightIssue(line=exc.lineno or 0, rule="syntax_error", message=str(exc))]

    issues: list[PreflightIssue] = []
    banned_imports = set(pol.banned_imports)
    banned_attrs = set(pol.banned_attrs)
    banned_dotted = set(pol.banned_dotted_attrs)
    banned_calls = set(pol.banned_calls)
    allowed_private = set(pol.allow_private_attr_names)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in banned_imports or alias.name in banned_imports:
                    issues.append(PreflightIssue(node.lineno, "banned_import", f"import {alias.name!r} is disallowed"))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            if mod and (root in banned_imports or mod in banned_imports):
                issues.append(PreflightIssue(node.lineno, "banned_import", f"from {mod} import ... is disallowed"))
        elif isinstance(node, ast.ClassDef) and pol.forbid_classes:
            issues.append(PreflightIssue(node.lineno, "forbid_class", f"class definition {node.name!r} is disallowed"))
        elif isinstance(node, ast.Attribute):
            if node.attr in banned_attrs:
                issues.append(PreflightIssue(node.lineno, "banned_attr", f"attribute {node.attr!r} is disallowed"))
            if pol.banned_private_attrs and node.attr.startswith("_") and node.attr not in allowed_private:
                issues.append(PreflightIssue(node.lineno, "private_attr", f"private attribute {node.attr!r} is disallowed"))
            dotted = _dotted_name(node)
            if dotted and dotted in banned_dotted:
                issues.append(PreflightIssue(node.lineno, "banned_dotted_attr", f"attribute access {dotted!r} is disallowed"))
        elif isinstance(node, ast.Call):
            dotted = _dotted_name(node.func)
            if dotted and dotted in banned_calls:
                issues.append(PreflightIssue(node.lineno, "banned_call", f"call to {dotted!r} is disallowed"))

    if pol.banned_substrings:
        for lineno, line in enumerate(text.splitlines(), 1):
            for needle in pol.banned_substrings:
                if needle and needle in line:
                    issues.append(PreflightIssue(lineno, "banned_substring", f"disallowed token {needle!r} found"))

    issues.sort(key=lambda item: (item.line, item.rule, item.message))
    return issues
