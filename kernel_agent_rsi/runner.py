"""Resumable local and SSH job runner with frozen SHA-256 manifests.

Workflow:
  prepare  Freeze input files into ``source-manifest.json`` + ``run-spec.json``.
  start    Launch the job asynchronously (local subprocess or SSH command).
  status   Query running/finished/failed state without restarting.
  follow   Wait up to ``--timeout`` seconds; exit 75 (DEADLINE_REACHED) on timeout.
  collect  Verify every output artifact against SHA-256 hashes.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

RUN_SPEC_SCHEMA = "kernel-agent-rsi-run/v1"
EXIT_DEADLINE = 75


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _safe_relpath(name: str) -> str:
    p = Path(name)
    if not name or p.is_absolute() or ".." in p.parts:
        raise ValueError(f"expected safe relative path, got {name!r}")
    return p.as_posix()


def prepare_attempt(
    attempt_dir: str | Path,
    *,
    job_id: str,
    command: list[str],
    files: dict[str, str | Path],
    expected_outputs: list[str] | None = None,
    transport: str = "local",
    ssh_host: str | None = None,
    remote_dir: str | None = None,
    wait_idle_cmd: str | None = None,
) -> dict[str, Any]:
    """Freeze inputs and write ``source-manifest.json`` and ``run-spec.json``."""
    if transport not in ("local", "ssh"):
        raise ValueError(f"unsupported transport: {transport!r} (expected 'local' or 'ssh')")
    if transport == "ssh" and (not ssh_host or not remote_dir):
        raise ValueError("ssh transport requires both ssh_host and remote_dir")
    if not command:
        raise ValueError("command must be nonempty")

    base = Path(attempt_dir)
    inputs_dir = base / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    manifest_files: dict[str, str] = {}
    for rel_raw, src_path in files.items():
        rel = _safe_relpath(rel_raw)
        src = Path(src_path).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"input file not found: {src}")
        dst = inputs_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        manifest_files[rel] = sha256_file(dst)

    outputs = [_safe_relpath(name) for name in (expected_outputs or [])]
    spec: dict[str, Any] = {
        "schema": RUN_SPEC_SCHEMA,
        "job_id": job_id,
        "transport": transport,
        "command": list(command),
        "files": sorted(manifest_files.keys()),
        "expected_outputs": outputs,
        "ssh_host": ssh_host,
        "remote_dir": remote_dir,
        "wait_idle_cmd": wait_idle_cmd,
    }
    manifest = {
        "schema": "kernel-agent-rsi-manifest/v1",
        "job_id": job_id,
        "files": manifest_files,
    }
    (base / "run-spec.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    (base / "source-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return spec


def _load_spec(attempt_dir: str | Path) -> dict[str, Any]:
    base = Path(attempt_dir)
    spec = json.loads((base / "run-spec.json").read_text(encoding="utf-8"))
    if spec.get("schema") != RUN_SPEC_SCHEMA:
        raise ValueError(f"invalid run-spec schema: {spec.get('schema')!r}")
    return spec


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def start_attempt(attempt_dir: str | Path) -> dict[str, Any]:
    """Start a prepared attempt without overwriting an already-running job."""
    base = Path(attempt_dir).resolve()
    spec = _load_spec(base)
    if spec["transport"] == "local":
        work_dir = base / "work"
        if (base / "exit_code").exists():
            raise RuntimeError("attempt already completed; prepare a new attempt instead of restarting")
        pid_file = base / "job.pid"
        if pid_file.exists() and _pid_alive(int(pid_file.read_text(encoding="utf-8").strip())):
            raise RuntimeError("attempt is already running")
        work_dir.mkdir(parents=True, exist_ok=True)
        for rel in spec["files"]:
            src = base / "inputs" / rel
            dst = work_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        stdout_path = base / "job.log"
        exit_path = base / "exit_code"
        cmd_str = " ".join(shlex.quote(arg) for arg in spec["command"])
        inner = f"{cmd_str}; echo $? > {shlex.quote(str(exit_path))}"
        # Double-fork via backgrounded shell so no lingering Popen child becomes a zombie
        # or triggers ResourceWarning when caller polls status/follow in the same process.
        launcher = (
            f"nohup sh -c {shlex.quote(inner)} >> {shlex.quote(str(stdout_path))} 2>&1 "
            f"< /dev/null & echo $! > {shlex.quote(str(pid_file))}"
        )
        subprocess.run(["/bin/sh", "-c", launcher], cwd=str(work_dir), check=True)
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        return {"state": "RUNNING", "pid": pid, "transport": "local"}

    # SSH transport: upload frozen inputs and launch detached remote shell.
    # Run wait_idle_cmd inside the backgrounded shell so `start` stays non-blocking.
    host = spec["ssh_host"]
    rdir = spec["remote_dir"]
    wait_cmd = spec.get("wait_idle_cmd")
    subprocess.run(["ssh", host, f"mkdir -p {shlex.quote(rdir)}"], check=True)
    subprocess.run(["scp", "-r", str(base / "inputs") + "/.", f"{host}:{rdir}/"], check=True)
    prefix = f"{wait_cmd} && " if wait_cmd else ""
    inner_cmd = f"{prefix}" + " ".join(shlex.quote(a) for a in spec["command"]) + "; echo $? > exit_code"
    remote_cmd = (
        f"cd {shlex.quote(rdir)} && "
        f"nohup sh -c {shlex.quote(inner_cmd)} > job.log 2>&1 < /dev/null & echo $! > job.pid"
    )
    subprocess.run(["ssh", host, remote_cmd], check=True)
    return {"state": "RUNNING", "transport": "ssh", "ssh_host": host, "remote_dir": rdir}


def status_attempt(attempt_dir: str | Path) -> dict[str, Any]:
    """Check job status without disturbing the running process."""
    base = Path(attempt_dir).resolve()
    spec = _load_spec(base)
    if spec["transport"] == "local":
        exit_file = base / "exit_code"
        if exit_file.exists():
            code = int(exit_file.read_text(encoding="utf-8").strip())
            return {"state": "SUCCEEDED" if code == 0 else "FAILED", "exit_code": code}
        pid_file = base / "job.pid"
        if pid_file.exists():
            pid = int(pid_file.read_text(encoding="utf-8").strip())
            if _pid_alive(pid):
                return {"state": "RUNNING", "pid": pid}
            return {"state": "EXITED_WITHOUT_CODE", "pid": pid}
        return {"state": "PREPARED"}

    host = spec["ssh_host"]
    rdir = spec["remote_dir"]
    probe = (
        f"cd {shlex.quote(rdir)} && "
        "if [ -f exit_code ]; then echo DONE:$(cat exit_code); "
        "elif [ -f job.pid ] && kill -0 $(cat job.pid) 2>/dev/null; then echo RUNNING:$(cat job.pid); "
        "elif [ -f job.pid ]; then echo LOST:$(cat job.pid); "
        "else echo PREPARED; fi"
    )
    proc = subprocess.run(["ssh", host, probe], capture_output=True, text=True, check=True)
    token = proc.stdout.strip().splitlines()[-1]
    if token.startswith("DONE:"):
        code = int(token.split(":", 1)[1].strip())
        return {"state": "SUCCEEDED" if code == 0 else "FAILED", "exit_code": code}
    if token.startswith("RUNNING:"):
        return {"state": "RUNNING", "pid": int(token.split(":", 1)[1].strip())}
    if token.startswith("LOST:"):
        return {"state": "EXITED_WITHOUT_CODE", "pid": int(token.split(":", 1)[1].strip())}
    return {"state": "PREPARED"}


def follow_attempt(
    attempt_dir: str | Path,
    *,
    timeout_s: float = 60.0,
    poll_interval_s: float = 0.25,
) -> dict[str, Any]:
    """Observe an attempt until terminal state or ``timeout_s`` (never kills it)."""
    deadline = time.monotonic() + timeout_s
    while True:
        st = status_attempt(attempt_dir)
        if st["state"] != "RUNNING":
            return st
        if time.monotonic() >= deadline:
            return {"state": "DEADLINE_REACHED", "exit_code": EXIT_DEADLINE}
        time.sleep(min(poll_interval_s, max(0.05, deadline - time.monotonic())))


def collect_attempt(attempt_dir: str | Path, destination: str | Path) -> dict[str, Any]:
    """Copy verified outputs and record SHA-256 digests."""
    base = Path(attempt_dir).resolve()
    dest = Path(destination).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    spec = _load_spec(base)
    st = status_attempt(base)
    if st["state"] not in ("SUCCEEDED", "FAILED"):
        raise RuntimeError(f"cannot collect non-terminal attempt in state {st['state']!r}")

    if spec["transport"] == "local":
        work_dir = base / "work"
        sources = list(spec["expected_outputs"])
        for rel in sources:
            src = work_dir / rel
            if not src.is_file():
                raise FileNotFoundError(f"expected output missing: {rel}")
            dst = dest / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        if (base / "job.log").is_file():
            shutil.copy2(base / "job.log", dest / "job.log")
    else:
        host = spec["ssh_host"]
        rdir = spec["remote_dir"]
        for rel in [*spec["expected_outputs"], "job.log"]:
            dst = dest / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["scp", f"{host}:{rdir}/{rel}", str(dst)], check=True)

    # Verify frozen inputs were not mutated in place.
    manifest = json.loads((base / "source-manifest.json").read_text(encoding="utf-8"))
    input_issues: list[str] = []
    for rel, expected_sha in manifest["files"].items():
        actual = sha256_file(base / "inputs" / rel)
        if actual != expected_sha:
            input_issues.append(f"frozen input mutated: {rel}")

    output_hashes: dict[str, str] = {}
    for rel in spec["expected_outputs"]:
        output_hashes[rel] = sha256_file(dest / rel)

    summary = {
        "schema": "kernel-agent-rsi-collect/v1",
        "job_id": spec["job_id"],
        "state": st["state"],
        "exit_code": st.get("exit_code"),
        "output_hashes": output_hashes,
        "input_issues": input_issues,
        "verified": (st["state"] == "SUCCEEDED" and not input_issues),
    }
    (dest / "collect-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
