"""Pluggable external GPU utilization monitors and environment guard checks.

A paired benchmark reading is only trustworthy when no external process is
active on the physical GPU immediately before and after each timed process.
This module abstracts vendor SMI tools behind a minimal protocol and validates
the recorded per-process environment payload.
"""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from typing import Any, Protocol

ENVIRONMENT_SCHEMA = "kernel-agent-rsi-env/v1"


class GpuMonitor(Protocol):
    """Minimal protocol for reading physical GPU utilization percentage."""

    backend_name: str

    def read_usage(self) -> int:
        """Return integer GPU utilization percentage in [0, 100]."""
        ...


def _parse_single_percent(values: list[str], source: str) -> int:
    if len(values) != 1:
        raise RuntimeError(f"expected one GPU usage percentage from {source}, got {len(values)}: {values!r}")
    pct = int(values[0])
    if not 0 <= pct <= 100:
        raise RuntimeError(f"GPU usage percentage out of range [0, 100] from {source}: {pct}")
    return pct


@dataclass(frozen=True)
class NvidiaSmiMonitor:
    """Read physical GPU utilization via ``nvidia-smi``."""

    device_index: int = 0
    timeout_s: float = 10.0
    backend_name: str = "nvidia-smi"

    def read_usage(self) -> int:
        cmd = [
            "nvidia-smi",
            "-i",
            str(self.device_index),
            "--query-gpu=utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=self.timeout_s)
        return self.parse_output(proc.stdout)

    @staticmethod
    def parse_output(stdout: str) -> int:
        values = re.findall(r"^\s*(\d+)\s*$", stdout, re.MULTILINE)
        return _parse_single_percent(values, "nvidia-smi")


@dataclass(frozen=True)
class RocmSmiMonitor:
    """Read physical GPU utilization via ``rocm-smi``."""

    device_index: int = 0
    timeout_s: float = 10.0
    backend_name: str = "rocm-smi"

    def read_usage(self) -> int:
        cmd = ["rocm-smi", "-d", str(self.device_index), "--showuse"]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=self.timeout_s)
        return self.parse_output(proc.stdout)

    @staticmethod
    def parse_output(stdout: str) -> int:
        values = re.findall(r"GPU\s*use\s*\(%\)\s*:\s*(\d+)", stdout, re.IGNORECASE)
        return _parse_single_percent(values, "rocm-smi")


@dataclass(frozen=True)
class MxSmiMonitor:
    """Read physical GPU utilization via ``mx-smi``."""

    device_index: int = 0
    timeout_s: float = 10.0
    backend_name: str = "mx-smi"

    def read_usage(self) -> int:
        cmd = ["mx-smi", "--show-usage"]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=self.timeout_s)
        return self.parse_output(proc.stdout, device_index=self.device_index)

    @staticmethod
    def parse_output(stdout: str, device_index: int = 0) -> int:
        values = re.findall(r"^\s*GPU\s*:\s*(\d+)\s*%\s*$", stdout, re.MULTILINE)
        if len(values) > 1 and 0 <= device_index < len(values):
            return _parse_single_percent([values[device_index]], f"mx-smi[{device_index}]")
        return _parse_single_percent(values, "mx-smi")


@dataclass(frozen=True)
class NoopMonitor:
    """CPU/CI monitor that always reports 0% utilization."""

    backend_name: str = "noop"

    def read_usage(self) -> int:
        return 0


class MockMonitor:
    """Deterministic monitor for unit tests and synthetic simulations."""

    def __init__(self, readings: list[int | Exception], backend_name: str = "mock") -> None:
        self._readings = list(readings)
        self._index = 0
        self.backend_name = backend_name

    def read_usage(self) -> int:
        if self._index >= len(self._readings):
            raise RuntimeError("MockMonitor exhausted")
        item = self._readings[self._index]
        self._index += 1
        if isinstance(item, Exception):
            raise item
        return _parse_single_percent([str(item)], self.backend_name)


def get_monitor(name: str, device_index: int = 0) -> GpuMonitor:
    """Factory returning a monitor instance by backend name."""
    key = name.strip().lower()
    if key in ("nvidia", "nvidia-smi"):
        return NvidiaSmiMonitor(device_index=device_index)
    if key in ("rocm", "rocm-smi"):
        return RocmSmiMonitor(device_index=device_index)
    if key in ("mx", "mx-smi", "maca"):
        return MxSmiMonitor(device_index=device_index)
    if key in ("noop", "none", "cpu"):
        return NoopMonitor()
    raise ValueError(f"unknown GPU monitor backend: {name!r} (expected nvidia-smi, rocm-smi, mx-smi, or noop)")


def make_environment_protocol(backend: str) -> dict[str, Any]:
    """Initialize an environment protocol record for one timed process."""
    return {
        "schema": ENVIRONMENT_SCHEMA,
        "backend": backend,
        "before_percent": None,
        "after_percent": None,
    }


def record_environment_reading(protocol: dict[str, Any], monitor: GpuMonitor, endpoint: str) -> None:
    """Capture ``before_percent`` or ``after_percent`` without discarding samples on error."""
    if endpoint not in ("before_percent", "after_percent"):
        raise ValueError(f"invalid environment endpoint: {endpoint!r}")
    try:
        protocol[endpoint] = monitor.read_usage()
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
        protocol[endpoint] = None
        protocol[f"{endpoint}_error"] = str(exc)


def validate_environment_protocol(protocol: Any) -> tuple[bool, str]:
    """Validate that a single process was bracketed by 0% external GPU activity.

    Returns ``(ok, reason)`` where ``reason`` is empty when valid.
    """
    if not isinstance(protocol, dict) or protocol.get("schema") != ENVIRONMENT_SCHEMA:
        return False, f"missing or invalid environment protocol schema (expected {ENVIRONMENT_SCHEMA})"
    values: list[int] = []
    for key in ("before_percent", "after_percent"):
        if protocol.get(f"{key}_error"):
            return False, f"environment monitor error at {key}: {protocol[f'{key}_error']}"
        val = protocol.get(key)
        if type(val) is not int or not 0 <= val <= 100:
            return False, f"environment reading {key} must be integer in [0, 100], got {val!r}"
        values.append(val)
    if any(values):
        return False, f"external physical GPU activity brackets timing: {values}"
    return True, ""
