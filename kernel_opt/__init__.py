"""Evaluator-first harness for agentic GPU kernel optimization."""

from .gpu_monitor import (
    ENVIRONMENT_SCHEMA,
    GpuMonitor,
    MockMonitor,
    MxSmiMonitor,
    NoopMonitor,
    NvidiaSmiMonitor,
    RocmSmiMonitor,
    get_monitor,
    validate_environment_protocol,
)
from .ledger import COLUMNS, ClosedIndex, freeze_delivery, lint_ledger, load_ledger
from .oracle import (
    HOLDOUT_SCHEMA,
    byte_floor_check,
    exercise_same_address,
    reserve_holdout,
    run_mutant_audit,
    validate_holdout_plan,
)
from .paired import balanced_order, run_paired_benchmark
from .preflight import PreflightIssue, PreflightPolicy, inspect_source
from .runner import (
    EXIT_DEADLINE,
    collect_attempt,
    follow_attempt,
    prepare_attempt,
    start_attempt,
    status_attempt,
)
from .verdict import (
    COLD_SCHEMA,
    Verdict,
    VerdictResult,
    compute_margin,
    compute_pair_reductions,
    evaluate_case,
    evaluate_results,
    exit_code_for_verdicts,
    render_verdict_markdown,
    validate_cold_protocol,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "COLUMNS",
    "COLD_SCHEMA",
    "ENVIRONMENT_SCHEMA",
    "EXIT_DEADLINE",
    "HOLDOUT_SCHEMA",
    "ClosedIndex",
    "GpuMonitor",
    "MockMonitor",
    "MxSmiMonitor",
    "NoopMonitor",
    "NvidiaSmiMonitor",
    "PreflightIssue",
    "PreflightPolicy",
    "RocmSmiMonitor",
    "Verdict",
    "VerdictResult",
    "balanced_order",
    "byte_floor_check",
    "collect_attempt",
    "compute_margin",
    "compute_pair_reductions",
    "evaluate_case",
    "evaluate_results",
    "exercise_same_address",
    "exit_code_for_verdicts",
    "follow_attempt",
    "freeze_delivery",
    "get_monitor",
    "inspect_source",
    "lint_ledger",
    "load_ledger",
    "prepare_attempt",
    "render_verdict_markdown",
    "reserve_holdout",
    "run_mutant_audit",
    "run_paired_benchmark",
    "start_attempt",
    "status_attempt",
    "validate_cold_protocol",
    "validate_environment_protocol",
    "validate_holdout_plan",
]
