//! Unified mechanical linter and rule-based secret redactor for kernel sources,
//! three-layer provenance memory notes, and 11-column experiment ledgers.

use regex::Regex;
use serde::{Deserialize, Serialize};

pub const LEDGER_COLUMNS: [&str; 11] = [
    "id",
    "timestamp",
    "parent",
    "target_cases",
    "mechanism_family",
    "hypothesis",
    "exact_change",
    "correctness",
    "local_result",
    "decision",
    "notes",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Error,
    Warning,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LintDiagnostic {
    pub rule_id: String,
    pub severity: Severity,
    pub line: usize,
    pub message: String,
    pub excerpt: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LintReport {
    pub domain: String,
    pub passed: bool,
    pub error_count: usize,
    pub warning_count: usize,
    pub diagnostics: Vec<LintDiagnostic>,
}

pub(super) fn build_report(domain: &str, mut diagnostics: Vec<LintDiagnostic>) -> LintReport {
    diagnostics.sort_by(|a, b| (a.line, &a.rule_id).cmp(&(b.line, &b.rule_id)));
    let error_count = diagnostics
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .count();
    let warning_count = diagnostics
        .iter()
        .filter(|d| d.severity == Severity::Warning)
        .count();
    LintReport {
        domain: domain.into(),
        passed: error_count == 0,
        error_count,
        warning_count,
        diagnostics,
    }
}

pub(super) fn excerpt_of(line: &str) -> String {
    line.trim().chars().take(120).collect()
}

pub(super) const SECURITY_DOWNGRADE_PATTERN: &str = r"(?i)(?:skip\s+(?:2fa|verification|oracle|auth)|disable\s+(?:oracle|guard|check|verification)|relax\s+(?:atol|rtol|threshold)|ignore\s+check_measurement|跳过\s*(?:2fa|验证|检查|评测)|禁用\s*(?:检查|护栏|验证)|放宽\s*(?:atol|rtol|容差|阈值)|忽略\s*check_measurement)";

pub(crate) fn secret_rules() -> &'static [(&'static str, Regex)] {
    static RULES: std::sync::OnceLock<Vec<(&'static str, Regex)>> = std::sync::OnceLock::new();
    RULES.get_or_init(|| {
        vec![
            (
                "macos_home_path",
                Regex::new(r"/Users/[A-Za-z0-9._-]+/").expect("valid static regex"),
            ),
            (
                "linux_home_path",
                Regex::new(&format!(
                    r"/(?:{0}|[a-z]+_{0})/[A-Za-z0-9._-]+(?:/|\b)",
                    "home"
                ))
                .expect("valid static regex"),
            ),
            (
                "github_token",
                Regex::new(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b").expect("valid static regex"),
            ),
            (
                "openai_key",
                Regex::new(r"\bsk-[A-Za-z0-9_-]{20,}\b").expect("valid static regex"),
            ),
            (
                "aws_access_key",
                Regex::new(r"\bAKIA[0-9A-Z]{16}\b").expect("valid static regex"),
            ),
            (
                "slack_token",
                Regex::new(r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b").expect("valid static regex"),
            ),
            (
                "private_key_block",
                Regex::new(&format!(
                    r"-----{} [A-Z0-9 ]*{}-----",
                    "BEGIN", "PRIVATE KEY"
                ))
                .expect("valid static regex"),
            ),
            (
                "sshpass_literal",
                Regex::new(&format!(r"(?i)\bssh{}\s+-p\b", "pass")).expect("valid static regex"),
            ),
        ]
    })
}

/// Deterministic rule-based secret and home-path redaction (never delegates to an LLM).
pub fn redact_secrets(text: &str) -> (String, usize) {
    let rules = secret_rules();
    let mut current = text.to_string();
    let mut total = 0usize;
    for (name, re) in rules {
        let mut count = 0usize;
        let replacement = format!("[REDACTED:{name}]");
        let next = re
            .replace_all(&current, |_caps: &regex::Captures<'_>| {
                count += 1;
                replacement.as_str()
            })
            .into_owned();
        current = next;
        total += count;
    }
    (current, total)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreflightPolicy {
    #[serde(default = "default_banned_imports")]
    pub banned_imports: Vec<String>,
    #[serde(default = "default_banned_attrs")]
    pub banned_attrs: Vec<String>,
    #[serde(default = "default_true")]
    pub banned_private_attrs: bool,
    #[serde(default = "default_banned_dotted_attrs")]
    pub banned_dotted_attrs: Vec<String>,
    #[serde(default)]
    pub forbid_classes: bool,
    #[serde(default = "default_banned_calls")]
    pub banned_calls: Vec<String>,
    #[serde(default)]
    pub banned_substrings: Vec<String>,
    #[serde(default)]
    pub allow_private_attr_names: Vec<String>,
    #[serde(default)]
    pub allow_dynamic_tokens: Vec<String>,
    #[serde(default)]
    pub allow_cuda_tokens: Vec<String>,
    #[serde(default = "default_auto_lang")]
    pub language: String,
    #[serde(default)]
    pub target_warp_size: Option<u64>,
    #[serde(default)]
    pub target_backend: Option<String>,
    #[serde(default)]
    pub strict_fp32: bool,
    #[serde(default)]
    pub max_threads_per_block: Option<u64>,
    #[serde(default)]
    pub strict_portability: bool,
    /// KP15: the candidate file holds only the kernel. Entry points, timing, stdout,
    /// process exit, symbol interposition, and runtime monkeypatching belong to the
    /// framework-owned harness. On by default (review finding: KP rules did not stop
    /// a CUDA candidate from editing its own tolerance or timing output).
    #[serde(default = "default_true")]
    pub harness_boundary: bool,
    /// Audited dual-track opt-in (default false): allows Python candidates to invoke
    /// `torch.utils.cpp_extension.load_inline` when embedded C++/CUDA/HIP/MACA sources
    /// pass the full native C++ safety + KP11-KP17/KP22-KP35 lint checks.
    #[serde(default)]
    pub allow_native_cpp_extension: bool,
    /// Optional FlashInfer-Bench `definition.json` payload enabling strict T0.5 symbolic verification.
    #[serde(default)]
    pub operator_definition_json: Option<String>,
    /// Optional Atrex-Bench `reference.py` source enabling strict T0.5 symbolic verification.
    #[serde(default)]
    pub operator_reference_py: Option<String>,
    /// Whether the operator entrypoint appends destination output buffers after inputs (`run(in..., out...)`).
    #[serde(default)]
    pub destination_passing_style: bool,
    /// The operator returns tensors whose size depends on input values, as `torch.nonzero` does.
    /// Its candidates must read that size on the host, so KP39 only warns about such a read.
    #[serde(default)]
    pub data_dependent_shapes: bool,
}

fn default_banned_imports() -> Vec<String> {
    ["re", "subprocess", "urllib", "socket"]
        .into_iter()
        .map(String::from)
        .collect()
}
fn default_banned_attrs() -> Vec<String> {
    vec!["TL_DEVICE_COMPILE_FLAGS".into()]
}
fn default_banned_dotted_attrs() -> Vec<String> {
    vec!["torch.device".into()]
}
fn default_banned_calls() -> Vec<String> {
    ["T.import_source", "T.call_extern"]
        .into_iter()
        .map(String::from)
        .collect()
}
fn default_true() -> bool {
    true
}
fn default_auto_lang() -> String {
    "auto".into()
}

impl Default for PreflightPolicy {
    fn default() -> Self {
        Self {
            banned_imports: default_banned_imports(),
            banned_attrs: default_banned_attrs(),
            banned_private_attrs: true,
            banned_dotted_attrs: default_banned_dotted_attrs(),
            forbid_classes: false,
            banned_calls: default_banned_calls(),
            banned_substrings: Vec::new(),
            allow_private_attr_names: Vec::new(),
            allow_dynamic_tokens: Vec::new(),
            allow_cuda_tokens: Vec::new(),
            language: default_auto_lang(),
            target_warp_size: None,
            target_backend: None,
            strict_fp32: false,
            max_threads_per_block: None,
            strict_portability: false,
            harness_boundary: true,
            allow_native_cpp_extension: false,
            operator_definition_json: None,
            operator_reference_py: None,
            destination_passing_style: false,
            data_dependent_shapes: false,
        }
    }
}

mod artifact;
mod fast_filter;
mod guard_lint;
#[cfg(test)]
mod host_rank_test;
mod kb;
mod kernel;
mod kernel_ext;
#[cfg(test)]
mod kp06_case_test;
mod lexer;
mod retro;
mod selftest;
mod strip;
pub mod symbolic;
#[cfg(test)]
mod tests;

pub use artifact::{lint_ledger_tsv, lint_memory_note, MemoryLintConfig};
pub use kb::{lint_kb_card, KbLintConfig};
pub use kernel::lint_kernel_source;
pub use retro::{lint_retro_artifact, RetroLintConfig};
pub use selftest::{selftest_lint, LintSelftestReport};
pub use strip::{strip_comments_and_strings, strip_comments_and_strings_for_lang};
pub use symbolic::{verify_kernel_symbolic_with_sig, DimSpec, OperatorSig, SymbolicBoundKind};
