//! Shared strict scoring for before/after bugfix-pair corpora.
//!
//! A pair counts as *detected* only when some rule fires on the pre-fix file inside a changed diff
//! hunk and fires fewer times inside the same hunk after the fix. Text drift of an unrelated
//! warning therefore never counts. Every score is reported next to its *reversed* control (the
//! same scoring with before/after swapped), which estimates how often a rule clears by accident.
#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

use karsi_core::lint::{lint_kernel_source, LintDiagnostic, PreflightPolicy, Severity};
use serde_json::{json, Value};

pub fn testdata_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("testdata")
}

/// Changed region of one unified-diff hunk as inclusive line ranges on both sides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hunk {
    pub old: (usize, usize),
    pub new: (usize, usize),
}

pub fn parse_hunks(diff: &str) -> Vec<Hunk> {
    fn range(tok: &str) -> Option<(usize, usize)> {
        let mut it = tok[1..].splitn(2, ',');
        let start: usize = it.next()?.parse().ok()?;
        let len: usize = it.next().map_or(Some(1), |n| n.parse().ok())?;
        Some((start, start + len.max(1) - 1))
    }
    diff.lines()
        .filter(|l| l.starts_with("@@ "))
        .filter_map(|l| {
            let mut toks = l.split_whitespace().skip(1);
            Some(Hunk {
                old: range(toks.next()?)?,
                new: range(toks.next()?)?,
            })
        })
        .collect()
}

pub fn corpus_policy(backend: &str, lang_tag: &str) -> PreflightPolicy {
    let language = match lang_tag {
        "triton" | "tilelang" => "python",
        "maca_cpp" => "maca",
        "hip_cpp" => "hip",
        _ => "cuda",
    };
    let own = |xs: &[&str]| xs.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
    PreflightPolicy {
        language: language.into(),
        target_backend: Some(backend.into()),
        target_warp_size: (backend == "maca").then_some(64),
        harness_boundary: false,
        banned_private_attrs: false,
        banned_imports: Vec::new(),
        banned_dotted_attrs: Vec::new(),
        banned_calls: Vec::new(),
        allow_dynamic_tokens: own(&[
            "getattr",
            "importlib",
            "ctypes",
            "builtins",
            "globals()",
            "locals()",
            "contextlib.suppress",
            "from contextlib import suppress",
        ]),
        allow_cuda_tokens: own(&[
            "asm volatile",
            "macro token-pasting ##",
            "cudaStreamCreate",
            "hipStreamCreate",
            "mcStreamCreate",
        ]),
        allow_native_cpp_extension: true,
        ..Default::default()
    }
}

/// KP01-KP08/KP10 police the candidate sandbox, not kernel semantics.
fn is_sandbox_rule(rule_id: &str) -> bool {
    matches!(
        rule_id,
        "KP01" | "KP02" | "KP03" | "KP04" | "KP05" | "KP06" | "KP07" | "KP08" | "KP10"
    )
}

fn cleared_rules(
    from: &[LintDiagnostic],
    to: &[LintDiagnostic],
    hunks: &[Hunk],
    reversed: bool,
    errors_only: bool,
) -> BTreeSet<String> {
    let count = |ds: &[LintDiagnostic], (lo, hi): (usize, usize)| {
        let mut m: BTreeMap<String, usize> = BTreeMap::new();
        for d in ds {
            if d.line >= lo && d.line <= hi && (!errors_only || d.severity == Severity::Error) {
                *m.entry(d.rule_id.clone()).or_default() += 1;
            }
        }
        m
    };
    let mut out = BTreeSet::new();
    for h in hunks {
        let (a, b) = if reversed {
            (h.new, h.old)
        } else {
            (h.old, h.new)
        };
        let after = count(to, b);
        for (rule, n) in count(from, a) {
            if n > after.get(&rule).copied().unwrap_or(0) {
                out.insert(rule);
            }
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct PairScore {
    pub id: String,
    pub detected: BTreeSet<String>,
    pub detected_error: BTreeSet<String>,
    pub reversed: BTreeSet<String>,
    pub fixed_file_warns: bool,
    pub new_error_after: bool,
}

pub fn score_pair(rec: &Value) -> PairScore {
    let s = |k: &str| rec[k].as_str().unwrap_or_else(|| panic!("missing {k}"));
    let pol = corpus_policy(s("backend"), s("language"));
    let run = |src: &str| -> Vec<LintDiagnostic> {
        lint_kernel_source(src, &pol)
            .diagnostics
            .into_iter()
            .filter(|d| !is_sandbox_rule(&d.rule_id))
            .collect()
    };
    let before = run(s("before_source"));
    let after = run(s("after_source"));
    let hunks = parse_hunks(s("diff_unified"));
    assert!(!hunks.is_empty(), "{}: diff has no hunk", s("id"));
    let errs = |ds: &[LintDiagnostic]| ds.iter().filter(|d| d.severity == Severity::Error).count();
    PairScore {
        id: s("id").to_string(),
        detected: cleared_rules(&before, &after, &hunks, false, false),
        detected_error: cleared_rules(&before, &after, &hunks, false, true),
        reversed: cleared_rules(&after, &before, &hunks, true, false),
        fixed_file_warns: !after.is_empty(),
        new_error_after: errs(&after) > errs(&before),
    }
}

/// Labels assigned by model annotators who never saw verifier output, keyed by pair id (`testdata/verifier_labels/labels.jsonl`).
pub fn load_labels() -> BTreeMap<String, Value> {
    let path = testdata_dir().join("verifier_labels").join("labels.jsonl");
    fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
        .lines()
        .map(|l| {
            let v: Value = serde_json::from_str(l).expect("label json");
            (v["id"].as_str().expect("label id").to_string(), v)
        })
        .collect()
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Tally {
    pub pairs: usize,
    pub detected: usize,
    pub detected_error: usize,
    pub reversed: usize,
    pub fixed_file_warns: usize,
    pub new_error_after: usize,
}

impl Tally {
    pub fn add(&mut self, s: &PairScore) {
        self.pairs += 1;
        self.detected += usize::from(!s.detected.is_empty());
        self.detected_error += usize::from(!s.detected_error.is_empty());
        self.reversed += usize::from(!s.reversed.is_empty());
        self.fixed_file_warns += usize::from(s.fixed_file_warns);
        self.new_error_after += usize::from(s.new_error_after);
    }
}

/// Tallies for: all pairs, labelled defect fixes, and defect fixes decidable from the single file.
/// Pairs without a label count only towards the first tier.
pub fn tally_ladder(scores: &[PairScore], labels: &BTreeMap<String, Value>) -> [Tally; 3] {
    let mut out = [Tally::default(); 3];
    for s in scores {
        out[0].add(s);
        let Some(l) = labels.get(&s.id) else {
            continue;
        };
        if l["kind"] == "defect_fix" {
            out[1].add(s);
            if l["vis"] == "single_file" {
                out[2].add(s);
            }
        }
    }
    out
}

pub fn print_ladder(name: &str, t: &[Tally; 3]) {
    for (tier, t) in ["all pairs", "defect fixes", "single-file defects"]
        .iter()
        .zip(t)
    {
        println!(
            "{name:12} {tier:20} n={:3} detected={:3} (error-level {:2}) reversed-control={:2} fixed-file-warns={:3} new-error={}",
            t.pairs, t.detected, t.detected_error, t.reversed, t.fixed_file_warns, t.new_error_after
        );
    }
}

/// Optional per-pair dump for offline analysis: set `KARSI_CORPUS_DUMP=<dir>`.
pub fn dump_scores(name: &str, scores: &[PairScore]) {
    if let Ok(dir) = std::env::var("KARSI_CORPUS_DUMP") {
        let body: String = scores
            .iter()
            .map(|s| {
                json!({"id": s.id, "detected": s.detected, "detected_error": s.detected_error,
                       "reversed": s.reversed, "fixed_file_warns": s.fixed_file_warns,
                       "new_error_after": s.new_error_after})
                .to_string()
                    + "\n"
            })
            .collect();
        fs::write(PathBuf::from(dir).join(format!("{name}.jsonl")), body).expect("write dump");
    }
}
