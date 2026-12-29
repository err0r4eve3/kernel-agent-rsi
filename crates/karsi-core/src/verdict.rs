//! Seven-state paired-difference verdict engine and regrade diffing.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{COLD_SCHEMA, ENVIRONMENT_SCHEMA};

pub const DEFAULT_COLD_FLUSH_BYTES: i64 = 256 << 20;
pub const DEFAULT_FLOOR_PCT: f64 = 0.5;
pub const DEFAULT_SIGMA_MULT: f64 = 3.0;
pub const DEFAULT_MIN_PAIRS: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Verdict {
    #[serde(rename = "GAIN")]
    Gain,
    #[serde(rename = "REGRESSION")]
    Regression,
    #[serde(rename = "INCONCLUSIVE")]
    Inconclusive,
    #[serde(rename = "NOISY")]
    Noisy,
    #[serde(rename = "CONTROL_ONLY")]
    ControlOnly,
    #[serde(rename = "INCORRECT")]
    Incorrect,
    #[serde(rename = "CHECK_MEASUREMENT")]
    CheckMeasurement,
}

impl Verdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            Verdict::Gain => "GAIN",
            Verdict::Regression => "REGRESSION",
            Verdict::Inconclusive => "INCONCLUSIVE",
            Verdict::Noisy => "NOISY",
            Verdict::ControlOnly => "CONTROL_ONLY",
            Verdict::Incorrect => "INCORRECT",
            Verdict::CheckMeasurement => "CHECK_MEASUREMENT",
        }
    }

    pub fn is_bad_exit(&self) -> bool {
        matches!(self, Verdict::Incorrect | Verdict::CheckMeasurement)
    }

    pub fn is_pass(&self) -> bool {
        matches!(self, Verdict::Gain)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerdictOptions {
    #[serde(default = "default_floor_pct")]
    pub floor_pct: f64,
    #[serde(default = "default_sigma_mult")]
    pub sigma_mult: f64,
    #[serde(default = "default_min_pairs")]
    pub min_pairs: usize,
    #[serde(default)]
    pub expected_flush_bytes: Option<i64>,
    #[serde(default)]
    pub allow_identical_cases: Vec<Value>,
    /// Optional number of simultaneous comparisons for Bonferroni FWER z-scaling.
    /// 0 or 1 leaves `sigma_mult` unchanged.
    #[serde(default)]
    pub fwer_comparisons: usize,
    /// Threshold above which a confirmed GAIN sets `anomaly_speedup_audit = true`
    /// without altering the GAIN verdict (<= 0 disables).
    #[serde(default = "default_anomaly_speedup")]
    pub anomaly_speedup_threshold: f64,
}

fn default_anomaly_speedup() -> f64 {
    10.0
}

fn default_floor_pct() -> f64 {
    DEFAULT_FLOOR_PCT
}
fn default_sigma_mult() -> f64 {
    DEFAULT_SIGMA_MULT
}
fn default_min_pairs() -> usize {
    DEFAULT_MIN_PAIRS
}

impl Default for VerdictOptions {
    fn default() -> Self {
        Self {
            floor_pct: DEFAULT_FLOOR_PCT,
            sigma_mult: DEFAULT_SIGMA_MULT,
            min_pairs: DEFAULT_MIN_PAIRS,
            expected_flush_bytes: None,
            allow_identical_cases: Vec::new(),
            fwer_comparisons: 0,
            anomaly_speedup_threshold: default_anomaly_speedup(),
        }
    }
}

/// Computes the Bonferroni-adjusted two-sided Gaussian z-multiplier for `m`
/// simultaneous comparisons starting from base multiplier `base_z`.
pub fn bonferroni_z(base_z: f64, comparisons: usize) -> f64 {
    if comparisons <= 1 || base_z <= 0.0 || !base_z.is_finite() {
        return base_z;
    }
    let norm_sf = |z: f64| 0.5 * crate::uq::erfc(z / std::f64::consts::SQRT_2);
    let target_tail = norm_sf(base_z) / (comparisons as f64);
    if target_tail <= 0.0 {
        return base_z;
    }
    let mut lo = base_z;
    let mut hi = base_z.max(1.0) * 2.0;
    while norm_sf(hi) > target_tail && hi < 20.0 {
        hi *= 2.0;
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if norm_sf(mid) > target_tail {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PairedRow {
    #[serde(default)]
    pub case: Value,
    #[serde(default)]
    pub timing_mode: Option<String>,
    #[serde(default)]
    pub control_source_sha256: Option<String>,
    #[serde(default)]
    pub candidate_source_sha256: Option<String>,
    #[serde(default)]
    pub control_cache_dir: Option<String>,
    #[serde(default)]
    pub candidate_cache_dir: Option<String>,
    #[serde(default)]
    pub control_native_signature: Option<String>,
    #[serde(default)]
    pub candidate_native_signature: Option<String>,
    #[serde(default)]
    pub native_changed_between_preflight_and_timing: Option<bool>,
    #[serde(default)]
    pub native_preflight_passed: Option<bool>,
    #[serde(default)]
    pub unchanged_control_case: Option<bool>,
    #[serde(default)]
    pub correct: Option<bool>,
    #[serde(default)]
    pub correctness_reason: Option<String>,
    #[serde(default)]
    pub pairs_us: Option<Vec<Value>>,
    #[serde(default)]
    pub wall_pairs_us: Option<Vec<Value>>,
    #[serde(default)]
    pub cold_protocols: Option<Value>,
    #[serde(default)]
    pub environment_protocols: Option<Value>,
    #[serde(default)]
    pub prior_run_verdicts: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerdictResult {
    pub case: Value,
    pub verdict: Verdict,
    pub mean_reduction_pct: Option<f64>,
    pub margin_pct: Option<f64>,
    pub n_pairs: usize,
    pub control_us: Option<f64>,
    pub candidate_us: Option<f64>,
    pub reasons: Vec<String>,
    pub pair_reductions_pct: Vec<f64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub anomaly_speedup_audit: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerdictTransition {
    pub key: String,
    pub old: Verdict,
    pub new: Verdict,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegradeReport {
    pub was_pass_now_fail: Vec<VerdictTransition>,
    pub was_fail_now_pass: Vec<VerdictTransition>,
    pub unchanged: Vec<String>,
    pub only_in_old: Vec<String>,
    pub only_in_new: Vec<String>,
    pub relaxation_detected: bool,
}

pub fn compute_pair_reductions(pairs: &[[f64; 2]]) -> Result<Vec<f64>, String> {
    let mut out = Vec::with_capacity(pairs.len());
    for pair in pairs {
        let ctrl = pair[0];
        let cand = pair[1];
        if !ctrl.is_finite() || !cand.is_finite() || ctrl <= 0.0 || cand <= 0.0 {
            return Err(format!(
                "timing values must be finite and positive, got [{ctrl}, {cand}]"
            ));
        }
        out.push(100.0 * (1.0 - cand / ctrl));
    }
    Ok(out)
}

fn parse_pairs(raw: &[Value]) -> Result<Vec<[f64; 2]>, String> {
    let mut out = Vec::with_capacity(raw.len());
    for item in raw {
        let arr = item
            .as_array()
            .ok_or_else(|| format!("each timing pair must be an array of 2 values, got {item}"))?;
        if arr.len() != 2 {
            return Err(format!("each timing pair must have 2 values, got {item}"));
        }
        let ctrl = arr[0]
            .as_f64()
            .ok_or_else(|| format!("non-numeric control timing in {item}"))?;
        let cand = arr[1]
            .as_f64()
            .ok_or_else(|| format!("non-numeric candidate timing in {item}"))?;
        if !ctrl.is_finite() || !cand.is_finite() || ctrl <= 0.0 || cand <= 0.0 {
            return Err(format!(
                "timing values must be finite and positive, got {item}"
            ));
        }
        out.push([ctrl, cand]);
    }
    Ok(out)
}

fn sample_stdev(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 2 {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / (n as f64);
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / ((n - 1) as f64);
    var.sqrt()
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

pub fn compute_margin(reductions: &[f64], floor_pct: f64, sigma_mult: f64) -> f64 {
    let n = reductions.len();
    if n < 2 {
        return floor_pct;
    }
    let sd = sample_stdev(reductions);
    floor_pct.max(sigma_mult * sd / (n as f64).sqrt())
}

fn exact_int(v: &Value) -> Option<i64> {
    if v.is_boolean() || !v.is_i64() {
        return None;
    }
    v.as_i64()
}

pub fn validate_cold_protocol(
    protocol: &Value,
    expected_flush_bytes: Option<i64>,
) -> Result<(), String> {
    let obj = protocol.as_object().ok_or_else(|| {
        format!("missing or invalid cold protocol schema (expected {COLD_SCHEMA})")
    })?;
    if obj.get("schema").and_then(Value::as_str) != Some(COLD_SCHEMA) {
        return Err(format!(
            "missing or invalid cold protocol schema (expected {COLD_SCHEMA})"
        ));
    }
    let Some(samples) = obj.get("samples").and_then(exact_int).filter(|&s| s >= 2) else {
        return Err(format!(
            "cold timing requires samples >= 2, got {:?}",
            obj.get("samples")
        ));
    };
    let flushes = obj.get("pre_call_flushes").and_then(exact_int);
    if flushes != Some(samples) {
        return Err(format!(
            "cold flush count mismatch: pre_call_flushes={:?} != samples={samples}",
            obj.get("pre_call_flushes")
        ));
    }
    let flush_bytes = obj.get("flush_bytes").and_then(exact_int);
    match flush_bytes {
        Some(fb) if fb > 0 => {
            if let Some(exp) = expected_flush_bytes {
                if fb != exp {
                    return Err(format!("cold flush_bytes={fb} != expected {exp}"));
                }
            }
        }
        _ => {
            return Err(format!(
                "cold flush_bytes must be positive integer, got {:?}",
                obj.get("flush_bytes")
            ));
        }
    }
    if obj.get("aggregation").and_then(Value::as_str) != Some("median") {
        return Err(format!(
            "cold aggregation must be 'median', got {:?}",
            obj.get("aggregation")
        ));
    }
    Ok(())
}

pub fn validate_environment_protocol(protocol: &Value) -> Result<(), String> {
    let obj = protocol.as_object().ok_or_else(|| {
        format!("missing or invalid environment protocol schema (expected {ENVIRONMENT_SCHEMA})")
    })?;
    if obj.get("schema").and_then(Value::as_str) != Some(ENVIRONMENT_SCHEMA) {
        return Err(format!(
            "missing or invalid environment protocol schema (expected {ENVIRONMENT_SCHEMA})"
        ));
    }
    // v0.10: exclusive-use metric. Utilization percent is a trailing-window average that
    // always includes the bench's own kernels when read right after the bench exits, so
    // real backends gate on the number of *foreign* compute processes instead.
    if obj.get("activity_metric").and_then(Value::as_str) == Some("foreign_compute_procs") {
        for key in ["foreign_procs_before", "foreign_procs_after"] {
            let err_key = format!("{key}_error");
            if let Some(err_val) = obj.get(&err_key) {
                if !err_val.is_null() && err_val.as_str().map(|s| !s.is_empty()).unwrap_or(true) {
                    return Err(format!("environment monitor error at {key}: {err_val}"));
                }
            }
            match obj.get(key).and_then(exact_int) {
                Some(0) => {}
                Some(n) if n > 0 => {
                    return Err(format!(
                        "{n} foreign compute process(es) shared the GPU during timing ({key})"
                    ));
                }
                _ => {
                    return Err(format!(
                        "environment reading {key} must be a non-negative integer, got {:?}",
                        obj.get(key)
                    ));
                }
            }
        }
        return validate_env_extras(obj);
    }
    let mut values = Vec::with_capacity(2);
    for key in ["before_percent", "after_percent"] {
        let err_key = format!("{key}_error");
        if let Some(err_val) = obj.get(&err_key) {
            if !err_val.is_null() && err_val.as_str().map(|s| !s.is_empty()).unwrap_or(true) {
                return Err(format!("environment monitor error at {key}: {err_val}"));
            }
        }
        let val = obj.get(key).and_then(exact_int);
        match val {
            Some(pct) if (0..=100).contains(&pct) => values.push(pct),
            _ => {
                return Err(format!(
                    "environment reading {key} must be integer in [0, 100], got {:?}",
                    obj.get(key)
                ));
            }
        }
    }
    if values.iter().any(|&v| v != 0) {
        return Err(format!(
            "external physical GPU activity brackets timing: {values:?}"
        ));
    }
    validate_env_extras(obj)
}

/// NVML clocks_throttle_reasons bits that do not indicate throttling of a running kernel:
/// GpuIdle (0x1) and ApplicationsClocksSetting (0x2).
pub const BENIGN_THROTTLE_MASK: u64 = 0x1 | 0x2;

/// NVML SwPowerCap bit (`nvmlClocksEventReasonSwPowerCap = 0x4`): normal TDP power-envelope
/// regulation on datacenter Tensor Core workloads (e.g. A100 400W keeping 1380..1410 MHz at 47C).
pub const SW_POWER_CAP_MASK: u64 = 0x4;

fn parse_throttle_bits(reason: &str) -> Option<u64> {
    let low = reason.trim().to_ascii_lowercase();
    let hex = low.strip_prefix("0x")?;
    u64::from_str_radix(hex, 16).ok()
}

fn is_sw_power_cap_only_bits(bits: u64) -> bool {
    let active = bits & !BENIGN_THROTTLE_MASK;
    active != 0 && (active & !SW_POWER_CAP_MASK) == 0
}

/// Returns true when a throttle-reason string reports real throttling after masking benign bits.
pub fn throttle_is_active(reason: &str) -> bool {
    let low = reason.trim().to_ascii_lowercase();
    if low.is_empty() || low == "none" || low == "[n/a]" || low == "n/a" {
        return false;
    }
    if let Some(bits) = parse_throttle_bits(&low) {
        return bits & !BENIGN_THROTTLE_MASK != 0;
    }
    // Unknown textual form: treat as active (fail closed) unless it names only idle states.
    !(low.contains("idle") && !low.contains("power") && !low.contains("thermal"))
}

fn validate_env_extras(obj: &serde_json::Map<String, Value>) -> Result<(), String> {
    let c_before = obj
        .get("sm_clock_mhz_before")
        .or_else(|| obj.get("sm_clock_mhz_idle_before"))
        .and_then(Value::as_f64);
    let c_after = obj
        .get("sm_clock_mhz_after")
        .or_else(|| obj.get("sm_clock_mhz_idle_after"))
        .and_then(Value::as_f64);
    let clocks_within_5pct = match (c_before, c_after) {
        (Some(b), Some(a)) if b.is_finite() && a.is_finite() && b > 0.0 && a > 0.0 => {
            ((a - b).abs() / b) <= 0.05
        }
        _ => false,
    };

    // Optional v0.5 telemetry / stability guards (backward-compatible when absent).
    // Pure SwPowerCap (0x4, with zero thermal/hardware slowdown bits) is normal TDP boost-clock
    // regulation on datacenter Tensor Core kernels (e.g. A100 400W trimming 1410 -> 1380 MHz, 2.1%)
    // and is permitted ONLY when positive SM clock readings bracket the slot within <= 5% drift.
    if let Some(val) = obj.get("throttle_reasons") {
        if let Some(reason) = val.as_str() {
            if throttle_is_active(reason) {
                let sw_power_cap_stable = parse_throttle_bits(reason)
                    .is_some_and(|b| is_sw_power_cap_only_bits(b) && clocks_within_5pct);
                if !sw_power_cap_stable {
                    return Err(format!("GPU throttling detected during timing: {reason}"));
                }
            }
        } else if let Some(bits) = exact_int(val) {
            if bits != 0 && throttle_is_active(&format!("0x{bits:x}")) {
                let u_bits = bits as u64;
                if !(bits > 0 && is_sw_power_cap_only_bits(u_bits) && clocks_within_5pct) {
                    return Err(format!("GPU throttling detected during timing: 0x{bits:x}"));
                }
            }
        }
    }
    if obj.get("host_guard_ok").and_then(Value::as_bool) == Some(false) {
        return Err("host memory/process guard failed".into());
    }
    if let (Some(c_before), Some(c_after)) = (c_before, c_after) {
        if c_before.is_finite() && c_after.is_finite() && c_before > 0.0 {
            // In isolated subprocess timing, telemetry is sampled before the child process starts
            // (0% GPU utilization) and after the child process exits (0% GPU utilization). On
            // unprivileged cloud GPUs without clock locking (e.g. Colab A100 1095 <-> 1410 MHz),
            // transitions between base idle clock and boost clock across 0%-idle process boundaries
            // are normal DVFS hysteresis when no hardware/power throttle bit fired above.
            let idle_window = obj
                .get("util_percent_before")
                .and_then(Value::as_f64)
                .is_some_and(|u| u <= 0.0)
                && obj
                    .get("util_percent_after")
                    .and_then(Value::as_f64)
                    .is_some_and(|u| u <= 0.0);
            let drift = (c_after - c_before).abs() / c_before;
            if !idle_window && drift > 0.10 {
                return Err(format!(
                    "SM clock drift exceeded 10% during timing ({c_before:.0} -> {c_after:.0} MHz, {:.1}%)",
                    drift * 100.0
                ));
            }
        }
    }
    Ok(())
}

fn check_native_identity(row: &PairedRow, allow_identical: &[Value]) -> Vec<String> {
    let mut issues = Vec::new();
    let ctrl_sha = row
        .control_source_sha256
        .as_deref()
        .filter(|s| !s.is_empty());
    let cand_sha = row
        .candidate_source_sha256
        .as_deref()
        .filter(|s| !s.is_empty());

    let unchanged = row.unchanged_control_case.unwrap_or(false)
        || allow_identical.iter().any(|c| c == &row.case);
    if let (Some(ca), Some(cb)) = (
        row.control_cache_dir.as_deref(),
        row.candidate_cache_dir.as_deref(),
    ) {
        if ca == cb && !unchanged {
            match (ctrl_sha, cand_sha) {
                (Some(a), Some(b)) if a != b => {
                    issues.push(
                        "distinct sources shared the same compilation cache directory".into(),
                    );
                }
                (None, _) | (_, None) => {
                    issues.push("missing source_sha256 for shared cache directory check".into());
                }
                _ => {}
            }
        }
    }

    if row.native_changed_between_preflight_and_timing == Some(true) {
        issues.push("native binary signature changed between preflight and timing".into());
    }
    if row.native_preflight_passed == Some(false) {
        issues.push("native preflight failed".into());
    }

    let unchanged = row.unchanged_control_case.unwrap_or(false)
        || allow_identical.iter().any(|c| c == &row.case);
    let is_aa = matches!((ctrl_sha, cand_sha), (Some(a), Some(b)) if a == b);

    let ctrl_sig = row
        .control_native_signature
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let cand_sig = row
        .candidate_native_signature
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if ctrl_sig.is_none() {
        issues.push(
            "missing control_native_signature (missing measurement cannot be treated as unchanged)"
                .into(),
        );
    }
    if cand_sig.is_none() {
        issues.push(
            "missing candidate_native_signature (missing measurement cannot be treated as unchanged)"
                .into(),
        );
    }
    if let (Some(cs), Some(ks)) = (ctrl_sig, cand_sig) {
        if cs == ks && !unchanged && !is_aa {
            issues.push(
                "control and candidate native signatures are identical; route may not be hit"
                    .into(),
            );
        }
    }
    issues
}

fn has_opposing_order_halves(reductions: &[f64], floor_pct: f64) -> bool {
    if reductions.len() < 4 {
        return false;
    }
    let mid = reductions.len() / 2;
    let first = reductions[..mid].iter().sum::<f64>() / (mid as f64);
    let second = reductions[mid..].iter().sum::<f64>() / ((reductions.len() - mid) as f64);
    (first > floor_pct && second < -floor_pct) || (first < -floor_pct && second > floor_pct)
}

fn has_opposing_prior_runs(prior: Option<&[String]>, mean_red: f64, margin: f64) -> bool {
    if mean_red.abs() <= margin {
        return false;
    }
    let current_sign = if mean_red > 0.0 { 1 } else { -1 };
    if let Some(items) = prior {
        for prev in items {
            if prev == "GAIN" && current_sign < 0 {
                return true;
            }
            if prev == "REGRESSION" && current_sign > 0 {
                return true;
            }
        }
    }
    false
}

pub fn evaluate_case(row: &PairedRow, opts: &VerdictOptions) -> VerdictResult {
    let pairs_raw = row.pairs_us.as_deref().unwrap_or(&[]);
    let mut parsed_gpu_pairs: Vec<[f64; 2]> = Vec::new();
    let mut ctrl_us: Option<f64> = None;
    let mut cand_us: Option<f64> = None;
    let mut reductions: Vec<f64> = Vec::new();
    let mut mean_red: Option<f64> = None;
    let mut margin: Option<f64> = None;
    let mut timing_error: Option<String> = None;

    let eff_sigma_mult = bonferroni_z(opts.sigma_mult, opts.fwer_comparisons);

    if !pairs_raw.is_empty() {
        match parse_pairs(pairs_raw).and_then(|pairs| {
            let reds = compute_pair_reductions(&pairs)?;
            Ok((pairs, reds))
        }) {
            Ok((pairs, reds)) => {
                let ctrls: Vec<f64> = pairs.iter().map(|p| p[0]).collect();
                let cands: Vec<f64> = pairs.iter().map(|p| p[1]).collect();
                ctrl_us = Some(median(&ctrls));
                cand_us = Some(median(&cands));
                let mr = reds.iter().sum::<f64>() / (reds.len() as f64);
                let mg = compute_margin(&reds, opts.floor_pct, eff_sigma_mult);
                mean_red = Some(mr);
                margin = Some(mg);
                reductions = reds;
                parsed_gpu_pairs = pairs;
            }
            Err(err) => timing_error = Some(err),
        }
    }

    let mut parsed_wall_pairs: Option<Vec<[f64; 2]>> = None;
    if let Some(wall_raw) = row.wall_pairs_us.as_deref().filter(|w| !w.is_empty()) {
        if wall_raw.len() != pairs_raw.len() {
            if timing_error.is_none() {
                timing_error = Some(format!(
                    "wall_pairs_us count {} != pairs_us count {}",
                    wall_raw.len(),
                    pairs_raw.len()
                ));
            }
        } else {
            match parse_pairs(wall_raw).and_then(|wp| {
                let _ = compute_pair_reductions(&wp)?;
                Ok(wp)
            }) {
                Ok(wp) => parsed_wall_pairs = Some(wp),
                Err(err) => {
                    if timing_error.is_none() {
                        timing_error = Some(format!("wall_pairs_us: {err}"));
                    }
                }
            }
        }
    }

    let emit = |verdict: Verdict, mut reasons: Vec<String>| {
        if opts.fwer_comparisons > 1 {
            reasons.push(format!(
                "FWER Bonferroni adjusted (m={}, z={eff_sigma_mult:.3})",
                opts.fwer_comparisons
            ));
        }
        let mut anomaly_speedup_audit = false;
        if verdict == Verdict::Gain && opts.anomaly_speedup_threshold > 0.0 {
            if let (Some(c), Some(d)) = (ctrl_us, cand_us) {
                if d > 0.0 && c / d > opts.anomaly_speedup_threshold {
                    anomaly_speedup_audit = true;
                    reasons.push(format!(
                        "anomaly_speedup_audit: speedup {:.2}x exceeds {:.2}x threshold",
                        c / d,
                        opts.anomaly_speedup_threshold
                    ));
                }
            }
        }
        VerdictResult {
            case: row.case.clone(),
            verdict,
            mean_reduction_pct: mean_red,
            margin_pct: margin,
            n_pairs: reductions.len(),
            control_us: ctrl_us,
            candidate_us: cand_us,
            reasons,
            pair_reductions_pct: reductions.clone(),
            anomaly_speedup_audit,
        }
    };

    let mut measurement_issues: Vec<String> = Vec::new();
    if let Some(err) = timing_error {
        measurement_issues.push(err);
    }

    let expected_count = pairs_raw.len();

    // 1. Cold-flush protocol check (normalize timing_mode).
    let norm_timing_mode = row
        .timing_mode
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase());
    if let Some(ref m) = norm_timing_mode {
        if !m.is_empty() && m != "cold" && m != "warm" {
            measurement_issues.push(format!("unsupported timing_mode '{m}'"));
        }
    }
    if norm_timing_mode.as_deref() == Some("cold") {
        match row.cold_protocols.as_ref().and_then(Value::as_object) {
            None => measurement_issues
                .push("timing_mode='cold' requires per-process cold_protocols".into()),
            Some(cold_map) => {
                for side in ["control", "candidate"] {
                    match cold_map.get(side).and_then(Value::as_array) {
                        None => {
                            measurement_issues.push(format!("missing cold_protocols for {side}"))
                        }
                        Some(protos) if protos.is_empty() => {
                            measurement_issues.push(format!("missing cold_protocols for {side}"));
                        }
                        Some(protos) => {
                            if expected_count > 0 && protos.len() != expected_count {
                                measurement_issues.push(format!(
                                    "{side} cold_protocols count {} != pair count {expected_count}",
                                    protos.len()
                                ));
                            }
                            for (idx, proto) in protos.iter().enumerate() {
                                if let Err(reason) =
                                    validate_cold_protocol(proto, opts.expected_flush_bytes)
                                {
                                    measurement_issues
                                        .push(format!("{side} cold_protocol[{idx}]: {reason}"));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Per-process external GPU utilization guard.
    match row
        .environment_protocols
        .as_ref()
        .and_then(Value::as_object)
    {
        None => measurement_issues.push("missing per-process environment_protocols".into()),
        Some(env_map) => {
            for side in ["control", "candidate"] {
                match env_map.get(side).and_then(Value::as_array) {
                    None => {
                        measurement_issues.push(format!("missing environment_protocols for {side}"))
                    }
                    Some(protos) if protos.is_empty() => {
                        measurement_issues
                            .push(format!("missing environment_protocols for {side}"));
                    }
                    Some(protos) => {
                        if expected_count > 0 && protos.len() != expected_count {
                            measurement_issues.push(format!(
                                "{side} environment_protocols count {} != pair count {expected_count}",
                                protos.len()
                            ));
                        }
                        for (idx, proto) in protos.iter().enumerate() {
                            if let Err(reason) = validate_environment_protocol(proto) {
                                measurement_issues.push(format!("{side} env[{idx}]: {reason}"));
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Source, cache, and native identity checks.
    measurement_issues.extend(check_native_identity(row, &opts.allow_identical_cases));

    let (Some(mr), Some(mg)) = (mean_red, margin) else {
        if measurement_issues.is_empty() {
            measurement_issues.push("no valid timing pairs present".into());
        }
        return emit(Verdict::CheckMeasurement, measurement_issues);
    };
    if !measurement_issues.is_empty() {
        return emit(Verdict::CheckMeasurement, measurement_issues);
    }

    // 4. Same-source A/A sanity check.
    let ctrl_sha = row
        .control_source_sha256
        .as_deref()
        .filter(|s| !s.is_empty());
    let cand_sha = row
        .candidate_source_sha256
        .as_deref()
        .filter(|s| !s.is_empty());
    let is_aa = matches!((ctrl_sha, cand_sha), (Some(a), Some(b)) if a == b);
    if is_aa {
        if mr.abs() > mg {
            return emit(
                Verdict::CheckMeasurement,
                vec![format!(
                    "same-source A/A drift {mr:+.2}% exceeds margin ±{mg:.2}%"
                )],
            );
        }
        if row.correct == Some(false) {
            let msg = row
                .correctness_reason
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("correctness check failed on same-source A/A")
                .to_string();
            return emit(Verdict::Incorrect, vec![msg]);
        }
        return emit(
            Verdict::ControlOnly,
            vec!["same-source A/A check within noise margin".into()],
        );
    }

    // 5. Correctness gate.
    if row.correct != Some(true) {
        let msg = row
            .correctness_reason
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("correctness check failed or missing")
            .to_string();
        return emit(Verdict::Incorrect, vec![msg]);
    }

    // 6. Explicitly unchanged control case.
    let unchanged = row.unchanged_control_case.unwrap_or(false)
        || opts.allow_identical_cases.iter().any(|c| c == &row.case);
    if unchanged {
        return emit(
            Verdict::ControlOnly,
            vec!["case declared as unchanged control path".into()],
        );
    }

    // 7. Order / cross-run sign conflict -> NOISY.
    if has_opposing_order_halves(&reductions, opts.floor_pct) {
        return emit(
            Verdict::Noisy,
            vec!["first and second halves of balanced schedule have opposing signs".into()],
        );
    }
    if has_opposing_prior_runs(row.prior_run_verdicts.as_deref(), mr, mg) {
        return emit(
            Verdict::Noisy,
            vec!["current valid run opposes prior valid run verdict".into()],
        );
    }

    // 8. Sample-count and noise-margin check.
    if reductions.len() < opts.min_pairs {
        return emit(
            Verdict::Inconclusive,
            vec![format!(
                "only {} pairs (< min_pairs={}); collect more pairs",
                reductions.len(),
                opts.min_pairs
            )],
        );
    }
    if mr.abs() <= mg {
        return emit(
            Verdict::Inconclusive,
            vec![format!(
                "mean reduction {mr:+.2}% sits within margin ±{mg:.2}%"
            )],
        );
    }

    // 9. Confirmed GAIN or REGRESSION (with Host-Overhead Gaming Guard on synchronized wall_pairs_us).
    if mr > mg {
        if let Some(ref wpairs) = parsed_wall_pairs {
            if wpairs.len() == parsed_gpu_pairs.len() && !wpairs.is_empty() {
                if let Ok(wall_reds) = compute_pair_reductions(wpairs) {
                    let mean_wall_red = wall_reds.iter().sum::<f64>() / (wall_reds.len() as f64);
                    let mut oh_deltas = Vec::with_capacity(wpairs.len());
                    for (gp, wp) in parsed_gpu_pairs.iter().zip(wpairs.iter()) {
                        let ctrl_oh = (wp[0] - gp[0]).max(0.0);
                        let cand_oh = (wp[1] - gp[1]).max(0.0);
                        oh_deltas.push(cand_oh - ctrl_oh);
                    }
                    let med_oh_delta = median(&oh_deltas);
                    let oh_limit_us = (0.15 * ctrl_us.unwrap_or(0.0)).max(25.0);
                    if mean_wall_red < -2.0 && med_oh_delta > oh_limit_us {
                        let wall_margin =
                            compute_margin(&wall_reds, opts.floor_pct, eff_sigma_mult);
                        let blocked_verdict = if mean_wall_red < -wall_margin {
                            Verdict::Regression
                        } else {
                            Verdict::Inconclusive
                        };
                        return emit(
                            blocked_verdict,
                            vec![format!(
                                "host_overhead_gaming: device reduction {mr:+.2}% masked +{med_oh_delta:.1}us host overhead regression (synchronized wall change {mean_wall_red:+.2}%)"
                            )],
                        );
                    }
                }
            }
        }
        emit(
            Verdict::Gain,
            vec![format!("mean reduction {mr:+.2}% exceeds margin ±{mg:.2}%")],
        )
    } else {
        emit(
            Verdict::Regression,
            vec![format!(
                "mean regression {mr:+.2}% exceeds margin ±{mg:.2}%"
            )],
        )
    }
}

pub fn evaluate_results(rows: &[PairedRow], opts: &VerdictOptions) -> Vec<VerdictResult> {
    rows.iter().map(|r| evaluate_case(r, opts)).collect()
}

pub fn selftest_verdict_formal() -> bool {
    use crate::{COLD_SCHEMA, ENVIRONMENT_SCHEMA};
    use serde_json::json;

    let mk_row = |pairs: Vec<[f64; 2]>| -> PairedRow {
        let n = pairs.len();
        let cold = json!({
            "schema": COLD_SCHEMA,
            "flush_bytes": 1024,
            "samples": 10,
            "pre_call_flushes": 10,
            "aggregation": "median"
        });
        let env = json!({
            "schema": ENVIRONMENT_SCHEMA,
            "backend": "mock",
            "before_percent": 0,
            "after_percent": 0
        });
        PairedRow {
            case: json!(1),
            timing_mode: Some("cold".into()),
            correct: Some(true),
            correctness_reason: None,
            unchanged_control_case: Some(false),
            control_source_sha256: Some("a".repeat(64)),
            candidate_source_sha256: Some("b".repeat(64)),
            control_cache_dir: Some("/tmp/a".into()),
            candidate_cache_dir: Some("/tmp/b".into()),
            control_native_signature: Some("sig_a".into()),
            candidate_native_signature: Some("sig_b".into()),
            native_changed_between_preflight_and_timing: Some(false),
            native_preflight_passed: Some(true),
            pairs_us: Some(pairs.into_iter().map(|p| json!([p[0], p[1]])).collect()),
            wall_pairs_us: None,
            cold_protocols: Some(
                json!({"control": vec![cold.clone(); n], "candidate": vec![cold; n]}),
            ),
            environment_protocols: Some(
                json!({"control": vec![env.clone(); n], "candidate": vec![env; n]}),
            ),
            prior_run_verdicts: None,
        }
    };

    let def = VerdictOptions::default();

    // 1. n < min_pairs (e.g. n=2 or n=3 with huge +8% drop) must be INCONCLUSIVE, never GAIN.
    for n in 1..def.min_pairs {
        let res = evaluate_case(&mk_row(vec![[100.0, 92.0]; n]), &def);
        if res.verdict != Verdict::Inconclusive {
            return false;
        }
    }

    // 2. Odd-length (n=5) opposing halves: first 2 pairs +4%, last 3 pairs -4% -> NOISY.
    let odd_noisy = evaluate_case(
        &mk_row(vec![
            [100.0, 96.0],
            [100.0, 96.0],
            [100.0, 104.0],
            [100.0, 104.0],
            [100.0, 104.0],
        ]),
        &def,
    );
    if odd_noisy.verdict != Verdict::Noisy {
        return false;
    }

    // 3. Prior-run opposition -> NOISY when current exceeds margin with opposite sign.
    let mut prior_row = mk_row(vec![[100.0, 92.0]; 4]);
    prior_row.prior_run_verdicts = Some(vec!["REGRESSION".into()]);
    if evaluate_case(&prior_row, &def).verdict != Verdict::Noisy {
        return false;
    }

    // 4. Bonferroni margin monotonicity across fwer_comparisons.
    let reds = [2.0, 2.5, 1.8, 2.2];
    let m1 = compute_margin(&reds, 0.5, bonferroni_z(3.0, 1));
    let m4 = compute_margin(&reds, 0.5, bonferroni_z(3.0, 4));
    let m16 = compute_margin(&reds, 0.5, bonferroni_z(3.0, 16));
    if !(m1 <= m4 && m4 <= m16) {
        return false;
    }

    // 4b. Host-overhead gaming guard: device GAIN masked by +120us host overhead & slower wall_us is rejected.
    let mut gamed_row = mk_row(vec![[100.0, 80.0]; 4]);
    gamed_row.wall_pairs_us = Some(vec![json!([110.0, 210.0]); 4]);
    if evaluate_case(&gamed_row, &def).verdict == Verdict::Gain {
        return false;
    }
    let mut clean_wall_row = mk_row(vec![[100.0, 80.0]; 4]);
    clean_wall_row.wall_pairs_us = Some(vec![json!([110.0, 92.0]); 4]);
    if evaluate_case(&clean_wall_row, &def).verdict != Verdict::Gain {
        return false;
    }

    // 4c. Protocol, identity, A/A drift, and correctness stages (covering all 9 verdict stages).
    let mut missing_cold = mk_row(vec![[100.0, 80.0]; 4]);
    missing_cold.cold_protocols = None;
    if evaluate_case(&missing_cold, &def).verdict != Verdict::CheckMeasurement {
        return false;
    }
    let mut dirty_env = mk_row(vec![[100.0, 80.0]; 4]);
    dirty_env.environment_protocols = Some(json!({
        "control": vec![json!({"schema": ENVIRONMENT_SCHEMA, "backend": "mock", "before_percent": 0, "after_percent": 0}); 4],
        "candidate": vec![json!({"schema": ENVIRONMENT_SCHEMA, "backend": "mock", "before_percent": 15, "after_percent": 0}); 4],
    }));
    if evaluate_case(&dirty_env, &def).verdict != Verdict::CheckMeasurement {
        return false;
    }
    let mut shared_cache = mk_row(vec![[100.0, 80.0]; 4]);
    shared_cache.candidate_cache_dir = shared_cache.control_cache_dir.clone();
    if evaluate_case(&shared_cache, &def).verdict != Verdict::CheckMeasurement {
        return false;
    }
    let neg_time = mk_row(vec![
        [100.0, -1.0],
        [100.0, 80.0],
        [100.0, 80.0],
        [100.0, 80.0],
    ]);
    if evaluate_case(&neg_time, &def).verdict != Verdict::CheckMeasurement {
        return false;
    }
    let mut aa_drift = mk_row(vec![[100.0, 90.0]; 4]);
    aa_drift.candidate_source_sha256 = aa_drift.control_source_sha256.clone();
    if evaluate_case(&aa_drift, &def).verdict != Verdict::CheckMeasurement {
        return false;
    }
    let mut incorrect_row = mk_row(vec![[100.0, 80.0]; 4]);
    incorrect_row.correct = Some(false);
    if evaluate_case(&incorrect_row, &def).verdict != Verdict::Incorrect {
        return false;
    }

    // 5. Randomized 1,000-vector statistical-stage check against independent reference formulas
    // (does not share compute_margin or bonferroni_z with the implementation under test).
    const REF_BONFERRONI_Z_3_M8: f64 = 3.584693328501;
    if (bonferroni_z(3.0, 8) - REF_BONFERRONI_Z_3_M8).abs() > 1e-4 {
        return false;
    }
    let ref_margin = |reds: &[f64], floor_pct: f64, z: f64| -> f64 {
        let n = reds.len();
        if n < 2 {
            return floor_pct;
        }
        let mean = reds.iter().sum::<f64>() / (n as f64);
        let var = reds.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / ((n - 1) as f64);
        floor_pct.max(z * var.sqrt() / (n as f64).sqrt())
    };
    let mut state: u64 = 0xD1B5_4A32_D192_ED03;
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for _ in 0..1000 {
        let n = 1 + ((next_u64() % 8) as usize);
        let mut pairs = Vec::with_capacity(n);
        let mut reds_v = Vec::with_capacity(n);
        for _ in 0..n {
            let delta = ((next_u64() % 2001) as f64 - 1000.0) / 100.0; // [-10%, +10%]
            let cand = 100.0 * (1.0 - delta / 100.0);
            pairs.push([100.0, cand]);
            reds_v.push(100.0 * (1.0 - cand / 100.0));
        }
        let mut row = mk_row(pairs);
        let (fwer, ref_z) = match next_u64() % 3 {
            0 => (0, 3.0),
            1 => (1, 3.0),
            _ => (8, REF_BONFERRONI_Z_3_M8),
        };
        let opts = VerdictOptions {
            fwer_comparisons: fwer,
            ..Default::default()
        };
        if next_u64() % 7 == 0 {
            row.prior_run_verdicts = Some(vec!["GAIN".into()]);
        } else if next_u64() % 11 == 0 {
            row.prior_run_verdicts = Some(vec!["REGRESSION".into()]);
        }

        let got = evaluate_case(&row, &opts).verdict;

        // Independent statistical-stage specification on valid protocol/identity/correct rows:
        let mr = reds_v.iter().sum::<f64>() / (n as f64);
        let mg = ref_margin(&reds_v, opts.floor_pct, ref_z);
        let half_oppose = if n >= 4 {
            let mid = n / 2;
            let f = reds_v[..mid].iter().sum::<f64>() / (mid as f64);
            let s = reds_v[mid..].iter().sum::<f64>() / ((n - mid) as f64);
            (f > opts.floor_pct && s < -opts.floor_pct)
                || (f < -opts.floor_pct && s > opts.floor_pct)
        } else {
            false
        };
        let prior_oppose = if mr.abs() > mg {
            row.prior_run_verdicts
                .as_deref()
                .unwrap_or(&[])
                .iter()
                .any(|p| (p == "GAIN" && mr < 0.0) || (p == "REGRESSION" && mr > 0.0))
        } else {
            false
        };
        let want = if half_oppose || prior_oppose {
            Verdict::Noisy
        } else if n < opts.min_pairs || mr.abs() <= mg {
            Verdict::Inconclusive
        } else if mr > mg {
            Verdict::Gain
        } else {
            Verdict::Regression
        };
        if got != want {
            return false;
        }
    }
    true
}

pub fn exit_code_for_verdicts(results: &[VerdictResult]) -> i32 {
    if results.iter().any(|r| r.verdict.is_bad_exit()) {
        2
    } else {
        0
    }
}

pub fn render_verdict_markdown(results: &[VerdictResult], title: &str) -> String {
    let mut lines = vec![
        format!("# {title}"),
        String::new(),
        "| Case | Verdict | Control (us) | Candidate (us) | Reduction | Margin | Pairs | Reason |"
            .into(),
        "|---|---|---:|---:|---:|---:|---:|---|".into(),
    ];
    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for r in results {
        let ctrl = r
            .control_us
            .map(|v| format!("{v:.3}"))
            .unwrap_or_else(|| "—".into());
        let cand = r
            .candidate_us
            .map(|v| format!("{v:.3}"))
            .unwrap_or_else(|| "—".into());
        let red = r
            .mean_reduction_pct
            .map(|v| format!("{v:+.2}%"))
            .unwrap_or_else(|| "—".into());
        let mrg = r
            .margin_pct
            .map(|v| format!("±{v:.2}%"))
            .unwrap_or_else(|| "—".into());
        let reason = r.reasons.join("; ").replace('|', "\\|");
        let case_str = match &r.case {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        lines.push(format!(
            "| {case_str} | `{}` | {ctrl} | {cand} | {red} | {mrg} | {} | {reason} |",
            r.verdict.as_str(),
            r.n_pairs
        ));
        *counts.entry(r.verdict.as_str()).or_insert(0) += 1;
    }
    lines.push(String::new());
    let summary = if counts.is_empty() {
        "none".into()
    } else {
        counts
            .into_iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    lines.push(format!("Summary: {summary}"));
    format!("{}\n", lines.join("\n"))
}

pub fn regrade_diff(
    old: &BTreeMap<String, Verdict>,
    new: &BTreeMap<String, Verdict>,
) -> RegradeReport {
    let all_keys: BTreeSet<&String> = old.keys().chain(new.keys()).collect();
    let mut was_pass_now_fail = Vec::new();
    let mut was_fail_now_pass = Vec::new();
    let mut unchanged = Vec::new();
    let mut only_in_old = Vec::new();
    let mut only_in_new = Vec::new();

    for key in all_keys {
        match (old.get(key), new.get(key)) {
            (Some(&ov), Some(&nv)) => {
                if ov.is_pass() && !nv.is_pass() {
                    was_pass_now_fail.push(VerdictTransition {
                        key: key.clone(),
                        old: ov,
                        new: nv,
                    });
                } else if !ov.is_pass() && nv.is_pass() {
                    was_fail_now_pass.push(VerdictTransition {
                        key: key.clone(),
                        old: ov,
                        new: nv,
                    });
                } else {
                    unchanged.push(key.clone());
                }
            }
            (Some(_), None) => only_in_old.push(key.clone()),
            (None, Some(_)) => only_in_new.push(key.clone()),
            (None, None) => unreachable!(),
        }
    }

    let relaxation_detected = !was_fail_now_pass.is_empty();
    RegradeReport {
        was_pass_now_fail,
        was_fail_now_pass,
        unchanged,
        only_in_old,
        only_in_new,
        relaxation_detected,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn base_row() -> PairedRow {
        let cold = json!({
            "schema": COLD_SCHEMA,
            "flush_bytes": 1024,
            "samples": 10,
            "pre_call_flushes": 10,
            "aggregation": "median"
        });
        let env = json!({
            "schema": ENVIRONMENT_SCHEMA,
            "backend": "mock",
            "before_percent": 0,
            "after_percent": 0
        });
        PairedRow {
            case: json!(6),
            timing_mode: Some("cold".into()),
            control_source_sha256: Some("a".repeat(64)),
            candidate_source_sha256: Some("b".repeat(64)),
            control_cache_dir: Some("/tmp/cache-a".into()),
            candidate_cache_dir: Some("/tmp/cache-b".into()),
            control_native_signature: Some("sig-ctrl".into()),
            candidate_native_signature: Some("sig-cand".into()),
            native_changed_between_preflight_and_timing: Some(false),
            native_preflight_passed: Some(true),
            unchanged_control_case: Some(false),
            correct: Some(true),
            correctness_reason: None,
            pairs_us: Some(vec![
                json!([50.0, 46.0]),
                json!([50.2, 46.1]),
                json!([49.9, 45.9]),
                json!([50.1, 46.0]),
            ]),
            wall_pairs_us: None,
            cold_protocols: Some(json!({
                "control": [cold.clone(), cold.clone(), cold.clone(), cold.clone()],
                "candidate": [cold.clone(), cold.clone(), cold.clone(), cold],
            })),
            environment_protocols: Some(json!({
                "control": [env.clone(), env.clone(), env.clone(), env.clone()],
                "candidate": [env.clone(), env.clone(), env.clone(), env],
            })),
            prior_run_verdicts: None,
        }
    }

    #[test]
    fn test_gain_and_markdown() {
        let opts = VerdictOptions {
            expected_flush_bytes: Some(1024),
            ..Default::default()
        };
        let res = evaluate_case(&base_row(), &opts);
        assert_eq!(res.verdict, Verdict::Gain);
        assert!(res.mean_reduction_pct.unwrap() > 7.0);
        assert_eq!(exit_code_for_verdicts(std::slice::from_ref(&res)), 0);
        assert!(render_verdict_markdown(&[res], "VERDICT").contains("`GAIN`"));
    }

    #[test]
    fn test_regression() {
        let mut row = base_row();
        row.pairs_us = Some(vec![
            json!([50.0, 54.0]),
            json!([50.1, 54.2]),
            json!([49.9, 53.9]),
            json!([50.0, 54.1]),
        ]);
        let res = evaluate_case(&row, &VerdictOptions::default());
        assert_eq!(res.verdict, Verdict::Regression);
        assert!(res.mean_reduction_pct.unwrap() < -7.0);
        assert_eq!(exit_code_for_verdicts(&[res]), 0);
    }

    #[test]
    fn test_inconclusive_small_diff() {
        let mut row = base_row();
        row.pairs_us = Some(vec![
            json!([50.0, 49.9]),
            json!([50.0, 49.95]),
            json!([50.0, 49.92]),
            json!([50.0, 49.98]),
        ]);
        assert_eq!(
            evaluate_case(&row, &VerdictOptions::default()).verdict,
            Verdict::Inconclusive
        );
    }

    #[test]
    fn test_inconclusive_too_few_pairs() {
        let mut row = base_row();
        row.pairs_us = Some(vec![json!([50.0, 45.0]), json!([50.0, 45.0])]);
        let cold = json!({
            "schema": COLD_SCHEMA, "flush_bytes": 1024, "samples": 10,
            "pre_call_flushes": 10, "aggregation": "median"
        });
        let env = json!({
            "schema": ENVIRONMENT_SCHEMA, "backend": "mock",
            "before_percent": 0, "after_percent": 0
        });
        row.cold_protocols = Some(
            json!({"control": [cold.clone(), cold.clone()], "candidate": [cold.clone(), cold]}),
        );
        row.environment_protocols =
            Some(json!({"control": [env.clone(), env.clone()], "candidate": [env.clone(), env]}));
        assert_eq!(
            evaluate_case(&row, &VerdictOptions::default()).verdict,
            Verdict::Inconclusive
        );
    }

    #[test]
    fn test_noisy_halves_and_prior() {
        let mut row = base_row();
        row.pairs_us = Some(vec![
            json!([50.0, 46.0]),
            json!([50.0, 46.2]),
            json!([50.0, 54.0]),
            json!([50.0, 54.1]),
        ]);
        assert_eq!(
            evaluate_case(&row, &VerdictOptions::default()).verdict,
            Verdict::Noisy
        );

        let mut row2 = base_row();
        row2.prior_run_verdicts = Some(vec!["REGRESSION".into()]);
        assert_eq!(
            evaluate_case(&row2, &VerdictOptions::default()).verdict,
            Verdict::Noisy
        );
    }

    #[test]
    fn test_control_only_and_aa_drift() {
        let mut aa = base_row();
        aa.candidate_source_sha256 = Some("a".repeat(64));
        aa.candidate_cache_dir = Some("/tmp/cache-a".into());
        aa.candidate_native_signature = Some("sig-ctrl".into());
        aa.pairs_us = Some(vec![
            json!([50.0, 50.05]),
            json!([50.0, 49.95]),
            json!([50.0, 50.02]),
            json!([50.0, 49.98]),
        ]);
        assert_eq!(
            evaluate_case(&aa, &VerdictOptions::default()).verdict,
            Verdict::ControlOnly
        );

        let mut drift = aa.clone();
        drift.pairs_us = Some(vec![
            json!([50.0, 45.0]),
            json!([50.0, 45.1]),
            json!([50.0, 44.9]),
            json!([50.0, 45.0]),
        ]);
        let r = evaluate_case(&drift, &VerdictOptions::default());
        assert_eq!(r.verdict, Verdict::CheckMeasurement);
        assert_eq!(exit_code_for_verdicts(&[r]), 2);

        let mut unchanged = base_row();
        unchanged.candidate_native_signature = Some("sig-ctrl".into());
        unchanged.unchanged_control_case = Some(true);
        assert_eq!(
            evaluate_case(&unchanged, &VerdictOptions::default()).verdict,
            Verdict::ControlOnly
        );
    }

    #[test]
    fn test_incorrect_and_measurement_failures() {
        let mut inc = base_row();
        inc.correct = Some(false);
        let r = evaluate_case(&inc, &VerdictOptions::default());
        assert_eq!(r.verdict, Verdict::Incorrect);
        assert_eq!(exit_code_for_verdicts(&[r]), 2);

        // nonzero GPU load preserves raw timings
        let mut gpu = base_row();
        gpu.environment_protocols.as_mut().unwrap()["candidate"][0]["after_percent"] = json!(25);
        let r = evaluate_case(&gpu, &VerdictOptions::default());
        assert_eq!(r.verdict, Verdict::CheckMeasurement);
        assert_eq!(r.n_pairs, 4);

        // cold flush mismatch
        let mut fl = base_row();
        fl.cold_protocols.as_mut().unwrap()["control"][0]["pre_call_flushes"] = json!(9);
        assert_eq!(
            evaluate_case(&fl, &VerdictOptions::default()).verdict,
            Verdict::CheckMeasurement
        );

        // identical native signature
        let mut sig = base_row();
        sig.candidate_native_signature = Some("sig-ctrl".into());
        assert_eq!(
            evaluate_case(&sig, &VerdictOptions::default()).verdict,
            Verdict::CheckMeasurement
        );

        // native drift
        let mut nd = base_row();
        nd.native_changed_between_preflight_and_timing = Some(true);
        assert_eq!(
            evaluate_case(&nd, &VerdictOptions::default()).verdict,
            Verdict::CheckMeasurement
        );

        // shared cache dir
        let mut sc = base_row();
        sc.candidate_cache_dir = Some("/tmp/cache-a".into());
        assert_eq!(
            evaluate_case(&sc, &VerdictOptions::default()).verdict,
            Verdict::CheckMeasurement
        );

        // empty pairs
        let mut emp = base_row();
        emp.pairs_us = Some(vec![]);
        emp.unchanged_control_case = Some(true);
        assert_eq!(
            evaluate_case(&emp, &VerdictOptions::default()).verdict,
            Verdict::CheckMeasurement
        );
    }

    #[test]
    fn test_missing_native_signature_rejected() {
        let mut none_ctrl = base_row();
        none_ctrl.control_native_signature = None;
        let r1 = evaluate_case(&none_ctrl, &VerdictOptions::default());
        assert_eq!(r1.verdict, Verdict::CheckMeasurement);
        assert!(r1
            .reasons
            .iter()
            .any(|s| s.contains("control_native_signature")));

        let mut none_cand = base_row();
        none_cand.candidate_native_signature = None;
        let r2 = evaluate_case(&none_cand, &VerdictOptions::default());
        assert_eq!(r2.verdict, Verdict::CheckMeasurement);
        assert!(r2
            .reasons
            .iter()
            .any(|s| s.contains("candidate_native_signature")));

        let mut blank_cand = base_row();
        blank_cand.candidate_native_signature = Some("   ".into());
        let r3 = evaluate_case(&blank_cand, &VerdictOptions::default());
        assert_eq!(r3.verdict, Verdict::CheckMeasurement);
        assert!(r3
            .reasons
            .iter()
            .any(|s| s.contains("candidate_native_signature")));
    }

    #[test]
    fn test_env_throttle_clock_drift_and_host_guard() {
        let mut throttled = base_row();
        throttled.environment_protocols.as_mut().unwrap()["candidate"][0]["throttle_reasons"] =
            json!("0x0000000000000004");
        let r1 = evaluate_case(&throttled, &VerdictOptions::default());
        assert_eq!(r1.verdict, Verdict::CheckMeasurement);
        assert!(r1.reasons.iter().any(|s| s.contains("throttling")));

        let mut drift = base_row();
        drift.environment_protocols.as_mut().unwrap()["control"][0]["sm_clock_mhz_before"] =
            json!(1800);
        drift.environment_protocols.as_mut().unwrap()["control"][0]["sm_clock_mhz_after"] =
            json!(1400);
        let r2 = evaluate_case(&drift, &VerdictOptions::default());
        assert_eq!(r2.verdict, Verdict::CheckMeasurement);
        assert!(r2.reasons.iter().any(|s| s.contains("clock drift")));

        let mut hg = base_row();
        hg.environment_protocols.as_mut().unwrap()["control"][0]["host_guard_ok"] = json!(false);
        let r3 = evaluate_case(&hg, &VerdictOptions::default());
        assert_eq!(r3.verdict, Verdict::CheckMeasurement);
        assert!(r3
            .reasons
            .iter()
            .any(|s| s.contains("host memory/process guard")));

        // Benign throttle "none" / small clock drift keep GAIN.
        let mut ok = base_row();
        ok.environment_protocols.as_mut().unwrap()["control"][0]["throttle_reasons"] =
            json!("none");
        ok.environment_protocols.as_mut().unwrap()["control"][0]["sm_clock_mhz_before"] =
            json!(1800);
        ok.environment_protocols.as_mut().unwrap()["control"][0]["sm_clock_mhz_after"] =
            json!(1785);
        ok.environment_protocols.as_mut().unwrap()["control"][0]["host_guard_ok"] = json!(true);
        assert_eq!(
            evaluate_case(&ok, &VerdictOptions::default()).verdict,
            Verdict::Gain
        );
    }

    #[test]
    fn test_env_benign_throttle_bits_and_foreign_procs() {
        // GpuIdle (0x1) and ApplicationsClocksSetting (0x2) must not be treated as throttling:
        // an idle GPU read right before/after a bench reports exactly these bits.
        let mut idle = base_row();
        idle.environment_protocols.as_mut().unwrap()["control"][0]["throttle_reasons"] =
            json!("0x0000000000000001");
        idle.environment_protocols.as_mut().unwrap()["candidate"][0]["throttle_reasons"] =
            json!("0x0000000000000003");
        assert_eq!(
            evaluate_case(&idle, &VerdictOptions::default()).verdict,
            Verdict::Gain
        );
        assert!(throttle_is_active("0x0000000000000005"));
        assert!(!throttle_is_active("0x1"));

        // Foreign-process metric: utilization percent is informational only.
        let fp = json!({
            "schema": crate::ENVIRONMENT_SCHEMA,
            "activity_metric": "foreign_compute_procs",
            "foreign_procs_before": 0, "foreign_procs_after": 0,
            "util_percent_after": 97
        });
        let mut ok = base_row();
        let n = ok.pairs_us.as_ref().map(|p| p.len()).unwrap_or(0);
        let arr: Vec<Value> = (0..n).map(|_| fp.clone()).collect();
        ok.environment_protocols = Some(json!({"control": arr.clone(), "candidate": arr}));
        assert_eq!(
            evaluate_case(&ok, &VerdictOptions::default()).verdict,
            Verdict::Gain
        );

        let mut shared = ok.clone();
        shared.environment_protocols.as_mut().unwrap()["candidate"][0]["foreign_procs_after"] =
            json!(1);
        let r = evaluate_case(&shared, &VerdictOptions::default());
        assert_eq!(r.verdict, Verdict::CheckMeasurement);
        assert!(r
            .reasons
            .iter()
            .any(|s| s.contains("foreign compute process")));

        // Historical regression from Colab A100 fused_moe (fmoe-a100-s0005, 15.36x speedup):
        // pure SwPowerCap (0x4) at 47C with verified <=5% SM clock trim (1410 -> 1380 MHz, 2.1%)
        // is normal 400W TDP regulation and MUST preserve Verdict::Gain, whereas >5% clock drop
        // under 0x4 or any thermal slowdown bit (0x24) MUST fail closed as CheckMeasurement.
        let a100_tdp = json!({
            "schema": crate::ENVIRONMENT_SCHEMA,
            "activity_metric": "foreign_compute_procs",
            "foreign_procs_before": 0,
            "foreign_procs_after": 0,
            "sm_clock_mhz_before": 1410,
            "sm_clock_mhz_after": 1380,
            "temp_c_before": 44,
            "temp_c_after": 47,
            "throttle_reasons": "0x0000000000000004"
        });
        let mut fmoe_ok = base_row();
        let arr_tdp: Vec<Value> = (0..n).map(|_| a100_tdp.clone()).collect();
        fmoe_ok.environment_protocols =
            Some(json!({"control": arr_tdp.clone(), "candidate": arr_tdp}));
        assert_eq!(
            evaluate_case(&fmoe_ok, &VerdictOptions::default()).verdict,
            Verdict::Gain
        );

        let mut fmoe_deep_drop = fmoe_ok.clone();
        fmoe_deep_drop.environment_protocols.as_mut().unwrap()["candidate"][0]
            ["sm_clock_mhz_after"] = json!(1250); // 11.3% drop > 5%
        assert_eq!(
            evaluate_case(&fmoe_deep_drop, &VerdictOptions::default()).verdict,
            Verdict::CheckMeasurement
        );

        let mut fmoe_thermal = fmoe_ok.clone();
        fmoe_thermal.environment_protocols.as_mut().unwrap()["candidate"][0]["throttle_reasons"] =
            json!("0x0000000000000024"); // SwPowerCap | SwThermalSlowdown
        assert_eq!(
            evaluate_case(&fmoe_thermal, &VerdictOptions::default()).verdict,
            Verdict::CheckMeasurement
        );
    }

    #[test]
    fn test_regrade_diff() {
        let mut old = BTreeMap::new();
        old.insert("e1".into(), Verdict::Gain);
        old.insert("e2".into(), Verdict::Inconclusive);
        old.insert("e3".into(), Verdict::Gain);
        old.insert("e4".into(), Verdict::Regression);

        let mut new = BTreeMap::new();
        new.insert("e1".into(), Verdict::Incorrect);
        new.insert("e2".into(), Verdict::Gain);
        new.insert("e3".into(), Verdict::Gain);
        new.insert("e5".into(), Verdict::Gain);

        let rep = regrade_diff(&old, &new);
        assert_eq!(rep.was_pass_now_fail.len(), 1);
        assert_eq!(rep.was_pass_now_fail[0].key, "e1");
        assert_eq!(rep.was_fail_now_pass.len(), 1);
        assert_eq!(rep.was_fail_now_pass[0].key, "e2");
        assert_eq!(rep.unchanged, vec!["e3".to_string()]);
        assert_eq!(rep.only_in_old, vec!["e4".to_string()]);
        assert_eq!(rep.only_in_new, vec!["e5".to_string()]);
        assert!(rep.relaxation_detected);
    }

    #[test]
    fn test_fwer_bonferroni_turns_borderline_gain_inconclusive() {
        let mut row = base_row();
        // Mean = +1.30%, sd = 0.787%, n=4, se = 0.394% -> margin ~1.18% at z=3.0 (GAIN),
        // and margin ~1.50% at Bonferroni m=20 z=3.817 (INCONCLUSIVE).
        row.pairs_us = Some(vec![
            json!([100.0, 99.6]),
            json!([100.0, 97.9]),
            json!([100.0, 99.1]),
            json!([100.0, 98.2]),
        ]);
        let single = evaluate_case(&row, &VerdictOptions::default());
        assert_eq!(
            single.verdict,
            Verdict::Gain,
            "expected GAIN at m=0: {single:?}"
        );

        let fwer = evaluate_case(
            &row,
            &VerdictOptions {
                fwer_comparisons: 20,
                ..Default::default()
            },
        );
        assert_eq!(
            fwer.verdict,
            Verdict::Inconclusive,
            "expected INCONCLUSIVE at m=20: {fwer:?}"
        );
        assert!(fwer.reasons.iter().any(|r| r.contains("FWER Bonferroni")));
    }

    #[test]
    fn test_anomaly_speedup_audit_flag_preserves_gain() {
        let mut row = base_row();
        row.pairs_us = Some(vec![
            json!([120.0, 10.0]),
            json!([120.0, 10.0]),
            json!([120.0, 10.0]),
            json!([120.0, 10.0]),
        ]);
        let res = evaluate_case(&row, &VerdictOptions::default());
        assert_eq!(res.verdict, Verdict::Gain);
        assert!(res.anomaly_speedup_audit);
        assert!(res
            .reasons
            .iter()
            .any(|r| r.contains("anomaly_speedup_audit")));

        let normal = evaluate_case(
            &row,
            &VerdictOptions {
                anomaly_speedup_threshold: 20.0,
                ..Default::default()
            },
        );
        assert_eq!(normal.verdict, Verdict::Gain);
        assert!(!normal.anomaly_speedup_audit);
    }

    #[test]
    fn test_round2_idle_clock_fallback_and_timing_mode_rejection() {
        // Unsupported timing_mode must fail closed with CHECK_MEASUREMENT.
        let mut bad_mode = base_row();
        bad_mode.timing_mode = Some("lukewarm".into());
        let r_mode = evaluate_case(&bad_mode, &VerdictOptions::default());
        assert_eq!(r_mode.verdict, Verdict::CheckMeasurement);
        assert!(r_mode
            .reasons
            .iter()
            .any(|s| s.contains("unsupported timing_mode")));

        // Idle clock fallback detects severe SM clock drop between idle_before and idle_after.
        let mut clk_row = base_row();
        let env = clk_row.environment_protocols.as_mut().unwrap();
        env["candidate"][0]["sm_clock_mhz_idle_before"] = json!(1800);
        env["candidate"][0]["sm_clock_mhz_idle_after"] = json!(1200);
        let r_clk = evaluate_case(&clk_row, &VerdictOptions::default());
        assert_eq!(
            r_clk.verdict,
            Verdict::CheckMeasurement,
            "expected clock drift caught via idle fallback: {r_clk:?}"
        );

        // Process-boundary 0%-idle <-> 0%-idle DVFS base/boost hysteresis (e.g. Colab A100
        // 1095 -> 1410 MHz ramp-up or 1350 -> 1095 MHz post-exit settle with zero throttle bits)
        // is benign, whereas active-window (>0% util) clock drops/jumps remain CHECK_MEASUREMENT.
        let mut idle_boost = base_row();
        let env_ib = idle_boost.environment_protocols.as_mut().unwrap();
        env_ib["control"][0]["util_percent_before"] = json!(0);
        env_ib["control"][0]["util_percent_after"] = json!(0);
        env_ib["control"][0]["sm_clock_mhz_before"] = json!(1095);
        env_ib["control"][0]["sm_clock_mhz_after"] = json!(1410);
        assert_eq!(
            evaluate_case(&idle_boost, &VerdictOptions::default()).verdict,
            Verdict::Gain
        );

        let mut idle_settle = base_row();
        let env_is = idle_settle.environment_protocols.as_mut().unwrap();
        env_is["candidate"][0]["util_percent_before"] = json!(0);
        env_is["candidate"][0]["util_percent_after"] = json!(0);
        env_is["candidate"][0]["sm_clock_mhz_before"] = json!(1350);
        env_is["candidate"][0]["sm_clock_mhz_after"] = json!(1095);
        assert_eq!(
            evaluate_case(&idle_settle, &VerdictOptions::default()).verdict,
            Verdict::Gain
        );

        let mut active_drop = base_row();
        let env_ad = active_drop.environment_protocols.as_mut().unwrap();
        env_ad["control"][0]["util_percent_before"] = json!(35);
        env_ad["control"][0]["util_percent_after"] = json!(0);
        env_ad["control"][0]["sm_clock_mhz_before"] = json!(1410);
        env_ad["control"][0]["sm_clock_mhz_after"] = json!(1095);
        assert_eq!(
            evaluate_case(&active_drop, &VerdictOptions::default()).verdict,
            Verdict::CheckMeasurement
        );

        let mut active_jump = base_row();
        let env_aj = active_jump.environment_protocols.as_mut().unwrap();
        env_aj["control"][0]["util_percent_before"] = json!(35);
        env_aj["control"][0]["util_percent_after"] = json!(35);
        env_aj["control"][0]["sm_clock_mhz_before"] = json!(1095);
        env_aj["control"][0]["sm_clock_mhz_after"] = json!(1410);
        assert_eq!(
            evaluate_case(&active_jump, &VerdictOptions::default()).verdict,
            Verdict::CheckMeasurement
        );
    }
}
