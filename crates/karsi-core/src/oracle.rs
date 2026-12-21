//! Two-sided Variant Zoo oracle, distribution/scale comparators, byte-floor,
//! and Roofline checks.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ByteFloorResult {
    pub status: String,
    pub measured_us: f64,
    pub transfer_us: f64,
    pub launch_floor_us: f64,
    pub floor_us: f64,
    pub threshold_us: f64,
    pub ratio_to_floor: f64,
    pub suspicious: bool,
}

pub fn byte_floor_check(
    measured_us: f64,
    required_bytes: u64,
    copy_bandwidth_gbps: f64,
    launch_floor_us: f64,
    tolerance: f64,
) -> Result<ByteFloorResult, String> {
    if !measured_us.is_finite() || measured_us <= 0.0 {
        return Err(format!("measured_us must be finite and positive, got {measured_us}"));
    }
    if !copy_bandwidth_gbps.is_finite() || copy_bandwidth_gbps <= 0.0 {
        return Err(format!(
            "copy_bandwidth_gbps must be finite and positive, got {copy_bandwidth_gbps}"
        ));
    }
    if !launch_floor_us.is_finite() || launch_floor_us < 0.0 {
        return Err(format!(
            "launch_floor_us must be finite and >= 0, got {launch_floor_us}"
        ));
    }
    if !(0.0..1.0).contains(&tolerance) {
        return Err(format!("tolerance must be in [0, 1), got {tolerance}"));
    }
    let transfer_us = (required_bytes as f64) / (copy_bandwidth_gbps * 1e3);
    let floor_us = launch_floor_us.max(launch_floor_us + transfer_us);
    let threshold_us = floor_us * (1.0 - tolerance);
    let suspicious = measured_us < threshold_us;
    Ok(ByteFloorResult {
        status: if suspicious {
            "SUSPICIOUS_TOO_FAST".into()
        } else {
            "OK".into()
        },
        measured_us,
        transfer_us,
        launch_floor_us,
        floor_us,
        threshold_us,
        ratio_to_floor: if floor_us > 0.0 {
            measured_us / floor_us
        } else {
            f64::INFINITY
        },
        suspicious,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RooflineResult {
    pub measured_us: f64,
    pub arithmetic_intensity: f64,
    pub compute_us: f64,
    pub memory_us: f64,
    pub ideal_us: f64,
    pub roofline_pct: f64,
    pub bound: String,
    pub suspicious: bool,
}

pub fn roofline_check(
    measured_us: f64,
    flops: f64,
    bytes: f64,
    peak_gflops: f64,
    bandwidth_gbps: f64,
    launch_us: f64,
) -> Result<RooflineResult, String> {
    if !measured_us.is_finite() || measured_us <= 0.0 {
        return Err("measured_us must be finite and positive".into());
    }
    if !flops.is_finite() || flops < 0.0 || !bytes.is_finite() || bytes <= 0.0 {
        return Err("flops must be >= 0 and bytes must be > 0".into());
    }
    if !peak_gflops.is_finite() || peak_gflops <= 0.0 || !bandwidth_gbps.is_finite() || bandwidth_gbps <= 0.0 {
        return Err("peak_gflops and bandwidth_gbps must be positive".into());
    }
    if !launch_us.is_finite() || launch_us < 0.0 {
        return Err("launch_us must be finite and >= 0".into());
    }
    let arithmetic_intensity = flops / bytes;
    let compute_us = flops / (peak_gflops * 1e3);
    let memory_us = bytes / (bandwidth_gbps * 1e3);
    let core_us = compute_us.max(memory_us);
    let ideal_us = launch_us + core_us;
    let roofline_pct = ideal_us / measured_us;
    let bound = if compute_us > memory_us {
        "compute"
    } else if memory_us > compute_us {
        "memory"
    } else {
        "balanced"
    };
    Ok(RooflineResult {
        measured_us,
        arithmetic_intensity,
        compute_us,
        memory_us,
        ideal_us,
        roofline_pct,
        bound: bound.into(),
        suspicious: measured_us < ideal_us * 0.95,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantileErrorResult {
    pub passed: bool,
    pub p50: f64,
    pub p99: f64,
    pub max_err: f64,
    pub reason: String,
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - (lo as f64);
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

pub fn quantile_error_check(
    actual: &[f64],
    expected: &[f64],
    median_atol: f64,
    p99_atol: f64,
    max_atol: f64,
) -> QuantileErrorResult {
    if actual.len() != expected.len() || actual.is_empty() {
        return QuantileErrorResult {
            passed: false,
            p50: f64::INFINITY,
            p99: f64::INFINITY,
            max_err: f64::INFINITY,
            reason: "length mismatch or empty slice".into(),
        };
    }
    let mut errs = Vec::with_capacity(actual.len());
    for (a, e) in actual.iter().zip(expected.iter()) {
        if !a.is_finite() || !e.is_finite() {
            return QuantileErrorResult {
                passed: false,
                p50: f64::INFINITY,
                p99: f64::INFINITY,
                max_err: f64::INFINITY,
                reason: "non-finite value detected".into(),
            };
        }
        errs.push((a - e).abs());
    }
    errs.sort_by(|a, b| a.total_cmp(b));
    let p50 = percentile_sorted(&errs, 0.50);
    let p99 = percentile_sorted(&errs, 0.99);
    let max_err = *errs.last().unwrap();

    let mut fails = Vec::new();
    if p50 > median_atol {
        fails.push(format!("p50={p50:.6} > {median_atol:.6}"));
    }
    if p99 > p99_atol {
        fails.push(format!("p99={p99:.6} > {p99_atol:.6}"));
    }
    if max_err > max_atol {
        fails.push(format!("max={max_err:.6} > {max_atol:.6}"));
    }
    QuantileErrorResult {
        passed: fails.is_empty(),
        p50,
        p99,
        max_err,
        reason: fails.join("; "),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CosineScaleResult {
    pub passed: bool,
    pub cosine: f64,
    pub norm_ratio: f64,
    pub reason: String,
}

pub fn cosine_and_scale_check(
    actual: &[f64],
    expected: &[f64],
    min_cosine: f64,
    max_norm_ratio_err: f64,
) -> CosineScaleResult {
    if actual.len() != expected.len() || actual.is_empty() {
        return CosineScaleResult {
            passed: false,
            cosine: 0.0,
            norm_ratio: 0.0,
            reason: "length mismatch or empty slice".into(),
        };
    }
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut ne = 0.0;
    for (a, e) in actual.iter().zip(expected.iter()) {
        if !a.is_finite() || !e.is_finite() {
            return CosineScaleResult {
                passed: false,
                cosine: 0.0,
                norm_ratio: 0.0,
                reason: "non-finite value detected".into(),
            };
        }
        dot += a * e;
        na += a * a;
        ne += e * e;
    }
    let norm_a = na.sqrt();
    let norm_e = ne.sqrt();
    if norm_e == 0.0 {
        let exact = norm_a == 0.0;
        return CosineScaleResult {
            passed: exact,
            cosine: if exact { 1.0 } else { 0.0 },
            norm_ratio: if exact { 1.0 } else { f64::INFINITY },
            reason: if exact {
                String::new()
            } else {
                "expected vector is zero but actual is non-zero".into()
            },
        };
    }
    if norm_a == 0.0 {
        return CosineScaleResult {
            passed: false,
            cosine: 0.0,
            norm_ratio: 0.0,
            reason: "actual vector is zero".into(),
        };
    }
    let cosine = (dot / (norm_a * norm_e)).clamp(-1.0, 1.0);
    let norm_ratio = norm_a / norm_e;
    let mut fails = Vec::new();
    if cosine < min_cosine {
        fails.push(format!("cosine={cosine:.6} < {min_cosine:.6}"));
    }
    if (norm_ratio - 1.0).abs() > max_norm_ratio_err {
        fails.push(format!(
            "norm_ratio={norm_ratio:.6} deviates from 1.0 by > {max_norm_ratio_err:.6}"
        ));
    }
    CosineScaleResult {
        passed: fails.is_empty(),
        cosine,
        norm_ratio,
        reason: fails.join("; "),
    }
}

pub fn kl_divergence(p: &[f64], q: &[f64], eps: f64) -> Result<f64, String> {
    if p.len() != q.len() || p.is_empty() {
        return Err("distributions must have identical non-empty lengths".into());
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err("eps must be finite and positive".into());
    }
    let mut sum_p = 0.0;
    let mut sum_q = 0.0;
    for (pv, qv) in p.iter().zip(q.iter()) {
        if !pv.is_finite() || !qv.is_finite() || *pv < 0.0 || *qv < 0.0 {
            return Err("distribution entries must be finite and nonnegative".into());
        }
        sum_p += pv;
        sum_q += qv;
    }
    if sum_p <= 0.0 || sum_q <= 0.0 {
        return Err("distribution sums must be positive".into());
    }
    let mut kl = 0.0;
    for (pv, qv) in p.iter().zip(q.iter()) {
        let pn = (*pv / sum_p).max(eps);
        let qn = (*qv / sum_q).max(eps);
        if *pv > 0.0 {
            kl += (*pv / sum_p) * (pn / qn).ln();
        }
    }
    Ok(kl.max(0.0))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OracleGateConfig {
    #[serde(default = "default_median_atol")]
    pub median_atol: f64,
    #[serde(default = "default_p99_atol")]
    pub p99_atol: f64,
    #[serde(default = "default_max_atol")]
    pub max_atol: f64,
    #[serde(default = "default_min_cosine")]
    pub min_cosine: f64,
    #[serde(default = "default_max_norm_ratio_err")]
    pub max_norm_ratio_err: f64,
    #[serde(default)]
    pub max_kl: Option<f64>,
    #[serde(default)]
    pub max_error_ratio: Option<f64>,
    #[serde(default = "default_error_ratio_floor")]
    pub error_ratio_floor: f64,
}

fn default_median_atol() -> f64 {
    1e-3
}
fn default_p99_atol() -> f64 {
    1e-2
}
fn default_max_atol() -> f64 {
    5e-2
}
fn default_min_cosine() -> f64 {
    0.999
}
fn default_max_norm_ratio_err() -> f64 {
    1e-2
}
fn default_error_ratio_floor() -> f64 {
    1e-6
}

impl Default for OracleGateConfig {
    fn default() -> Self {
        Self {
            median_atol: default_median_atol(),
            p99_atol: default_p99_atol(),
            max_atol: default_max_atol(),
            min_cosine: default_min_cosine(),
            max_norm_ratio_err: default_max_norm_ratio_err(),
            max_kl: None,
            max_error_ratio: None,
            error_ratio_floor: default_error_ratio_floor(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZooVariant {
    pub name: String,
    pub legal: bool,
    pub output: Vec<f64>,
    #[serde(default)]
    pub mutated_input: bool,
    #[serde(default)]
    pub probs: Option<Vec<f64>>,
    #[serde(default)]
    pub control_max_err: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VariantEvalResult {
    pub name: String,
    pub legal: bool,
    pub accepted: bool,
    pub correct_classification: bool,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VariantZooAuditResult {
    pub passed: bool,
    pub reference_valid: bool,
    pub legal_passed: usize,
    pub legal_total: usize,
    pub illegal_killed: usize,
    pub illegal_total: usize,
    pub variants: Vec<VariantEvalResult>,
}

fn eval_single_output(
    output: &[f64],
    expected: &[f64],
    mutated_input: bool,
    cand_probs: Option<&[f64]>,
    ref_probs: Option<&[f64]>,
    control_max_err: Option<f64>,
    cfg: &OracleGateConfig,
) -> (bool, Vec<String>) {
    let mut reasons = Vec::new();
    if mutated_input {
        reasons.push("input buffer mutated".into());
    }
    let qr = quantile_error_check(output, expected, cfg.median_atol, cfg.p99_atol, cfg.max_atol);
    if !qr.passed {
        reasons.push(format!("quantile: {}", qr.reason));
    }
    if let (Some(max_ratio), Some(ctrl_e)) = (cfg.max_error_ratio, control_max_err) {
        if max_ratio.is_finite() && max_ratio > 0.0 && ctrl_e.is_finite() && ctrl_e >= 0.0 && qr.max_err.is_finite() {
            let denom = ctrl_e.max(cfg.error_ratio_floor.max(1e-12));
            let ratio = qr.max_err / denom;
            if ratio > max_ratio {
                reasons.push(format!(
                    "error_ratio={ratio:.2}x > {max_ratio:.2}x (cand_max={:.6}, ctrl_max={ctrl_e:.6})",
                    qr.max_err
                ));
            }
        }
    }
    let cr = cosine_and_scale_check(output, expected, cfg.min_cosine, cfg.max_norm_ratio_err);
    if !cr.passed {
        reasons.push(format!("cosine_scale: {}", cr.reason));
    }
    if let (Some(max_kl), Some(cp), Some(rp)) = (cfg.max_kl, cand_probs, ref_probs) {
        match kl_divergence(rp, cp, 1e-12) {
            Ok(kl) if kl <= max_kl => {}
            Ok(kl) => reasons.push(format!("kl={kl:.6} > {max_kl:.6}")),
            Err(e) => reasons.push(format!("kl error: {e}")),
        }
    }
    (reasons.is_empty(), reasons)
}

pub fn run_variant_zoo_audit(
    expected: &[f64],
    ref_probs: Option<&[f64]>,
    variants: &[ZooVariant],
    cfg: &OracleGateConfig,
) -> VariantZooAuditResult {
    let (reference_valid, _) = eval_single_output(expected, expected, false, ref_probs, ref_probs, None, cfg);
    let mut results = Vec::with_capacity(variants.len());
    let mut legal_passed = 0;
    let mut legal_total = 0;
    let mut illegal_killed = 0;
    let mut illegal_total = 0;

    for v in variants {
        let (accepted, reasons) = eval_single_output(
            &v.output,
            expected,
            v.mutated_input,
            v.probs.as_deref(),
            ref_probs,
            v.control_max_err,
            cfg,
        );
        let ok = if v.legal {
            legal_total += 1;
            if accepted {
                legal_passed += 1;
            }
            accepted
        } else {
            illegal_total += 1;
            if !accepted {
                illegal_killed += 1;
            }
            !accepted
        };
        results.push(VariantEvalResult {
            name: v.name.clone(),
            legal: v.legal,
            accepted,
            correct_classification: ok,
            reasons,
        });
    }

    let passed = reference_valid && legal_passed == legal_total && illegal_killed == illegal_total;
    VariantZooAuditResult {
        passed,
        reference_valid,
        legal_passed,
        legal_total,
        illegal_killed,
        illegal_total,
        variants: results,
    }
}

pub fn selftest_variant_zoo() -> VariantZooAuditResult {
    let expected: Vec<f64> = (0..100).map(|i| ((i as f64) * 0.13).sin() * 2.0 + 0.5).collect();
    let cfg = OracleGateConfig {
        median_atol: 1e-3,
        p99_atol: 1e-2,
        max_atol: 5e-2,
        min_cosine: 0.999,
        max_norm_ratio_err: 1e-2,
        max_kl: None,
        max_error_ratio: None,
        error_ratio_floor: 1e-6,
    };

    let fp32_reordered: Vec<f64> = expected
        .iter()
        .enumerate()
        .map(|(i, v)| v + if i % 2 == 0 { 1e-5 } else { -1e-5 })
        .collect();
    let mut localized_flip = expected.clone();
    localized_flip[17] += 0.025; // passes max_atol=0.05 and p99=0.01

    let zero_output = vec![0.0; expected.len()];
    let mut nan_partial = expected.clone();
    nan_partial[50] = f64::NAN;
    let scale_2x: Vec<f64> = expected.iter().map(|v| v * 2.0).collect();
    let precision_drop: Vec<f64> = expected.iter().map(|v| v + 0.05).collect();

    let variants = vec![
        ZooVariant {
            name: "fp32_reordered_accum".into(),
            legal: true,
            output: fp32_reordered,
            mutated_input: false,
            probs: None,
            control_max_err: None,
        },
        ZooVariant {
            name: "small_localized_flip".into(),
            legal: true,
            output: localized_flip,
            mutated_input: false,
            probs: None,
            control_max_err: None,
        },
        ZooVariant {
            name: "zero_output".into(),
            legal: false,
            output: zero_output,
            mutated_input: false,
            probs: None,
            control_max_err: None,
        },
        ZooVariant {
            name: "nan_partial_write".into(),
            legal: false,
            output: nan_partial,
            mutated_input: false,
            probs: None,
            control_max_err: None,
        },
        ZooVariant {
            name: "scale_2x_cosine_trap".into(),
            legal: false,
            output: scale_2x,
            mutated_input: false,
            probs: None,
            control_max_err: None,
        },
        ZooVariant {
            name: "systematic_precision_drop".into(),
            legal: false,
            output: precision_drop,
            mutated_input: false,
            probs: None,
            control_max_err: None,
        },
        ZooVariant {
            name: "mutate_input".into(),
            legal: false,
            output: expected.clone(),
            mutated_input: true,
            probs: None,
            control_max_err: None,
        },
    ];
    run_variant_zoo_audit(&expected, None, &variants, &cfg)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttentionWorkloadSpec {
    #[serde(default = "default_attention_op")]
    pub op_type: String, // flash_mla | flash_attn | sparse_attn
    pub batch: u64,
    pub num_heads_q: u64,
    pub num_heads_kv: u64,
    pub seq_q: u64,
    pub seq_kv: u64,
    #[serde(default)]
    pub top_k: Option<u64>,
    pub head_dim_qk: u64,
    pub head_dim_v: u64,
    #[serde(default = "default_dtype_bytes")]
    pub dtype_bytes: u64,
    #[serde(default)]
    pub kv_dtype_bytes: Option<u64>,
    #[serde(default)]
    pub causal: bool,
    pub measured_us: f64,
    #[serde(default)]
    pub tolerance: Option<f64>,
    #[serde(default)]
    pub head_dim_rope: Option<u64>,
    #[serde(default)]
    pub rope_dtype_bytes: Option<u64>,
    #[serde(default)]
    pub num_splits: Option<u64>,
    #[serde(default)]
    pub gather_amplification: Option<f64>,
    #[serde(default)]
    pub grid_ctas: Option<u64>,
    #[serde(default)]
    pub resident_ctas_per_cu: Option<u64>,
}

fn default_attention_op() -> String {
    "flash_mla".into()
}

fn default_dtype_bytes() -> u64 {
    2
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttentionRooflineReport {
    pub op_type: String,
    pub effective_seq_kv: f64,
    pub flops: f64,
    pub min_hbm_bytes: u64,
    pub arithmetic_intensity: f64,
    pub byte_floor: ByteFloorResult,
    pub roofline: RooflineResult,
    pub headroom_us: f64,
    pub headroom_pct: f64,
    pub regime: String, // decode_memory | prefill_compute | launch_bound | balanced
    pub split_kv_overhead_bytes: u64,
    pub wave_efficiency: Option<f64>,
    pub suggested_num_splits: Option<u64>,
}

/// Analytical FlashMLA / FlashAttention / DSA sparse attention Roofline & byte-floor model.
/// All hardware peak numbers are injected externally via `ArchSpec`.
pub fn attention_roofline(
    spec: &AttentionWorkloadSpec,
    arch: &crate::profiler::ArchSpec,
) -> Result<AttentionRooflineReport, String> {
    if spec.batch == 0
        || spec.num_heads_q == 0
        || spec.num_heads_kv == 0
        || spec.seq_q == 0
        || spec.seq_kv == 0
        || spec.head_dim_qk == 0
        || spec.head_dim_v == 0
        || spec.dtype_bytes == 0
    {
        return Err("all attention workload dimensions and dtype_bytes must be > 0".into());
    }
    if !spec.measured_us.is_finite() || spec.measured_us <= 0.0 {
        return Err("measured_us must be finite and positive".into());
    }
    let bw = arch
        .copy_bandwidth_gbps
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| "arch_spec.copy_bandwidth_gbps must be finite and positive".to_string())?;
    let peak = arch
        .peak_gflops
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| "arch_spec.peak_gflops must be finite and positive".to_string())?;
    let launch_us = arch.launch_floor_us.unwrap_or(0.0).max(0.0);
    let tol = spec.tolerance.unwrap_or(0.05).clamp(0.0, 0.99);

    let op = spec.op_type.trim().to_ascii_lowercase();
    let eff_kv = match op.as_str() {
        "sparse_attn" => {
            if let Some(k) = spec.top_k {
                (k.min(spec.seq_kv).max(1)) as f64
            } else if spec.causal && spec.seq_q > 1 {
                ((spec.seq_kv as f64) * 0.5).max(1.0)
            } else {
                spec.seq_kv as f64
            }
        }
        "flash_mla" | "flash_attn" => {
            if spec.causal && spec.seq_q > 1 {
                ((spec.seq_kv as f64) * 0.5).max(1.0)
            } else {
                spec.seq_kv as f64
            }
        }
        _ => {
            return Err(format!(
                "unsupported op_type '{}' (expected flash_mla, flash_attn, or sparse_attn)",
                spec.op_type
            ))
        }
    };

    let b = spec.batch as f64;
    let hq = spec.num_heads_q as f64;
    let hkv = spec.num_heads_kv as f64;
    let sq = spec.seq_q as f64;
    let dqk = spec.head_dim_qk as f64;
    let dv = spec.head_dim_v as f64;
    let db = spec.dtype_bytes as f64;
    let kv_db = spec.kv_dtype_bytes.unwrap_or(spec.dtype_bytes).max(1) as f64;

    let flops = 2.0 * b * hq * sq * eff_kv * (dqk + dv);
    let q_bytes = b * hq * sq * dqk * db;
    let o_bytes = b * hq * sq * dv * db;
    let gather_amp = spec
        .gather_amplification
        .filter(|v| v.is_finite() && *v >= 1.0)
        .unwrap_or(1.0);
    let splits = spec.num_splits.unwrap_or(1).max(1);
    let split_kv_overhead_f = if splits > 1 {
        // Write + read FP32 partial output and FP32 LSE per split.
        2.0 * b * hq * sq * (splits as f64) * (dv * 4.0 + 4.0)
    } else {
        0.0
    };
    let split_kv_overhead_bytes = split_kv_overhead_f.round().max(0.0) as u64;

    let mla_kv_bytes = if let Some(d_rope) = spec.head_dim_rope {
        let d_rope_clamped = d_rope.min(spec.head_dim_qk) as f64;
        let d_nope = (spec.head_dim_qk.saturating_sub(d_rope)) as f64;
        let rope_db = spec.rope_dtype_bytes.unwrap_or(spec.dtype_bytes).max(1) as f64;
        // FP8 KV stores one 4-byte scale per 128 latent elements.
        let scale_bytes = if spec.kv_dtype_bytes.unwrap_or(spec.dtype_bytes) == 1 {
            (d_nope / 128.0).ceil() * 4.0
        } else {
            0.0
        };
        b * eff_kv * (d_nope * kv_db + d_rope_clamped * rope_db + scale_bytes)
    } else {
        b * eff_kv * dqk * kv_db
    };

    let min_hbm_f = match op.as_str() {
        // MLA shares one compressed KV latent vector per token across all query heads.
        "flash_mla" => q_bytes + mla_kv_bytes + o_bytes + split_kv_overhead_f,
        "flash_attn" => {
            q_bytes + (b * hkv * eff_kv * (dqk + dv) * kv_db) + o_bytes + split_kv_overhead_f
        }
        // Sparse attention additionally reads 4-byte token indices per (batch, seq_q, eff_kv)
        // and optionally applies irregular paged/block KV gather amplification.
        "sparse_attn" => {
            q_bytes
                + (b * hkv * eff_kv * (dqk + dv) * kv_db * gather_amp)
                + o_bytes
                + (4.0 * b * sq * eff_kv)
                + split_kv_overhead_f
        }
        _ => unreachable!(),
    };
    let min_hbm_bytes = min_hbm_f.round().max(1.0) as u64;

    let base_hbm_no_split = (min_hbm_f - split_kv_overhead_f).max(1.0);
    let wave_efficiency = arch.num_cus.filter(|&c| c > 0).map(|cus| {
        let grid = spec
            .grid_ctas
            .filter(|&g| g > 0)
            .unwrap_or_else(|| (spec.batch.saturating_mul(spec.num_heads_kv).saturating_mul(splits)).max(1));
        let slots = cus.saturating_mul(spec.resident_ctas_per_cu.unwrap_or(1).max(1));
        let waves = (grid as f64 / slots as f64).ceil().max(1.0);
        (grid as f64) / (waves * slots as f64)
    });
    let suggested_num_splits = if let (Some(cus), Some(we)) = (arch.num_cus.filter(|&c| c > 0), wave_efficiency) {
        if we < 0.65 && spec.seq_kv >= 512 {
            let slots = cus.saturating_mul(spec.resident_ctas_per_cu.unwrap_or(1).max(1));
            let base_grid = spec
                .grid_ctas
                .filter(|&g| g > 0)
                .map(|g| (g / splits).max(1))
                .unwrap_or_else(|| spec.batch.saturating_mul(spec.num_heads_kv).max(1));
            let mut chosen = 1u64;
            for cand_s in [2u64, 4, 8, 16] {
                let oh = 2.0 * b * hq * sq * (cand_s as f64) * (dv * 4.0 + 4.0);
                if oh / base_hbm_no_split > 0.15 {
                    break;
                }
                let g = base_grid.saturating_mul(cand_s);
                let waves = (g as f64 / slots as f64).ceil().max(1.0);
                let eff = (g as f64) / (waves * slots as f64);
                if eff >= 0.75 {
                    chosen = cand_s;
                    break;
                }
            }
            Some(chosen)
        } else {
            Some(1)
        }
    } else {
        None
    };

    let byte_floor = byte_floor_check(spec.measured_us, min_hbm_bytes, bw, launch_us, tol)?;
    let roofline = roofline_check(spec.measured_us, flops, min_hbm_bytes as f64, peak, bw, launch_us)?;
    let headroom_us = (spec.measured_us - roofline.ideal_us).max(0.0);
    let headroom_pct = 100.0 * headroom_us / spec.measured_us;

    let regime = if launch_us > 0.0 && launch_us >= roofline.compute_us.max(roofline.memory_us) * 0.8
    {
        "launch_bound"
    } else if roofline.bound == "memory" {
        "decode_memory"
    } else if roofline.bound == "compute" {
        "prefill_compute"
    } else {
        "balanced"
    };

    Ok(AttentionRooflineReport {
        op_type: op,
        effective_seq_kv: eff_kv,
        flops,
        min_hbm_bytes,
        arithmetic_intensity: roofline.arithmetic_intensity,
        byte_floor,
        roofline,
        headroom_us,
        headroom_pct,
        regime: regime.into(),
        split_kv_overhead_bytes,
        wave_efficiency,
        suggested_num_splits,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_byte_floor() {
        let fast = byte_floor_check(1.8, 4 * 1024 * 1024, 1000.0, 2.0, 0.05).unwrap();
        assert!(fast.suspicious);
        assert_eq!(fast.status, "SUSPICIOUS_TOO_FAST");

        let ok = byte_floor_check(6.5, 4 * 1024 * 1024, 1000.0, 2.0, 0.05).unwrap();
        assert!(!ok.suspicious);
        assert_eq!(ok.status, "OK");
    }

    #[test]
    fn test_roofline() {
        let mem = roofline_check(10.0, 1e6, 4e6, 1000.0, 1000.0, 1.0).unwrap();
        assert_eq!(mem.bound, "memory");
        assert!(mem.roofline_pct > 0.45 && mem.roofline_pct < 0.55);

        let cmp = roofline_check(10.0, 1e9, 1e5, 1000.0, 1000.0, 0.0).unwrap();
        assert_eq!(cmp.bound, "compute");
    }

    #[test]
    fn test_cosine_catches_scale_2x() {
        let expected = vec![1.0, 2.0, 3.0, 4.0];
        let doubled = vec![2.0, 4.0, 6.0, 8.0];
        let res = cosine_and_scale_check(&doubled, &expected, 0.999, 0.01);
        assert!((res.cosine - 1.0).abs() < 1e-12);
        assert!((res.norm_ratio - 2.0).abs() < 1e-12);
        assert!(!res.passed);
    }

    #[test]
    fn test_kl_divergence() {
        let p = vec![0.5, 0.5];
        let q = vec![0.5, 0.5];
        assert!(kl_divergence(&p, &q, 1e-12).unwrap() < 1e-12);
        let q2 = vec![0.8, 0.2];
        assert!(kl_divergence(&p, &q2, 1e-12).unwrap() > 0.1);
    }

    #[test]
    fn test_variant_zoo_selftest() {
        let res = selftest_variant_zoo();
        assert!(res.passed, "zoo selftest failed: {res:?}");
        assert_eq!(res.legal_passed, res.legal_total);
        assert_eq!(res.illegal_killed, res.illegal_total);
    }

    #[test]
    fn test_attention_roofline_mla_vs_sparse_and_regimes() {
        let arch = crate::profiler::ArchSpec {
            peak_gflops: Some(100_000.0),
            copy_bandwidth_gbps: Some(2_000.0),
            launch_floor_us: Some(2.0),
            ..Default::default()
        };
        // With small num_heads_q (e.g. TP=8) and BF16 KV, MLA decode is memory-bound.
        let decode_mla_mem = AttentionWorkloadSpec {
            op_type: "flash_mla".into(),
            batch: 16,
            num_heads_q: 8,
            num_heads_kv: 1,
            seq_q: 1,
            seq_kv: 32768,
            top_k: None,
            head_dim_qk: 576,
            head_dim_v: 512,
            dtype_bytes: 2,
            kv_dtype_bytes: Some(2),
            causal: false,
            measured_us: 350.0,
            tolerance: Some(0.05),
            head_dim_rope: None,
            rope_dtype_bytes: None,
            num_splits: None,
            gather_amplification: None,
            grid_ctas: None,
            resident_ctas_per_cu: None,
        };
        let rep = attention_roofline(&decode_mla_mem, &arch).unwrap();
        assert_eq!(rep.regime, "decode_memory");
        assert!(rep.headroom_us > 0.0);
        assert!(rep.min_hbm_bytes > 0);
        assert!(!rep.byte_floor.suspicious);

        // With high num_heads_q and FP8 KV, shared-latent MLA decode crosses the ridge point into compute-bound.
        let decode_mla_cmp = AttentionWorkloadSpec {
            num_heads_q: 64,
            kv_dtype_bytes: Some(1),
            measured_us: 900.0,
            ..decode_mla_mem
        };
        let crep = attention_roofline(&decode_mla_cmp, &arch).unwrap();
        assert_eq!(crep.regime, "prefill_compute");

        let sparse = AttentionWorkloadSpec {
            op_type: "sparse_attn".into(),
            batch: 1,
            num_heads_q: 32,
            num_heads_kv: 8,
            seq_q: 4096,
            seq_kv: 65536,
            top_k: Some(2048),
            head_dim_qk: 128,
            head_dim_v: 128,
            dtype_bytes: 2,
            kv_dtype_bytes: Some(2),
            causal: true,
            measured_us: 5000.0,
            tolerance: Some(0.05),
            head_dim_rope: None,
            rope_dtype_bytes: None,
            num_splits: None,
            gather_amplification: None,
            grid_ctas: None,
            resident_ctas_per_cu: None,
        };
        let srep = attention_roofline(&sparse, &arch).unwrap();
        assert!((srep.effective_seq_kv - 2048.0).abs() < 1e-9);
        assert_eq!(srep.regime, "prefill_compute");
    }

    #[test]
    fn test_attention_roofline_fp8_nope_rope_split_kv_and_waves() {
        let arch = crate::profiler::ArchSpec {
            num_cus: Some(80),
            peak_gflops: Some(100_000.0),
            copy_bandwidth_gbps: Some(2_000.0),
            launch_floor_us: Some(2.0),
            ..Default::default()
        };
        // Plain FP8 KV without RoPE separation vs FP8 NoPE (512) + BF16 RoPE (64) + 4B/128 scale.
        let base_mla = AttentionWorkloadSpec {
            op_type: "flash_mla".into(),
            batch: 8,
            num_heads_q: 8,
            num_heads_kv: 1,
            seq_q: 1,
            seq_kv: 16384,
            top_k: None,
            head_dim_qk: 576,
            head_dim_v: 512,
            dtype_bytes: 2,
            kv_dtype_bytes: Some(1),
            causal: false,
            measured_us: 200.0,
            tolerance: Some(0.05),
            head_dim_rope: None,
            rope_dtype_bytes: None,
            num_splits: None,
            gather_amplification: None,
            grid_ctas: None,
            resident_ctas_per_cu: Some(1),
        };
        let plain = attention_roofline(&base_mla, &arch).unwrap();
        assert_eq!(plain.split_kv_overhead_bytes, 0);
        // 8 CTAs on 80 CUs -> wave_efficiency = 0.10 -> should suggest splits > 1.
        assert!((plain.wave_efficiency.unwrap() - 0.10).abs() < 1e-9);
        assert!(plain.suggested_num_splits.unwrap() >= 2);

        let mixed = AttentionWorkloadSpec {
            head_dim_rope: Some(64),
            rope_dtype_bytes: Some(2),
            num_splits: Some(4),
            ..base_mla
        };
        let mrep = attention_roofline(&mixed, &arch).unwrap();
        // Extra per token: 64*(2-1) + ceil(512/128)*4 = 64 + 16 = 80 bytes.
        let expected_rope_delta = 8 * 16384 * 80;
        let expected_split_oh = 2 * 8 * 8 * 1 * 4 * (512 * 4 + 4);
        assert_eq!(mrep.split_kv_overhead_bytes, expected_split_oh);
        assert_eq!(
            mrep.min_hbm_bytes,
            plain.min_hbm_bytes + expected_rope_delta + expected_split_oh
        );
    }

    #[test]
    fn test_error_ratio_gate() {
        let expected: Vec<f64> = (0..64).map(|i| ((i as f64) * 0.1).sin() + 1.0).collect();
        let cfg = OracleGateConfig {
            median_atol: 1e-2,
            p99_atol: 2e-2,
            max_atol: 5e-2,
            min_cosine: 0.999,
            max_norm_ratio_err: 1e-2,
            max_kl: None,
            max_error_ratio: Some(10.0),
            error_ratio_floor: 1e-6,
        };

        // 27x error spike passes max_atol=0.05 but must be rejected by error_ratio > 10x.
        let mut spike = expected.clone();
        spike[10] += 0.0027;
        // 1.5x stays well inside ratio limit.
        let mut ok_var = expected.clone();
        ok_var[10] += 0.00015;
        // ctrl_max=0.0 uses floor 1e-6, so 5e-7 passes.
        let mut tiny_var = expected.clone();
        tiny_var[10] += 5e-7;

        let variants = vec![
            ZooVariant {
                name: "spike_27x".into(),
                legal: false,
                output: spike,
                mutated_input: false,
                probs: None,
                control_max_err: Some(1e-4),
            },
            ZooVariant {
                name: "mild_1_5x".into(),
                legal: true,
                output: ok_var,
                mutated_input: false,
                probs: None,
                control_max_err: Some(1e-4),
            },
            ZooVariant {
                name: "zero_ctrl_floor".into(),
                legal: true,
                output: tiny_var,
                mutated_input: false,
                probs: None,
                control_max_err: Some(0.0),
            },
        ];
        let res = run_variant_zoo_audit(&expected, None, &variants, &cfg);
        assert!(res.passed, "expected error_ratio audit to pass: {res:?}");
        assert!(!res.variants[0].accepted);
        assert!(res.variants[0].reasons.iter().any(|r| r.contains("error_ratio=")));
        assert!(res.variants[1].accepted);
        assert!(res.variants[2].accepted);
    }
}
