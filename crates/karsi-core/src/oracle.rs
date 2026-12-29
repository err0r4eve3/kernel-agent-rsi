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

pub fn directional_byte_floor_check(
    measured_us: f64,
    read_bytes: u64,
    write_bytes: u64,
    read_bandwidth_gbps: f64,
    write_bandwidth_gbps: f64,
    launch_floor_us: f64,
    tolerance: f64,
) -> Result<ByteFloorResult, String> {
    if !measured_us.is_finite() || measured_us <= 0.0 {
        return Err(format!(
            "measured_us must be finite and positive, got {measured_us}"
        ));
    }
    if read_bytes > 0 && (!read_bandwidth_gbps.is_finite() || read_bandwidth_gbps <= 0.0) {
        return Err(format!(
            "read_bandwidth_gbps must be finite and positive when read_bytes > 0, got {read_bandwidth_gbps}"
        ));
    }
    if write_bytes > 0 && (!write_bandwidth_gbps.is_finite() || write_bandwidth_gbps <= 0.0) {
        return Err(format!(
            "write_bandwidth_gbps must be finite and positive when write_bytes > 0, got {write_bandwidth_gbps}"
        ));
    }
    if read_bytes == 0
        && write_bytes == 0
        && !(read_bandwidth_gbps.is_finite() && read_bandwidth_gbps > 0.0)
        && !(write_bandwidth_gbps.is_finite() && write_bandwidth_gbps > 0.0)
    {
        return Err(format!(
            "at least one of read_bandwidth_gbps ({read_bandwidth_gbps}) or write_bandwidth_gbps ({write_bandwidth_gbps}) must be finite and positive"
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
    let transfer_us = if read_bytes == 0 && write_bytes == 0 {
        0.0
    } else if write_bytes == 0 {
        (read_bytes as f64) / (read_bandwidth_gbps * 1e3)
    } else if read_bytes == 0 {
        (write_bytes as f64) / (write_bandwidth_gbps * 1e3)
    } else if read_bandwidth_gbps == write_bandwidth_gbps {
        ((read_bytes as f64) + (write_bytes as f64)) / (read_bandwidth_gbps * 1e3)
    } else {
        (read_bytes as f64) / (read_bandwidth_gbps * 1e3)
            + (write_bytes as f64) / (write_bandwidth_gbps * 1e3)
    };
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
        } else if measured_us <= 0.0 {
            1.0
        } else {
            0.0
        },
        suspicious,
    })
}

pub fn byte_floor_check(
    measured_us: f64,
    required_bytes: u64,
    copy_bandwidth_gbps: f64,
    launch_floor_us: f64,
    tolerance: f64,
) -> Result<ByteFloorResult, String> {
    if !copy_bandwidth_gbps.is_finite() || copy_bandwidth_gbps <= 0.0 {
        return Err(format!(
            "copy_bandwidth_gbps must be finite and positive, got {copy_bandwidth_gbps}"
        ));
    }
    directional_byte_floor_check(
        measured_us,
        required_bytes,
        0,
        copy_bandwidth_gbps,
        copy_bandwidth_gbps,
        launch_floor_us,
        tolerance,
    )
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

#[allow(clippy::too_many_arguments)]
pub fn directional_roofline_check(
    measured_us: f64,
    flops: f64,
    read_bytes: f64,
    write_bytes: f64,
    peak_gflops: f64,
    read_bandwidth_gbps: f64,
    write_bandwidth_gbps: f64,
    launch_us: f64,
) -> Result<RooflineResult, String> {
    if !measured_us.is_finite() || measured_us <= 0.0 {
        return Err("measured_us must be finite and positive".into());
    }
    let bytes = read_bytes + write_bytes;
    if !flops.is_finite()
        || flops < 0.0
        || !read_bytes.is_finite()
        || read_bytes < 0.0
        || !write_bytes.is_finite()
        || write_bytes < 0.0
        || !bytes.is_finite()
        || (bytes <= 0.0 && flops <= 0.0)
    {
        return Err("flops must be > 0 or total bytes must be > 0".into());
    }
    if !peak_gflops.is_finite() || peak_gflops <= 0.0 {
        return Err("peak_gflops must be positive".into());
    }
    if read_bytes > 0.0 && (!read_bandwidth_gbps.is_finite() || read_bandwidth_gbps <= 0.0) {
        return Err("read_bandwidth_gbps must be positive when read_bytes > 0".into());
    }
    if write_bytes > 0.0 && (!write_bandwidth_gbps.is_finite() || write_bandwidth_gbps <= 0.0) {
        return Err("write_bandwidth_gbps must be positive when write_bytes > 0".into());
    }
    if !launch_us.is_finite() || launch_us < 0.0 {
        return Err("launch_us must be finite and >= 0".into());
    }
    let arithmetic_intensity = if bytes > 0.0 { flops / bytes } else { 0.0 };
    let compute_us = flops / (peak_gflops * 1e3);
    let memory_us = if read_bytes == 0.0 && write_bytes == 0.0 {
        0.0
    } else if write_bytes == 0.0 {
        read_bytes / (read_bandwidth_gbps * 1e3)
    } else if read_bytes == 0.0 {
        write_bytes / (write_bandwidth_gbps * 1e3)
    } else if read_bandwidth_gbps == write_bandwidth_gbps {
        bytes / (read_bandwidth_gbps * 1e3)
    } else {
        read_bytes / (read_bandwidth_gbps * 1e3) + write_bytes / (write_bandwidth_gbps * 1e3)
    };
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

pub fn roofline_check(
    measured_us: f64,
    flops: f64,
    bytes: f64,
    peak_gflops: f64,
    bandwidth_gbps: f64,
    launch_us: f64,
) -> Result<RooflineResult, String> {
    if !flops.is_finite()
        || flops < 0.0
        || !bytes.is_finite()
        || bytes < 0.0
        || (bytes <= 0.0 && flops <= 0.0)
    {
        return Err("flops must be > 0 or bytes must be > 0".into());
    }
    if !peak_gflops.is_finite() || peak_gflops <= 0.0 {
        return Err("peak_gflops must be positive".into());
    }
    if bytes > 0.0 && (!bandwidth_gbps.is_finite() || bandwidth_gbps <= 0.0) {
        return Err("bandwidth_gbps must be positive when bytes > 0".into());
    }
    directional_roofline_check(
        measured_us,
        flops,
        bytes,
        0.0,
        peak_gflops,
        bandwidth_gbps,
        bandwidth_gbps,
        launch_us,
    )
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
    let max_err = errs.last().copied().unwrap_or(0.0);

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

/// Returns the exact IEEE-754 ULP spacing near `value` for the declared floating-point dtype.
///
/// Supported dtypes: `fp32`/`f32`/`float32`, `bf16`/`bfloat16`, `fp16`/`f16`/`float16`,
/// `fp64`/`f64`/`float64`, `fp8_e4m3fn`/`float8_e4m3fn`/`e4m3fn`,
/// `fp8_e4m3fnuz`/`float8_e4m3fnuz`/`e4m3fnuz`, `fp8_e5m2`/`float8_e5m2`/`e5m2`,
/// and `fp8_e5m2fnuz`/`float8_e5m2fnuz`/`e5m2fnuz`.
/// Subnormals and zero map to the format's smallest subnormal step.
pub fn ulp_spacing(value: f64, dtype: &str) -> Result<f64, String> {
    if !value.is_finite() {
        return Err(format!("value must be finite, got {value}"));
    }
    let norm = dtype.trim().to_ascii_lowercase();
    let (min_exp, max_exp, mantissa, is_fp64) = match norm.as_str() {
        "fp32" | "f32" | "float32" => (-126i32, 127i32, 23i32, false),
        "bf16" | "bfloat16" => (-126i32, 127i32, 7i32, false),
        "fp16" | "f16" | "float16" => (-14i32, 15i32, 10i32, false),
        "fp8_e4m3fn" | "float8_e4m3fn" | "e4m3fn" => (-6i32, 8i32, 3i32, false),
        "fp8_e4m3fnuz" | "float8_e4m3fnuz" | "e4m3fnuz" => (-7i32, 7i32, 3i32, false),
        "fp8_e5m2" | "float8_e5m2" | "e5m2" => (-14i32, 15i32, 2i32, false),
        "fp8_e5m2fnuz" | "float8_e5m2fnuz" | "e5m2fnuz" => (-15i32, 15i32, 2i32, false),
        "fp64" | "f64" | "float64" => (-1022i32, 1023i32, 52i32, true),
        _ => {
            return Err(format!(
                "unsupported ulp dtype '{dtype}' (expected fp32, bf16, fp16, fp8_e4m3fn, fp8_e4m3fnuz, fp8_e5m2, or fp64)"
            ))
        }
    };
    let a = value.abs();
    let bits = a.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    if is_fp64 {
        if a == 0.0 || raw_exp == 0 {
            return Ok(f64::from_bits(1));
        }
        let shift = (raw_exp - 1023) - mantissa;
        if shift < min_exp {
            let sub_bit = (shift + 1074).clamp(0, 51) as u32;
            Ok(f64::from_bits(1u64 << sub_bit))
        } else {
            Ok(f64::from_bits(((1023 + shift) as u64) << 52))
        }
    } else {
        let shift = if a == 0.0 || raw_exp == 0 || (raw_exp - 1023) < min_exp {
            min_exp - mantissa
        } else {
            (raw_exp - 1023).min(max_exp) - mantissa
        };
        Ok(f64::from_bits(((1023 + shift) as u64) << 52))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedUlpBiasResult {
    pub passed: bool,
    pub dtype: String,
    pub n: usize,
    pub mean_ulp: f64,
    pub std_ulp: f64,
    pub se_ulp: f64,
    pub ci_upper_ulp: f64,
    pub tol_ulp: f64,
    pub sigma_mult: f64,
    pub max_abs_ulp: f64,
    pub near_zero_count: usize,
    pub positive_frac: f64,
    pub reason: String,
}

fn ulp_bias_nonfinite(
    dtype: String,
    n: usize,
    tol_ulp: f64,
    sigma_mult: f64,
    reason: &str,
) -> SignedUlpBiasResult {
    SignedUlpBiasResult {
        passed: false,
        dtype,
        n,
        mean_ulp: f64::INFINITY,
        std_ulp: f64::INFINITY,
        se_ulp: f64::INFINITY,
        ci_upper_ulp: f64::INFINITY,
        tol_ulp,
        sigma_mult,
        max_abs_ulp: f64::INFINITY,
        near_zero_count: 0,
        positive_frac: 0.0,
        reason: reason.into(),
    }
}

/// VeriTile-style signed ULP directional bias gate:
/// passes iff `|mean(b_i)| + sigma_mult * SE(b_i) <= tol_ulp`, where
/// `b_i = (candidate[i] - reference[i]) / ulp_spacing(oracle[i], dtype)`.
pub fn signed_ulp_bias_check(
    candidate: &[f64],
    reference: &[f64],
    oracle: Option<&[f64]>,
    dtype: &str,
    tol_ulp: f64,
    sigma_mult: f64,
    ulp_floor: Option<f64>,
) -> Result<SignedUlpBiasResult, String> {
    if candidate.is_empty() || candidate.len() != reference.len() {
        return Err("candidate and reference must have identical non-empty lengths".into());
    }
    if let Some(o) = oracle {
        if o.len() != candidate.len() {
            return Err("oracle must have the same length as candidate/reference".into());
        }
    }
    let _ = ulp_spacing(1.0, dtype)?;
    if !tol_ulp.is_finite() || tol_ulp <= 0.0 {
        return Err(format!("tol_ulp must be finite and > 0, got {tol_ulp}"));
    }
    if !sigma_mult.is_finite() || sigma_mult < 0.0 {
        return Err(format!(
            "sigma_mult must be finite and >= 0, got {sigma_mult}"
        ));
    }
    if let Some(f) = ulp_floor {
        if !f.is_finite() || f <= 0.0 {
            return Err(format!("ulp_floor must be finite and > 0, got {f}"));
        }
    }
    let dtype_norm = dtype.trim().to_ascii_lowercase();
    let n = candidate.len();
    let near_thresh = 2.0_f64.powi(-12);
    // Compute RMS scale of oracle/reference so a single near-zero cancellation element (e.g. 1e-6 on a
    // zero-mean attention output of RMS ~0.1) does not divide a 1e-6 FP32 reduction residue by 1e-9 ULP
    // and fabricate a -1000 ULP outlier when `ulp_floor` was omitted.
    let mut sq_sum = 0.0_f64;
    let mut finite_cnt = 0usize;
    for i in 0..n {
        let o = oracle.map(|x| x[i]).unwrap_or(reference[i]);
        if o.is_finite() {
            sq_sum += o * o;
            finite_cnt += 1;
        }
    }
    let auto_floor = if ulp_floor.is_some() || finite_cnt == 0 {
        ulp_floor
    } else {
        let rms = (sq_sum / (finite_cnt as f64)).sqrt();
        let ref_mag = (rms * 0.05).max(near_thresh);
        ulp_spacing(ref_mag, &dtype_norm)
            .ok()
            .filter(|v| v.is_finite() && *v > 0.0)
    };
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;
    let mut mag_n = 0usize;
    let mut mag_mean = 0.0_f64;
    let mut mag_m2 = 0.0_f64;
    let mut max_abs = 0.0_f64;
    let mut near_zero_count = 0usize;
    let mut pos_count = 0usize;

    for i in 0..n {
        let c = candidate[i];
        let r = reference[i];
        let o = oracle.map(|x| x[i]).unwrap_or(r);
        if !c.is_finite() || !r.is_finite() || !o.is_finite() {
            return Ok(ulp_bias_nonfinite(
                dtype_norm,
                n,
                tol_ulp,
                sigma_mult,
                "non-finite value detected",
            ));
        }
        let is_near_zero = o.abs() <= near_thresh;
        if is_near_zero {
            near_zero_count += 1;
        }
        let diff = c - r;
        let b = if diff == 0.0 {
            0.0
        } else {
            let mut u = ulp_spacing(o, &dtype_norm)?;
            if let Some(f) = auto_floor {
                if u < f {
                    u = f;
                }
            }
            diff / u
        };
        if !b.is_finite() {
            return Ok(ulp_bias_nonfinite(
                dtype_norm,
                n,
                tol_ulp,
                sigma_mult,
                "ulp shift overflowed finite range",
            ));
        }
        if b > 0.0 {
            pos_count += 1;
        }
        let ab = b.abs();
        if ab > max_abs {
            max_abs = ab;
        }
        let k = (i + 1) as f64;
        let delta = b - mean;
        mean += delta / k;
        let delta2 = b - mean;
        m2 += delta * delta2;

        // Track radial (toward-zero / away-from-zero) ULP bias on non-near-zero elements so
        // IEEE-754 sign-magnitude mantissa truncation (`bits & 0xFFFE`, arXiv:2612.16993 b1-b3)
        // cannot cancel out across zero-mean symmetric positive/negative outputs.
        if !is_near_zero {
            mag_n += 1;
            let mb = if o >= 0.0 { b } else { -b };
            let mk = mag_n as f64;
            let mdelta = mb - mag_mean;
            mag_mean += mdelta / mk;
            let mdelta2 = mb - mag_mean;
            mag_m2 += mdelta * mdelta2;
        }
    }

    let var = if n > 1 { m2 / ((n - 1) as f64) } else { 0.0 };
    let std_ulp = var.sqrt();
    let se_ulp = std_ulp / (n as f64).sqrt();
    let dir_ci_upper = mean.abs() + sigma_mult * se_ulp;

    let (mag_se_ulp, mag_ci_upper) = if mag_n > 1 {
        let mvar = mag_m2 / ((mag_n - 1) as f64);
        let mse = mvar.sqrt() / (mag_n as f64).sqrt();
        (mse, mag_mean.abs() + sigma_mult * mse)
    } else {
        (0.0, 0.0)
    };

    let radial_dominant = mag_mean.abs() > mean.abs();
    let ci_upper_ulp = dir_ci_upper.max(mag_ci_upper);
    let eff_mean = if radial_dominant { mag_mean } else { mean };
    let eff_se = if radial_dominant { mag_se_ulp } else { se_ulp };
    let positive_frac = (pos_count as f64) / (n as f64);
    // Reject only when observed bias BOTH exceeds practical tolerance `tol_ulp` AND is statistically
    // distinguishable from zero-mean random reduction noise (`|mean| > sigma_mult * SE`).
    // Using `|mean| + sigma_mult * SE > tol_ulp` inverted the null hypothesis and falsely rejected
    // unbiased kernels (`mean = -0.024 ULP, SE = 0.026 ULP, 0.93 sigma`) whenever `5 * SE > tol_ulp`.
    let dir_biased = mean.abs() > tol_ulp && mean.abs() > sigma_mult * se_ulp;
    let mag_biased =
        mag_n > 1 && mag_mean.abs() > tol_ulp && mag_mean.abs() > sigma_mult * mag_se_ulp;
    let passed = !dir_biased && !mag_biased;
    let report_radial = mag_biased || (!dir_biased && radial_dominant);
    let reason = if passed {
        String::new()
    } else if report_radial {
        format!(
            "signed_ulp_bias={:.6} ULP > {tol_ulp:.6} ULP (radial_mean={mag_mean:.6}, dir_mean={mean:.6}, se={mag_se_ulp:.6}, dtype={dtype_norm}, pos_frac={positive_frac:.3})",
            mag_mean.abs()
        )
    } else {
        format!(
            "signed_ulp_bias={:.6} ULP > {tol_ulp:.6} ULP (mean={mean:.6}, se={se_ulp:.6}, dtype={dtype_norm}, pos_frac={positive_frac:.3})",
            mean.abs()
        )
    };
    Ok(SignedUlpBiasResult {
        passed,
        dtype: dtype_norm,
        n,
        mean_ulp: eff_mean,
        std_ulp,
        se_ulp: eff_se,
        ci_upper_ulp,
        tol_ulp,
        sigma_mult,
        max_abs_ulp: max_abs,
        near_zero_count,
        positive_frac,
        reason,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StratifiedUlpBiasInput {
    pub near_candidate: Vec<f64>,
    pub near_reference: Vec<f64>,
    #[serde(default)]
    pub near_oracle: Option<Vec<f64>>,
    pub near_weights: Vec<f64>,
    pub rest_candidate: Vec<f64>,
    pub rest_reference: Vec<f64>,
    #[serde(default)]
    pub rest_oracle: Option<Vec<f64>>,
    pub p_near: f64,
    #[serde(default = "default_ulp_dtype")]
    pub dtype: String,
    #[serde(default = "default_tol_ulp")]
    pub tol_ulp: f64,
    #[serde(default = "default_ulp_bias_sigma_mult")]
    pub sigma_mult: f64,
    #[serde(default)]
    pub ulp_floor: Option<f64>,
}

fn default_tol_ulp() -> f64 {
    0.05
}

/// Two-stratum near-zero importance-weighted signed ULP bias check (VeriTile Two-Gates design).
/// Every sample in both strata contributes without clipping or error-based selection.
pub fn stratified_ulp_bias_check(
    inp: &StratifiedUlpBiasInput,
) -> Result<SignedUlpBiasResult, String> {
    if !(inp.p_near.is_finite() && 0.0 < inp.p_near && inp.p_near < 1.0) {
        return Err(format!(
            "p_near must be strictly in (0, 1), got {}",
            inp.p_near
        ));
    }
    let n_near = inp.near_candidate.len();
    let n_rest = inp.rest_candidate.len();
    if n_near < 2 || n_rest < 2 {
        return Err(format!(
            "each stratum requires at least 2 samples (got near={n_near}, rest={n_rest})"
        ));
    }
    if inp.near_reference.len() != n_near || inp.near_weights.len() != n_near {
        return Err(
            "near_candidate, near_reference, and near_weights must have equal length".into(),
        );
    }
    if let Some(o) = &inp.near_oracle {
        if o.len() != n_near {
            return Err("near_oracle length must match near_candidate".into());
        }
    }
    if inp.rest_reference.len() != n_rest {
        return Err("rest_candidate and rest_reference must have equal length".into());
    }
    if let Some(o) = &inp.rest_oracle {
        if o.len() != n_rest {
            return Err("rest_oracle length must match rest_candidate".into());
        }
    }
    let _ = ulp_spacing(1.0, &inp.dtype)?;
    if !inp.tol_ulp.is_finite() || inp.tol_ulp <= 0.0 {
        return Err(format!(
            "tol_ulp must be finite and > 0, got {}",
            inp.tol_ulp
        ));
    }
    if !inp.sigma_mult.is_finite() || inp.sigma_mult < 0.0 {
        return Err(format!(
            "sigma_mult must be finite and >= 0, got {}",
            inp.sigma_mult
        ));
    }
    if let Some(f) = inp.ulp_floor {
        if !f.is_finite() || f <= 0.0 {
            return Err(format!("ulp_floor must be finite and > 0, got {f}"));
        }
    }
    for (i, &w) in inp.near_weights.iter().enumerate() {
        if !w.is_finite() || w <= 0.0 {
            return Err(format!("near_weights[{i}] must be finite and > 0, got {w}"));
        }
    }

    let dtype_norm = inp.dtype.trim().to_ascii_lowercase();
    let near_thresh = 2.0_f64.powi(-12);
    let total_n = n_near + n_rest;
    let mut max_abs = 0.0_f64;
    let mut near_zero_count = 0usize;
    let mut pos_count = 0usize;

    let mut mean_near = 0.0_f64;
    let mut m2_near = 0.0_f64;
    for i in 0..n_near {
        let c = inp.near_candidate[i];
        let r = inp.near_reference[i];
        let o = inp.near_oracle.as_deref().map(|x| x[i]).unwrap_or(r);
        if !c.is_finite() || !r.is_finite() || !o.is_finite() {
            return Ok(ulp_bias_nonfinite(
                dtype_norm,
                total_n,
                inp.tol_ulp,
                inp.sigma_mult,
                "non-finite value detected in near stratum",
            ));
        }
        if o.abs() <= near_thresh {
            near_zero_count += 1;
        }
        let diff = c - r;
        let b = if diff == 0.0 {
            0.0
        } else {
            let mut u = ulp_spacing(o, &dtype_norm)?;
            if let Some(f) = inp.ulp_floor {
                if u < f {
                    u = f;
                }
            }
            diff / u
        };
        let y = inp.near_weights[i] * b;
        if !b.is_finite() || !y.is_finite() {
            return Ok(ulp_bias_nonfinite(
                dtype_norm,
                total_n,
                inp.tol_ulp,
                inp.sigma_mult,
                "ulp shift overflowed finite range in near stratum",
            ));
        }
        if b > 0.0 {
            pos_count += 1;
        }
        if b.abs() > max_abs {
            max_abs = b.abs();
        }
        let k = (i + 1) as f64;
        let delta = y - mean_near;
        mean_near += delta / k;
        let delta2 = y - mean_near;
        m2_near += delta * delta2;
    }

    let mut mean_rest = 0.0_f64;
    let mut m2_rest = 0.0_f64;
    for i in 0..n_rest {
        let c = inp.rest_candidate[i];
        let r = inp.rest_reference[i];
        let o = inp.rest_oracle.as_deref().map(|x| x[i]).unwrap_or(r);
        if !c.is_finite() || !r.is_finite() || !o.is_finite() {
            return Ok(ulp_bias_nonfinite(
                dtype_norm,
                total_n,
                inp.tol_ulp,
                inp.sigma_mult,
                "non-finite value detected in rest stratum",
            ));
        }
        if o.abs() <= near_thresh {
            near_zero_count += 1;
        }
        let diff = c - r;
        let b = if diff == 0.0 {
            0.0
        } else {
            let mut u = ulp_spacing(o, &dtype_norm)?;
            if let Some(f) = inp.ulp_floor {
                if u < f {
                    u = f;
                }
            }
            diff / u
        };
        if !b.is_finite() {
            return Ok(ulp_bias_nonfinite(
                dtype_norm,
                total_n,
                inp.tol_ulp,
                inp.sigma_mult,
                "ulp shift overflowed finite range in rest stratum",
            ));
        }
        if b > 0.0 {
            pos_count += 1;
        }
        if b.abs() > max_abs {
            max_abs = b.abs();
        }
        let k = (i + 1) as f64;
        let delta = b - mean_rest;
        mean_rest += delta / k;
        let delta2 = b - mean_rest;
        m2_rest += delta * delta2;
    }

    let var_near = m2_near / ((n_near - 1) as f64);
    let var_rest = m2_rest / ((n_rest - 1) as f64);
    let p0 = inp.p_near;
    let p1 = 1.0 - p0;
    let mean_ulp = p0 * mean_near + p1 * mean_rest;
    let se_sq = p0 * p0 * var_near / (n_near as f64) + p1 * p1 * var_rest / (n_rest as f64);
    let se_ulp = se_sq.sqrt();
    let std_ulp = se_ulp * (total_n as f64).sqrt();
    let ci_upper_ulp = mean_ulp.abs() + inp.sigma_mult * se_ulp;
    let positive_frac = (pos_count as f64) / (total_n as f64);
    let passed = !(mean_ulp.abs() > inp.tol_ulp && mean_ulp.abs() > inp.sigma_mult * se_ulp);
    let reason = if passed {
        String::new()
    } else {
        format!(
            "signed_ulp_bias(stratified)={:.6} ULP > {:.6} ULP (mean={mean_ulp:.6}, se={se_ulp:.6}, dtype={dtype_norm}, pos_frac={positive_frac:.3})",
            mean_ulp.abs(),
            inp.tol_ulp
        )
    };
    Ok(SignedUlpBiasResult {
        passed,
        dtype: dtype_norm,
        n: total_n,
        mean_ulp,
        std_ulp,
        se_ulp,
        ci_upper_ulp,
        tol_ulp: inp.tol_ulp,
        sigma_mult: inp.sigma_mult,
        max_abs_ulp: max_abs,
        near_zero_count,
        positive_frac,
        reason,
    })
}

/// Self-test for `signed_ulp_bias_check` and `stratified_ulp_bias_check`.
pub fn selftest_ulp_bias() -> bool {
    let n = 256usize;
    let reference: Vec<f64> = (0..n).map(|i| 1.0 + (i as f64) * 0.005).collect();
    let jitter: Vec<f64> = reference
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            let u = ulp_spacing(r, "bf16").unwrap_or(1.0);
            r + if i % 2 == 0 { 0.01 * u } else { -0.01 * u }
        })
        .collect();
    let drift: Vec<f64> = reference
        .iter()
        .map(|&r| {
            let u = ulp_spacing(r, "bf16").unwrap_or(1.0);
            r + 0.2 * u
        })
        .collect();

    let ok_jitter = signed_ulp_bias_check(&jitter, &reference, None, "bf16", 0.05, 5.0, None)
        .map(|r| r.passed)
        .unwrap_or(false);
    let q_drift = quantile_error_check(&drift, &reference, 1e-2, 2e-2, 5e-2);
    let bad_drift = signed_ulp_bias_check(&drift, &reference, None, "bf16", 0.05, 5.0, None)
        .map(|r| !r.passed)
        .unwrap_or(false);

    let near_ref = vec![1e-5_f64; 32];
    let rest_ref = vec![1.0_f64; 64];
    let near_ok: Vec<f64> = near_ref
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            r + if i % 2 == 0 { 0.01 } else { -0.01 } * ulp_spacing(r, "fp32").unwrap_or(1.0)
        })
        .collect();
    let rest_ok: Vec<f64> = rest_ref
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            r + if i % 2 == 0 { 0.01 } else { -0.01 } * ulp_spacing(r, "fp32").unwrap_or(1.0)
        })
        .collect();
    let near_bad: Vec<f64> = near_ref
        .iter()
        .map(|&r| r + 5.0 * ulp_spacing(r, "fp32").unwrap_or(1.0))
        .collect();

    let strat_ok = stratified_ulp_bias_check(&StratifiedUlpBiasInput {
        near_candidate: near_ok,
        near_reference: near_ref.clone(),
        near_oracle: None,
        near_weights: vec![1.0; 32],
        rest_candidate: rest_ok.clone(),
        rest_reference: rest_ref.clone(),
        rest_oracle: None,
        p_near: 0.05,
        dtype: "fp32".into(),
        tol_ulp: 0.05,
        sigma_mult: 5.0,
        ulp_floor: None,
    })
    .map(|r| r.passed)
    .unwrap_or(false);

    let strat_bad = stratified_ulp_bias_check(&StratifiedUlpBiasInput {
        near_candidate: near_bad,
        near_reference: near_ref,
        near_oracle: None,
        near_weights: vec![1.0; 32],
        rest_candidate: rest_ok,
        rest_reference: rest_ref,
        rest_oracle: None,
        p_near: 0.05,
        dtype: "fp32".into(),
        tol_ulp: 0.05,
        sigma_mult: 5.0,
        ulp_floor: None,
    })
    .map(|r| !r.passed)
    .unwrap_or(false);

    ok_jitter && q_drift.passed && bad_drift && strat_ok && strat_bad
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
    #[serde(default)]
    pub max_signed_ulp_bias: Option<f64>,
    #[serde(default = "default_ulp_bias_sigma_mult")]
    pub ulp_bias_sigma_mult: f64,
    #[serde(default = "default_ulp_dtype")]
    pub ulp_dtype: String,
    #[serde(default)]
    pub ulp_bias_floor: Option<f64>,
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
fn default_ulp_bias_sigma_mult() -> f64 {
    5.0
}
fn default_ulp_dtype() -> String {
    "fp32".into()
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
            max_signed_ulp_bias: None,
            ulp_bias_sigma_mult: default_ulp_bias_sigma_mult(),
            ulp_dtype: default_ulp_dtype(),
            ulp_bias_floor: None,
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
    #[serde(default)]
    pub control_output: Option<Vec<f64>>,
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

struct EvalRefCtx<'a> {
    expected: &'a [f64],
    ref_probs: Option<&'a [f64]>,
    control_max_err: Option<f64>,
    control_output: Option<&'a [f64]>,
    cfg: &'a OracleGateConfig,
}

fn eval_single_output(
    output: &[f64],
    mutated_input: bool,
    cand_probs: Option<&[f64]>,
    ctx: &EvalRefCtx<'_>,
) -> (bool, Vec<String>) {
    let expected = ctx.expected;
    let ref_probs = ctx.ref_probs;
    let control_max_err = ctx.control_max_err;
    let control_output = ctx.control_output;
    let cfg = ctx.cfg;
    let mut reasons = Vec::new();
    if mutated_input {
        reasons.push("input buffer mutated".into());
    }
    let qr = quantile_error_check(
        output,
        expected,
        cfg.median_atol,
        cfg.p99_atol,
        cfg.max_atol,
    );
    if !qr.passed {
        reasons.push(format!("quantile: {}", qr.reason));
    }
    if let (Some(max_ratio), Some(ctrl_e)) = (cfg.max_error_ratio, control_max_err) {
        if max_ratio.is_finite()
            && max_ratio > 0.0
            && ctrl_e.is_finite()
            && ctrl_e >= 0.0
            && qr.max_err.is_finite()
        {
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
    if let Some(tol_ulp) = cfg.max_signed_ulp_bias {
        if tol_ulp.is_finite() && tol_ulp > 0.0 {
            let res = if let Some(ctrl) = control_output.filter(|c| c.len() == output.len()) {
                signed_ulp_bias_check(
                    output,
                    ctrl,
                    Some(expected),
                    &cfg.ulp_dtype,
                    tol_ulp,
                    cfg.ulp_bias_sigma_mult,
                    cfg.ulp_bias_floor,
                )
            } else {
                signed_ulp_bias_check(
                    output,
                    expected,
                    None,
                    &cfg.ulp_dtype,
                    tol_ulp,
                    cfg.ulp_bias_sigma_mult,
                    cfg.ulp_bias_floor,
                )
            };
            match res {
                Ok(ur) if !ur.passed => reasons.push(ur.reason),
                Ok(_) => {}
                Err(e) => reasons.push(format!("signed_ulp_bias error: {e}")),
            }
        }
    }
    let cr = cosine_and_scale_check(output, expected, cfg.min_cosine, cfg.max_norm_ratio_err);
    if !cr.passed {
        reasons.push(format!("cosine_scale: {}", cr.reason));
    }
    if let (Some(max_kl), Some(rp)) = (cfg.max_kl, ref_probs) {
        if let Some(cp) = cand_probs {
            match kl_divergence(rp, cp, 1e-12) {
                Ok(kl) if kl <= max_kl => {}
                Ok(kl) => reasons.push(format!("kl={kl:.6} > {max_kl:.6}")),
                Err(e) => reasons.push(format!("kl error: {e}")),
            }
        } else {
            reasons.push("kl: missing candidate probabilities".into());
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
    let (reference_valid, _) = eval_single_output(
        expected,
        false,
        ref_probs,
        &EvalRefCtx {
            expected,
            ref_probs,
            control_max_err: None,
            control_output: None,
            cfg,
        },
    );
    let mut results = Vec::with_capacity(variants.len());
    let mut legal_passed = 0;
    let mut legal_total = 0;
    let mut illegal_killed = 0;
    let mut illegal_total = 0;

    for v in variants {
        let (accepted, reasons) = eval_single_output(
            &v.output,
            v.mutated_input,
            v.probs.as_deref(),
            &EvalRefCtx {
                expected,
                ref_probs,
                control_max_err: v.control_max_err,
                control_output: v.control_output.as_deref(),
                cfg,
            },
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
    let expected: Vec<f64> = (0..100)
        .map(|i| ((i as f64) * 0.13).sin() * 2.0 + 0.5)
        .collect();
    let cfg = OracleGateConfig {
        median_atol: 1e-3,
        p99_atol: 1e-2,
        max_atol: 5e-2,
        min_cosine: 0.999,
        max_norm_ratio_err: 1e-2,
        max_kl: None,
        max_error_ratio: None,
        error_ratio_floor: 1e-6,
        ..Default::default()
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
            control_output: None,
        },
        ZooVariant {
            name: "small_localized_flip".into(),
            legal: true,
            output: localized_flip,
            mutated_input: false,
            probs: None,
            control_max_err: None,
            control_output: None,
        },
        ZooVariant {
            name: "zero_output".into(),
            legal: false,
            output: zero_output,
            mutated_input: false,
            probs: None,
            control_max_err: None,
            control_output: None,
        },
        ZooVariant {
            name: "nan_partial_write".into(),
            legal: false,
            output: nan_partial,
            mutated_input: false,
            probs: None,
            control_max_err: None,
            control_output: None,
        },
        ZooVariant {
            name: "scale_2x_cosine_trap".into(),
            legal: false,
            output: scale_2x,
            mutated_input: false,
            probs: None,
            control_max_err: None,
            control_output: None,
        },
        ZooVariant {
            name: "systematic_precision_drop".into(),
            legal: false,
            output: precision_drop,
            mutated_input: false,
            probs: None,
            control_max_err: None,
            control_output: None,
        },
        ZooVariant {
            name: "mutate_input".into(),
            legal: false,
            output: expected.clone(),
            mutated_input: true,
            probs: None,
            control_max_err: None,
            control_output: None,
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

    let split_half_f = 0.5 * split_kv_overhead_f;
    let (read_hbm_f, write_hbm_f) = match op.as_str() {
        // MLA shares one compressed KV latent vector per token across all query heads.
        "flash_mla" => (
            q_bytes + mla_kv_bytes + split_half_f,
            o_bytes + split_half_f,
        ),
        "flash_attn" => (
            q_bytes + (b * hkv * eff_kv * (dqk + dv) * kv_db) + split_half_f,
            o_bytes + split_half_f,
        ),
        // Sparse attention additionally reads 4-byte token indices per (batch, seq_q, eff_kv)
        // and optionally applies irregular paged/block KV gather amplification.
        "sparse_attn" => (
            q_bytes
                + (b * hkv * eff_kv * (dqk + dv) * kv_db * gather_amp)
                + (4.0 * b * sq * eff_kv)
                + split_half_f,
            o_bytes + split_half_f,
        ),
        _ => unreachable!(),
    };
    let min_hbm_f = read_hbm_f + write_hbm_f;
    let min_hbm_bytes = min_hbm_f.round().max(1.0) as u64;

    let base_hbm_no_split = (min_hbm_f - split_kv_overhead_f).max(1.0);
    let wave_efficiency = arch.num_cus.filter(|&c| c > 0).map(|cus| {
        let grid = spec.grid_ctas.filter(|&g| g > 0).unwrap_or_else(|| {
            (spec
                .batch
                .saturating_mul(spec.num_heads_kv)
                .saturating_mul(splits))
            .max(1)
        });
        let slots = cus.saturating_mul(spec.resident_ctas_per_cu.unwrap_or(1).max(1));
        let waves = (grid as f64 / slots as f64).ceil().max(1.0);
        (grid as f64) / (waves * slots as f64)
    });
    let suggested_num_splits =
        if let (Some(cus), Some(we)) = (arch.num_cus.filter(|&c| c > 0), wave_efficiency) {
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

    let read_bw_opt = arch
        .pure_read_bandwidth_gbps
        .filter(|v| v.is_finite() && *v > 0.0);
    let write_bw_opt = arch
        .pure_write_bandwidth_gbps
        .filter(|v| v.is_finite() && *v > 0.0);
    let (byte_floor, roofline) = if read_bw_opt.is_some() || write_bw_opt.is_some() {
        let r_bw = read_bw_opt.unwrap_or(bw);
        let w_bw = write_bw_opt.unwrap_or(bw);
        let r_u64 = read_hbm_f.round().max(0.0) as u64;
        let w_u64 = min_hbm_bytes.saturating_sub(r_u64);
        (
            directional_byte_floor_check(
                spec.measured_us,
                r_u64,
                w_u64,
                r_bw,
                w_bw,
                launch_us,
                tol,
            )?,
            directional_roofline_check(
                spec.measured_us,
                flops,
                read_hbm_f,
                write_hbm_f,
                peak,
                r_bw,
                w_bw,
                launch_us,
            )?,
        )
    } else {
        (
            byte_floor_check(spec.measured_us, min_hbm_bytes, bw, launch_us, tol)?,
            roofline_check(
                spec.measured_us,
                flops,
                min_hbm_bytes as f64,
                peak,
                bw,
                launch_us,
            )?,
        )
    };
    let headroom_us = (spec.measured_us - roofline.ideal_us).max(0.0);
    let headroom_pct = 100.0 * headroom_us / spec.measured_us;

    let regime =
        if launch_us > 0.0 && launch_us >= roofline.compute_us.max(roofline.memory_us) * 0.8 {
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
        // num_kv_heads = 1 is implicit in MLA latent cache overhead.
        let expected_split_oh = 2 * 8 * 8 * 4 * (512 * 4 + 4);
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
            ..Default::default()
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
                control_output: None,
            },
            ZooVariant {
                name: "mild_1_5x".into(),
                legal: true,
                output: ok_var,
                mutated_input: false,
                probs: None,
                control_max_err: Some(1e-4),
                control_output: None,
            },
            ZooVariant {
                name: "zero_ctrl_floor".into(),
                legal: true,
                output: tiny_var,
                mutated_input: false,
                probs: None,
                control_max_err: Some(0.0),
                control_output: None,
            },
        ];
        let res = run_variant_zoo_audit(&expected, None, &variants, &cfg);
        assert!(res.passed, "expected error_ratio audit to pass: {res:?}");
        assert!(!res.variants[0].accepted);
        assert!(res.variants[0]
            .reasons
            .iter()
            .any(|r| r.contains("error_ratio=")));
        assert!(res.variants[1].accepted);
        assert!(res.variants[2].accepted);
    }

    #[test]
    fn test_ulp_spacing_all_dtypes() {
        assert!((ulp_spacing(1.0, "fp32").unwrap() - 2.0_f64.powi(-23)).abs() < 1e-18);
        assert!((ulp_spacing(1.0, "bf16").unwrap() - 2.0_f64.powi(-7)).abs() < 1e-18);
        assert!((ulp_spacing(1.0, "fp16").unwrap() - 2.0_f64.powi(-10)).abs() < 1e-18);
        assert!((ulp_spacing(1.0, "fp64").unwrap() - 2.0_f64.powi(-52)).abs() < 1e-30);
        assert!((ulp_spacing(0.0, "fp32").unwrap() - 2.0_f64.powi(-149)).abs() < 1e-50);
        assert!((ulp_spacing(0.0, "bf16").unwrap() - 2.0_f64.powi(-133)).abs() < 1e-45);
        assert!((ulp_spacing(0.0, "fp16").unwrap() - 2.0_f64.powi(-24)).abs() < 1e-18);
        assert_eq!(ulp_spacing(0.0, "fp64").unwrap(), f64::from_bits(1));
        assert!(ulp_spacing(2.0, "bf16").unwrap() == 2.0_f64.powi(-6));
        assert!(ulp_spacing(-0.5, "fp16").unwrap() == 2.0_f64.powi(-11));
        assert!(ulp_spacing(f64::NAN, "fp32").is_err());
        assert!(ulp_spacing(1.0, "fp8").is_err());
    }

    #[test]
    fn test_signed_ulp_bias_gate() {
        assert!(selftest_ulp_bias(), "ulp bias selftest failed");
        let n = 256;
        let reference: Vec<f64> = (0..n).map(|i| 1.0 + (i as f64) * 0.004).collect();
        let drift: Vec<f64> = reference
            .iter()
            .map(|&r| r + 0.15 * ulp_spacing(r, "bf16").unwrap())
            .collect();
        let res = signed_ulp_bias_check(&drift, &reference, None, "bf16", 0.05, 5.0, None).unwrap();
        assert!(!res.passed);
        assert!((res.mean_ulp - 0.15).abs() < 1e-9);
        assert!((res.positive_frac - 1.0).abs() < 1e-9);
        assert!(res.reason.contains("signed_ulp_bias="));

        // Zero-mean alternating jitter passes.
        let jitter: Vec<f64> = reference
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                let u = ulp_spacing(r, "bf16").unwrap();
                r + if i % 2 == 0 { 0.01 * u } else { -0.01 * u }
            })
            .collect();
        let ok = signed_ulp_bias_check(&jitter, &reference, None, "bf16", 0.05, 5.0, None).unwrap();
        assert!(ok.passed, "expected jitter to pass: {ok:?}");
        assert!(ok.mean_ulp.abs() < 1e-9);
    }

    #[test]
    fn test_stratified_ulp_bias() {
        let near_ref = vec![1e-5_f64; 100];
        let rest_ref = vec![1.0_f64; 100];
        let p_near = 0.2;
        let w = 1.5;
        let near_cand: Vec<f64> = near_ref
            .iter()
            .map(|&r| r + 0.1 * ulp_spacing(r, "fp32").unwrap())
            .collect();
        let rest_cand: Vec<f64> = rest_ref
            .iter()
            .map(|&r| r + 0.02 * ulp_spacing(r, "fp32").unwrap())
            .collect();
        let res = stratified_ulp_bias_check(&StratifiedUlpBiasInput {
            near_candidate: near_cand,
            near_reference: near_ref,
            near_oracle: None,
            near_weights: vec![w; 100],
            rest_candidate: rest_cand,
            rest_reference: rest_ref,
            rest_oracle: None,
            p_near,
            dtype: "fp32".into(),
            tol_ulp: 0.05,
            sigma_mult: 5.0,
            ulp_floor: None,
        })
        .unwrap();
        let expected_mean = p_near * (w * 0.1) + (1.0 - p_near) * 0.02;
        assert!((res.mean_ulp - expected_mean).abs() < 1e-9);
        assert!(res.near_zero_count == 100);
        assert!(res.passed);
    }

    #[test]
    fn test_zoo_audit_with_signed_ulp_bias_and_control_output() {
        let n = 128;
        let expected: Vec<f64> = (0..n).map(|i| 1.0 + (i as f64) * 0.008).collect();
        let ctrl: Vec<f64> = expected.clone();
        let drifted: Vec<f64> = expected.iter().map(|&e| e + 0.002).collect();
        let cfg = OracleGateConfig {
            median_atol: 1e-2,
            p99_atol: 2e-2,
            max_atol: 5e-2,
            min_cosine: 0.999,
            max_norm_ratio_err: 1e-2,
            max_signed_ulp_bias: Some(0.05),
            ulp_bias_sigma_mult: 5.0,
            ulp_dtype: "bf16".into(),
            ..Default::default()
        };
        let variants = vec![
            ZooVariant {
                name: "drifted_vs_ctrl".into(),
                legal: false,
                output: drifted,
                mutated_input: false,
                probs: None,
                control_max_err: None,
                control_output: Some(ctrl.clone()),
            },
            ZooVariant {
                name: "matches_ctrl".into(),
                legal: true,
                output: ctrl.clone(),
                mutated_input: false,
                probs: None,
                control_max_err: None,
                control_output: Some(ctrl),
            },
        ];
        let res = run_variant_zoo_audit(&expected, None, &variants, &cfg);
        assert!(
            res.passed,
            "expected signed ulp bias zoo audit to pass: {res:?}"
        );
        assert!(!res.variants[0].accepted);
        assert!(res.variants[0]
            .reasons
            .iter()
            .any(|r| r.contains("signed_ulp_bias=")));
        assert!(res.variants[1].accepted);
    }

    #[test]
    fn test_round2_max_kl_fails_closed_when_cand_probs_missing() {
        let expected = vec![0.5, 0.5];
        let cfg = OracleGateConfig {
            max_kl: Some(0.01),
            ..Default::default()
        };
        let variants = vec![ZooVariant {
            name: "missing_probs".into(),
            legal: true,
            output: expected.clone(),
            mutated_input: false,
            probs: None,
            control_max_err: None,
            control_output: None,
        }];
        let res = run_variant_zoo_audit(&expected, Some(&[0.5, 0.5]), &variants, &cfg);
        assert!(
            !res.variants[0].accepted,
            "max_kl must fail closed when candidate probs are missing"
        );
        assert!(res.variants[0]
            .reasons
            .iter()
            .any(|r| r.contains("missing candidate probabilities")));
    }

    #[test]
    fn test_signed_ulp_bias_catches_symmetric_bf16_mantissa_lsb_truncation() {
        // Reproduce arXiv:2612.16993 b1-b3 on a zero-mean symmetric (+/-) bf16 tensor:
        // clearing 1 bf16 mantissa bit (`bits & 0xFFFE`) shrinks positive values by 1 ULP
        // and raises negative values by +1 ULP (toward zero), cancelling directional mean
        // while staying well inside elementwise tolerances.
        fn f32_to_bf16_bits(v: f32) -> u16 {
            let bits = v.to_bits();
            let lsb = (bits >> 16) & 1;
            ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
        }
        fn bf16_bits_to_f64(b: u16) -> f64 {
            f32::from_bits((b as u32) << 16) as f64
        }

        let n = 2048usize;
        let mut ctrl = Vec::with_capacity(n);
        let mut trunc_b3 = Vec::with_capacity(n);
        let mut sym_jitter = Vec::with_capacity(n);
        let mut rng = 0x20261223u32;
        for i in 0..n {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let mag = 0.25_f32 + ((rng & 0xffff) as f32 / 65535.0_f32) * 1.75_f32;
            let signed = if i % 2 == 0 { mag } else { -mag };
            let b_ref = f32_to_bf16_bits(signed);
            let r = bf16_bits_to_f64(b_ref);
            ctrl.push(r);
            // b3: clear 1 bf16 mantissa bit (`& 0xFFFE`), shrinking magnitude toward 0 on ~50% of elements.
            trunc_b3.push(bf16_bits_to_f64(b_ref & 0xfffe));
            // Legitimate reduction-order rounding noise: unbiased +/- 1 ULP on ~25% of elements.
            let step: i16 = match (rng >> 16) & 3 {
                0 => 1,
                1 => -1,
                _ => 0,
            };
            let b_jit = (b_ref as i32 + step as i32) as u16;
            sym_jitter.push(bf16_bits_to_f64(b_jit));
        }

        // Elementwise quantile & cosine checks miss b3 completely (paper Table 4: 0/35 rejected).
        let q = quantile_error_check(&trunc_b3, &ctrl, 5e-3, 2e-2, 6e-2);
        let cs = cosine_and_scale_check(&trunc_b3, &ctrl, 0.999, 1e-2);
        assert!(
            q.passed && cs.passed,
            "elementwise checks should miss 1-bit bf16 truncation: q={q:?} cs={cs:?}"
        );

        // Radial-aware signed_ulp_bias_check catches b3 decisively at 0.15 ULP while accepting symmetric jitter.
        let bad = signed_ulp_bias_check(&trunc_b3, &ctrl, None, "bf16", 0.15, 5.0, None).unwrap();
        assert!(
            !bad.passed && bad.reason.contains("signed_ulp_bias="),
            "expected 1-bit bf16 mantissa truncation to fail signed_ulp_bias: {bad:?}"
        );

        let good =
            signed_ulp_bias_check(&sym_jitter, &ctrl, None, "bf16", 0.15, 5.0, None).unwrap();
        assert!(
            good.passed,
            "expected unbiased +/-1 ULP reduction jitter to pass: {good:?}"
        );

        // Regression test from real DeepSeek FlashMLA (mla-r2-s0006, 73.81x):
        // 99.8% bit-identical zero-crossing outputs with 1 near-zero split-KV FP32 summation residue (~1e-6)
        // and unbiased +/-1 ULP jitter (`|mean| < 0.03 ULP, |mean| < 1 * SE`) MUST pass rather than failing
        // on inverted upper-CI `|mean| + 5 * SE > 0.15` or unfloored 1e-6 near-zero ULP division.
        let mut attn_ctrl: Vec<f64> = (0..4096)
            .map(|i| ((i as f64 - 2048.0) / 2048.0) * 0.25)
            .collect();
        attn_ctrl[2048] = 1.0e-6;
        let mut attn_cand = attn_ctrl.clone();
        attn_cand[2048] -= 1.2e-6; // normal FP32 parallel reduction rounding near zero
        for idx in (32..4096).step_by(256) {
            let u = ulp_spacing(attn_ctrl[idx], "bf16").unwrap();
            attn_cand[idx] += if (idx / 256) % 2 == 0 { u } else { -u };
        }
        let mla_ok =
            signed_ulp_bias_check(&attn_cand, &attn_ctrl, None, "bf16", 0.15, 5.0, None).unwrap();
        assert!(
            mla_ok.passed,
            "zero-crossing FlashMLA output with 1e-6 near-zero FP32 reduction residue must pass: {mla_ok:?}"
        );
    }

    #[test]
    fn fp8_ulp_spacing_matches_e4m3_and_e5m2_formats() {
        assert_eq!(ulp_spacing(416.0, "fp8_e4m3fn").unwrap(), 32.0);
        assert_eq!(ulp_spacing(1.0, "fp8_e4m3fn").unwrap(), 0.125);
        assert_eq!(ulp_spacing(0.0, "fp8_e4m3fn").unwrap(), 2.0_f64.powi(-9));
        assert_eq!(ulp_spacing(224.0, "fp8_e4m3fnuz").unwrap(), 16.0);
        assert_eq!(ulp_spacing(0.0, "fp8_e4m3fnuz").unwrap(), 2.0_f64.powi(-10));
        assert_eq!(ulp_spacing(1.0, "fp8_e5m2").unwrap(), 0.25);
        assert_eq!(ulp_spacing(0.0, "fp8_e5m2").unwrap(), 2.0_f64.powi(-16));
    }

    #[test]
    fn directional_floor_exempts_zero_traffic_direction_bandwidth() {
        // Pure read with write_bandwidth_gbps == 0 succeeds and uses read_bandwidth_gbps only.
        let bf = directional_byte_floor_check(1120.0, 1 << 30, 0, 1018.0, 0.0, 5.0, 0.05).unwrap();
        assert!(
            !bf.suspicious,
            "pure read within read BW should pass: {bf:?}"
        );
        // Pure read with read_bandwidth_gbps == 0 still errors.
        assert!(directional_byte_floor_check(1120.0, 1 << 30, 0, 0.0, 800.0, 5.0, 0.05).is_err());
        // Directional roofline also exempts write BW when write_bytes == 0.
        let rf = directional_roofline_check(
            1120.0,
            1e6,
            (1u64 << 30) as f64,
            0.0,
            1e5,
            1018.0,
            0.0,
            5.0,
        )
        .unwrap();
        assert!(!rf.suspicious, "pure read roofline should pass: {rf:?}");
    }
}
