//! Deterministic physical bottleneck analysis, 3-limit occupancy model,
//! single-wave criterion, coverage self-reporting, and profiler trap guards.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::oracle::{byte_floor_check, roofline_check, ByteFloorResult, RooflineResult};
use crate::PROFILE_SCHEMA;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ArchSpec {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub num_cus: Option<u64>,
    #[serde(default)]
    pub warp_size: Option<u64>,
    #[serde(default)]
    pub max_threads_per_cu: Option<u64>,
    #[serde(default)]
    pub max_regs_per_cu: Option<u64>,
    #[serde(default)]
    pub max_shared_mem_per_cu_bytes: Option<u64>,
    #[serde(default)]
    pub max_shared_mem_per_workgroup_bytes: Option<u64>,
    #[serde(default)]
    pub reg_alloc_granularity: Option<u64>,
    #[serde(default)]
    pub max_blocks_per_cu: Option<u64>,
    #[serde(default)]
    pub peak_gflops: Option<f64>,
    #[serde(default)]
    pub copy_bandwidth_gbps: Option<f64>,
    #[serde(default)]
    pub launch_floor_us: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StallSample {
    pub reason: String,
    pub pct: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProfileKernelInput {
    pub name: String,
    #[serde(default)]
    pub device_time_us: Option<f64>,
    #[serde(default)]
    pub calls: Option<u64>,
    #[serde(default)]
    pub grid_ctas: Option<u64>,
    #[serde(default)]
    pub threads_per_block: Option<u64>,
    #[serde(default)]
    pub registers_per_thread: Option<u64>,
    #[serde(default)]
    pub shared_mem_bytes: Option<u64>,
    #[serde(default)]
    pub dram_bytes: Option<f64>,
    #[serde(default)]
    pub flops: Option<f64>,
    #[serde(default)]
    pub compute_pct: Option<f64>,
    #[serde(default)]
    pub memory_pct: Option<f64>,
    #[serde(default)]
    pub l2_hit_pct: Option<f64>,
    #[serde(default)]
    pub wave_life_cycles: Option<f64>,
    #[serde(default)]
    pub total_cycles: Option<f64>,
    #[serde(default)]
    pub stall_top: Vec<StallSample>,
    #[serde(default)]
    pub raw_metrics: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProfileAnalyzeRequest {
    pub backend: String,
    #[serde(default)]
    pub kernels: Vec<ProfileKernelInput>,
    #[serde(default)]
    pub arch_spec: Option<ArchSpec>,
    #[serde(default)]
    pub collector_missing_dimensions: Vec<String>,
    #[serde(default)]
    pub collector_warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OccupancyAnalysis {
    pub thread_limit_ctas: Option<u64>,
    pub register_limit_ctas: Option<u64>,
    pub shared_mem_limit_ctas: Option<u64>,
    pub block_limit_ctas: Option<u64>,
    pub resident_ctas_per_cu: Option<u64>,
    pub resident_threads_per_cu: Option<u64>,
    pub occupancy_pct: Option<f64>,
    pub limiting_factor: String,
    pub waves: Option<f64>,
    pub single_wave: Option<bool>,
    pub is_upper_bound: bool,
    pub coverage: String, // complete | partial_upper_bound | insufficient
    pub missing_dimensions: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelDiagnosis {
    pub name: String,
    pub device_time_us: Option<f64>,
    pub bottleneck: String,
    pub occupancy: OccupancyAnalysis,
    pub byte_floor: Option<ByteFloorResult>,
    pub roofline: Option<RooflineResult>,
    pub recommended_levers: Vec<String>,
    pub anti_patterns: Vec<String>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoverageSummary {
    pub overall: String, // complete | partial_upper_bound | insufficient
    pub missing_dimensions: Vec<String>,
    pub kernels_analyzed: usize,
    pub kernels_with_full_occupancy: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileAnalysisReport {
    pub schema: String,
    pub backend: String,
    pub arch_name: Option<String>,
    pub coverage: CoverageSummary,
    pub warnings: Vec<String>,
    pub kernels: Vec<KernelDiagnosis>,
}

fn is_fixed_window_metric_key(k: &str) -> bool {
    let low = k.to_ascii_lowercase();
    let norm: String = low
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    norm.contains("total_cycles")
        || norm.contains("ap_busy_duty")
        || norm.contains("mte_duty_ratio")
        || norm.contains("issue_efficiency")
}

fn analyze_occupancy(
    k: &ProfileKernelInput,
    arch: &ArchSpec,
    collector_missing: &[String],
) -> OccupancyAnalysis {
    let mut missing: BTreeSet<String> = collector_missing.iter().cloned().collect();

    let threads = k.threads_per_block.filter(|&v| v > 0);
    if threads.is_none() {
        missing.insert("threads_per_block".into());
    }

    let thread_limit = match (arch.max_threads_per_cu.filter(|&v| v > 0), threads) {
        (Some(max_t), Some(t)) => Some(max_t / t),
        (None, _) => {
            missing.insert("arch.max_threads_per_cu".into());
            None
        }
        _ => None,
    };

    let reg_limit = match (
        arch.max_regs_per_cu.filter(|&v| v > 0),
        threads,
        k.registers_per_thread.filter(|&v| v > 0),
    ) {
        (Some(max_r), Some(t), Some(r)) => {
            let alloc_r = match arch.reg_alloc_granularity {
                Some(g) if g > 1 => r.div_ceil(g).saturating_mul(g),
                _ => r,
            };
            Some(max_r / (t.saturating_mul(alloc_r)))
        }
        (None, _, _) => {
            missing.insert("arch.max_regs_per_cu".into());
            None
        }
        (_, _, None) => {
            missing.insert("registers_per_thread".into());
            None
        }
        _ => None,
    };

    let shared_limit = match (arch.max_shared_mem_per_cu_bytes.filter(|&v| v > 0), k.shared_mem_bytes) {
        (Some(_), Some(s))
            if arch
                .max_shared_mem_per_workgroup_bytes
                .filter(|&cap| cap > 0)
                .map(|cap| s > cap)
                .unwrap_or(false) =>
        {
            Some(0)
        }
        (Some(max_s), Some(s)) if s > 0 => Some(max_s / s),
        (Some(_), Some(0)) => arch.max_blocks_per_cu.filter(|&v| v > 0).or(thread_limit),
        (None, _) => {
            missing.insert("arch.max_shared_mem_per_cu_bytes".into());
            None
        }
        (_, None) => {
            missing.insert("shared_mem_bytes".into());
            None
        }
        _ => None,
    };

    let block_limit = arch.max_blocks_per_cu.filter(|&v| v > 0);

    let mut candidates: Vec<(&'static str, u64)> = Vec::new();
    if let Some(v) = thread_limit {
        candidates.push(("threads", v));
    }
    if let Some(v) = reg_limit {
        candidates.push(("registers", v));
    }
    // Only treat shared_mem as a potential limiting factor when shared_mem_bytes > 0.
    if k.shared_mem_bytes.unwrap_or(0) > 0 {
        if let Some(v) = shared_limit {
            candidates.push(("shared_mem", v));
        }
    }
    if let Some(v) = block_limit {
        candidates.push(("max_blocks", v));
    }

    let core_limits_count = [thread_limit, reg_limit, shared_limit]
        .iter()
        .filter(|x| x.is_some())
        .count();

    let (resident_ctas, limiting_factor) = if candidates.is_empty() {
        (None, "unknown".to_string())
    } else {
        let min_val = candidates.iter().map(|(_, v)| *v).min().unwrap();
        let names: Vec<&str> = candidates
            .iter()
            .filter(|(_, v)| *v == min_val)
            .map(|(n, _)| *n)
            .collect();
        (Some(min_val), names.join("+"))
    };

    let resident_threads = match (resident_ctas, threads) {
        (Some(c), Some(t)) => Some(c.saturating_mul(t)),
        _ => None,
    };

    let occupancy_pct = match (resident_threads, arch.max_threads_per_cu.filter(|&v| v > 0)) {
        (Some(rt), Some(mt)) => Some(100.0 * (rt as f64) / (mt as f64)),
        _ => None,
    };

    let waves = match (k.grid_ctas.filter(|&v| v > 0), resident_ctas, arch.num_cus.filter(|&v| v > 0)) {
        (Some(g), Some(rc), Some(cus)) if rc > 0 => Some((g as f64) / ((rc * cus) as f64)),
        _ => {
            if k.grid_ctas.filter(|&v| v > 0).is_none() {
                missing.insert("grid_ctas".into());
            }
            if arch.num_cus.filter(|&v| v > 0).is_none() {
                missing.insert("arch.num_cus".into());
            }
            None
        }
    };

    let single_wave = waves.map(|w| w <= 1.0);
    let is_upper_bound = core_limits_count < 3;
    let coverage = if core_limits_count == 3 {
        "complete".to_string()
    } else if core_limits_count > 0 {
        "partial_upper_bound".to_string()
    } else {
        "insufficient".to_string()
    };

    OccupancyAnalysis {
        thread_limit_ctas: thread_limit,
        register_limit_ctas: reg_limit,
        shared_mem_limit_ctas: shared_limit,
        block_limit_ctas: block_limit,
        resident_ctas_per_cu: resident_ctas,
        resident_threads_per_cu: resident_threads,
        occupancy_pct,
        limiting_factor,
        waves,
        single_wave,
        is_upper_bound,
        coverage,
        missing_dimensions: missing.into_iter().collect(),
    }
}

fn classify_bottleneck(
    k: &ProfileKernelInput,
    occ: &OccupancyAnalysis,
    roof: Option<&RooflineResult>,
) -> (String, Vec<String>, Vec<String>) {
    let mut levers: Vec<String> = Vec::new();
    let mut anti: Vec<String> = Vec::new();

    let comp = k.compute_pct.unwrap_or(0.0);
    let mem = k.memory_pct.unwrap_or(0.0);
    let has_util = k.compute_pct.is_some() || k.memory_pct.is_some();

    let bound = if occ.single_wave == Some(true) {
        levers.push("Shorten per-CTA critical dependency chain (prefetch, instruction scheduling, reduce serial steps)".into());
        levers.push("Consider grid shape experiments separately (direction is kernel-specific)".into());
        anti.push("Avoid adding CTAs or split-K/stream-K (grid already fits in a single wave)".into());
        anti.push("Avoid reducing registers solely to boost residency while single_wave is true".into());
        "single_wave_chain_bound"
    } else if let Some(dur) = k.device_time_us {
        if dur <= 10.0 && has_util && comp < 50.0 && mem < 50.0 {
            levers.push("Reduce kernel launches / fuse adjacent tiny kernels or test launch grid shape".into());
            anti.push("Avoid micro vector-op rewrites (recip/select removal is typically neutral on launch-bound kernels)".into());
            "launch_latency_bound"
        } else if k.memory_pct.is_some() && mem >= 60.0 && mem >= comp + 10.0 {
            levers.push("Increase vectorized/coalesced load width, tile reuse across adjacent tokens, or reduce redundant global reads".into());
            anti.push("Avoid aggressive compute micro-optimizations before reducing DRAM traffic".into());
            "memory_bandwidth_bound"
        } else if k.compute_pct.is_some() && comp >= 60.0 && comp >= mem + 10.0 {
            levers.push("Reduce vector/special-function instructions (e.g., per-group reciprocal instead of per-element divide, drop redundant selects)".into());
            anti.push("Avoid adding serial dependency chains or extra fragments that stall pipelines".into());
            "compute_mte_bound"
        } else if occ.limiting_factor.contains("shared_mem") && occ.occupancy_pct.map(|p| p < 35.0).unwrap_or(false) {
            levers.push("Raise threads_per_block (keeping shared_mem fixed doubles resident threads per CU; always verify register delta and compile-screen first)".into());
            anti.push("Do not evaluate residency by CTA count alone; track resident_threads_per_cu".into());
            "shared_mem_occupancy_bound"
        } else if occ.limiting_factor.contains("registers") && occ.occupancy_pct.map(|p| p < 35.0).unwrap_or(false) {
            levers.push("Trim live register lifetimes in source or test higher threads_per_block (compile-screen both sides and re-measure regs)".into());
            anti.push("Avoid hard register caps that spill into private/local memory unless measured end-to-end".into());
            "register_occupancy_bound"
        } else if let Some(r) = roof {
            if r.bound == "memory" {
                levers.push("Reduce global memory traffic / improve L2 hit rate and coalescing".into());
                "memory_bandwidth_bound"
            } else if r.bound == "compute" {
                levers.push("Reduce compute/vector instructions on the critical path".into());
                "compute_mte_bound"
            } else {
                "balanced_or_latency_bound"
            }
        } else if !has_util && occ.coverage == "insufficient" {
            "unknown_insufficient_metrics"
        } else {
            "balanced_or_latency_bound"
        }
    } else if !has_util && occ.coverage == "insufficient" {
        "unknown_insufficient_metrics"
    } else if k.memory_pct.is_some() && mem >= 60.0 && mem >= comp + 10.0 {
        levers.push("Reduce DRAM traffic or improve load coalescing and tile reuse".into());
        "memory_bandwidth_bound"
    } else if k.compute_pct.is_some() && comp >= 60.0 && comp >= mem + 10.0 {
        levers.push("Cut redundant vector/special-function instructions on the hot path".into());
        "compute_mte_bound"
    } else {
        "balanced_or_latency_bound"
    };

    if occ.single_wave == Some(true) {
        if let Some(wlc) = k.wave_life_cycles {
            levers.push(format!(
                "Shorten per-CTA critical dependency chain (wave_life_cycles={wlc:.0}: prefetch, instruction scheduling, reduce serial steps)"
            ));
        }
    }

    // Stall-reason driven concrete lever routing (sorted descending by percentage).
    let mut stalls: Vec<&StallSample> = k
        .stall_top
        .iter()
        .filter(|s| s.pct.is_finite() && s.pct > 0.0)
        .collect();
    stalls.sort_by(|a, b| b.pct.total_cmp(&a.pct));
    for (idx, s) in stalls.iter().enumerate() {
        if (idx > 0 && s.pct < 12.0) || s.pct < 10.0 {
            continue;
        }
        let r = s.reason.to_ascii_lowercase();
        let pct = s.pct;
        if r.contains("long_scoreboard")
            || r.contains("tex_throttle")
            || r.contains("lg_throttle")
            || r.contains("mem_dep")
            || r.contains("vm_cnt")
        {
            levers.push(format!(
                "Stall '{}' ({pct:.1}%): overlap global/paged KV loads via double-buffered async prefetch (cp.async / software pipelining) and widen vectorized loads (float4/int4)",
                s.reason
            ));
            anti.push(
                "Avoid adding ALU micro-tweaks while memory dependency stalls dominate".into(),
            );
        } else if r.contains("barrier") || r.contains("cta_waiting") || r.contains("sync") {
            levers.push(format!(
                "Stall '{}' ({pct:.1}%): reduce __syncthreads() frequency, balance warp work (e.g. FlashMLA O_L/O_R vertical split), or use warp specialization",
                s.reason
            ));
            anti.push("Avoid extra intra-tile barriers in the inner K/V loop".into());
        } else if r.contains("short_scoreboard")
            || r.contains("mio_throttle")
            || r.contains("shared")
            || r.contains("bank")
            || r.contains("lds")
        {
            levers.push(format!(
                "Stall '{}' ({pct:.1}%): eliminate shared-memory/LDS bank conflicts via XOR swizzling or +8 padding",
                s.reason
            ));
            anti.push("Avoid unpadded row-major shared tiles with power-of-two strides".into());
        } else if r.contains("math_pipe")
            || r.contains("exec_dep")
            || r.contains("sfu")
            || r.contains("mte")
            || r.contains("valu")
        {
            levers.push(format!(
                "Stall '{}' ({pct:.1}%): interleave independent MMA/accumulator chains and replace expf/div with pre-scaled exp2f/rcp",
                s.reason
            ));
        } else if r.contains("not_selected")
            || r.contains("no_instruction")
            || r.contains("imc")
            || r.contains("icache")
        {
            levers.push(format!(
                "Stall '{}' ({pct:.1}%): tune unroll factor / occupancy to balance warp scheduling and I-cache footprint",
                s.reason
            ));
        }
    }

    if let Some(hit) = k.l2_hit_pct {
        if hit.is_finite() && hit < 50.0 {
            levers.push(format!(
                "Low L2 hit rate ({hit:.1}%): swizzle CTA rasterization order or tile KV-cache blocks for L2 locality"
            ));
        }
    }

    // MACA mcTracer / mcProfiler PMU stall-tree rules (STALL_001, STALL_002, STALL_005).
    let raw_get = |target: &str| -> Option<f64> {
        k.raw_metrics
            .iter()
            .find(|(rk, rv)| rk.eq_ignore_ascii_case(target) && rv.is_finite())
            .map(|(_, rv)| *rv)
    };
    let host_gap = raw_get("host_launch_gap_us");
    let gpu_idle = raw_get("gpu_idle_ratio");
    let small_kernel = k.device_time_us.map(|t| t < 10.0).unwrap_or(false);
    if (host_gap.map(|g| g > 3.0).unwrap_or(false) && small_kernel)
        || gpu_idle.map(|r| r > 0.15).unwrap_or(false)
    {
        levers.push(format!(
            "STALL_001 (host launch/L2 flush bubble: gap={:.2}us, idle_ratio={:.2}): enable MACA_LAUNCH_MODE=1 / MACA_GRAPH_LAUNCH_MODE=1 or vertically fuse adjacent small kernels",
            host_gap.unwrap_or(0.0),
            gpu_idle.unwrap_or(0.0),
        ));
    }
    if let Some(imb) = raw_get("dpc_computing_cycles_imbalance") {
        if imb > 1.35 {
            levers.push(format!(
                "STALL_002 (DPC imbalance={imb:.2} > 1.35): apply Split-K/Split-KV or align persistent grid to runtime multiProcessorCount to eliminate tail waves"
            ));
        }
    }
    if let Some(duty_raw) = raw_get("l2c_duty_ratio") {
        let duty_pct = if duty_raw <= 1.0 { duty_raw * 100.0 } else { duty_raw };
        let high_l2_hit = k.l2_hit_pct.map(|h| h > 70.0).unwrap_or(false);
        let bsm_active = raw_get("bsm_workgroup_memory_instructions")
            .map(|v| v > 0.0)
            .unwrap_or(false)
            || raw_get("shared_memeory_occupancy")
                .map(|v| v > 0.0)
                .unwrap_or(false);
        if duty_pct < 35.0 && high_l2_hit && bsm_active {
            levers.push(format!(
                "STALL_005 (L2C duty={duty_pct:.1}% < 35%, L2 hit>70%, BSM active): apply 256B XOR swizzle or +4 fp16 (+8B) stride padding to eliminate WSM 32-bank conflicts; evaluate 512-thread CTA"
            ));
        }
    }

    // Deduplicate while preserving order.
    let mut seen_l = BTreeSet::new();
    levers.retain(|x| seen_l.insert(x.clone()));
    let mut seen_a = BTreeSet::new();
    anti.retain(|x| seen_a.insert(x.clone()));

    (bound.to_string(), levers, anti)
}

pub fn analyze_profile(req: &ProfileAnalyzeRequest) -> Result<ProfileAnalysisReport, String> {
    let backend = req.backend.trim().to_ascii_lowercase();
    if backend.is_empty() {
        return Err("profiler backend must be nonempty".into());
    }
    let arch = req.arch_spec.clone().unwrap_or_default();

    let mut global_warnings: Vec<String> = req.collector_warnings.clone();
    let mut global_missing: BTreeSet<String> =
        req.collector_missing_dimensions.iter().cloned().collect();
    let mut full_occ_count = 0usize;
    let mut diagnoses = Vec::with_capacity(req.kernels.len());

    let mut mcprof_window_warned = false;
    let mut mcprof_duty_warned = false;

    for k in &req.kernels {
        let mut kwarnings = Vec::new();
        let occ = analyze_occupancy(k, &arch, &req.collector_missing_dimensions);
        if occ.coverage == "complete" {
            full_occ_count += 1;
        }
        for m in &occ.missing_dimensions {
            global_missing.insert(m.clone());
        }
        if occ.is_upper_bound {
            kwarnings.push(format!(
                "occupancy is {} (missing: {}); do not treat resident_ctas/waves as exact",
                occ.coverage,
                occ.missing_dimensions.join(", ")
            ));
        }

        if backend == "mcprofiler" {
            let has_window_key = k.total_cycles.is_some()
                || k.raw_metrics.keys().any(|mk| is_fixed_window_metric_key(mk));
            if has_window_key {
                let msg = "mcprofiler_fixed_window_total_cycles: Summary Total Cycles on mcProfiler can reflect a fixed sampling window (~8.2k-8.9k cycles), not kernel duration; use device_time_us for latency and wave_life_cycles for CTA chain length.".to_string();
                kwarnings.push(msg.clone());
                if !mcprof_window_warned {
                    global_warnings.push(msg);
                    mcprof_window_warned = true;
                }
            }
        }

        let sanitized_k;
        let k_for_cls = if backend == "mcprofiler" {
            let mut bad_duty = Vec::new();
            if let Some(v) = k.compute_pct {
                if !v.is_finite() || !(0.0..=100.0).contains(&v) {
                    bad_duty.push(format!("compute_pct={v}"));
                }
            }
            if let Some(v) = k.memory_pct {
                if !v.is_finite() || !(0.0..=100.0).contains(&v) {
                    bad_duty.push(format!("memory_pct={v}"));
                }
            }
            let mut bad_raw_keys = Vec::new();
            for (rk, &rv) in &k.raw_metrics {
                if rk.to_ascii_lowercase().contains("duty")
                    && (!rv.is_finite() || !(0.0..=100.0).contains(&rv))
                {
                    bad_duty.push(format!("{rk}={rv}"));
                    bad_raw_keys.push(rk.clone());
                }
            }
            if !bad_duty.is_empty() {
                let mut sk = k.clone();
                if let Some(v) = sk.compute_pct {
                    if !v.is_finite() || !(0.0..=100.0).contains(&v) {
                        sk.compute_pct = None;
                    }
                }
                if let Some(v) = sk.memory_pct {
                    if !v.is_finite() || !(0.0..=100.0).contains(&v) {
                        sk.memory_pct = None;
                    }
                }
                for rk in bad_raw_keys {
                    sk.raw_metrics.remove(&rk);
                }
                let msg = format!(
                    "mcprofiler_invalid_duty_overflow: out-of-range duty metrics [{}] ignored (disable --single-pass and rerun multi-pass)",
                    bad_duty.join(", ")
                );
                kwarnings.push(msg.clone());
                if !mcprof_duty_warned {
                    global_warnings.push(msg);
                    mcprof_duty_warned = true;
                }
                sanitized_k = sk;
                &sanitized_k
            } else {
                k
            }
        } else {
            k
        };

        let byte_floor = match (
            k.device_time_us,
            k.dram_bytes,
            arch.copy_bandwidth_gbps,
            arch.launch_floor_us,
        ) {
            (Some(t), Some(b), Some(bw), Some(lf)) if t > 0.0 && b >= 0.0 && bw > 0.0 && lf >= 0.0 => {
                byte_floor_check(t, b as u64, bw, lf, 0.05).ok()
            }
            _ => None,
        };
        if let Some(ref bf) = byte_floor {
            if bf.suspicious {
                kwarnings.push(format!(
                    "SUSPICIOUS_TOO_FAST: device_time_us={:.3} < byte_floor threshold={:.3}",
                    bf.measured_us, bf.threshold_us
                ));
            }
        }

        let roofline = match (
            k.device_time_us,
            k.flops,
            k.dram_bytes,
            arch.peak_gflops,
            arch.copy_bandwidth_gbps,
        ) {
            (Some(t), Some(fl), Some(b), Some(pk), Some(bw))
                if t > 0.0 && fl >= 0.0 && b > 0.0 && pk > 0.0 && bw > 0.0 =>
            {
                let lf = arch.launch_floor_us.unwrap_or(0.0).max(0.0);
                roofline_check(t, fl, b, pk, bw, lf).ok()
            }
            _ => None,
        };
        if let Some(ref rf) = roofline {
            if rf.suspicious {
                kwarnings.push(format!(
                    "SUSPICIOUS_TOO_FAST: device_time_us={:.3} below ideal roofline {:.3}us",
                    rf.measured_us, rf.ideal_us
                ));
            }
        }

        let (bottleneck, levers, anti) = classify_bottleneck(k_for_cls, &occ, roofline.as_ref());
        diagnoses.push(KernelDiagnosis {
            name: k.name.clone(),
            device_time_us: k.device_time_us,
            bottleneck,
            occupancy: occ,
            byte_floor,
            roofline,
            recommended_levers: levers,
            anti_patterns: anti,
            warnings: kwarnings,
        });
    }

    let overall = if req.kernels.is_empty() {
        "insufficient".to_string()
    } else if full_occ_count == req.kernels.len() && global_missing.is_empty() {
        "complete".to_string()
    } else if full_occ_count > 0 || diagnoses.iter().any(|d| d.occupancy.coverage == "partial_upper_bound") {
        "partial_upper_bound".to_string()
    } else {
        "insufficient".to_string()
    };

    Ok(ProfileAnalysisReport {
        schema: PROFILE_SCHEMA.into(),
        backend,
        arch_name: arch.name,
        coverage: CoverageSummary {
            overall,
            missing_dimensions: global_missing.into_iter().collect(),
            kernels_analyzed: req.kernels.len(),
            kernels_with_full_occupancy: full_occ_count,
        },
        warnings: global_warnings,
        kernels: diagnoses,
    })
}

pub fn selftest_profiler() -> bool {
    let req = ProfileAnalyzeRequest {
        backend: "mcprofiler".into(),
        arch_spec: Some(ArchSpec {
            name: Some("generic-test-gpu".into()),
            num_cus: Some(80),
            warp_size: Some(32),
            max_threads_per_cu: Some(2048),
            max_regs_per_cu: Some(65536),
            max_shared_mem_per_cu_bytes: Some(65536),
            max_shared_mem_per_workgroup_bytes: None,
            reg_alloc_granularity: None,
            max_blocks_per_cu: Some(16),
            peak_gflops: Some(50000.0),
            copy_bandwidth_gbps: Some(1000.0),
            launch_floor_us: Some(2.0),
        }),
        kernels: vec![ProfileKernelInput {
            name: "test_kernel".into(),
            device_time_us: Some(25.0),
            grid_ctas: Some(128),
            threads_per_block: Some(128),
            registers_per_thread: Some(64),
            shared_mem_bytes: Some(32768),
            total_cycles: Some(8400.0),
            ..Default::default()
        }],
        ..Default::default()
    };
    match analyze_profile(&req) {
        Ok(rep) => {
            let k = &rep.kernels[0];
            rep.coverage.overall == "complete"
                && k.occupancy.limiting_factor == "shared_mem"
                && k.occupancy.resident_ctas_per_cu == Some(2)
                && k.occupancy.resident_threads_per_cu == Some(256)
                && k.occupancy.single_wave == Some(true)
                && rep
                    .warnings
                    .iter()
                    .any(|w| w.contains("mcprofiler_fixed_window_total_cycles"))
        }
        Err(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_arch() -> ArchSpec {
        ArchSpec {
            name: Some("example-gpu".into()),
            num_cus: Some(100),
            warp_size: Some(32),
            max_threads_per_cu: Some(2048),
            max_regs_per_cu: Some(131072),
            max_shared_mem_per_cu_bytes: Some(65536),
            max_shared_mem_per_workgroup_bytes: None,
            reg_alloc_granularity: None,
            max_blocks_per_cu: Some(16),
            peak_gflops: Some(50000.0),
            copy_bandwidth_gbps: Some(1000.0),
            launch_floor_us: Some(2.0),
        }
    }

    #[test]
    fn test_three_limit_shared_mem_binding_and_single_wave() {
        let rep = analyze_profile(&ProfileAnalyzeRequest {
            backend: "ncu".into(),
            arch_spec: Some(sample_arch()),
            kernels: vec![ProfileKernelInput {
                name: "k_shared".into(),
                device_time_us: Some(40.0),
                grid_ctas: Some(150),
                threads_per_block: Some(128),
                registers_per_thread: Some(64), // reg_lim = 16
                shared_mem_bytes: Some(32768),  // sh_lim = 2 (binds!)
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();
        let k = &rep.kernels[0];
        assert_eq!(k.occupancy.coverage, "complete");
        assert!(!k.occupancy.is_upper_bound);
        assert_eq!(k.occupancy.limiting_factor, "shared_mem");
        assert_eq!(k.occupancy.resident_ctas_per_cu, Some(2));
        assert_eq!(k.occupancy.resident_threads_per_cu, Some(256));
        assert_eq!(k.occupancy.single_wave, Some(true));
        assert_eq!(k.bottleneck, "single_wave_chain_bound");
    }

    #[test]
    fn test_partial_coverage_reports_upper_bound() {
        let rep = analyze_profile(&ProfileAnalyzeRequest {
            backend: "ncu".into(),
            arch_spec: Some(sample_arch()),
            kernels: vec![ProfileKernelInput {
                name: "k_no_shmem".into(),
                device_time_us: Some(20.0),
                grid_ctas: Some(200),
                threads_per_block: Some(128),
                registers_per_thread: Some(64),
                shared_mem_bytes: None,
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();
        let k = &rep.kernels[0];
        assert_eq!(k.occupancy.coverage, "partial_upper_bound");
        assert!(k.occupancy.is_upper_bound);
        assert!(k
            .occupancy
            .missing_dimensions
            .contains(&"shared_mem_bytes".to_string()));
        assert!(k.warnings.iter().any(|w| w.contains("partial_upper_bound")));
    }

    #[test]
    fn test_mcprofiler_fixed_window_warning() {
        let mut raw = BTreeMap::new();
        raw.insert("AP busy Duty".into(), 11.98);
        let rep = analyze_profile(&ProfileAnalyzeRequest {
            backend: "mcprofiler".into(),
            arch_spec: Some(sample_arch()),
            kernels: vec![ProfileKernelInput {
                name: "small_k".into(),
                device_time_us: Some(6.0),
                total_cycles: Some(8210.0),
                wave_life_cycles: Some(1400.0),
                raw_metrics: raw,
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();
        assert!(rep
            .warnings
            .iter()
            .any(|w| w.contains("mcprofiler_fixed_window_total_cycles")));
    }

    #[test]
    fn test_compute_and_memory_lever_routing_and_roofline() {
        let rep = analyze_profile(&ProfileAnalyzeRequest {
            backend: "ncu".into(),
            arch_spec: Some(sample_arch()),
            kernels: vec![
                ProfileKernelInput {
                    name: "k_comp".into(),
                    device_time_us: Some(30.0),
                    grid_ctas: Some(4096),
                    threads_per_block: Some(128),
                    registers_per_thread: Some(64),
                    shared_mem_bytes: Some(4096),
                    compute_pct: Some(72.0),
                    memory_pct: Some(35.0),
                    dram_bytes: Some(1_000_000.0),
                    flops: Some(100_000_000.0),
                    ..Default::default()
                },
                ProfileKernelInput {
                    name: "k_mem".into(),
                    device_time_us: Some(1.0), // below byte floor!
                    grid_ctas: Some(4096),
                    threads_per_block: Some(128),
                    registers_per_thread: Some(64),
                    shared_mem_bytes: Some(4096),
                    compute_pct: Some(20.0),
                    memory_pct: Some(85.0),
                    dram_bytes: Some(4_000_000.0),
                    ..Default::default()
                },
            ],
            ..Default::default()
        })
        .unwrap();
        assert_eq!(rep.kernels[0].bottleneck, "compute_mte_bound");
        assert!(rep.kernels[0].roofline.is_some());
        assert_eq!(rep.kernels[1].bottleneck, "memory_bandwidth_bound");
        assert!(rep.kernels[1].byte_floor.as_ref().unwrap().suspicious);
        assert!(rep.kernels[1]
            .warnings
            .iter()
            .any(|w| w.contains("SUSPICIOUS_TOO_FAST")));
    }

    #[test]
    fn test_selftest_profiler_ok() {
        assert!(selftest_profiler());
    }

    #[test]
    fn test_zero_shared_mem_not_reported_as_limiting() {
        let rep = analyze_profile(&ProfileAnalyzeRequest {
            backend: "ncu".into(),
            arch_spec: Some(sample_arch()),
            kernels: vec![ProfileKernelInput {
                name: "k_zero_smem".into(),
                device_time_us: Some(20.0),
                grid_ctas: Some(2000),
                threads_per_block: Some(128),
                registers_per_thread: Some(32), // reg_lim = 32, thread_lim = 16, max_blocks = 16
                shared_mem_bytes: Some(0),
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();
        let k = &rep.kernels[0];
        assert_eq!(k.occupancy.coverage, "complete");
        assert_eq!(k.occupancy.resident_ctas_per_cu, Some(16));
        assert!(
            !k.occupancy.limiting_factor.contains("shared_mem"),
            "0-byte shared mem should not be named as limiting_factor, got {}",
            k.occupancy.limiting_factor
        );
    }

    #[test]
    fn test_stall_reason_and_l2_hit_lever_routing() {
        let rep = analyze_profile(&ProfileAnalyzeRequest {
            backend: "ncu".into(),
            arch_spec: Some(sample_arch()),
            kernels: vec![ProfileKernelInput {
                name: "flash_mla_decode".into(),
                device_time_us: Some(45.0),
                grid_ctas: Some(1024),
                threads_per_block: Some(128),
                registers_per_thread: Some(64),
                shared_mem_bytes: Some(16384),
                l2_hit_pct: Some(32.5),
                stall_top: vec![
                    StallSample { reason: "long_scoreboard".into(), pct: 34.0 },
                    StallSample { reason: "barrier".into(), pct: 21.0 },
                    StallSample { reason: "short_scoreboard".into(), pct: 15.0 },
                    StallSample { reason: "not_selected".into(), pct: 4.0 },
                ],
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();
        let k = &rep.kernels[0];
        let joined = k.recommended_levers.join("\n");
        assert!(joined.contains("cp.async"), "expected long_scoreboard lever: {joined}");
        assert!(joined.contains("O_L/O_R"), "expected barrier lever: {joined}");
        assert!(joined.contains("XOR swizzling"), "expected bank conflict lever: {joined}");
        assert!(joined.contains("Low L2 hit rate"), "expected L2 hit lever: {joined}");
        assert!(!joined.contains("not_selected"), "low-pct stall should be ignored: {joined}");
    }

    #[test]
    fn test_maca_stall_001_002_005_rules() {
        let mut raw = std::collections::BTreeMap::new();
        raw.insert("host_launch_gap_us".into(), 5.5);
        raw.insert("gpu_idle_ratio".into(), 0.32);
        raw.insert("dpc_computing_cycles_imbalance".into(), 1.62);
        raw.insert("l2c_duty_ratio".into(), 0.24);
        raw.insert("bsm_workgroup_memory_instructions".into(), 4096.0);
        raw.insert("shared_memeory_occupancy".into(), 50.0);

        let rep = analyze_profile(&ProfileAnalyzeRequest {
            backend: "mcprofiler".into(),
            arch_spec: Some(sample_arch()),
            kernels: vec![ProfileKernelInput {
                name: "mla_mc_pmu".into(),
                device_time_us: Some(6.0),
                l2_hit_pct: Some(82.0),
                raw_metrics: raw,
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();
        let joined = rep.kernels[0].recommended_levers.join("\n");
        assert!(joined.contains("STALL_001"), "expected STALL_001: {joined}");
        assert!(joined.contains("STALL_002"), "expected STALL_002: {joined}");
        assert!(joined.contains("STALL_005"), "expected STALL_005: {joined}");

        // Regression: shared_memeory_occupancy == 0.0 must NOT false-positive STALL_005.
        let mut raw_zero = std::collections::BTreeMap::new();
        raw_zero.insert("l2c_duty_ratio".into(), 0.24);
        raw_zero.insert("shared_memeory_occupancy".into(), 0.0);
        let rep_zero = analyze_profile(&ProfileAnalyzeRequest {
            backend: "mcprofiler".into(),
            arch_spec: Some(sample_arch()),
            kernels: vec![ProfileKernelInput {
                name: "no_wsm_k".into(),
                device_time_us: Some(20.0),
                l2_hit_pct: Some(85.0),
                raw_metrics: raw_zero,
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();
        let joined_zero = rep_zero.kernels[0].recommended_levers.join("\n");
        assert!(!joined_zero.contains("STALL_005"), "0.0 WSM should not trigger STALL_005: {joined_zero}");
    }

    #[test]
    fn test_mcprofiler_invalid_duty_overflow_sanitized() {
        let mut raw = std::collections::BTreeMap::new();
        raw.insert("ap_mte_duty".into(), 373.27);
        let rep = analyze_profile(&ProfileAnalyzeRequest {
            backend: "mcprofiler".into(),
            arch_spec: Some(sample_arch()),
            kernels: vec![ProfileKernelInput {
                name: "gemm_single_pass".into(),
                device_time_us: Some(25.0),
                compute_pct: Some(1527.43),
                l2_hit_pct: Some(30.0),
                raw_metrics: raw,
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();
        let k = &rep.kernels[0];
        assert_ne!(k.bottleneck, "compute_mte_bound");
        assert!(rep.warnings.iter().any(|w| w.contains("mcprofiler_invalid_duty_overflow")));
        assert!(k.warnings.iter().any(|w| w.contains("mcprofiler_invalid_duty_overflow")));
        assert_eq!(
            k.recommended_levers.iter().filter(|l| l.contains("Low L2 hit rate")).count(),
            1
        );
    }

    #[test]
    fn test_reg_alloc_granularity_and_workgroup_lds_cap() {
        let mut arch = sample_arch();
        arch.num_cus = Some(96);
        arch.warp_size = Some(32);
        arch.max_threads_per_cu = Some(1024);
        arch.max_regs_per_cu = Some(98304); // 2 SIMDs/CU * 1536 VGPR * 32 lanes
        arch.max_shared_mem_per_cu_bytes = Some(131072);
        arch.max_shared_mem_per_workgroup_bytes = Some(65536);
        arch.max_blocks_per_cu = Some(16);
        arch.reg_alloc_granularity = Some(24);

        let rep96 = analyze_profile(&ProfileAnalyzeRequest {
            backend: "rocprofv3".into(),
            arch_spec: Some(arch.clone()),
            kernels: vec![ProfileKernelInput {
                name: "k96".into(),
                threads_per_block: Some(32),
                registers_per_thread: Some(96),
                shared_mem_bytes: Some(0),
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();
        let rep97 = analyze_profile(&ProfileAnalyzeRequest {
            backend: "rocprofv3".into(),
            arch_spec: Some(arch.clone()),
            kernels: vec![ProfileKernelInput {
                name: "k97".into(),
                threads_per_block: Some(32),
                registers_per_thread: Some(97), // rounds up to 120 with granule=24
                shared_mem_bytes: Some(0),
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();
        assert_eq!(rep96.kernels[0].occupancy.register_limit_ctas, Some(32));
        assert_eq!(rep97.kernels[0].occupancy.register_limit_ctas, Some(25));

        let rep_over = analyze_profile(&ProfileAnalyzeRequest {
            backend: "rocprofv3".into(),
            arch_spec: Some(arch),
            kernels: vec![ProfileKernelInput {
                name: "k_over_lds".into(),
                threads_per_block: Some(256),
                registers_per_thread: Some(32),
                shared_mem_bytes: Some(65537),
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();
        assert_eq!(rep_over.kernels[0].occupancy.shared_mem_limit_ctas, Some(0));
    }
}
