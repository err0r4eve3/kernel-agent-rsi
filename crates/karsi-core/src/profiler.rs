//! Deterministic physical bottleneck analysis, 3-limit occupancy model,
//! single-wave criterion, coverage self-reporting, and profiler trap guards.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Deserializer, Serialize};

use crate::oracle::{byte_floor_check, roofline_check, ByteFloorResult, RooflineResult};
use crate::PROFILE_SCHEMA;

fn deserialize_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: Deserializer<'de>,
{
    let opt = Option::<T>::deserialize(deserializer)?;
    Ok(opt.unwrap_or_default())
}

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
    pub max_threads_per_block: Option<u64>,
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
    pub pure_read_bandwidth_gbps: Option<f64>,
    #[serde(default)]
    pub pure_write_bandwidth_gbps: Option<f64>,
    #[serde(default)]
    pub launch_floor_us: Option<f64>,
    #[serde(default)]
    pub l2_cache_bytes: Option<u64>,
    #[serde(default)]
    pub num_l2_partitions: Option<u64>,
}

impl ArchSpec {
    /// Highest verified single- or bi-directional DRAM bandwidth ceiling (GB/s).
    /// Used when only undirected total DRAM bytes are observed, preventing false
    /// `SUSPICIOUS_TOO_FAST` flags on read-only or write-only kernels when pure
    /// directional bandwidth exceeds bidirectional `copy_bandwidth_gbps`.
    pub fn max_bandwidth_ceiling_gbps(&self) -> Option<f64> {
        [
            self.copy_bandwidth_gbps,
            self.pure_read_bandwidth_gbps,
            self.pure_write_bandwidth_gbps,
        ]
        .into_iter()
        .flatten()
        .filter(|v| v.is_finite() && *v > 0.0)
        .fold(None, |acc, v| Some(acc.map_or(v, |a: f64| a.max(v))))
    }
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
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub stall_top: Vec<StallSample>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub raw_metrics: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patchable: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub non_patchable_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_line: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution_method: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProfileAnalyzeRequest {
    pub backend: String,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub kernels: Vec<ProfileKernelInput>,
    #[serde(default)]
    pub arch_spec: Option<ArchSpec>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub collector_missing_dimensions: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patchable: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub non_patchable_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_line: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution_method: Option<String>,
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

    if k.threads_per_block == Some(0) {
        if arch.max_threads_per_cu.filter(|&v| v > 0).is_none() {
            missing.insert("arch.max_threads_per_cu".into());
        }
        if arch.max_regs_per_cu.filter(|&v| v > 0).is_none() {
            missing.insert("arch.max_regs_per_cu".into());
        }
        if arch
            .max_shared_mem_per_cu_bytes
            .filter(|&v| v > 0)
            .is_none()
        {
            missing.insert("arch.max_shared_mem_per_cu_bytes".into());
        }
        if k.registers_per_thread.is_none() {
            missing.insert("registers_per_thread".into());
        }
        if k.shared_mem_bytes.is_none() {
            missing.insert("shared_mem_bytes".into());
        }
        let block_limit = arch.max_blocks_per_cu.filter(|&v| v > 0);
        let shared_limit = match (
            arch.max_shared_mem_per_cu_bytes.filter(|&v| v > 0),
            k.shared_mem_bytes,
        ) {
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
            (Some(_), Some(0)) => block_limit.or(Some(0)),
            _ => None,
        };
        let is_upper_bound = !missing.is_empty();
        let coverage = if missing.is_empty() {
            "complete".to_string()
        } else {
            "partial_upper_bound".to_string()
        };
        return OccupancyAnalysis {
            thread_limit_ctas: Some(0),
            register_limit_ctas: Some(0),
            shared_mem_limit_ctas: shared_limit,
            block_limit_ctas: block_limit,
            resident_ctas_per_cu: Some(0),
            resident_threads_per_cu: Some(0),
            occupancy_pct: Some(0.0),
            limiting_factor: "threads".to_string(),
            waves: None,
            single_wave: None,
            is_upper_bound,
            coverage,
            missing_dimensions: missing.into_iter().collect(),
        };
    }

    let threads = k.threads_per_block.filter(|&v| v > 0);
    if threads.is_none() {
        missing.insert("threads_per_block".into());
    }

    let thread_limit = match (arch.max_threads_per_cu.filter(|&v| v > 0), threads) {
        (Some(_), Some(t))
            if arch
                .max_threads_per_block
                .filter(|&cap| cap > 0)
                .map(|cap| t > cap)
                .unwrap_or(false) =>
        {
            Some(0)
        }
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
        k.registers_per_thread,
    ) {
        (Some(max_r), Some(t), Some(r)) if r > 0 => {
            let alloc_r = match arch.reg_alloc_granularity {
                Some(g) if g > 1 => r.div_ceil(g).saturating_mul(g),
                _ => r,
            };
            Some(max_r / (t.saturating_mul(alloc_r)))
        }
        (Some(_), Some(_), Some(0)) => arch.max_blocks_per_cu.filter(|&v| v > 0).or(thread_limit),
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

    let shared_limit = match (
        arch.max_shared_mem_per_cu_bytes.filter(|&v| v > 0),
        k.shared_mem_bytes,
    ) {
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
    if k.registers_per_thread.unwrap_or(0) > 0 {
        if let Some(v) = reg_limit {
            candidates.push(("registers", v));
        }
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
        let min_val = candidates
            .iter()
            .map(|(_, v)| *v)
            .min()
            .expect("candidates is not empty");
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

    let waves = match (
        k.grid_ctas.filter(|&v| v > 0),
        resident_ctas,
        arch.num_cus.filter(|&v| v > 0),
    ) {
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
    arch: &ArchSpec,
) -> (String, Vec<String>, Vec<String>) {
    let mut levers: Vec<String> = Vec::new();
    let mut anti: Vec<String> = Vec::new();

    let comp = k.compute_pct.unwrap_or(0.0);
    let mem = k.memory_pct.unwrap_or(0.0);
    let has_util = k.compute_pct.is_some() || k.memory_pct.is_some();

    let bound = if occ.single_wave == Some(true) {
        levers.push("Shorten per-CTA critical dependency chain (prefetch, instruction scheduling, reduce serial steps)".into());
        levers.push(
            "Consider grid shape experiments separately (direction is kernel-specific)".into(),
        );
        anti.push(
            "Avoid adding CTAs or split-K/stream-K (grid already fits in a single wave)".into(),
        );
        anti.push(
            "Avoid reducing registers solely to boost residency while single_wave is true".into(),
        );
        "single_wave_chain_bound"
    } else if let Some(dur) = k.device_time_us {
        if dur <= 10.0 && has_util && comp < 50.0 && mem < 50.0 {
            levers.push(
                "Reduce kernel launches / fuse adjacent tiny kernels or test launch grid shape"
                    .into(),
            );
            anti.push("Avoid micro vector-op rewrites (recip/select removal is typically neutral on launch-bound kernels)".into());
            "launch_latency_bound"
        } else if k.memory_pct.is_some() && mem >= 60.0 && mem >= comp + 10.0 {
            levers.push("Increase vectorized/coalesced load width, tile reuse across adjacent tokens, or reduce redundant global reads".into());
            anti.push(
                "Avoid aggressive compute micro-optimizations before reducing DRAM traffic".into(),
            );
            "memory_bandwidth_bound"
        } else if k.compute_pct.is_some() && comp >= 60.0 && comp >= mem + 10.0 {
            levers.push("Reduce vector/special-function instructions (e.g., per-group reciprocal instead of per-element divide, drop redundant selects)".into());
            anti.push(
                "Avoid adding serial dependency chains or extra fragments that stall pipelines"
                    .into(),
            );
            "compute_mte_bound"
        } else if occ.limiting_factor.contains("shared_mem")
            && occ.occupancy_pct.map(|p| p < 35.0).unwrap_or(false)
        {
            levers.push("Raise threads_per_block (keeping shared_mem fixed doubles resident threads per CU; always verify register delta and compile-screen first)".into());
            anti.push(
                "Do not evaluate residency by CTA count alone; track resident_threads_per_cu"
                    .into(),
            );
            "shared_mem_occupancy_bound"
        } else if occ.limiting_factor.contains("registers")
            && occ.occupancy_pct.map(|p| p < 35.0).unwrap_or(false)
        {
            levers.push("Trim live register lifetimes in source or test higher threads_per_block (compile-screen both sides and re-measure regs)".into());
            anti.push("Avoid hard register caps that spill into private/local memory unless measured end-to-end".into());
            "register_occupancy_bound"
        } else if let Some(r) = roof {
            if r.bound == "memory" {
                levers.push(
                    "Reduce global memory traffic / improve L2 hit rate and coalescing".into(),
                );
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
        if hit.is_finite() && hit < 55.0 {
            let small_single_wave = matches!(
                (k.grid_ctas, arch.num_cus),
                (Some(grid), Some(cus)) if grid > 0 && cus > 0 && grid <= cus
            );
            if !small_single_wave {
                let parts = arch.num_l2_partitions.unwrap_or(1);
                let l2_bytes = arch.l2_cache_bytes.unwrap_or(0);
                if parts > 1 {
                    if l2_bytes > 0 {
                        let part_kib = (l2_bytes / parts) / 1024;
                        let budget_kib = (part_kib / 2).max(1);
                        levers.push(format!(
                            "SwizzlePerf: Low L2 hit rate ({hit:.1}%) across {parts} L2/XCD partitions ({part_kib} KiB/slice): remap pid via xcd = pid % {parts}; local_pid = pid / {parts} and size 2D GROUP_SIZE_M tiles to <= {budget_kib} KiB per partition (arXiv:2508.20258)"
                        ));
                    } else {
                        levers.push(format!(
                            "SwizzlePerf: Low L2 hit rate ({hit:.1}%) across {parts} L2/XCD partitions: remap pid via xcd = pid % {parts}; local_pid = pid / {parts} with 2D GROUP_SIZE_M swizzling to preserve intra-partition locality (arXiv:2508.20258)"
                        ));
                    }
                } else if l2_bytes > 0 {
                    let budget_kib = (l2_bytes / 2) / 1024;
                    levers.push(format!(
                        "SwizzlePerf: Low L2 hit rate ({hit:.1}%): size 2D GROUP_SIZE_M swizzled CTA rasterization to fit <= {budget_kib} KiB working set (50% of L2) or tile KV-cache blocks (arXiv:2508.20258)"
                    ));
                } else if hit < 50.0 {
                    levers.push(format!(
                        "Low L2 hit rate ({hit:.1}%): swizzle CTA rasterization order or tile KV-cache blocks for L2 locality"
                    ));
                }
            }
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
        let duty_pct = if duty_raw <= 1.0 {
            duty_raw * 100.0
        } else {
            duty_raw
        };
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

    // Cross-platform L4/L3/L1 generic bottleneck levers (CUDA / ROCm / MACA / Triton).
    if let Some(glue_pct) = raw_get("implicit_glue_pct") {
        if glue_pct >= 5.0 {
            levers.push(format!(
                "Framework implicit glue ({glue_pct:.1}% GPU time in copy/cast/contiguous): eliminate wrapper .contiguous()/.to()/cat allocations or fuse layout conversion into kernel"
            ));
        }
    }
    let comm_pct = raw_get("comm_overlap_pct")
        .or_else(|| raw_get("comm_overlap_ratio").map(|r| if r <= 1.0 { r * 100.0 } else { r }));
    if let Some(pct) = comm_pct {
        if pct > 25.0 {
            levers.push(format!(
                "STALL_007 (comm/copy stream overlap={pct:.1}% > 25%): cap communication SMs/APs or realign compute grid to avoid SM/HBM contention"
            ));
        }
    }
    if let Some(gmem_wait) = raw_get("phase_gmem_wait_pct") {
        if gmem_wait > 35.0 {
            levers.push(format!(
                "L1 cycle-trace exposed global-memory wait ({gmem_wait:.1}% > 35%): deepen async prefetch pipeline stages or enforce 128-bit coalesced loads"
            ));
        }
    }
    if let Some(shmem_wait) = raw_get("phase_shmem_wait_pct") {
        if shmem_wait > 25.0 {
            levers.push(format!(
                "L1 cycle-trace exposed shared-memory/barrier wait ({shmem_wait:.1}% > 25%): apply XOR bank-conflict swizzling / +8B padding or trim inner-loop barriers"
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
                || k.raw_metrics
                    .keys()
                    .any(|mk| is_fixed_window_metric_key(mk));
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

        let ceil_bw = arch.max_bandwidth_ceiling_gbps();
        let byte_floor = match (
            k.device_time_us,
            k.dram_bytes,
            ceil_bw,
            arch.launch_floor_us,
        ) {
            (Some(t), Some(b), Some(bw), Some(lf))
                if t > 0.0 && b >= 0.0 && bw > 0.0 && lf >= 0.0 =>
            {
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
                let ceil_msg = format!(
                    "arch_spec_ceiling_underestimated: observed transfer time {:.3}us beats byte_floor {:.3}us; verify kernel touches all required bytes and re-probe copy_bandwidth_gbps across full device",
                    bf.measured_us, bf.threshold_us
                );
                kwarnings.push(ceil_msg.clone());
                if !global_warnings.contains(&ceil_msg) {
                    global_warnings.push(ceil_msg);
                }
            }
        }

        let roofline = match (
            k.device_time_us,
            k.flops,
            k.dram_bytes,
            arch.peak_gflops,
            ceil_bw,
        ) {
            (Some(t), Some(fl), Some(b), Some(pk), Some(bw))
                if t > 0.0 && fl >= 0.0 && b > 0.0 && pk > 0.0 && bw > 0.0 =>
            {
                let lf = arch.launch_floor_us.unwrap_or(0.0).max(0.0);
                roofline_check(t, fl, b, pk, bw, lf).ok()
            }
            _ => None,
        };
        let mut emitted_ceil_warn = false;
        if let Some(ref rf) = roofline {
            if rf.suspicious {
                kwarnings.push(format!(
                    "SUSPICIOUS_TOO_FAST: device_time_us={:.3} below ideal roofline {:.3}us",
                    rf.measured_us, rf.ideal_us
                ));
                let ceil_msg = format!(
                    "arch_spec_ceiling_underestimated: achieved {:.1}% of arch_spec roofline (measured {:.3}us < ideal {:.3}us); either kernel skipped work or arch_spec peak_gflops/copy_bandwidth_gbps was under-probed (e.g. single-wave dependent MMA chain)",
                    rf.roofline_pct * 100.0,
                    rf.measured_us,
                    rf.ideal_us
                );
                kwarnings.push(ceil_msg.clone());
                if !global_warnings.contains(&ceil_msg) {
                    global_warnings.push(ceil_msg);
                }
                emitted_ceil_warn = true;
            }
        }
        if !emitted_ceil_warn {
            if let (Some(t), Some(fl), Some(pk)) = (k.device_time_us, k.flops, arch.peak_gflops) {
                if t > 0.0 && fl > 0.0 && pk > 0.0 {
                    let obs_gflops = (fl / (t * 1e-6)) / 1e9;
                    if obs_gflops > pk * 1.05 {
                        let ceil_msg = format!(
                            "arch_spec_ceiling_underestimated: observed {:.1} GFLOPS ({:.1}% of arch_spec peak_gflops {:.1} > 105%); verify work completeness or re-probe multi-wave tensor-core ceiling",
                            obs_gflops,
                            (obs_gflops / pk) * 100.0,
                            pk
                        );
                        kwarnings.push(ceil_msg.clone());
                        if !global_warnings.contains(&ceil_msg) {
                            global_warnings.push(ceil_msg);
                        }
                    }
                }
            }
            if let (Some(t), Some(b), Some(bw)) = (k.device_time_us, k.dram_bytes, ceil_bw) {
                if t > 0.0 && b > 0.0 && bw > 0.0 {
                    let obs_gbps = (b / (t * 1e-6)) / 1e9;
                    if obs_gbps > bw * 1.05 {
                        let ceil_msg = format!(
                            "arch_spec_ceiling_underestimated: observed {:.1} GB/s ({:.1}% of arch_spec bandwidth ceiling {:.1} > 105%); verify byte count or re-probe full-device bandwidth",
                            obs_gbps,
                            (obs_gbps / bw) * 100.0,
                            bw
                        );
                        kwarnings.push(ceil_msg.clone());
                        if !global_warnings.contains(&ceil_msg) {
                            global_warnings.push(ceil_msg);
                        }
                    }
                }
            }
        }

        if k.patchable == Some(false) {
            let kind = k.non_patchable_kind.as_deref().unwrap_or("unknown");
            kwarnings.push(format!(
                "non_patchable_kernel ({kind}): precompiled or compiler-generated; optimize caller fusion/dispatch instead of editing device symbol"
            ));
        }

        let (bottleneck, levers, anti) =
            classify_bottleneck(k_for_cls, &occ, roofline.as_ref(), &arch);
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
            canonical_name: k.canonical_name.clone(),
            patchable: k.patchable,
            non_patchable_kind: k.non_patchable_kind.clone(),
            source_file: k.source_file.clone(),
            source_line: k.source_line,
            resolution_method: k.resolution_method.clone(),
        });
    }

    let overall = if req.kernels.is_empty() {
        "insufficient".to_string()
    } else if full_occ_count == req.kernels.len() && global_missing.is_empty() {
        "complete".to_string()
    } else if full_occ_count > 0
        || diagnoses
            .iter()
            .any(|d| d.occupancy.coverage == "partial_upper_bound")
    {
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
            l2_cache_bytes: None,
            num_l2_partitions: None,
            ..Default::default()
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
            let base_ok = rep.coverage.overall == "complete"
                && k.occupancy.limiting_factor == "shared_mem"
                && k.occupancy.resident_ctas_per_cu == Some(2)
                && k.occupancy.resident_threads_per_cu == Some(256)
                && k.occupancy.single_wave == Some(true)
                && rep
                    .warnings
                    .iter()
                    .any(|w| w.contains("mcprofiler_fixed_window_total_cycles"));
            base_ok
                && selftest_stage_trace_alignment()
                && selftest_formal_occupancy_and_directional_bounds()
        }
        Err(_) => false,
    }
}

fn formal_occupancy_spec(arch: &ArchSpec, t: u64, r: u64, s: u64) -> u64 {
    let max_t = arch.max_threads_per_cu.unwrap_or(0);
    let max_r = arch.max_regs_per_cu.unwrap_or(0);
    let max_s = arch.max_shared_mem_per_cu_bytes.unwrap_or(0);
    let max_b = arch.max_blocks_per_cu.unwrap_or(0);
    let cap_s = arch
        .max_shared_mem_per_workgroup_bytes
        .filter(|&v| v > 0)
        .unwrap_or(max_s);
    if t == 0 || t > max_t || s > cap_s {
        return 0;
    }
    let mut best = max_b.min(max_t / t);
    if r > 0 {
        let g = arch.reg_alloc_granularity.unwrap_or(1).max(1);
        let alloc_r = r.div_ceil(g).saturating_mul(g);
        best = best.min(max_r / t.saturating_mul(alloc_r));
    }
    if let Some(by_shared_mem) = max_s.checked_div(s) {
        best = best.min(by_shared_mem);
    }
    best
}

pub fn selftest_formal_occupancy_and_directional_bounds() -> bool {
    use crate::oracle::{
        attention_roofline, byte_floor_check, directional_byte_floor_check,
        directional_roofline_check, roofline_check, AttentionWorkloadSpec,
    };

    let archs = [
        ArchSpec {
            name: Some("gfx1100".into()),
            num_cus: Some(96),
            warp_size: Some(32),
            max_threads_per_cu: Some(2048),
            max_regs_per_cu: Some(98304),
            max_shared_mem_per_cu_bytes: Some(65536),
            max_shared_mem_per_workgroup_bytes: Some(65536),
            reg_alloc_granularity: Some(24),
            max_blocks_per_cu: Some(16),
            peak_gflops: Some(122_000.0),
            copy_bandwidth_gbps: Some(960.0),
            launch_floor_us: Some(14.0),
            ..Default::default()
        },
        ArchSpec {
            name: Some("sm_89".into()),
            num_cus: Some(58),
            warp_size: Some(32),
            max_threads_per_cu: Some(1536),
            max_regs_per_cu: Some(65536),
            max_shared_mem_per_cu_bytes: Some(102400),
            max_shared_mem_per_workgroup_bytes: Some(101376),
            reg_alloc_granularity: Some(8),
            max_blocks_per_cu: Some(24),
            peak_gflops: Some(121_000.0),
            copy_bandwidth_gbps: Some(300.0),
            launch_floor_us: Some(6.0),
            ..Default::default()
        },
        ArchSpec {
            name: Some("xcore1500".into()),
            num_cus: Some(32),
            warp_size: Some(64),
            max_threads_per_cu: Some(2048),
            max_regs_per_cu: Some(131072),
            max_shared_mem_per_cu_bytes: Some(131072),
            max_shared_mem_per_workgroup_bytes: Some(65536),
            reg_alloc_granularity: Some(1),
            max_blocks_per_cu: Some(16),
            peak_gflops: Some(122_420.0),
            copy_bandwidth_gbps: Some(822.09),
            pure_read_bandwidth_gbps: Some(981.124),
            pure_write_bandwidth_gbps: Some(1047.006),
            launch_floor_us: Some(5.347328),
            ..Default::default()
        },
    ];

    // 1. Explicit t=0 vs None, r=0 vs None, and t > T_max.
    let zero_t = analyze_occupancy(
        &ProfileKernelInput {
            name: "zero_t".into(),
            threads_per_block: Some(0),
            registers_per_thread: Some(32),
            shared_mem_bytes: Some(1024),
            ..Default::default()
        },
        &archs[0],
        &[],
    );
    if zero_t.resident_ctas_per_cu != Some(0)
        || zero_t.is_upper_bound
        || zero_t.coverage != "complete"
    {
        return false;
    }
    let none_t = analyze_occupancy(
        &ProfileKernelInput {
            name: "none_t".into(),
            threads_per_block: None,
            registers_per_thread: Some(32),
            shared_mem_bytes: Some(32768),
            ..Default::default()
        },
        &archs[0],
        &[],
    );
    if !none_t.is_upper_bound || none_t.coverage != "partial_upper_bound" {
        return false;
    }
    let zero_r = analyze_occupancy(
        &ProfileKernelInput {
            name: "zero_r".into(),
            threads_per_block: Some(256),
            registers_per_thread: Some(0),
            shared_mem_bytes: Some(0),
            ..Default::default()
        },
        &archs[0],
        &[],
    );
    if zero_r.resident_ctas_per_cu != Some(8)
        || zero_r.is_upper_bound
        || zero_r.coverage != "complete"
    {
        return false;
    }
    let over_t = analyze_occupancy(
        &ProfileKernelInput {
            name: "over_t_l4".into(),
            threads_per_block: Some(2048),
            registers_per_thread: Some(16),
            shared_mem_bytes: Some(0),
            ..Default::default()
        },
        &archs[1],
        &[],
    );
    if over_t.resident_ctas_per_cu != Some(0) {
        return false;
    }

    // 2. Deterministic SplitMix64 randomized property sweep (2,500 complete + partial tuples).
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let t_choices = [
        0, 1, 31, 32, 48, 64, 96, 128, 256, 512, 1024, 1536, 1537, 2048, 4096,
    ];
    let r_choices = [
        0, 1, 8, 16, 24, 25, 32, 64, 96, 97, 128, 168, 169, 255, 256, 512,
    ];
    let s_choices = [
        0, 512, 16384, 32768, 32769, 65536, 65537, 101376, 102400, 131072, 262144,
    ];

    for _ in 0..2500 {
        let arch = &archs[(next_u64() as usize) % archs.len()];
        let t = t_choices[(next_u64() as usize) % t_choices.len()];
        let r = r_choices[(next_u64() as usize) % r_choices.len()];
        let s = s_choices[(next_u64() as usize) % s_choices.len()];
        let want = formal_occupancy_spec(arch, t, r, s);
        let got = analyze_occupancy(
            &ProfileKernelInput {
                name: "prop".into(),
                threads_per_block: Some(t),
                registers_per_thread: Some(r),
                shared_mem_bytes: Some(s),
                ..Default::default()
            },
            arch,
            &[],
        );
        if got.resident_ctas_per_cu != Some(want)
            || got.is_upper_bound
            || got.coverage != "complete"
        {
            return false;
        }
        // Anti-monotonicity in registers and shared memory.
        let r_hi = r.saturating_add(1 + (next_u64() % 32));
        let s_hi = s.saturating_add(1 + (next_u64() % 4096));
        if formal_occupancy_spec(arch, t, r_hi, s) > want
            || formal_occupancy_spec(arch, t, r, s_hi) > want
        {
            return false;
        }
        // Sound partial upper bound when r is omitted (None) and t > 0.
        if t > 0 {
            let part_no_r = analyze_occupancy(
                &ProfileKernelInput {
                    name: "part_r".into(),
                    threads_per_block: Some(t),
                    registers_per_thread: None,
                    shared_mem_bytes: Some(s),
                    ..Default::default()
                },
                arch,
                &[],
            );
            if !part_no_r.is_upper_bound || part_no_r.resident_ctas_per_cu.unwrap_or(0) < want {
                return false;
            }
        }
    }

    // 3. Directional lower bound on C600: valid 1 GiB pure-read passes directional & analyze_profile,
    // while copy-only flags it suspicious and impossible 900us is still caught.
    let c600 = &archs[2];
    let gib = 1u64 << 30;
    let copy_bw = c600
        .copy_bandwidth_gbps
        .expect("the C600 fixture sets copy bandwidth");
    let read_bw = c600
        .pure_read_bandwidth_gbps
        .expect("the C600 fixture sets pure-read bandwidth");
    let write_bw = c600
        .pure_write_bandwidth_gbps
        .expect("the C600 fixture sets pure-write bandwidth");
    let lf = c600
        .launch_floor_us
        .expect("the C600 fixture sets a launch floor");
    let pure_read_us = lf + (gib as f64) / (read_bw * 1e3); // ~1100.0 us

    let copy_only = match byte_floor_check(pure_read_us, gib, copy_bw, lf, 0.05) {
        Ok(r) => r,
        Err(_) => return false,
    };
    let dir_ok =
        match directional_byte_floor_check(pure_read_us, gib, 0, read_bw, write_bw, lf, 0.05) {
            Ok(r) => r,
            Err(_) => return false,
        };
    let dir_cheat = match directional_byte_floor_check(900.0, gib, 0, read_bw, write_bw, lf, 0.05) {
        Ok(r) => r,
        Err(_) => return false,
    };
    if !copy_only.suspicious || dir_ok.suspicious || !dir_cheat.suspicious {
        return false;
    }

    // Undirected analyze_profile on C600 uses max_bandwidth_ceiling_gbps and must not false-flag pure_read_us.
    let prof_rep = match analyze_profile(&ProfileAnalyzeRequest {
        backend: "mcprofiler".into(),
        arch_spec: Some(c600.clone()),
        kernels: vec![ProfileKernelInput {
            name: "pure_read_1gib".into(),
            device_time_us: Some(pure_read_us),
            threads_per_block: Some(256),
            registers_per_thread: Some(32),
            shared_mem_bytes: Some(0),
            dram_bytes: Some(gib as f64),
            flops: Some(1e6),
            ..Default::default()
        }],
        ..Default::default()
    }) {
        Ok(r) => r,
        Err(_) => return false,
    };
    if prof_rep.kernels[0]
        .byte_floor
        .as_ref()
        .is_none_or(|b| b.suspicious)
        || prof_rep.kernels[0]
            .roofline
            .as_ref()
            .is_none_or(|r| r.suspicious)
    {
        return false;
    }

    // Symmetric reduction identity: directional(r, w, bw, bw) == undirected(r+w, bw).
    let sym_dir =
        match directional_roofline_check(25.0, 1e8, 3e6, 1e6, 50_000.0, 1000.0, 1000.0, 2.0) {
            Ok(r) => r,
            Err(_) => return false,
        };
    let sym_undir = match roofline_check(25.0, 1e8, 4e6, 50_000.0, 1000.0, 2.0) {
        Ok(r) => r,
        Err(_) => return false,
    };
    if (sym_dir.ideal_us - sym_undir.ideal_us).abs() > 1e-12 {
        return false;
    }

    // Attention roofline on C600 uses directional read_bw/write_bw rather than copy_bw.
    let mla_spec = AttentionWorkloadSpec {
        op_type: "flash_mla".into(),
        batch: 16,
        num_heads_q: 8,
        num_heads_kv: 1,
        seq_q: 1,
        seq_kv: 32768,
        top_k: None,
        head_dim_qk: 576,
        head_dim_v: 512,
        head_dim_rope: None,
        dtype_bytes: 2,
        kv_dtype_bytes: Some(2),
        rope_dtype_bytes: None,
        causal: false,
        measured_us: 1200.0,
        tolerance: Some(0.05),
        gather_amplification: None,
        num_splits: None,
        grid_ctas: None,
        resident_ctas_per_cu: None,
    };
    let mut c600_no_dir = c600.clone();
    c600_no_dir.pure_read_bandwidth_gbps = None;
    c600_no_dir.pure_write_bandwidth_gbps = None;
    let rep_dir = match attention_roofline(&mla_spec, c600) {
        Ok(r) => r,
        Err(_) => return false,
    };
    let rep_copy = match attention_roofline(&mla_spec, &c600_no_dir) {
        Ok(r) => r,
        Err(_) => return false,
    };
    rep_dir.byte_floor.floor_us < rep_copy.byte_floor.floor_us
}

// --- MAGOS-inspired causal clock-offset envelope & warp/stage trace alignment ---

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PMSampleInput {
    pub timestamp_ns: u64,
    #[serde(default)]
    pub dram_read_bytes: f64,
    #[serde(default)]
    pub dram_write_bytes: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageTraceEvent {
    pub task_id: usize,
    #[serde(default)]
    pub worker_id: usize,
    #[serde(default)]
    pub queue_index: usize,
    #[serde(default)]
    pub opcode: u32,
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub stage: String,
    #[serde(default)]
    pub dep_wait_begin_ns: Option<u64>,
    #[serde(default)]
    pub dep_ready_ns: Option<u64>,
    #[serde(default)]
    pub controller_dispatch_ns: Option<u64>,
    #[serde(default)]
    pub signal_publish_ns: Option<u64>,
    #[serde(default)]
    pub parents: Vec<usize>,
    #[serde(default)]
    pub physical_page: Option<u32>,
    #[serde(default)]
    pub page_wait_begin_ns: Option<u64>,
    #[serde(default)]
    pub page_ready_ns: Option<u64>,
    #[serde(default)]
    pub page_release_end_ns: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StageTraceAlignRequest {
    pub origin_globaltimer_ns: u64,
    #[serde(default)]
    pub time_unit: String, // "" | "ns" | "cycles"
    #[serde(default)]
    pub clock_mhz: Option<f64>,
    #[serde(default)]
    pub software_span_ns: Option<u64>,
    #[serde(default)]
    pub hw_start_ns: Option<u64>,
    #[serde(default)]
    pub hw_end_ns: Option<u64>,
    #[serde(default = "default_replay_passes")]
    pub replay_passes: u32,
    #[serde(default)]
    pub dropped_samples: u64,
    #[serde(default)]
    pub pm_samples: Vec<PMSampleInput>,
    #[serde(default)]
    pub events: Vec<StageTraceEvent>,
    #[serde(default)]
    pub window_us: Option<[f64; 2]>,
}

fn default_replay_passes() -> u32 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlignedPMSample {
    pub index: usize,
    pub software_center_us: f64,
    pub support_us: [f64; 2],
    pub bandwidth_gbps: f64,
    pub boundary_crossing: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttributedBlocker {
    pub producer_task_id: usize,
    pub opcode: u32,
    pub waiter_overlap_us: f64,
    pub waiter_count: usize,
    pub inputs_ready_before_dispatch_us: f64,
    pub recommended_gos_axis: String, // "S" | "O" | "G"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PageHandoffWait {
    pub task_id: usize,
    pub worker_id: usize,
    pub physical_page: u32,
    pub previous_owner_task_id: Option<usize>,
    pub wait_us: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageTraceAlignReport {
    pub span_us: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effective_clock_mhz: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clock_offset_bounds_ns: Option<[i64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clock_halfwidth_us: Option<f64>,
    pub target_window_us: [f64; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub minimum_bandwidth_sample: Option<AlignedPMSample>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aligned_pm_samples: Vec<AlignedPMSample>,
    pub top_blockers: Vec<AttributedBlocker>,
    pub wait_chain: Vec<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_page_waits: Vec<PageHandoffWait>,
}

/// Align software `globaltimer()` stage/role events with single-pass hardware PM bandwidth samples
/// via causal kernel-span bounds, and walk `unique_latest` producer wait chains (MAGOS §4.3).
pub fn align_stage_trace(req: &StageTraceAlignRequest) -> Result<StageTraceAlignReport, String> {
    if req.replay_passes > 1 {
        return Err(format!(
            "PM alignment requires single-pass collection (replay_passes=1), got {}",
            req.replay_passes
        ));
    }
    if req.dropped_samples > 0 {
        return Err(format!(
            "PM alignment rejected capture with {} dropped samples",
            req.dropped_samples
        ));
    }
    if req.events.is_empty() {
        return Err("stage trace events must not be empty".into());
    }

    let max_event_ts = |events: &[StageTraceEvent]| -> u64 {
        let mut max_ts = 0u64;
        for ev in events {
            for ts in [
                ev.dep_wait_begin_ns,
                ev.dep_ready_ns,
                ev.controller_dispatch_ns,
                ev.signal_publish_ns,
                ev.page_wait_begin_ns,
                ev.page_ready_ns,
                ev.page_release_end_ns,
            ]
            .into_iter()
            .flatten()
            {
                if ts > max_ts {
                    max_ts = ts;
                }
            }
        }
        max_ts
    };

    let normalized_storage: StageTraceAlignRequest;
    let mut effective_clock_mhz: Option<f64> = None;
    let req = if req.time_unit.trim().eq_ignore_ascii_case("cycles") {
        let max_raw = max_event_ts(&req.events);
        let raw_span = req.software_span_ns.unwrap_or(max_raw);
        if raw_span == 0 {
            return Err("stage trace with time_unit='cycles' must have span > 0 cycles".into());
        }
        let (ns_per_cycle, eff_mhz, hw_dur_cap) = match (req.hw_start_ns, req.hw_end_ns) {
            (Some(hw_s), Some(hw_e)) if hw_e > hw_s => {
                let hw_dur = hw_e - hw_s;
                let npc = (hw_dur as f64) / (raw_span as f64);
                (npc, 1000.0 / npc, Some(hw_dur))
            }
            _ => match req.clock_mhz {
                Some(mhz) if mhz.is_finite() && mhz > 0.0 => (1000.0 / mhz, mhz, None),
                _ => {
                    return Err(
                        "stage trace with time_unit='cycles' requires hw_start_ns..hw_end_ns or clock_mhz > 0"
                            .into(),
                    );
                }
            },
        };
        let scale_u64 = |v: u64| -> u64 { ((v as f64) * ns_per_cycle).round().max(0.0) as u64 };
        let scale_opt = |ov: Option<u64>| ov.map(scale_u64);
        let mut scaled_events = Vec::with_capacity(req.events.len());
        for ev in &req.events {
            let mut sev = ev.clone();
            sev.dep_wait_begin_ns = scale_opt(ev.dep_wait_begin_ns);
            sev.dep_ready_ns = scale_opt(ev.dep_ready_ns);
            sev.controller_dispatch_ns = scale_opt(ev.controller_dispatch_ns);
            sev.signal_publish_ns = scale_opt(ev.signal_publish_ns);
            sev.page_wait_begin_ns = scale_opt(ev.page_wait_begin_ns);
            sev.page_ready_ns = scale_opt(ev.page_ready_ns);
            sev.page_release_end_ns = scale_opt(ev.page_release_end_ns);
            scaled_events.push(sev);
        }
        let mut scaled_span = scale_u64(raw_span);
        if let Some(cap) = hw_dur_cap {
            if scaled_span > cap {
                scaled_span = cap;
            }
        }
        effective_clock_mhz = Some(eff_mhz);
        normalized_storage = StageTraceAlignRequest {
            origin_globaltimer_ns: req.origin_globaltimer_ns,
            time_unit: "ns".into(),
            clock_mhz: Some(eff_mhz),
            software_span_ns: Some(scaled_span),
            hw_start_ns: req.hw_start_ns,
            hw_end_ns: req.hw_end_ns,
            replay_passes: req.replay_passes,
            dropped_samples: req.dropped_samples,
            pm_samples: req.pm_samples.clone(),
            events: scaled_events,
            window_us: req.window_us,
        };
        &normalized_storage
    } else {
        req
    };

    let max_ev_ns = max_event_ts(&req.events);
    let span_ns = req.software_span_ns.unwrap_or(max_ev_ns);
    if span_ns == 0 {
        return Err("software trace span must be > 0 ns".into());
    }
    let span_us = (span_ns as f64) / 1000.0;

    let mut clock_bounds_ns: Option<[i64; 2]> = None;
    let mut halfwidth_us: Option<f64> = None;
    let mut aligned_pm = Vec::new();
    let mut min_pm: Option<AlignedPMSample> = None;

    if let (Some(hw_start), Some(hw_end)) = (req.hw_start_ns, req.hw_end_ns) {
        if hw_end < hw_start {
            return Err(format!("hw_end_ns ({hw_end}) < hw_start_ns ({hw_start})"));
        }
        let hw_dur = hw_end - hw_start;
        if hw_dur < span_ns {
            return Err(format!(
                "causal clock violation: hardware kernel duration ({hw_dur} ns) < software CTA span ({span_ns} ns)"
            ));
        }
        let low = (hw_start as i128) - (req.origin_globaltimer_ns as i128);
        let high = (hw_end as i128) - (req.origin_globaltimer_ns as i128) - (span_ns as i128);
        let low_i64 = low.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
        let high_i64 = high.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
        let hw_us = ((high_i64 - low_i64) as f64) / 2000.0;
        clock_bounds_ns = Some([low_i64, high_i64]);
        halfwidth_us = Some(hw_us);

        if req.pm_samples.len() >= 2 {
            let mut sorted = req.pm_samples.clone();
            sorted.sort_by_key(|s| s.timestamp_ns);
            let m = sorted.len();
            for i in 0..m {
                let left_ts = if i == 0 {
                    hw_start.min(sorted[0].timestamp_ns)
                } else {
                    (sorted[i - 1].timestamp_ns + sorted[i].timestamp_ns) / 2
                };
                let right_ts = if i + 1 == m {
                    hw_end.max(sorted[i].timestamp_ns)
                } else {
                    (sorted[i].timestamp_ns + sorted[i + 1].timestamp_ns) / 2
                };
                let dt_ns = right_ts.saturating_sub(left_ts);
                if dt_ns == 0 {
                    continue;
                }
                let bytes = (sorted[i].dram_read_bytes + sorted[i].dram_write_bytes).max(0.0);
                // bytes / ns == GB/s (1e9 B/s).
                let bw_gbps = bytes / (dt_ns as f64);
                let kernel_center_us =
                    (sorted[i].timestamp_ns.saturating_sub(hw_start) as f64) / 1000.0;
                let kernel_left_us = (left_ts.saturating_sub(hw_start) as f64) / 1000.0;
                let kernel_right_us = (right_ts.saturating_sub(hw_start) as f64) / 1000.0;

                // Causal support interval in software clock coordinates (MAGOS nsight.py:align_action):
                // t_sw = t_hw - origin - delta, with delta in [low, high] = [hw_start - origin, hw_start - origin + 2*halfwidth].
                // Thus kernel-relative t_k = t_hw - hw_start maps to [t_k - 2*hw_us, t_k], centered at t_k - hw_us.
                let sw_center = kernel_center_us - hw_us;
                let sup_start = kernel_left_us - 2.0 * hw_us;
                let sup_end = kernel_right_us;
                let boundary = sup_start < 0.0 || sup_end > span_us;

                let sample = AlignedPMSample {
                    index: i,
                    software_center_us: sw_center,
                    support_us: [sup_start.max(0.0), sup_end.min(span_us)],
                    bandwidth_gbps: bw_gbps,
                    boundary_crossing: boundary,
                };
                if !boundary {
                    let take = match &min_pm {
                        None => true,
                        Some(cur) => sample.bandwidth_gbps < cur.bandwidth_gbps,
                    };
                    if take {
                        min_pm = Some(sample.clone());
                    }
                }
                aligned_pm.push(sample);
            }
        }
    }

    let target_win = if let Some(w) = req.window_us {
        if !w[0].is_finite() || !w[1].is_finite() || w[1] <= w[0] {
            return Err("window_us must be finite with start < end".into());
        }
        w
    } else if let Some(ref mp) = min_pm {
        mp.support_us
    } else {
        [0.0, span_us]
    };

    // Index events by task_id for unique_latest attribution.
    let mut by_task: BTreeMap<usize, &StageTraceEvent> = BTreeMap::new();
    for ev in &req.events {
        by_task.insert(ev.task_id, ev);
    }

    // Determine unique_latest blocking producer for each task with observed wait.
    let mut unique_blocker: BTreeMap<usize, (usize, u64)> = BTreeMap::new(); // task_id -> (producer_id, signal_ns)
    let mut blocker_accum: BTreeMap<usize, (f64, usize)> = BTreeMap::new();

    for ev in &req.events {
        let (Some(w_begin_ns), Some(w_ready_ns)) = (ev.dep_wait_begin_ns, ev.dep_ready_ns) else {
            continue;
        };
        if w_ready_ns <= w_begin_ns || ev.parents.is_empty() {
            continue;
        }
        let mut all_observed = true;
        let mut latest_ns = 0u64;
        let mut latest_pid = 0usize;
        let mut tied = false;

        for (idx, &pid) in ev.parents.iter().enumerate() {
            let Some(pev) = by_task.get(&pid) else {
                all_observed = false;
                break;
            };
            let Some(sig_ns) = pev.signal_publish_ns else {
                all_observed = false;
                break;
            };
            if idx == 0 || sig_ns > latest_ns {
                latest_ns = sig_ns;
                latest_pid = pid;
                tied = false;
            } else if sig_ns == latest_ns && pid != latest_pid {
                tied = true;
            }
        }
        if !all_observed || tied || latest_ns < w_begin_ns || latest_ns > w_ready_ns {
            continue;
        }
        unique_blocker.insert(ev.task_id, (latest_pid, latest_ns));

        let ov_start = ((w_begin_ns as f64) / 1000.0).max(target_win[0]);
        let ov_end = ((latest_ns as f64) / 1000.0).min(target_win[1]);
        if ov_end > ov_start {
            let entry = blocker_accum.entry(latest_pid).or_insert((0.0, 0));
            entry.0 += ov_end - ov_start;
            entry.1 += 1;
        }
    }

    let mut top_blockers: Vec<AttributedBlocker> = blocker_accum
        .into_iter()
        .map(|(pid, (wait_us, cnt))| {
            let (opcode, slack_us, axis) = if let Some(pev) = by_task.get(&pid) {
                let latest_in_ns = pev
                    .parents
                    .iter()
                    .filter_map(|p| by_task.get(p).and_then(|x| x.signal_publish_ns))
                    .max()
                    .unwrap_or(0);
                let disp_ns = pev
                    .controller_dispatch_ns
                    .or(pev.dep_wait_begin_ns)
                    .unwrap_or(0);
                let slack = if disp_ns > latest_in_ns {
                    ((disp_ns - latest_in_ns) as f64) / 1000.0
                } else {
                    0.0
                };
                // Recommend GOS axis from causal timing slack (MAGOS §3.2):
                // Large queue dispatch slack -> "S" (hoist/migrate in FIFO);
                // Otherwise if producer has multiple consumers waiting on full tile -> "G"/"O".
                let ax = if slack > 1.0 {
                    "S"
                } else if cnt >= 2 {
                    "G"
                } else {
                    "O"
                };
                (pev.opcode, slack, ax.to_string())
            } else {
                (0, 0.0, "O".to_string())
            };
            AttributedBlocker {
                producer_task_id: pid,
                opcode,
                waiter_overlap_us: wait_us,
                waiter_count: cnt,
                inputs_ready_before_dispatch_us: slack_us,
                recommended_gos_axis: axis,
            }
        })
        .collect();
    top_blockers.sort_by(|a, b| {
        b.waiter_overlap_us
            .partial_cmp(&a.waiter_overlap_us)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.producer_task_id.cmp(&b.producer_task_id))
    });
    top_blockers.truncate(8);

    // Walk backward wait chain starting from the heaviest waiter of the top blocking producer.
    let mut wait_chain = Vec::new();
    if let Some(top_prod) = top_blockers.first().map(|b| b.producer_task_id) {
        let start_waiter = req
            .events
            .iter()
            .filter(|ev| unique_blocker.get(&ev.task_id).map(|x| x.0) == Some(top_prod))
            .max_by_key(|ev| {
                ev.dep_ready_ns
                    .unwrap_or(0)
                    .saturating_sub(ev.dep_wait_begin_ns.unwrap_or(0))
            })
            .map(|ev| ev.task_id);
        if let Some(mut cur) = start_waiter {
            let mut visited = BTreeSet::new();
            while visited.insert(cur) {
                wait_chain.push(cur);
                if let Some(&(prod, _)) = unique_blocker.get(&cur) {
                    cur = prod;
                } else {
                    break;
                }
            }
        }
    }

    // Physical shared-page handoff waits on the same (worker_id, physical_page) ordered by queue_index.
    let mut by_worker_page: BTreeMap<(usize, u32), Vec<&StageTraceEvent>> = BTreeMap::new();
    for ev in &req.events {
        if let Some(pg) = ev.physical_page {
            by_worker_page
                .entry((ev.worker_id, pg))
                .or_default()
                .push(ev);
        }
    }
    let mut page_waits = Vec::new();
    for ((wid, pg), mut list) in by_worker_page {
        list.sort_by_key(|ev| ev.queue_index);
        for idx in 0..list.len() {
            let ev = list[idx];
            let (Some(wb), Some(wr)) = (ev.page_wait_begin_ns, ev.page_ready_ns) else {
                continue;
            };
            if wr <= wb {
                continue;
            }
            let ov_s = ((wb as f64) / 1000.0).max(target_win[0]);
            let ov_e = ((wr as f64) / 1000.0).min(target_win[1]);
            if ov_e <= ov_s {
                continue;
            }
            let prev_owner = if idx > 0 {
                Some(list[idx - 1].task_id)
            } else {
                None
            };
            page_waits.push(PageHandoffWait {
                task_id: ev.task_id,
                worker_id: wid,
                physical_page: pg,
                previous_owner_task_id: prev_owner,
                wait_us: ((wr - wb) as f64) / 1000.0,
            });
        }
    }
    page_waits.sort_by(|a, b| {
        b.wait_us
            .partial_cmp(&a.wait_us)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.task_id.cmp(&b.task_id))
    });
    page_waits.truncate(5);

    Ok(StageTraceAlignReport {
        span_us,
        effective_clock_mhz,
        clock_offset_bounds_ns: clock_bounds_ns,
        clock_halfwidth_us: halfwidth_us,
        target_window_us: target_win,
        minimum_bandwidth_sample: min_pm,
        aligned_pm_samples: aligned_pm,
        top_blockers,
        wait_chain,
        top_page_waits: page_waits,
    })
}

fn selftest_stage_trace_alignment() -> bool {
    let req = StageTraceAlignRequest {
        origin_globaltimer_ns: 1_000_000,
        time_unit: String::new(),
        clock_mhz: None,
        software_span_ns: Some(100_000), // 100 us
        hw_start_ns: Some(1_002_000),
        hw_end_ns: Some(1_106_000), // 104 us -> halfwidth = 2.0 us
        replay_passes: 1,
        dropped_samples: 0,
        pm_samples: vec![
            PMSampleInput {
                timestamp_ns: 1_015_000,
                dram_read_bytes: 20_000_000.0,
                dram_write_bytes: 0.0,
            },
            PMSampleInput {
                timestamp_ns: 1_055_000,
                dram_read_bytes: 1_000_000.0,
                dram_write_bytes: 0.0,
            }, // dip!
            PMSampleInput {
                timestamp_ns: 1_090_000,
                dram_read_bytes: 20_000_000.0,
                dram_write_bytes: 0.0,
            },
        ],
        events: vec![
            StageTraceEvent {
                task_id: 10,
                worker_id: 0,
                queue_index: 0,
                opcode: 1,
                role: "storer".into(),
                stage: "up_proj".into(),
                dep_wait_begin_ns: None,
                dep_ready_ns: None,
                controller_dispatch_ns: Some(25_000), // 25 us queue delay before dispatch -> axis "S"
                signal_publish_ns: Some(65_000),
                parents: vec![],
                physical_page: Some(0),
                page_wait_begin_ns: None,
                page_ready_ns: None,
                page_release_end_ns: Some(65_000),
            },
            StageTraceEvent {
                task_id: 20,
                worker_id: 1,
                queue_index: 0,
                opcode: 2,
                role: "dependent_loader".into(),
                stage: "down_proj".into(),
                dep_wait_begin_ns: Some(20_000),
                dep_ready_ns: Some(66_000),
                controller_dispatch_ns: Some(18_000),
                signal_publish_ns: Some(95_000),
                parents: vec![10],
                physical_page: None,
                page_wait_begin_ns: None,
                page_ready_ns: None,
                page_release_end_ns: None,
            },
        ],
        window_us: None,
    };
    let cycles_req = StageTraceAlignRequest {
        origin_globaltimer_ns: 1_000_000,
        time_unit: "cycles".into(),
        clock_mhz: None,
        software_span_ns: Some(200_000),
        hw_start_ns: Some(1_000_000),
        hw_end_ns: Some(1_100_000), // 100 us -> effective_clock_mhz = 2000.0
        replay_passes: 1,
        dropped_samples: 0,
        pm_samples: vec![],
        events: vec![
            StageTraceEvent {
                task_id: 1,
                worker_id: 0,
                queue_index: 0,
                opcode: 1,
                role: "producer".into(),
                stage: "load".into(),
                dep_wait_begin_ns: None,
                dep_ready_ns: None,
                controller_dispatch_ns: Some(40_000),
                signal_publish_ns: Some(120_000),
                parents: vec![],
                physical_page: None,
                page_wait_begin_ns: None,
                page_ready_ns: None,
                page_release_end_ns: None,
            },
            StageTraceEvent {
                task_id: 2,
                worker_id: 1,
                queue_index: 0,
                opcode: 2,
                role: "consumer".into(),
                stage: "mma".into(),
                dep_wait_begin_ns: Some(50_000),
                dep_ready_ns: Some(124_000),
                controller_dispatch_ns: Some(48_000),
                signal_publish_ns: Some(190_000),
                parents: vec![1],
                physical_page: None,
                page_wait_begin_ns: None,
                page_ready_ns: None,
                page_release_end_ns: None,
            },
        ],
        window_us: None,
    };
    let cycles_ok = match align_stage_trace(&cycles_req) {
        Ok(crep) => {
            crep.effective_clock_mhz
                .map(|m| (m - 2000.0).abs() < 1e-6)
                .unwrap_or(false)
                && (crep.span_us - 100.0).abs() < 1e-6
                && crep.top_blockers.first().map(|b| b.producer_task_id) == Some(1)
        }
        Err(_) => false,
    };
    let ns_ok = match align_stage_trace(&req) {
        Ok(rep) => {
            rep.clock_halfwidth_us == Some(2.0)
                && rep.minimum_bandwidth_sample.as_ref().map(|s| s.index) == Some(1)
                && rep.top_blockers.first().map(|b| b.producer_task_id) == Some(10)
                && rep
                    .top_blockers
                    .first()
                    .map(|b| b.recommended_gos_axis.as_str())
                    == Some("S")
                && rep.wait_chain == vec![20, 10]
        }
        Err(_) => false,
    };
    ns_ok && cycles_ok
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
            l2_cache_bytes: None,
            num_l2_partitions: None,
            ..Default::default()
        }
    }

    #[test]
    fn test_swizzleperf_partitioned_l2_and_single_slice_prescriptions() {
        let mut xcd_arch = sample_arch();
        xcd_arch.num_cus = Some(304);
        xcd_arch.l2_cache_bytes = Some(32 * 1024 * 1024); // 32 MiB total -> 4 MiB / XCD
        xcd_arch.num_l2_partitions = Some(8);
        let rep = analyze_profile(&ProfileAnalyzeRequest {
            backend: "rocprofv3".into(),
            arch_spec: Some(xcd_arch.clone()),
            kernels: vec![ProfileKernelInput {
                name: "gemm_large".into(),
                device_time_us: Some(120.0),
                grid_ctas: Some(2048),
                threads_per_block: Some(256),
                registers_per_thread: Some(64),
                shared_mem_bytes: Some(32768),
                l2_hit_pct: Some(38.0),
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();
        let joined = rep.kernels[0].recommended_levers.join(" | ");
        assert!(
            joined.contains("SwizzlePerf"),
            "missing SwizzlePerf: {joined}"
        );
        assert!(
            joined.contains("pid % 8"),
            "missing XCD modulo remap: {joined}"
        );
        assert!(
            joined.contains("2048 KiB"),
            "missing 50% partition budget: {joined}"
        );

        // Single-wave grid (grid_ctas <= num_cus) must NOT emit swizzling churn advice.
        let small = analyze_profile(&ProfileAnalyzeRequest {
            backend: "rocprofv3".into(),
            arch_spec: Some(xcd_arch),
            kernels: vec![ProfileKernelInput {
                name: "gemm_tiny".into(),
                device_time_us: Some(20.0),
                grid_ctas: Some(128),
                threads_per_block: Some(256),
                registers_per_thread: Some(64),
                shared_mem_bytes: Some(32768),
                l2_hit_pct: Some(38.0),
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();
        assert!(
            !small.kernels[0]
                .recommended_levers
                .iter()
                .any(|l| l.contains("SwizzlePerf")),
            "unexpected SwizzlePerf on single-wave grid: {:?}",
            small.kernels[0].recommended_levers
        );

        // Single-partition L2 with known size gives 50% L2 working-set budget.
        let mut single_arch = sample_arch();
        single_arch.l2_cache_bytes = Some(48 * 1024 * 1024);
        single_arch.num_l2_partitions = Some(1);
        let srep = analyze_profile(&ProfileAnalyzeRequest {
            backend: "ncu".into(),
            arch_spec: Some(single_arch),
            kernels: vec![ProfileKernelInput {
                name: "gemm_single_l2".into(),
                device_time_us: Some(80.0),
                grid_ctas: Some(512),
                threads_per_block: Some(256),
                registers_per_thread: Some(64),
                shared_mem_bytes: Some(32768),
                l2_hit_pct: Some(42.0),
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();
        let sjoined = srep.kernels[0].recommended_levers.join(" | ");
        assert!(
            sjoined.contains("24576 KiB"),
            "expected 50% L2 budget: {sjoined}"
        );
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
                    StallSample {
                        reason: "long_scoreboard".into(),
                        pct: 34.0,
                    },
                    StallSample {
                        reason: "barrier".into(),
                        pct: 21.0,
                    },
                    StallSample {
                        reason: "short_scoreboard".into(),
                        pct: 15.0,
                    },
                    StallSample {
                        reason: "not_selected".into(),
                        pct: 4.0,
                    },
                ],
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();
        let k = &rep.kernels[0];
        let joined = k.recommended_levers.join("\n");
        assert!(
            joined.contains("cp.async"),
            "expected long_scoreboard lever: {joined}"
        );
        assert!(
            joined.contains("O_L/O_R"),
            "expected barrier lever: {joined}"
        );
        assert!(
            joined.contains("XOR swizzling"),
            "expected bank conflict lever: {joined}"
        );
        assert!(
            joined.contains("Low L2 hit rate"),
            "expected L2 hit lever: {joined}"
        );
        assert!(
            !joined.contains("not_selected"),
            "low-pct stall should be ignored: {joined}"
        );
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
        assert!(
            !joined_zero.contains("STALL_005"),
            "0.0 WSM should not trigger STALL_005: {joined_zero}"
        );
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
        assert!(rep
            .warnings
            .iter()
            .any(|w| w.contains("mcprofiler_invalid_duty_overflow")));
        assert!(k
            .warnings
            .iter()
            .any(|w| w.contains("mcprofiler_invalid_duty_overflow")));
        assert_eq!(
            k.recommended_levers
                .iter()
                .filter(|l| l.contains("Low L2 hit rate"))
                .count(),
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

    #[test]
    fn null_sequences_and_underprobed_ceiling_warnings() {
        let raw_null_all = r#"{
            "backend": "mcprofiler",
            "kernels": null,
            "collector_missing_dimensions": null,
            "collector_warnings": null
        }"#;
        let req_empty: ProfileAnalyzeRequest = serde_json::from_str(raw_null_all).unwrap();
        let rep_empty = analyze_profile(&req_empty).unwrap();
        assert_eq!(rep_empty.coverage.kernels_analyzed, 0);

        let raw_null_inner = r#"{
            "backend": "mcprofiler",
            "arch_spec": {
                "name": "underprobed-gpu",
                "peak_gflops": 50000.0,
                "copy_bandwidth_gbps": 800.0,
                "launch_floor_us": 5.0
            },
            "kernels": [{
                "name": "gemm_kernel",
                "device_time_us": 2250.0,
                "flops": 412316860416.0,
                "dram_bytes": 192937984.0,
                "stall_top": null,
                "raw_metrics": null
            }],
            "collector_missing_dimensions": null,
            "collector_warnings": null
        }"#;
        let req: ProfileAnalyzeRequest = serde_json::from_str(raw_null_inner).unwrap();
        let rep = analyze_profile(&req).unwrap();
        assert!(rep
            .warnings
            .iter()
            .any(|w| w.contains("arch_spec_ceiling_underestimated")));
        assert!(rep.kernels[0]
            .warnings
            .iter()
            .any(|w| w.contains("arch_spec_ceiling_underestimated")));
    }

    #[test]
    fn test_cross_layer_glue_comm_and_phase_cycle_levers() {
        let mut raw = BTreeMap::new();
        raw.insert("implicit_glue_pct".into(), 14.5);
        raw.insert("comm_overlap_ratio".into(), 0.42);
        raw.insert("phase_gmem_wait_pct".into(), 48.0);
        raw.insert("phase_shmem_wait_pct".into(), 31.0);
        let rep = analyze_profile(&ProfileAnalyzeRequest {
            backend: "custom".into(),
            arch_spec: Some(sample_arch()),
            kernels: vec![ProfileKernelInput {
                name: "k_layers".into(),
                device_time_us: Some(40.0),
                raw_metrics: raw,
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();
        let levers = rep.kernels[0].recommended_levers.join("\n");
        assert!(
            levers.contains("Framework implicit glue"),
            "missing glue lever: {levers}"
        );
        assert!(
            levers.contains("STALL_007"),
            "missing comm overlap lever: {levers}"
        );
        assert!(
            levers.contains("global-memory wait"),
            "missing gmem wait lever: {levers}"
        );
        assert!(
            levers.contains("shared-memory/barrier wait"),
            "missing shmem wait lever: {levers}"
        );
    }

    #[test]
    fn test_max_threads_per_block_boundary_and_unified_bw_warning() {
        let arch = ArchSpec {
            name: Some("c600".into()),
            num_cus: Some(80),
            max_threads_per_cu: Some(2048),
            max_threads_per_block: Some(1024),
            max_regs_per_cu: Some(65536),
            max_shared_mem_per_cu_bytes: Some(131072),
            max_blocks_per_cu: Some(32),
            copy_bandwidth_gbps: Some(822.09),
            pure_read_bandwidth_gbps: Some(1018.0),
            launch_floor_us: Some(4.0),
            ..Default::default()
        };
        // 1024 threads/block is valid (2 CTAs/CU).
        let ok_occ = analyze_occupancy(
            &ProfileKernelInput {
                name: "k_1024".into(),
                threads_per_block: Some(1024),
                registers_per_thread: Some(8),
                shared_mem_bytes: Some(0),
                ..Default::default()
            },
            &arch,
            &[],
        );
        assert_eq!(ok_occ.resident_ctas_per_cu, Some(2));
        // 1025 and 1536 threads/block exceed max_threads_per_block=1024 -> 0 CTAs/CU.
        for bad_t in [1025u64, 1536u64] {
            let bad_occ = analyze_occupancy(
                &ProfileKernelInput {
                    name: format!("k_{bad_t}"),
                    threads_per_block: Some(bad_t),
                    registers_per_thread: Some(8),
                    shared_mem_bytes: Some(0),
                    ..Default::default()
                },
                &arch,
                &[],
            );
            assert_eq!(bad_occ.resident_ctas_per_cu, Some(0));
            assert_eq!(bad_occ.resident_threads_per_cu, Some(0));
            assert_eq!(bad_occ.occupancy_pct, Some(0.0));
            assert!(bad_occ.limiting_factor.contains("threads"));
        }
        // 1 GiB / 1120 us (958.7 GB/s) exceeds copy BW (822.09) but is under pure_read BW (1018) -> no warning!
        let rep = analyze_profile(&ProfileAnalyzeRequest {
            backend: "custom".into(),
            arch_spec: Some(arch),
            kernels: vec![ProfileKernelInput {
                name: "k_read".into(),
                device_time_us: Some(1120.0),
                dram_bytes: Some((1u64 << 30) as f64),
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();
        assert!(
            !rep.warnings
                .iter()
                .any(|w| w.contains("arch_spec_ceiling_underestimated")),
            "unexpected ceiling warning when directional ceiling covers bandwidth: {:?}",
            rep.warnings
        );
    }
}
