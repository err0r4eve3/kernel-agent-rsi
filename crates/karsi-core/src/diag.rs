//! Deterministic compiler, sanitizer, and end-to-end Amdahl diagnostics.
//!
//! Covers:
//! - `ptxas -v` register/smem/lmem/spill parsing
//! - `compute-sanitizer` (`memcheck` / `racecheck` / `initcheck` / `synccheck`) parsing
//! - Amdahl end-to-end speedup ranking for model-level operator profiles

use std::collections::BTreeSet;

use regex::Regex;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PtxasKernelInfo {
    pub name: String,
    pub registers_per_thread: Option<u64>,
    pub smem_bytes: u64,
    pub lmem_bytes: u64,
    pub spill_stores_bytes: u64,
    pub spill_loads_bytes: u64,
    pub cmem_bytes: u64,
    pub has_spills: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PtxasReport {
    pub kernels: Vec<PtxasKernelInfo>,
    pub has_spills: bool,
    pub total_spill_bytes: u64,
    pub max_registers_per_thread: Option<u64>,
    pub warnings: Vec<String>,
}

/// Parses `nvcc --ptxas-options=-v` output into structured per-kernel resource usage.
pub fn parse_ptxas_output(stderr: &str) -> PtxasReport {
    let re_compile = Regex::new(r"Compiling entry function '([^']+)'").unwrap();
    let re_fn_props =
        Regex::new(r"(?i)Function\s+properties\s+for\s+['`]?([A-Za-z0-9_:$<>]+)['`]?").unwrap();
    let re_regs = Regex::new(r"\bUsed\s+(\d+)\s+registers\b").unwrap();
    let re_smem = Regex::new(r"(\d+)\s+bytes\s+smem").unwrap();
    let re_lmem = Regex::new(r"(\d+)\s+bytes\s+lmem").unwrap();
    let re_stack_frame = Regex::new(r"(?i)(\d+)\s+bytes?\s+stack\s+frame").unwrap();
    let re_spill_store = Regex::new(r"(?i)(\d+)\s+bytes?\s+spill\s+stores?").unwrap();
    let re_spill_load = Regex::new(r"(?i)(\d+)\s+bytes?\s+spill\s+loads?").unwrap();
    let re_cmem = Regex::new(r"(\d+)\s+bytes\s+cmem\[0\]").unwrap();

    let mut kernels: Vec<PtxasKernelInfo> = Vec::new();
    let mut current_name: Option<String> = None;
    let mut pending_stack = 0u64;
    let mut pending_spill_s = 0u64;
    let mut pending_spill_l = 0u64;

    for line in stderr.lines() {
        if let Some(caps) = re_compile.captures(line) {
            current_name = Some(caps[1].to_string());
            pending_stack = 0;
            pending_spill_s = 0;
            pending_spill_l = 0;
            continue;
        }
        if let Some(caps) = re_fn_props.captures(line) {
            if current_name.is_none() {
                current_name = Some(caps[1].to_string());
            }
            continue;
        }
        if !re_regs.is_match(line) {
            if let Some(sf) = re_stack_frame
                .captures(line)
                .and_then(|c| c[1].parse::<u64>().ok())
            {
                pending_stack = pending_stack.max(sf);
            }
            if let Some(ss) = re_spill_store
                .captures(line)
                .and_then(|c| c[1].parse::<u64>().ok())
            {
                pending_spill_s = pending_spill_s.max(ss);
            }
            if let Some(sl) = re_spill_load
                .captures(line)
                .and_then(|c| c[1].parse::<u64>().ok())
            {
                pending_spill_l = pending_spill_l.max(sl);
            }
            continue;
        }
        let regs = re_regs
            .captures(line)
            .and_then(|c| c[1].parse::<u64>().ok());
        let smem = re_smem
            .captures(line)
            .and_then(|c| c[1].parse::<u64>().ok())
            .unwrap_or(0);
        let stack = re_stack_frame
            .captures(line)
            .and_then(|c| c[1].parse::<u64>().ok())
            .unwrap_or(0)
            .max(pending_stack);
        let lmem = re_lmem
            .captures(line)
            .and_then(|c| c[1].parse::<u64>().ok())
            .unwrap_or(0)
            .max(stack);
        let spill_s = re_spill_store
            .captures(line)
            .and_then(|c| c[1].parse::<u64>().ok())
            .unwrap_or(0)
            .max(pending_spill_s);
        let spill_l = re_spill_load
            .captures(line)
            .and_then(|c| c[1].parse::<u64>().ok())
            .unwrap_or(0)
            .max(pending_spill_l);
        let cmem = re_cmem
            .captures(line)
            .and_then(|c| c[1].parse::<u64>().ok())
            .unwrap_or(0);
        let has_spills = spill_s > 0 || spill_l > 0 || lmem > 0 || stack > 0;
        let name = current_name
            .take()
            .unwrap_or_else(|| format!("kernel_{}", kernels.len()));
        pending_stack = 0;
        pending_spill_s = 0;
        pending_spill_l = 0;
        kernels.push(PtxasKernelInfo {
            name,
            registers_per_thread: regs,
            smem_bytes: smem,
            lmem_bytes: lmem,
            spill_stores_bytes: spill_s,
            spill_loads_bytes: spill_l,
            cmem_bytes: cmem,
            has_spills,
        });
    }

    let mut total_spill_bytes = 0u64;
    let mut max_regs: Option<u64> = None;
    let mut warnings = Vec::new();
    for k in &kernels {
        total_spill_bytes += k.spill_stores_bytes + k.spill_loads_bytes;
        if let Some(r) = k.registers_per_thread {
            max_regs = Some(max_regs.map_or(r, |m| m.max(r)));
            if r >= 128 {
                warnings.push(format!(
                    "kernel '{}' uses {r} registers/thread (>=128 may sharply limit occupancy)",
                    k.name
                ));
            }
        }
        if k.has_spills {
            warnings.push(format!(
                "kernel '{}' spilled registers (lmem={}B, spill_stores={}B, spill_loads={}B)",
                k.name, k.lmem_bytes, k.spill_stores_bytes, k.spill_loads_bytes
            ));
        }
    }

    let has_spills = kernels.iter().any(|k| k.has_spills);
    PtxasReport {
        kernels,
        has_spills,
        total_spill_bytes,
        max_registers_per_thread: max_regs,
        warnings,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SanitizerReport {
    pub passed: bool,
    pub error_count: u64,
    pub hazard_categories: Vec<String>,
    pub excerpts: Vec<String>,
}

/// Parses NVIDIA `compute-sanitizer` (`memcheck` / `racecheck` / `initcheck` / `synccheck`) output.
/// Fails closed (`passed = false`, category `missing_summary`) when no `ERROR SUMMARY` / `RACECHECK SUMMARY`
/// line is present so empty or truncated logs cannot silently pass.
pub fn parse_sanitizer_output(output: &str) -> SanitizerReport {
    let re_summary = Regex::new(r"(?i)ERROR\s+SUMMARY:\s*(\d+)\s+errors?").unwrap();
    let re_race_summary = Regex::new(
        r"(?i)RACECHECK\s+SUMMARY:\s*(\d+)\s+hazards?\s+displayed(?:\s*\((\d+)\s+errors?)?",
    )
    .unwrap();
    let mut summary_count: Option<u64> = None;
    let mut saw_summary = false;
    let mut cats = BTreeSet::new();
    let mut excerpts = Vec::new();

    for raw in output.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(caps) = re_race_summary.captures(line) {
            saw_summary = true;
            let hazards = caps[1].parse::<u64>().unwrap_or(0);
            let errs = caps
                .get(2)
                .and_then(|m| m.as_str().parse::<u64>().ok())
                .unwrap_or(0);
            let rc_total = hazards.max(errs);
            summary_count = Some(summary_count.map_or(rc_total, |prev| prev.max(rc_total)));
            if rc_total > 0 {
                cats.insert("racecheck_hazard".to_string());
                if excerpts.len() < 12 {
                    excerpts.push(line.chars().take(160).collect());
                }
            }
            continue;
        }
        if let Some(caps) = re_summary.captures(line) {
            saw_summary = true;
            if let Ok(ec) = caps[1].parse::<u64>() {
                summary_count = Some(summary_count.map_or(ec, |prev| prev.max(ec)));
            }
            continue;
        }
        let low = line.to_ascii_lowercase();
        let mut matched = false;
        if low.contains("invalid __global__")
            || low.contains("invalid __shared__")
            || low.contains("invalid __local__")
            || low.contains("out-of-bounds")
            || low.contains("misaligned address")
        {
            cats.insert("memcheck_oob".to_string());
            matched = true;
        }
        if low.contains("hazard") || low.contains("racecheck") && low.contains("error") {
            cats.insert("racecheck_hazard".to_string());
            matched = true;
        }
        if low.contains("uninitialized") {
            cats.insert("initcheck_uninit".to_string());
            matched = true;
        }
        if low.contains("divergent")
            || low.contains("barrier") && low.contains("error")
            || low.contains("synccheck") && low.contains("error")
        {
            cats.insert("synccheck_divergence".to_string());
            matched = true;
        }
        if (matched || low.contains("========= error")) && excerpts.len() < 12 {
            let trimmed: String = line.chars().take(160).collect();
            if !trimmed.is_empty() {
                excerpts.push(trimmed);
            }
        }
    }

    if !saw_summary && cats.is_empty() {
        cats.insert("missing_summary".to_string());
    }
    let cat_floor = cats.len() as u64;
    let inferred = match summary_count {
        Some(n) => n.max(cat_floor),
        None => cat_floor.max(1),
    };
    let passed = saw_summary && inferred == 0 && cats.is_empty();
    SanitizerReport {
        passed,
        error_count: inferred,
        hazard_categories: cats.into_iter().collect(),
        excerpts,
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AmdahlOpInput {
    pub name: String,
    pub duration_us: f64,
    #[serde(default)]
    pub speedup_cap: Option<f64>,
    #[serde(default)]
    pub launch_floor_us: Option<f64>,
    #[serde(default)]
    pub patchable: Option<bool>,
    #[serde(default)]
    pub non_patchable_kind: Option<String>,
    #[serde(default)]
    pub source_file: Option<String>,
    #[serde(default)]
    pub source_line: Option<usize>,
    #[serde(default)]
    pub source_symbol: Option<String>,
    #[serde(default)]
    pub resolution_method: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AmdahlOpRanked {
    pub rank: usize,
    pub name: String,
    pub duration_us: f64,
    pub share_pct: f64,
    pub theoretical_ceiling: f64,
    pub capped_ceiling: f64,
    pub speedup_cap_used: f64,
    pub below_launch_floor: bool,
    pub patchable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub non_patchable_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_line: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_symbol: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution_method: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AmdahlRankReport {
    pub total_duration_us: f64,
    pub patchable_share_pct: f64,
    pub non_patchable_share_pct: f64,
    pub ranked: Vec<AmdahlOpRanked>,
}

/// Ranks operators by Amdahl end-to-end speedup leverage (descending capped ceiling),
/// placing patchable operators ahead of non-patchable ones (locked at 1.0x ceiling).
pub fn amdahl_rank(ops: &[AmdahlOpInput]) -> Result<AmdahlRankReport, String> {
    if ops.is_empty() {
        return Ok(AmdahlRankReport {
            total_duration_us: 0.0,
            patchable_share_pct: 0.0,
            non_patchable_share_pct: 0.0,
            ranked: Vec::new(),
        });
    }
    let mut total = 0.0;
    let mut patchable_dur = 0.0;
    let mut non_patchable_dur = 0.0;
    for op in ops {
        if !op.duration_us.is_finite() || op.duration_us < 0.0 {
            return Err(format!(
                "duration_us must be finite and >= 0 for op '{}', got {}",
                op.name, op.duration_us
            ));
        }
        total += op.duration_us;
        if op.patchable.unwrap_or(true) {
            patchable_dur += op.duration_us;
        } else {
            non_patchable_dur += op.duration_us;
        }
    }
    if total <= 0.0 {
        return Err("total duration_us must be > 0".into());
    }

    let mut ranked: Vec<AmdahlOpRanked> = ops
        .iter()
        .map(|op| {
            let frac = (op.duration_us / total).clamp(0.0, 1.0);
            let is_patchable = op.patchable.unwrap_or(true);
            let (cap, theoretical, capped) = if !is_patchable {
                (1.0, 1.0, 1.0)
            } else {
                let c = op
                    .speedup_cap
                    .filter(|v| v.is_finite() && *v > 1.0)
                    .unwrap_or(4.0);
                let theo = if frac >= 1.0 {
                    f64::INFINITY
                } else {
                    1.0 / (1.0 - frac)
                };
                let cap_ceil = 1.0 / ((1.0 - frac) + frac / c);
                let theo_clamped = if theo.is_finite() { theo } else { 1_000_000.0 };
                (c, theo_clamped, cap_ceil)
            };
            let below_floor = op
                .launch_floor_us
                .map(|lf| lf.is_finite() && op.duration_us < lf)
                .unwrap_or(false);
            AmdahlOpRanked {
                rank: 0,
                name: op.name.clone(),
                duration_us: op.duration_us,
                share_pct: frac * 100.0,
                theoretical_ceiling: theoretical,
                capped_ceiling: capped,
                speedup_cap_used: cap,
                below_launch_floor: below_floor,
                patchable: is_patchable,
                non_patchable_kind: op.non_patchable_kind.clone(),
                source_file: op.source_file.clone(),
                source_line: op.source_line,
                source_symbol: op.source_symbol.clone(),
                resolution_method: op.resolution_method.clone(),
            }
        })
        .collect();

    ranked.sort_by(|a, b| {
        b.patchable
            .cmp(&a.patchable)
            .then_with(|| b.capped_ceiling.total_cmp(&a.capped_ceiling))
            .then_with(|| b.duration_us.total_cmp(&a.duration_us))
    });
    for (i, item) in ranked.iter_mut().enumerate() {
        item.rank = i + 1;
    }

    Ok(AmdahlRankReport {
        total_duration_us: total,
        patchable_share_pct: (patchable_dur / total) * 100.0,
        non_patchable_share_pct: (non_patchable_dur / total) * 100.0,
        ranked,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompilerErrorItem {
    #[serde(default)]
    pub file: String,
    #[serde(default)]
    pub line: usize,
    #[serde(default)]
    pub col: usize,
    pub severity: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompilerResourceInfo {
    pub name: String,
    pub registers_per_thread: Option<u64>,
    pub sgprs: Option<u64>,
    #[serde(default)]
    pub agprs: Option<u64>,
    pub smem_bytes: u64,
    pub spill_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub static_max_warps: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompilerDiagReport {
    pub ptxas: PtxasReport,
    pub generic_resources: Vec<CompilerResourceInfo>,
    pub has_spills: bool,
    pub max_registers_per_thread: Option<u64>,
    pub total_errors: usize,
    pub errors: Vec<CompilerErrorItem>,
    pub compressed_digest: String,
    pub omitted_lines: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mma_inst_count: Option<u64>,
}

/// Parses compiler diagnostics across `nvcc/ptxas` and Clang/LLVM/HIP/MACA (`mxcc`/`hipcc`/`amdgpu`),
/// deduplicating actionable errors and compressing output to <= 15 lines for slow-LLM repair loops.
pub fn parse_compiler_diag(stderr: &str, max_errors: usize) -> CompilerDiagReport {
    let cap = if max_errors == 0 { 8 } else { max_errors };
    let ptxas = parse_ptxas_output(stderr);

    let re_diag =
        Regex::new(r"^(?:([^:\s][^:]*):(\d+):(?:(\d+):)?\s*)?(fatal error|error):\s*(.+)$")
            .unwrap();
    let re_fn_props =
        Regex::new(r"(?i)function\s+properties\s+for\s+['`]?([A-Za-z0-9_:$<>]+)['`]?").unwrap();
    let re_fn_hdr =
        Regex::new(r"(?:Compiling entry function|kernel|function)\s+['`]?([A-Za-z0-9_:$<>]+)['`]?")
            .unwrap();
    let re_ptxas_used = Regex::new(r"\bUsed\s+\d+\s+registers\b").unwrap();
    let re_used_mt = Regex::new(r"(?i)\bUsed\s+(\d+)\s+MTregisters?\b").unwrap();
    let re_used_st = Regex::new(r"(?i)\b(\d+)\s+STregisters?\b").unwrap();
    let re_vgpr =
        Regex::new(r"(?i)\b(?:vgpr[s]?|mt(?:reg(?:isters?)?)?|registers?)\s*[:=]?\s*(\d+)\b")
            .unwrap();
    let re_mt_short = Regex::new(r"\b(\d+)\s+MT\b").unwrap();
    let re_sgpr =
        Regex::new(r"(?i)\b(?:sgpr[s]?|st(?:reg(?:isters?)?)?)\s*[:=]?\s*(\d+)\b").unwrap();
    let re_st_short = Regex::new(r"\b(\d+)\s+ST\b").unwrap();
    let re_agpr = Regex::new(r"(?i)\bagpr[s]?\s*[:=]?\s*(\d+)\b").unwrap();
    let re_lds = Regex::new(
        r"(?i)\b(?:lds|smem|wsm|bsm|group_segment_fixed_size|shared(?:\s+mem(?:ory)?)?)\s*[:=]?\s*(\d+)\s*(kib|kb|bytes?|b)?\b",
    )
    .unwrap();
    let re_shared_after_num = Regex::new(
        r"(?i)\b(\d+)\s*(kib|kb|bytes?|b)\s+(?:shared(?:\s+mem(?:ory)?)?|wsm|bsm|smem)\b",
    )
    .unwrap();
    let re_static_max_warps = Regex::new(r"(?i)\bstaticMaxWarps\s*[:=]?\s*(\d+)\b").unwrap();
    let re_spill_stores = Regex::new(r"(?i)(\d+)\s+bytes?\s+spill\s+stores?").unwrap();
    let re_spill_loads = Regex::new(r"(?i)(\d+)\s+bytes?\s+spill\s+loads?").unwrap();
    let re_stack_frame = Regex::new(r"(?i)(\d+)\s+bytes?\s+stack\s+frame").unwrap();
    let re_scratch = Regex::new(
        r"(?i)\b(?:scratch|lmem|spill(?:\s+(?:stores?|loads?|bytes?))?)\s*[:=]?\s*(\d+)\b",
    )
    .unwrap();
    // ROCm .amdgpu_metadata YAML / llvm-readelf --notes fields.
    let re_amd_name = Regex::new(r"^\.?name\s*:\s*'?([^'\s]+)'?$").unwrap();
    let re_amd_vgpr = Regex::new(r"^\.?vgpr_count\s*:\s*(\d+)").unwrap();
    let re_amd_sgpr = Regex::new(r"^\.?sgpr_count\s*:\s*(\d+)").unwrap();
    let re_amd_agpr = Regex::new(r"^\.?agpr_count\s*:\s*(\d+)").unwrap();
    let re_amd_vspill = Regex::new(r"^\.?vgpr_spill_count\s*:\s*(\d+)").unwrap();
    let re_amd_grp = Regex::new(r"^\.?group_segment_fixed_size\s*:\s*(\d+)").unwrap();
    let re_amd_priv = Regex::new(r"^\.?private_segment_fixed_size\s*:\s*(\d+)").unwrap();
    let re_mma_inst = Regex::new(
        r"(?:__builtin_mxc_mma_[A-Za-z0-9_]*|@llvm\.mxc\.mma[A-Za-z0-9_.]*|\bmma_16x16[A-Za-z0-9_]*|\bv_mfma_[A-Za-z0-9_]*|\bv_wmma_[A-Za-z0-9_]*|\bmma\.sync\b)",
    )
    .unwrap();
    let mma_hits = re_mma_inst.find_iter(stderr).count() as u64;
    let looks_like_asm_or_ir = stderr.contains(".text")
        || stderr.contains("define ")
        || stderr.contains("entry:")
        || stderr.contains("ret ")
        || stderr.contains("dlink");
    let mma_inst_count = if mma_hits > 0 || looks_like_asm_or_ir {
        Some(mma_hits)
    } else {
        None
    };

    let mut generic_resources: Vec<CompilerResourceInfo> = Vec::new();
    let mut errors: Vec<CompilerErrorItem> = Vec::new();
    let mut seen_errors: BTreeSet<String> = BTreeSet::new();
    let mut cur_name: Option<String> = None;
    let mut omitted = 0usize;
    let mut total_errors = 0usize;
    let mut amd_cur: Option<CompilerResourceInfo> = None;
    let mut amd_has_name = false;
    let flush_amd = |amd_cur: &mut Option<CompilerResourceInfo>,
                     amd_has_name: &mut bool,
                     out: &mut Vec<CompilerResourceInfo>| {
        *amd_has_name = false;
        if let Some(info) = amd_cur.take() {
            if info.registers_per_thread.is_some()
                || info.sgprs.is_some()
                || info.agprs.is_some()
                || info.smem_bytes > 0
                || info.spill_bytes > 0
            {
                out.push(info);
            }
        }
    };

    for raw in stderr.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let low = line.to_ascii_lowercase();
        if low.starts_with("in instantiation of")
            || low.starts_with("required from")
            || low.starts_with("note: candidate")
            || low.contains("in file included from")
        {
            omitted += 1;
            continue;
        }
        let amd_line = if let Some(rest) = line.strip_prefix("- ") {
            flush_amd(&mut amd_cur, &mut amd_has_name, &mut generic_resources);
            rest.trim()
        } else {
            line
        };
        let amd_low = amd_line.to_ascii_lowercase();
        if let Some(c) = re_amd_name.captures(amd_line) {
            if let Some(ref mut existing) = amd_cur {
                if !amd_has_name {
                    existing.name = c[1].to_string();
                    amd_has_name = true;
                    cur_name = Some(c[1].to_string());
                    continue;
                }
            }
            flush_amd(&mut amd_cur, &mut amd_has_name, &mut generic_resources);
            amd_cur = Some(CompilerResourceInfo {
                name: c[1].to_string(),
                registers_per_thread: None,
                sgprs: None,
                agprs: None,
                smem_bytes: 0,
                spill_bytes: 0,
                static_max_warps: None,
            });
            amd_has_name = true;
            cur_name = Some(c[1].to_string());
            continue;
        }
        if amd_line.starts_with('.')
            || amd_low.starts_with("vgpr_count:")
            || amd_low.starts_with("sgpr_count:")
            || amd_low.starts_with("agpr_count:")
            || amd_low.starts_with("vgpr_spill_count:")
            || amd_low.starts_with("group_segment_fixed_size:")
            || amd_low.starts_with("private_segment_fixed_size:")
        {
            let mut matched_amd = false;
            fn ensure_amd<'a>(
                amd_cur: &'a mut Option<CompilerResourceInfo>,
                cur_name: &Option<String>,
                len: usize,
            ) -> &'a mut CompilerResourceInfo {
                amd_cur.get_or_insert_with(|| CompilerResourceInfo {
                    name: cur_name.clone().unwrap_or_else(|| format!("kernel_{len}")),
                    registers_per_thread: None,
                    sgprs: None,
                    agprs: None,
                    smem_bytes: 0,
                    spill_bytes: 0,
                    static_max_warps: None,
                })
            }
            if let Some(c) = re_amd_vgpr.captures(amd_line) {
                if let Ok(v) = c[1].parse::<u64>() {
                    ensure_amd(&mut amd_cur, &cur_name, generic_resources.len())
                        .registers_per_thread = Some(v);
                    matched_amd = true;
                }
            } else if let Some(c) = re_amd_sgpr.captures(amd_line) {
                if let Ok(v) = c[1].parse::<u64>() {
                    ensure_amd(&mut amd_cur, &cur_name, generic_resources.len()).sgprs = Some(v);
                    matched_amd = true;
                }
            } else if let Some(c) = re_amd_agpr.captures(amd_line) {
                if let Ok(v) = c[1].parse::<u64>() {
                    ensure_amd(&mut amd_cur, &cur_name, generic_resources.len()).agprs = Some(v);
                    matched_amd = true;
                }
            } else if let Some(c) = re_amd_vspill.captures(amd_line) {
                if let Ok(v) = c[1].parse::<u64>() {
                    let info = ensure_amd(&mut amd_cur, &cur_name, generic_resources.len());
                    info.spill_bytes = info.spill_bytes.max(v);
                    matched_amd = true;
                }
            } else if let Some(c) = re_amd_grp.captures(amd_line) {
                if let Ok(v) = c[1].parse::<u64>() {
                    let info = ensure_amd(&mut amd_cur, &cur_name, generic_resources.len());
                    info.smem_bytes = info.smem_bytes.max(v);
                    matched_amd = true;
                }
            } else if let Some(c) = re_amd_priv.captures(amd_line) {
                if let Ok(v) = c[1].parse::<u64>() {
                    // ROCm LLVM may omit .vgpr_spill_count when 0; non-zero private_segment_fixed_size indicates spill/scratch.
                    let info = ensure_amd(&mut amd_cur, &cur_name, generic_resources.len());
                    info.spill_bytes = info.spill_bytes.max(v);
                    matched_amd = true;
                }
            }
            if matched_amd {
                continue;
            }
        }
        if let Some(c) = re_fn_props.captures(line) {
            cur_name = Some(c[1].trim_end_matches(':').to_string());
        } else if let Some(c) = re_fn_hdr.captures(line) {
            cur_name = Some(c[1].trim_end_matches(':').to_string());
        }
        // Parse non-ptxas resource lines (LLVM/HIP/MACA verbose & -resource-usage / -Rpass-analysis output).
        if !re_ptxas_used.is_match(line)
            && (low.contains("vgpr")
                || low.contains("sgpr")
                || low.contains("agpr")
                || low.contains("mtreg")
                || low.contains("streg")
                || low.contains("registers")
                || low.contains("lds")
                || low.contains("wsm")
                || low.contains("bsm")
                || low.contains("shared mem")
                || low.contains("group_segment_fixed_size")
                || low.contains("scratch")
                || low.contains("spill")
                || low.contains("stack frame")
                || low.contains("staticmaxwarps")
                || low.contains("function properties")
                || line.contains(" MT")
                || line.contains(" ST"))
        {
            let regs = re_used_mt
                .captures(line)
                .or_else(|| re_vgpr.captures(line))
                .or_else(|| re_mt_short.captures(line))
                .and_then(|c| c[1].parse::<u64>().ok());
            let sgprs = re_used_st
                .captures(line)
                .or_else(|| re_sgpr.captures(line))
                .or_else(|| re_st_short.captures(line))
                .and_then(|c| c[1].parse::<u64>().ok());
            let agprs = re_agpr
                .captures(line)
                .and_then(|c| c[1].parse::<u64>().ok());
            let smem = re_lds
                .captures(line)
                .or_else(|| re_shared_after_num.captures(line))
                .and_then(|c| {
                    let v = c[1].parse::<u64>().ok()?;
                    let unit = c
                        .get(2)
                        .map(|m| m.as_str().to_ascii_lowercase())
                        .unwrap_or_default();
                    if unit == "kb" || unit == "kib" {
                        Some(v.saturating_mul(1024))
                    } else {
                        Some(v)
                    }
                })
                .unwrap_or(0);
            let static_max_warps = re_static_max_warps
                .captures(line)
                .and_then(|c| c[1].parse::<u64>().ok());
            let spill_s = re_spill_stores
                .captures(line)
                .and_then(|c| c[1].parse::<u64>().ok())
                .unwrap_or(0);
            let spill_l = re_spill_loads
                .captures(line)
                .and_then(|c| c[1].parse::<u64>().ok())
                .unwrap_or(0);
            let stack_b = re_stack_frame
                .captures(line)
                .and_then(|c| c[1].parse::<u64>().ok())
                .unwrap_or(0);
            let spill = if spill_s > 0 || spill_l > 0 {
                spill_s.saturating_add(spill_l)
            } else if stack_b > 0 {
                stack_b
            } else {
                re_scratch
                    .captures(line)
                    .and_then(|c| c[1].parse::<u64>().ok())
                    .unwrap_or(0)
            };
            if regs.is_some()
                || sgprs.is_some()
                || agprs.is_some()
                || smem > 0
                || spill > 0
                || static_max_warps.is_some()
            {
                let merged = if let Some(ref kname) = cur_name {
                    if let Some(last) = generic_resources.last_mut() {
                        if last.name == *kname
                            && !(last.registers_per_thread.is_some() && regs.is_some())
                        {
                            if last.registers_per_thread.is_none() {
                                last.registers_per_thread = regs;
                            }
                            if last.sgprs.is_none() {
                                last.sgprs = sgprs;
                            }
                            if last.agprs.is_none() {
                                last.agprs = agprs;
                            }
                            if last.static_max_warps.is_none() {
                                last.static_max_warps = static_max_warps;
                            }
                            last.smem_bytes = last.smem_bytes.max(smem);
                            last.spill_bytes = last.spill_bytes.max(spill);
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !merged {
                    generic_resources.push(CompilerResourceInfo {
                        name: cur_name
                            .clone()
                            .unwrap_or_else(|| format!("kernel_{}", generic_resources.len())),
                        registers_per_thread: regs,
                        sgprs,
                        agprs,
                        smem_bytes: smem,
                        spill_bytes: spill,
                        static_max_warps,
                    });
                }
            }
        }
        if let Some(caps) = re_diag.captures(line) {
            let file = caps
                .get(1)
                .map(|m| m.as_str().to_string())
                .unwrap_or_default();
            let lineno = caps
                .get(2)
                .and_then(|m| m.as_str().parse::<usize>().ok())
                .unwrap_or(0);
            let col = caps
                .get(3)
                .and_then(|m| m.as_str().parse::<usize>().ok())
                .unwrap_or(0);
            let sev = caps[4].to_string();
            let msg = caps[5].trim().to_string();
            let dedup_key = format!("{file}:{lineno}:{msg}");
            if seen_errors.insert(dedup_key) {
                total_errors += 1;
                if errors.len() < cap {
                    errors.push(CompilerErrorItem {
                        file,
                        line: lineno,
                        col,
                        severity: sev,
                        message: msg,
                    });
                } else {
                    omitted += 1;
                }
            } else {
                omitted += 1;
            }
        }
    }

    flush_amd(&mut amd_cur, &mut amd_has_name, &mut generic_resources);

    let has_spills = ptxas.has_spills || generic_resources.iter().any(|r| r.spill_bytes > 0);
    let mut max_regs = ptxas.max_registers_per_thread;
    for r in &generic_resources {
        if let Some(v) = r.registers_per_thread {
            max_regs = Some(max_regs.map_or(v, |m| m.max(v)));
        }
    }

    let mut digest_lines: Vec<String> = Vec::new();
    for e in &errors {
        if digest_lines.len() >= 12 {
            break;
        }
        let loc = if e.file.is_empty() {
            String::new()
        } else if e.col > 0 {
            format!("{}:{}:{}: ", e.file, e.line, e.col)
        } else {
            format!("{}:{}: ", e.file, e.line)
        };
        digest_lines.push(format!("{loc}{}: {}", e.severity, e.message));
    }
    if has_spills && digest_lines.len() < 14 {
        digest_lines.push(format!(
            "resource_warning: register spill detected (ptxas_spill={}B, generic_spills={})",
            ptxas.total_spill_bytes,
            generic_resources
                .iter()
                .filter(|r| r.spill_bytes > 0)
                .count()
        ));
    }
    if let Some(mr) = max_regs {
        if mr >= 128 && digest_lines.len() < 14 {
            digest_lines.push(format!(
                "resource_warning: high register pressure max_regs={mr}/thread"
            ));
        }
    }
    if digest_lines.is_empty() {
        for raw in stderr.lines() {
            let t = raw.trim();
            if !t.is_empty() {
                digest_lines.push(t.chars().take(180).collect());
                if digest_lines.len() >= 10 {
                    break;
                }
            }
        }
    }
    digest_lines.truncate(15);

    CompilerDiagReport {
        ptxas,
        generic_resources,
        has_spills,
        max_registers_per_thread: max_regs,
        total_errors,
        errors,
        compressed_digest: digest_lines.join("\n"),
        omitted_lines: omitted,
        mma_inst_count,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceDiffReport {
    pub control_regs: Option<u64>,
    pub candidate_regs: Option<u64>,
    pub delta_regs: Option<i64>,
    pub control_smem_bytes: u64,
    pub candidate_smem_bytes: u64,
    pub delta_smem_bytes: i64,
    pub control_spill_bytes: u64,
    pub candidate_spill_bytes: u64,
    pub delta_spill_bytes: i64,
    pub control_occupancy_pct: Option<f64>,
    pub candidate_occupancy_pct: Option<f64>,
    pub delta_occupancy_pct: Option<f64>,
    pub control_resident_ctas: Option<u64>,
    pub candidate_resident_ctas: Option<u64>,
    pub regressed_spill: bool,
    pub regressed_occupancy: bool,
    pub summary: String,
}

fn summarize_resources(rep: &CompilerDiagReport) -> (Option<u64>, u64, u64) {
    let regs = rep.max_registers_per_thread;
    let mut smem = rep
        .ptxas
        .kernels
        .iter()
        .map(|k| k.smem_bytes)
        .max()
        .unwrap_or(0);
    for g in &rep.generic_resources {
        smem = smem.max(g.smem_bytes);
    }
    let spill = rep.ptxas.total_spill_bytes
        + rep
            .generic_resources
            .iter()
            .map(|g| g.spill_bytes)
            .sum::<u64>();
    (regs, smem, spill)
}

fn eval_occupancy_from_resources(
    regs: Option<u64>,
    smem: u64,
    arch: Option<&crate::profiler::ArchSpec>,
    threads_per_block: Option<u64>,
    grid_ctas: Option<u64>,
) -> (Option<f64>, Option<u64>) {
    let (Some(a), Some(tpb)) = (arch, threads_per_block) else {
        return (None, None);
    };
    let req = crate::profiler::ProfileAnalyzeRequest {
        backend: "compiler_diff".into(),
        arch_spec: Some(a.clone()),
        kernels: vec![crate::profiler::ProfileKernelInput {
            name: "k".into(),
            threads_per_block: Some(tpb),
            grid_ctas,
            registers_per_thread: regs,
            shared_mem_bytes: Some(smem),
            ..Default::default()
        }],
        ..Default::default()
    };
    match crate::profiler::analyze_profile(&req) {
        Ok(pr) if !pr.kernels.is_empty() => (
            pr.kernels[0].occupancy.occupancy_pct,
            pr.kernels[0].occupancy.resident_ctas_per_cu,
        ),
        _ => (None, None),
    }
}

/// Diffs compiler resource usage (ptxas / LLVM / HIP / MACA) between control and candidate
/// and optionally evaluates occupancy delta against an external `ArchSpec`.
pub fn diff_compiler_resources(
    control_stderr: &str,
    candidate_stderr: &str,
    arch: Option<&crate::profiler::ArchSpec>,
    threads_per_block: Option<u64>,
    grid_ctas: Option<u64>,
) -> ResourceDiffReport {
    let ctrl_diag = parse_compiler_diag(control_stderr, 4);
    let cand_diag = parse_compiler_diag(candidate_stderr, 4);
    let (c_regs, c_smem, c_spill) = summarize_resources(&ctrl_diag);
    let (n_regs, n_smem, n_spill) = summarize_resources(&cand_diag);

    let delta_regs = match (c_regs, n_regs) {
        (Some(a), Some(b)) => Some(b as i64 - a as i64),
        _ => None,
    };
    let delta_smem = n_smem as i64 - c_smem as i64;
    let delta_spill = n_spill as i64 - c_spill as i64;

    let (c_occ, c_ctas) =
        eval_occupancy_from_resources(c_regs, c_smem, arch, threads_per_block, grid_ctas);
    let (n_occ, n_ctas) =
        eval_occupancy_from_resources(n_regs, n_smem, arch, threads_per_block, grid_ctas);
    let delta_occ = match (c_occ, n_occ) {
        (Some(a), Some(b)) => Some(b - a),
        _ => None,
    };
    let regressed_spill = n_spill > c_spill;
    let regressed_occupancy = delta_occ.map(|d| d < -1e-6).unwrap_or(false);

    let mut parts = Vec::new();
    match (c_regs, n_regs, delta_regs) {
        (Some(a), Some(b), Some(d)) => parts.push(format!("regs: {a}->{b} ({d:+})")),
        (None, Some(b), _) => parts.push(format!("regs: ?->{b}")),
        (Some(a), None, _) => parts.push(format!("regs: {a}->?")),
        _ => {}
    }
    parts.push(format!("smem: {c_smem}->{n_smem}B ({delta_smem:+}B)"));
    if regressed_spill {
        parts.push(format!("spill: {c_spill}->{n_spill}B (REGRESSED)"));
    } else {
        parts.push(format!("spill: {c_spill}->{n_spill}B ({delta_spill:+}B)"));
    }
    if let (Some(a), Some(b), Some(d)) = (c_occ, n_occ, delta_occ) {
        parts.push(format!("occ: {a:.1}%->{b:.1}% ({d:+.1}pp)"));
    }

    ResourceDiffReport {
        control_regs: c_regs,
        candidate_regs: n_regs,
        delta_regs,
        control_smem_bytes: c_smem,
        candidate_smem_bytes: n_smem,
        delta_smem_bytes: delta_smem,
        control_spill_bytes: c_spill,
        candidate_spill_bytes: n_spill,
        delta_spill_bytes: delta_spill,
        control_occupancy_pct: c_occ,
        candidate_occupancy_pct: n_occ,
        delta_occupancy_pct: delta_occ,
        control_resident_ctas: c_ctas,
        candidate_resident_ctas: n_ctas,
        regressed_spill,
        regressed_occupancy,
        summary: parts.join(", "),
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NumericalDiagRequest {
    #[serde(default)]
    pub check_stderr: String,
    #[serde(default)]
    pub actual: Option<Vec<f64>>,
    #[serde(default)]
    pub expected: Option<Vec<f64>>,
    #[serde(default)]
    pub target_warp_size: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NumericalDiagReport {
    pub category: String,
    pub confidence: String,
    pub summary: String,
    pub hints: Vec<String>,
}

/// Classifies correctness/numerical failure modes from check stderr and/or optional sample vectors,
/// emitting concise repair hints tailored for FlashMLA / DSA / CUDA / MACA kernels.
pub fn diagnose_numerical_failure(req: &NumericalDiagRequest) -> NumericalDiagReport {
    // 1. Vector-level deterministic diagnosis when actual & expected are supplied.
    if let (Some(actual), Some(expected)) = (req.actual.as_deref(), req.expected.as_deref()) {
        if !actual.is_empty() && actual.len() == expected.len() {
            let n = actual.len();
            if actual.iter().any(|v| !v.is_finite()) {
                return NumericalDiagReport {
                    category: "NAN_OR_INF".into(),
                    confidence: "high".into(),
                    summary: "candidate output contains NaN or Inf values".into(),
                    hints: vec![
                        "Guard online-softmax max-subtraction (initialize m_i = -FLT_MAX) and check masked causal rows where l_i == 0 before dividing".into(),
                        "Check for uninitialized shared memory or out-of-bounds KV tile loads".into(),
                    ],
                };
            }
            let norm_a = actual.iter().map(|v| v * v).sum::<f64>().sqrt();
            let norm_e = expected.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm_a == 0.0 && norm_e > 0.0 {
                return NumericalDiagReport {
                    category: "ALL_ZERO_OUTPUT".into(),
                    confidence: "high".into(),
                    summary: "candidate output is identically zero while reference is non-zero".into(),
                    hints: vec![
                        "Verify launch grid/block indices and early-return bounds guards".into(),
                        "Check output pointer offset calculation and final writeback store predicate".into(),
                    ],
                };
            }
            let dot: f64 = actual.iter().zip(expected.iter()).map(|(a, e)| a * e).sum();
            let cosine = if norm_a > 0.0 && norm_e > 0.0 {
                (dot / (norm_a * norm_e)).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let norm_ratio = if norm_e > 0.0 { norm_a / norm_e } else { 0.0 };

            let errs: Vec<f64> = actual
                .iter()
                .zip(expected.iter())
                .map(|(a, e)| (a - e).abs())
                .collect();
            let max_err = errs.iter().copied().fold(0.0_f64, f64::max);

            // Boundary/tail check: last 25% of elements vs prefix 75% (checked before global scale).
            if n >= 8 {
                let split = (n * 3) / 4;
                let prefix_max = errs[..split].iter().copied().fold(0.0_f64, f64::max);
                let prefix_mean = errs[..split].iter().sum::<f64>() / (split as f64);
                let tail_mean = errs[split..].iter().sum::<f64>() / ((n - split) as f64);
                if prefix_max <= 1e-3 && tail_mean > 1e-3 && tail_mean > prefix_mean * 5.0 {
                    return NumericalDiagReport {
                        category: "BOUNDARY_TAIL_ERROR".into(),
                        confidence: "high".into(),
                        summary: format!(
                            "errors localized to tail 25% (prefix_max={prefix_max:.2e}, tail_mean={tail_mean:.2e})"
                        ),
                        hints: vec![
                            "Check non-multiple-of-BLOCK_N KV tail masking and boundary predicates".into(),
                            "Verify causal mask edge and DSA sparse top-K -1 sentinel handling".into(),
                        ],
                    };
                }
            }

            // Periodic warp/split reduction check: 64-lane second-half errors or stride-32 pattern
            // (checked before global scale because small localized skew can still have high cosine).
            if n >= 64 {
                let first_half_err: f64 = errs
                    .chunks(64)
                    .flat_map(|ch| ch.iter().take(32))
                    .copied()
                    .sum::<f64>();
                let second_half_err: f64 = errs
                    .chunks(64)
                    .flat_map(|ch| ch.iter().skip(32))
                    .copied()
                    .sum::<f64>();
                let half_skew = second_half_err > 1e-2 && second_half_err > first_half_err * 5.0;
                let warp64_skew = req.target_warp_size == Some(64) && half_skew;
                let stride32_err = errs
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| i % 32 == 31)
                    .map(|(_, e)| *e)
                    .sum::<f64>();
                let other_err = errs
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| i % 32 != 31)
                    .map(|(_, e)| *e)
                    .sum::<f64>()
                    / 31.0;
                if warp64_skew
                    || half_skew
                    || (stride32_err > 1e-2 && stride32_err > other_err * 5.0)
                {
                    return NumericalDiagReport {
                        category: "WARP_OR_SPLIT_REDUCTION_ERROR".into(),
                        confidence: "high".into(),
                        summary: "periodic lane/chunk error pattern indicates incomplete warp or split reduction".into(),
                        hints: vec![
                            "Ensure 64-lane wavefront reductions include shuffle offset 32 (or loop from warpSize >> 1)".into(),
                            "Check Split-KV partial output / LSE reduction order and barrier placement".into(),
                        ],
                    };
                }
            }

            if cosine >= 0.995 && (norm_ratio - 1.0).abs() > 0.02 {
                return NumericalDiagReport {
                    category: "CONSTANT_SCALE_ERROR".into(),
                    confidence: "high".into(),
                    summary: format!(
                        "high cosine ({cosine:.5}) with constant scale drift (norm_ratio={norm_ratio:.4})"
                    ),
                    hints: vec![
                        "Check softmax scale factor (1/sqrt(d)) and missing LOG2E multiplier when switching expf -> exp2f".into(),
                        "Check Split-KV LSE combine rescale factor exp(m_part - m_global) / l_global".into(),
                    ],
                };
            }

            if max_err < 0.05 && cosine >= 0.99 {
                return NumericalDiagReport {
                    category: "PRECISION_DRIFT".into(),
                    confidence: "medium".into(),
                    summary: format!(
                        "small global precision drift (max_err={max_err:.5}, cosine={cosine:.5})"
                    ),
                    hints: vec![
                        "Keep online-softmax running max/sum and MMA accumulators in FP32".into(),
                        "Verify FP8/BF16 dequantization block-scale alignment and rounding mode"
                            .into(),
                    ],
                };
            }
        }
    }

    // 2. Text-based fallback from check_stderr.
    let low = req.check_stderr.to_ascii_lowercase();
    if low.contains("nan") || low.contains("inf") {
        return NumericalDiagReport {
            category: "NAN_OR_INF".into(),
            confidence: "medium".into(),
            summary: "check stderr reports NaN or Inf values".into(),
            hints: vec![
                "Guard online-softmax max-subtraction and masked causal rows where l_i == 0".into(),
                "Check uninitialized shared memory or invalid KV indices".into(),
            ],
        };
    }
    if low.contains("all zero") || low.contains("actual vector is zero") || low.contains("norm=0") {
        return NumericalDiagReport {
            category: "ALL_ZERO_OUTPUT".into(),
            confidence: "medium".into(),
            summary: "check stderr reports all-zero output".into(),
            hints: vec!["Verify launch grid bounds and output writeback index".into()],
        };
    }
    if low.contains("norm_ratio") || low.contains("scale") {
        return NumericalDiagReport {
            category: "CONSTANT_SCALE_ERROR".into(),
            confidence: "medium".into(),
            summary: "check stderr reports scale/norm ratio drift".into(),
            hints: vec![
                "Check 1/sqrt(d) scaling, LOG2E factor for exp2f, and Split-KV LSE rescaling"
                    .into(),
            ],
        };
    }
    if low.contains("tail")
        || low.contains("boundary")
        || low.contains("oob")
        || low.contains("out of range")
    {
        return NumericalDiagReport {
            category: "BOUNDARY_TAIL_ERROR".into(),
            confidence: "medium".into(),
            summary: "check stderr indicates boundary/tail indexing mismatch".into(),
            hints: vec![
                "Check non-multiple-of-BLOCK_N tail guard and causal/sparse -1 sentinel mask"
                    .into(),
            ],
        };
    }
    if low.contains("lse")
        || low.contains("split")
        || low.contains("warp")
        || low.contains("shuffle")
        || low.contains("reduction")
    {
        return NumericalDiagReport {
            category: "WARP_OR_SPLIT_REDUCTION_ERROR".into(),
            confidence: "medium".into(),
            summary: "check stderr references warp/split/LSE reduction mismatch".into(),
            hints: vec![
                "Ensure 64-lane wavefront reductions include offset 32 (or warpSize >> 1) and verify Split-KV combine math".into(),
            ],
        };
    }
    if low.contains("stride") || low.contains("index") || low.contains("mismatch at") {
        return NumericalDiagReport {
            category: "STRIDE_OR_INDEX_ERROR".into(),
            confidence: "medium".into(),
            summary: "check stderr indicates stride or indexing mismatch".into(),
            hints: vec![
                "Check paged-KV block stride, head offset, and batch indexing arithmetic".into(),
            ],
        };
    }

    NumericalDiagReport {
        category: "UNKNOWN".into(),
        confidence: "low".into(),
        summary: "could not classify numerical failure from available evidence".into(),
        hints: vec![
            "Run single-tile minimal case and compare intermediate QK logits, softmax LSE, and O tile against reference".into(),
        ],
    }
}

/// Counter-free static diagnosis for lowered IR (PTX, LLVM IR, TTGIR/MLIR, AMDGCN, MACA asm, SASS, RISC-V V).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IrDiagReport {
    pub format: String,
    pub total_ops: usize,
    pub sync_barrier_count: usize,
    pub min_vec_load_bits: Option<u32>,
    pub max_vec_load_bits: Option<u32>,
    pub scalar_op_count: usize,
    pub scalar_op_ratio: f64,
    pub spill_op_count: usize,
    #[serde(default)]
    pub false_war_count: usize,
    #[serde(default)]
    pub false_waw_count: usize,
    #[serde(default)]
    pub unique_phys_regs: usize,
    #[serde(default)]
    pub max_dep_chain_depth: usize,
    #[serde(default)]
    pub cross_unit_interleave_ratio: f64,
    #[serde(default)]
    pub max_live_range_span: usize,
    #[serde(default)]
    pub probe_opportunities: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtregs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stregs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wsm_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spill_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mma_inst_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_gvmcnt_wait_distance: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_gvmcnt_wait_distance: Option<usize>,
    pub dominant_bound: String,
    pub summary: String,
    pub hints: Vec<String>,
}

/// Contrastive IR diff report checking PAIR-V transformation realization and post-RA false dependences.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IrDiffReport {
    pub format: String,
    pub intended_family: String,
    pub ir_noop: bool,
    pub transformation_realized: bool,
    pub false_dep_blocking: bool,
    pub delta_false_war: i64,
    pub delta_false_waw: i64,
    pub delta_dep_depth: i64,
    pub delta_interleave_ratio: f64,
    pub delta_live_range_span: i64,
    pub delta_spill_ops: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_mtregs: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_wsm_bytes: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_spill_bytes: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_mma_count: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_min_gvmcnt_wait_distance: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unrealized_reason: Option<String>,
    pub control: IrDiagReport,
    pub candidate: IrDiagReport,
    pub summary: String,
    pub hints: Vec<String>,
}

fn detect_ir_format(ir_text: &str, hint: Option<&str>) -> String {
    if let Some(h) = hint.map(|s| s.trim().to_ascii_lowercase()) {
        if !h.is_empty() && h != "auto" {
            return h;
        }
    }
    let low = ir_text.to_ascii_lowercase();
    let re_sass = Regex::new(r"\b(?:FFMA|HMMA|IMAD|LDG\.|LDS\.|STG\.|BAR\.SYNC)\b").unwrap();
    let re_amd_pure = Regex::new(r"\b(?:v_(?:add|sub|mul|fma|xor|and|or|min|max|mov|lshl|lshr)_|s_(?:add|mul|mov|and|or|endpgm))").unwrap();
    let re_rvv =
        Regex::new(r"\b(?:vsetvli|vle\d+\.v|vse\d+\.v|vmin\.vv|vxor\.vv|vns\d+)\b").unwrap();
    if low.contains("__builtin_mxc_")
        || low.contains("mxc_mma")
        || low.contains("arrive_gvmcnt")
        || low.contains("arrive_bsmcnt")
        || low.contains("wait_bsmcnt")
        || low.contains("mtregisters")
        || low.contains("stregisters")
        || low.contains("ldg_b128")
        || low.contains("ldg_b64")
        || low.contains("mma_16x16x16")
        || low.contains("dlink-asm")
        || (low.contains("xcore1") && (low.contains(".text") || low.contains("mtreg")))
        || (low.contains("snop 0") && low.contains("wsm"))
    {
        "maca_asm".into()
    } else if ir_text.contains(".visible .entry")
        || ir_text.contains("ld.global")
        || ir_text.contains("bar.sync")
    {
        "ptx".into()
    } else if ir_text.contains("tt.load")
        || ir_text.contains("tt.store")
        || ir_text.contains("triton_gpu")
    {
        "ttgir".into()
    } else if ir_text.contains("v_mfma_")
        || ir_text.contains("global_load_")
        || ir_text.contains("buffer_load_")
        || ir_text.contains("ds_read")
        || ir_text.contains("s_waitcnt")
        || ir_text.contains("s_barrier")
        || re_amd_pure.is_match(ir_text)
    {
        "amdgcn".into()
    } else if re_sass.is_match(ir_text) {
        "sass".into()
    } else if re_rvv.is_match(ir_text) {
        "riscv-v".into()
    } else {
        "llvm".into()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IrUnit {
    MemLoad,
    MemStore,
    ComputeMma,
    ComputeValu,
    ComputeBitSfu,
    ScalarAddr,
    Sync,
    Other,
}

#[derive(Debug, Default)]
struct IrFlowStats {
    false_war_count: usize,
    false_waw_count: usize,
    unique_phys_regs: usize,
    max_dep_chain_depth: usize,
    cross_unit_interleave_ratio: f64,
    max_live_range_span: usize,
    probe_opportunities: Vec<String>,
}

fn strip_inline_comment(line: &str) -> &str {
    let mut s = line;
    if let Some(i) = s.find("//") {
        s = &s[..i];
    }
    if let Some(i) = s.find(';') {
        s = &s[..i];
    }
    if let Some(i) = s.find('#') {
        s = &s[..i];
    }
    s.trim()
}

fn is_ir_code_line(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.starts_with("//")
        || trimmed.starts_with(';')
        || trimmed.starts_with('.')
        || trimmed.starts_with('}')
        || trimmed.starts_with('{')
        || trimmed.ends_with(':')
        || trimmed.starts_with("define ")
        || trimmed.starts_with("declare ")
        || trimmed.starts_with("func.func")
    {
        return None;
    }
    let clean = strip_inline_comment(trimmed);
    if clean.is_empty() || clean.ends_with(':') {
        return None;
    }
    Some(clean)
}

fn classify_ir_unit(low: &str, format: &str) -> IrUnit {
    if low.contains("bar.sync")
        || low.contains("barrier.sync")
        || low.contains("membar")
        || low.contains("s_barrier")
        || low.contains("s.barrier")
        || low.contains("s_waitcnt")
        || low.contains("syncthreads")
        || low.contains("gpu.barrier")
        || low.contains("fence ")
        || low.contains("set_cross_flag")
        || low.contains("wait_cross_flag")
    {
        return IrUnit::Sync;
    }
    if format == "ptx" {
        if low.starts_with("ld.global")
            || low.starts_with("ld.shared")
            || low.starts_with("ld.local")
            || low.starts_with("cp.async")
        {
            return IrUnit::MemLoad;
        }
        if low.starts_with("st.global")
            || low.starts_with("st.shared")
            || low.starts_with("st.local")
        {
            return IrUnit::MemStore;
        }
        if low.starts_with("mma.") || low.starts_with("wmma.") || low.starts_with("wgmma.") {
            return IrUnit::ComputeMma;
        }
        if low.starts_with("xor.")
            || low.starts_with("and.")
            || low.starts_with("or.")
            || low.starts_with("not.")
            || low.starts_with("ex2.")
            || low.starts_with("rcp.")
            || low.starts_with("rsqrt.")
            || low.starts_with("sin.")
            || low.starts_with("cos.")
        {
            return IrUnit::ComputeBitSfu;
        }
        if low.starts_with("fma.")
            || low.starts_with("add.f")
            || low.starts_with("mul.f")
            || low.starts_with("min.")
            || low.starts_with("max.")
        {
            return IrUnit::ComputeValu;
        }
        if low.starts_with("add.s")
            || low.starts_with("add.u")
            || low.starts_with("mad.lo")
            || low.starts_with("mul.lo")
            || low.starts_with("shl.")
            || low.starts_with("shr.")
            || low.starts_with("setp.")
            || low.starts_with("selp.")
            || low.starts_with("mov.u")
            || low.starts_with("mov.s")
            || low.starts_with("lea")
            || low.starts_with("bra ")
        {
            return IrUnit::ScalarAddr;
        }
        return IrUnit::Other;
    }
    if format == "maca_asm" {
        if low.contains("arrive_gvmcnt")
            || low.contains("arrive_bsmcnt")
            || low.contains("wait_bsmcnt")
            || low.contains("stop_reordering")
            || low.starts_with("snop")
            || low.contains("barrier")
            || low.contains("syncthreads")
        {
            return IrUnit::Sync;
        }
        if low.contains("ldg_b")
            || low.contains("load_global_async")
            || low.contains("ld_wsm")
            || low.contains("ld_bsm")
            || low.contains("ld_shared")
            || low.contains("ld_local")
            || low.contains("global_load")
            || low.contains("ds_read")
        {
            return IrUnit::MemLoad;
        }
        if low.contains("stg_b")
            || low.contains("st_wsm")
            || low.contains("st_bsm")
            || low.contains("st_shared")
            || low.contains("st_local")
            || low.contains("global_store")
            || low.contains("ds_write")
        {
            return IrUnit::MemStore;
        }
        if low.contains("mma_16x16") || low.contains("mxc_mma") || low.contains("llvm.mxc.mma") {
            return IrUnit::ComputeMma;
        }
        if low.contains("byte_perm")
            || low.contains("pk_fma")
            || low.contains("shfl")
            || low.contains("xor")
            || low.contains("exp2")
            || low.contains("rcp")
            || low.contains("rsq")
        {
            return IrUnit::ComputeBitSfu;
        }
        if low.starts_with("v_")
            || low.contains("fadd")
            || low.contains("fmul")
            || low.contains("fma")
            || low.contains("cvt")
        {
            return IrUnit::ComputeValu;
        }
        if low.starts_with("s_")
            || low.starts_with("mov")
            || low.starts_with("add")
            || low.starts_with("mad")
            || low.starts_with("shl")
            || low.starts_with("shr")
        {
            return IrUnit::ScalarAddr;
        }
        return IrUnit::Other;
    }
    if format == "amdgcn" {
        if low.starts_with("global_load")
            || low.starts_with("buffer_load")
            || low.starts_with("ds_read")
            || low.starts_with("flat_load")
        {
            return IrUnit::MemLoad;
        }
        if low.starts_with("global_store")
            || low.starts_with("buffer_store")
            || low.starts_with("ds_write")
            || low.starts_with("flat_store")
        {
            return IrUnit::MemStore;
        }
        if low.starts_with("v_mfma") || low.starts_with("v_wmma") {
            return IrUnit::ComputeMma;
        }
        if low.starts_with("v_xor")
            || low.starts_with("v_and")
            || low.starts_with("v_or")
            || low.starts_with("v_exp")
            || low.starts_with("v_rcp")
            || low.starts_with("v_rsq")
            || low.starts_with("v_log")
        {
            return IrUnit::ComputeBitSfu;
        }
        if low.starts_with("v_") {
            return IrUnit::ComputeValu;
        }
        if low.starts_with("s_") {
            return IrUnit::ScalarAddr;
        }
        return IrUnit::Other;
    }
    if format == "sass" {
        if low.starts_with("ldg.") || low.starts_with("lds.") || low.starts_with("ld.") {
            return IrUnit::MemLoad;
        }
        if low.starts_with("stg.") || low.starts_with("sts.") || low.starts_with("st.") {
            return IrUnit::MemStore;
        }
        if low.starts_with("hmma") || low.starts_with("mma") || low.starts_with("imma") {
            return IrUnit::ComputeMma;
        }
        if low.starts_with("lop3")
            || low.starts_with("mufu")
            || low.starts_with("shfl")
            || low.starts_with("xor")
        {
            return IrUnit::ComputeBitSfu;
        }
        if low.starts_with("ffma")
            || low.starts_with("fadd")
            || low.starts_with("fmul")
            || low.starts_with("fmnmx")
        {
            return IrUnit::ComputeValu;
        }
        if low.starts_with("imad")
            || low.starts_with("iadd")
            || low.starts_with("lea")
            || low.starts_with("mov")
            || low.starts_with("bra")
        {
            return IrUnit::ScalarAddr;
        }
        return IrUnit::Other;
    }
    if format == "riscv-v" {
        if low.starts_with("vle")
            || low.starts_with("vlse")
            || low.starts_with("vluxei")
            || low.starts_with("vload")
        {
            return IrUnit::MemLoad;
        }
        if low.starts_with("vse")
            || low.starts_with("vsse")
            || low.starts_with("vsuxei")
            || low.starts_with("vstore")
        {
            return IrUnit::MemStore;
        }
        if low.starts_with("vxor")
            || low.starts_with("vand")
            || low.starts_with("vor")
            || low.starts_with("vnot")
            || low.starts_with("vsrl")
            || low.starts_with("vsll")
        {
            return IrUnit::ComputeBitSfu;
        }
        if low.starts_with("v") && !low.starts_with("vset") {
            return IrUnit::ComputeValu;
        }
        if low.starts_with("add")
            || low.starts_with("addi")
            || low.starts_with("slli")
            || low.starts_with("mul")
            || low.starts_with("vset")
        {
            return IrUnit::ScalarAddr;
        }
        return IrUnit::Other;
    }
    // llvm / ttgir
    if low.contains("load ") || low.contains("tt.load") {
        IrUnit::MemLoad
    } else if low.contains("store ") || low.contains("tt.store") {
        IrUnit::MemStore
    } else if low.contains("mfma") || low.contains("mma") || low.contains("tt.dot") {
        IrUnit::ComputeMma
    } else if low.contains(" xor ")
        || low.contains(" and ")
        || low.contains(" or ")
        || low.contains("exp2")
        || low.contains("rcp")
    {
        IrUnit::ComputeBitSfu
    } else if low.contains("fadd")
        || low.contains("fmul")
        || low.contains("fma")
        || low.contains("fsub")
        || low.contains("arith.addf")
        || low.contains("arith.mulf")
    {
        IrUnit::ComputeValu
    } else if low.contains("getelementptr")
        || low.contains(" add i")
        || low.contains(" mul i")
        || low.contains(" icmp ")
        || low.contains("arith.addi")
    {
        IrUnit::ScalarAddr
    } else {
        IrUnit::Other
    }
}

fn expand_reg_token(tok: &str, format: &str) -> Vec<String> {
    let mut t = tok
        .trim()
        .trim_matches(|c: char| matches!(c, ',' | ';' | '(' | ')' | '{' | '}'));
    while t.starts_with('[') && t.ends_with(']') && t.len() >= 2 {
        t = &t[1..t.len() - 1];
    }
    if t.is_empty() {
        return Vec::new();
    }
    let low = t.to_ascii_lowercase();
    match format {
        "ptx" => {
            if let Some(rest) = low.strip_prefix('%') {
                if rest.starts_with("rd")
                    || rest.starts_with('r')
                    || rest.starts_with('f')
                    || rest.starts_with('h')
                    || rest.starts_with('p')
                {
                    return vec![low];
                }
            }
            Vec::new()
        }
        "maca_asm" => {
            let re_range = Regex::new(r"^(mt|st|[vasr])\[(\d+):(\d+)\]$").unwrap();
            if let Some(c) = re_range.captures(&low) {
                let prefix = &c[1];
                if let (Ok(lo), Ok(hi)) = (c[2].parse::<u32>(), c[3].parse::<u32>()) {
                    if hi >= lo && hi - lo <= 16 {
                        return (lo..=hi).map(|n| format!("{prefix}{n}")).collect();
                    }
                }
            }
            if let Some(rest) = low.strip_prefix("mt").or_else(|| low.strip_prefix("st")) {
                if !rest.is_empty() && rest.chars().all(|ch| ch.is_ascii_digit()) {
                    return vec![low];
                }
            }
            if (low.starts_with('v') || low.starts_with('r') || low.starts_with('s'))
                && low.len() >= 2
                && low[1..].chars().all(|ch| ch.is_ascii_digit())
            {
                return vec![low];
            }
            Vec::new()
        }
        "amdgcn" => {
            let re_range = Regex::new(r"^([vas])\[(\d+):(\d+)\]$").unwrap();
            if let Some(c) = re_range.captures(&low) {
                let prefix = &c[1];
                if let (Ok(lo), Ok(hi)) = (c[2].parse::<u32>(), c[3].parse::<u32>()) {
                    if hi >= lo && hi - lo <= 16 {
                        return (lo..=hi).map(|n| format!("{prefix}{n}")).collect();
                    }
                }
            }
            if (low.starts_with('v') || low.starts_with('a') || low.starts_with('s'))
                && low.len() >= 2
                && low[1..].chars().all(|ch| ch.is_ascii_digit())
            {
                return vec![low];
            }
            Vec::new()
        }
        "sass" => {
            if let Some(rest) = low.strip_prefix("ur").or_else(|| low.strip_prefix("sr")) {
                if !rest.is_empty() && rest.chars().all(|ch| ch.is_ascii_digit()) {
                    return vec![low];
                }
            }
            if low.starts_with('r')
                && low.len() >= 2
                && low[1..].chars().all(|ch| ch.is_ascii_digit())
            {
                return vec![low];
            }
            Vec::new()
        }
        "riscv-v" => {
            if let Some(rest) = low.strip_prefix("vns") {
                if !rest.is_empty() && rest.chars().all(|ch| ch.is_ascii_digit()) {
                    return vec![low];
                }
            }
            if low.starts_with('v')
                && low.len() >= 2
                && low[1..].chars().all(|ch| ch.is_ascii_digit())
            {
                return vec![low];
            }
            if (low.starts_with('a')
                || low.starts_with('t')
                || low.starts_with('s')
                || low.starts_with('x'))
                && low.len() >= 2
                && low[1..].chars().all(|ch| ch.is_ascii_digit())
            {
                return vec![low];
            }
            Vec::new()
        }
        _ => {
            if low.starts_with('%') && low.len() >= 2 {
                vec![low]
            } else {
                Vec::new()
            }
        }
    }
}

fn is_scalar_addr_reg(reg: &str, format: &str) -> bool {
    match format {
        "ptx" => reg.starts_with("%rd"),
        "maca_asm" => reg.starts_with("st") || reg.starts_with('s'),
        "amdgcn" => reg.starts_with('s'),
        "sass" => reg.starts_with("ur") || reg.starts_with("sr"),
        "riscv-v" => !reg.starts_with('v'),
        _ => false,
    }
}

fn canonical_assoc_stem(op: &str) -> String {
    let mut s = op.trim().to_ascii_lowercase();
    if let Some(dot) = s.split('.').next() {
        if !matches!(dot, "arith" | "llvm") {
            s = dot.to_string();
        } else if let Some(rest) = s.strip_prefix("arith.") {
            s = rest.to_string();
        }
    }
    if let Some(rest) = s.strip_prefix("v_").or_else(|| s.strip_prefix("s_")) {
        s = rest.to_string();
    }
    if let Some(first) = s.split('_').next() {
        s = first.to_string();
    }
    match s.as_str() {
        "add" | "vadd" | "fadd" | "iadd" | "addi" => "add".into(),
        "xor" | "vxor" => "xor".into(),
        "min" | "vmin" | "fmnmx" => "min".into(),
        "max" | "vmax" => "max".into(),
        "or" | "vor" | "lop3" => "or".into(),
        "fma" | "ffma" => "fma".into(),
        _ => s,
    }
}

fn extract_regs_from_segment(seg: &str, format: &str, out: &mut Vec<String>) {
    let re_tok =
        Regex::new(r"(?:%[a-zA-Z][a-zA-Z0-9_]*|\b(?:mt|st|[vasr])\[\d+:\d+\]|\b[a-zA-Z]+\d+\b)")
            .unwrap();
    for m in re_tok.find_iter(seg) {
        for r in expand_reg_token(m.as_str(), format) {
            if !out.contains(&r) {
                out.push(r);
            }
        }
    }
}

fn is_reg_range_bracket(operand: &str, bracket_start: usize, bracket_end: usize) -> bool {
    let inner = operand
        .get(bracket_start + 1..bracket_end - 1)
        .unwrap_or("");
    let Some((lo, hi)) = inner.split_once(':') else {
        return false;
    };
    if lo.is_empty()
        || hi.is_empty()
        || !lo.chars().all(|c| c.is_ascii_digit())
        || !hi.chars().all(|c| c.is_ascii_digit())
    {
        return false;
    }
    let prefix = &operand[..bracket_start];
    let p_low = prefix.to_ascii_lowercase();
    let ends_with_reg_pfx = ["mt", "st", "v", "a", "s", "r"].iter().any(|pfx| {
        if let Some(before) = p_low.strip_suffix(pfx) {
            before
                .chars()
                .next_back()
                .map(|c| !c.is_ascii_alphanumeric() && c != '_')
                .unwrap_or(true)
        } else {
            false
        }
    });
    ends_with_reg_pfx
}

fn parse_inst_regs(
    line: &str,
    format: &str,
    unit: IrUnit,
) -> (String, Vec<String>, Vec<String>, Vec<String>) {
    // Returns (opcode_lower, defs, data_reads, addr_reads)
    if format == "llvm" || format == "ttgir" {
        let mut defs = Vec::new();
        let mut reads = Vec::new();
        let rhs = if let Some(eq) = line.find('=') {
            extract_regs_from_segment(&line[..eq], format, &mut defs);
            &line[eq + 1..]
        } else {
            line
        };
        let op = rhs
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        extract_regs_from_segment(rhs, format, &mut reads);
        return (op, defs, reads, Vec::new());
    }

    let trimmed = line.trim();
    // Strip optional PTX predicate guard `@%p1` / `@!%p1`.
    let after_pred = if trimmed.starts_with('@') {
        trimmed
            .split_once(char::is_whitespace)
            .map(|(_, r)| r.trim())
            .unwrap_or(trimmed)
    } else {
        trimmed
    };
    let (op_raw, rest) = if let Some(paren_idx) = after_pred.find('(') {
        let ws_idx = after_pred.find(char::is_whitespace);
        if ws_idx.map(|w| paren_idx < w).unwrap_or(true) {
            let args = after_pred[paren_idx + 1..]
                .trim()
                .strip_suffix(')')
                .unwrap_or(after_pred[paren_idx + 1..].trim());
            (&after_pred[..paren_idx], args.trim())
        } else if let Some((o, r)) = after_pred.split_once(char::is_whitespace) {
            (o, r.trim())
        } else {
            (after_pred, "")
        }
    } else {
        match after_pred.split_once(char::is_whitespace) {
            Some((o, r)) => (o, r.trim()),
            None => (after_pred, ""),
        }
    };
    let op = op_raw.to_ascii_lowercase();
    if rest.is_empty()
        || matches!(unit, IrUnit::Sync)
        || op == "ret"
        || op == "exit"
        || op == "bra"
        || op == "s_endpgm"
    {
        return (op, Vec::new(), Vec::new(), Vec::new());
    }

    // Split top-level comma operands without breaking `[r1+r2]` or `v[0:3]`.
    let mut ops: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    for ch in rest.chars() {
        match ch {
            '[' | '(' | '{' => {
                depth += 1;
                cur.push(ch);
            }
            ']' | ')' | '}' => {
                depth -= 1;
                cur.push(ch);
            }
            ',' if depth == 0 => {
                ops.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() {
        ops.push(cur.trim().to_string());
    }

    let has_dst = !matches!(unit, IrUnit::MemStore);
    let mut defs = Vec::new();
    let mut data_reads = Vec::new();
    let mut addr_reads = Vec::new();
    let re_bracket = Regex::new(r"\[[^\]]+\]|\([^)]+\)").unwrap();

    for (i, operand) in ops.iter().enumerate() {
        if i == 0 && has_dst {
            // For RISC-V stores and vsetvli, dst is already handled; extract def regs only.
            extract_regs_from_segment(operand, format, &mut defs);
            continue;
        }
        if matches!(unit, IrUnit::MemLoad | IrUnit::MemStore) {
            let mut matched_addr = false;
            let mut outside = String::new();
            let mut last_end = 0usize;
            for bm in re_bracket.find_iter(operand) {
                if bm.as_str().starts_with('[')
                    && is_reg_range_bracket(operand, bm.start(), bm.end())
                {
                    continue;
                }
                matched_addr = true;
                outside.push_str(&operand[last_end..bm.start()]);
                outside.push(' ');
                last_end = bm.end();
                extract_regs_from_segment(bm.as_str(), format, &mut addr_reads);
            }
            if matched_addr {
                outside.push_str(&operand[last_end..]);
                extract_regs_from_segment(&outside, format, &mut data_reads);
            } else if format == "amdgcn"
                && operand.trim_start().to_ascii_lowercase().starts_with("s[")
            {
                extract_regs_from_segment(operand, format, &mut addr_reads);
            } else if format == "riscv-v" {
                let mut tmp = Vec::new();
                extract_regs_from_segment(operand, format, &mut tmp);
                for r in tmp {
                    if is_scalar_addr_reg(&r, format) {
                        if !addr_reads.contains(&r) {
                            addr_reads.push(r);
                        }
                    } else if !data_reads.contains(&r) {
                        data_reads.push(r);
                    }
                }
            } else {
                extract_regs_from_segment(operand, format, &mut data_reads);
            }
        } else {
            extract_regs_from_segment(operand, format, &mut data_reads);
        }
    }
    (op, defs, data_reads, addr_reads)
}

fn analyze_ir_flow(ir_text: &str, format: &str, spill_op_count: usize) -> IrFlowStats {
    use std::collections::{BTreeMap, BTreeSet};

    struct InstInfo {
        unit: IrUnit,
        op_stem: String,
        depth: usize,
        defs: Vec<String>,
        data_reads: Vec<String>,
        addr_reads: Vec<String>,
    }

    let mut insts: Vec<InstInfo> = Vec::new();
    let mut last_def: BTreeMap<String, usize> = BTreeMap::new();
    let mut readers_since_def: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut first_def: BTreeMap<String, usize> = BTreeMap::new();
    let mut last_use: BTreeMap<String, usize> = BTreeMap::new();
    let mut all_regs: BTreeSet<String> = BTreeSet::new();
    let mut ancestors: Vec<BTreeSet<usize>> = Vec::new();

    let mut false_war_count = 0usize;
    let mut false_waw_count = 0usize;

    for raw in ir_text.lines() {
        let Some(clean) = is_ir_code_line(raw) else {
            continue;
        };
        let low = clean.to_ascii_lowercase();
        let unit = classify_ir_unit(&low, format);
        let (op, defs, data_reads, addr_reads) = parse_inst_regs(clean, format, unit);
        let idx = insts.len();

        let mut anc: BTreeSet<usize> = BTreeSet::new();
        let mut depth = 1usize;

        // Track true RAW dependencies from both data reads and scalar address reads.
        for r in data_reads.iter().chain(addr_reads.iter()) {
            all_regs.insert(r.clone());
            last_use.insert(r.clone(), idx);
            if let Some(&w_idx) = last_def.get(r) {
                anc.insert(w_idx);
                if let Some(pa) = ancestors.get(w_idx) {
                    anc.extend(pa.iter().copied());
                }
                depth = depth.max(insts[w_idx].depth + 1);
            }
        }

        // Diagnose post-RA false dependences on vector/data registers (PAIR-V §3.3).
        // Scalar address registers are excluded from false WAR/WAW counting so base pointers do not trigger noise.
        let is_post_ra_fmt = matches!(format, "ptx" | "amdgcn" | "maca_asm" | "sass" | "riscv-v");
        if is_post_ra_fmt {
            for d in &defs {
                if is_scalar_addr_reg(d, format)
                    && matches!(
                        unit,
                        IrUnit::ScalarAddr | IrUnit::MemLoad | IrUnit::MemStore
                    )
                {
                    continue;
                }
                if let Some(rlist) = readers_since_def.get(d) {
                    if rlist
                        .iter()
                        .any(|&r_idx| r_idx < idx && !anc.contains(&r_idx))
                    {
                        false_war_count += 1;
                    }
                }
                if let Some(&w_idx) = last_def.get(d) {
                    let has_readers = readers_since_def
                        .get(d)
                        .map(|v| !v.is_empty())
                        .unwrap_or(false);
                    if (!anc.contains(&w_idx) || !has_readers) && w_idx < idx {
                        false_waw_count += 1;
                    }
                }
            }
        }

        // Update state after checking current instruction against prior reads/writes.
        for r in &data_reads {
            readers_since_def.entry(r.clone()).or_default().push(idx);
        }
        for r in &addr_reads {
            readers_since_def.entry(r.clone()).or_default().push(idx);
        }
        for d in &defs {
            all_regs.insert(d.clone());
            first_def.entry(d.clone()).or_insert(idx);
            last_def.insert(d.clone(), idx);
            readers_since_def.insert(d.clone(), Vec::new());
        }

        ancestors.push(anc);
        let op_stem = canonical_assoc_stem(&op);
        insts.push(InstInfo {
            unit,
            op_stem,
            depth,
            defs,
            data_reads,
            addr_reads,
        });
    }

    let max_dep_chain_depth = insts.iter().map(|i| i.depth).max().unwrap_or(0);
    let unique_phys_regs = all_regs.len();

    let mut max_live_range_span = 0usize;
    for (reg, def_idx) in &first_def {
        if let Some(&use_idx) = last_use.get(reg) {
            if use_idx > *def_idx {
                max_live_range_span = max_live_range_span.max(use_idx - def_idx);
            }
        }
    }

    // Cross-unit interleave ratio over active non-sync/non-scalar-addr instructions.
    let active_units: Vec<IrUnit> = insts
        .iter()
        .map(|i| i.unit)
        .filter(|u| !matches!(u, IrUnit::Sync | IrUnit::ScalarAddr | IrUnit::Other))
        .collect();
    let cross_unit_interleave_ratio = if active_units.len() >= 2 {
        let switches = active_units.windows(2).filter(|w| w[0] != w[1]).count();
        switches as f64 / (active_units.len() - 1) as f64
    } else {
        0.0
    };

    let mut unit_counts: BTreeMap<u8, usize> = BTreeMap::new();
    for u in &active_units {
        let key = match u {
            IrUnit::MemLoad => 1,
            IrUnit::MemStore => 2,
            IrUnit::ComputeMma => 3,
            IrUnit::ComputeValu => 4,
            IrUnit::ComputeBitSfu => 5,
            _ => 0,
        };
        if key > 0 {
            *unit_counts.entry(key).or_insert(0) += 1;
        }
    }
    let active_unit_kinds = unit_counts.values().filter(|&&c| c >= 2).count();

    let mut opps = Vec::new();
    // F1: Dependence depth reduction (same associative op stem chain depth >= 4).
    let mut f1_hit = false;
    if max_dep_chain_depth >= 4 {
        for (idx, ins) in insts.iter().enumerate() {
            if ins.depth >= 4
                && matches!(
                    ins.op_stem.as_str(),
                    "add" | "xor" | "min" | "max" | "or" | "fma"
                )
            {
                let same_stem_anc = ancestors[idx]
                    .iter()
                    .filter(|&&a| insts[a].op_stem == ins.op_stem)
                    .count();
                if same_stem_anc >= 2 {
                    f1_hit = true;
                    break;
                }
            }
        }
    }
    if f1_hit {
        opps.push("F1_DEPENDENCE_DEPTH_REDUCTION".into());
    }

    // F2: Cross-unit interleaving.
    if active_unit_kinds >= 2 && cross_unit_interleave_ratio < 0.35 {
        opps.push("F2_CROSS_UNIT_INTERLEAVE".into());
    }

    // F3: Critical chain first.
    if max_dep_chain_depth >= 4 {
        if let Some((crit_idx, _)) = insts.iter().enumerate().max_by_key(|(_, i)| i.depth) {
            let crit_root = ancestors[crit_idx]
                .iter()
                .copied()
                .min()
                .unwrap_or(crit_idx);
            let has_short_before = (0..crit_root).any(|i| {
                !matches!(
                    insts[i].unit,
                    IrUnit::Sync | IrUnit::ScalarAddr | IrUnit::Other
                ) && insts[i].depth <= 2
                    && !ancestors[crit_idx].contains(&i)
            });
            if has_short_before {
                opps.push("F3_CRITICAL_CHAIN_FIRST".into());
            }
        }
    }

    // F4: Live range and rematerialization.
    if max_live_range_span >= 8 && (spill_op_count > 0 || unique_phys_regs >= 24) {
        opps.push("F4_LIVE_RANGE_REMAT".into());
    }

    // F5: Interleaving memory loads and independent computation.
    for (idx, ins) in insts.iter().enumerate() {
        if ins.unit != IrUnit::MemLoad || ins.defs.is_empty() {
            continue;
        }
        let end_win = (idx + 3).min(insts.len());
        let consumed_soon = (idx + 1..end_win).any(|j| {
            insts[j].data_reads.iter().any(|r| ins.defs.contains(r))
                || insts[j].addr_reads.iter().any(|r| ins.defs.contains(r))
        });
        if consumed_soon {
            let has_indep_compute = insts.iter().enumerate().any(|(k, other)| {
                k != idx
                    && matches!(
                        other.unit,
                        IrUnit::ComputeMma | IrUnit::ComputeValu | IrUnit::ComputeBitSfu
                    )
                    && !ancestors[k].contains(&idx)
                    && !other
                        .defs
                        .iter()
                        .any(|d| ins.data_reads.contains(d) || ins.addr_reads.contains(d))
            });
            if has_indep_compute {
                opps.push("F5_LOAD_COMPUTE_OVERLAP".into());
                break;
            }
        }
    }

    // Post-RA false dependence recoloring opportunity.
    if false_war_count + false_waw_count >= 2 {
        opps.push("POST_RA_FALSE_DEP_RECOLOR".into());
    }

    IrFlowStats {
        false_war_count,
        false_waw_count,
        unique_phys_regs,
        max_dep_chain_depth,
        cross_unit_interleave_ratio,
        max_live_range_span,
        probe_opportunities: opps,
    }
}

fn normalized_ir_skeleton(ir_text: &str, mask_regs: bool) -> Vec<String> {
    let re_ws = Regex::new(r"\s+").unwrap();
    let re_reg_num = Regex::new(r"(%[a-zA-Z]+|\b(?:vns|ur|sr|[vVaAsSrRtTxX]))\d+").unwrap();
    let mut out = Vec::new();
    for raw in ir_text.lines() {
        let Some(clean) = is_ir_code_line(raw) else {
            continue;
        };
        let norm = re_ws.replace_all(clean, " ").trim().to_ascii_lowercase();
        let line = if mask_regs {
            re_reg_num.replace_all(&norm, "$1<R>").into_owned()
        } else {
            norm
        };
        out.push(line);
    }
    out
}

/// Compares control and candidate lowered IR to verify PAIR-V transformation realization,
/// detect compiler-eliminated `ir_noop` edits, and flag post-RA WAR/WAW false dependences.
pub fn diff_lowered_ir(
    control_ir: &str,
    candidate_ir: &str,
    format_hint: Option<&str>,
    intended_family: Option<&str>,
) -> IrDiffReport {
    let format = detect_ir_format(candidate_ir, format_hint);
    let ctrl_fmt = if format_hint.is_some() {
        format.as_str()
    } else {
        ""
    };
    let control = diagnose_lowered_ir(
        control_ir,
        if ctrl_fmt.is_empty() {
            None
        } else {
            Some(ctrl_fmt)
        },
    );
    let candidate = diagnose_lowered_ir(candidate_ir, Some(&format));

    let fam = intended_family
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "general".into());

    let ctrl_exact = normalized_ir_skeleton(control_ir, false);
    let cand_exact = normalized_ir_skeleton(candidate_ir, false);
    let ctrl_masked = normalized_ir_skeleton(control_ir, true);
    let cand_masked = normalized_ir_skeleton(candidate_ir, true);

    let is_recolor =
        fam.contains("recolor") || fam.contains("false-dep") || fam.contains("false_dep");
    let ir_noop = if is_recolor {
        ctrl_exact == cand_exact
    } else {
        ctrl_exact == cand_exact || ctrl_masked == cand_masked
    };

    let delta_false_war = candidate.false_war_count as i64 - control.false_war_count as i64;
    let delta_false_waw = candidate.false_waw_count as i64 - control.false_waw_count as i64;
    let delta_dep_depth = candidate.max_dep_chain_depth as i64 - control.max_dep_chain_depth as i64;
    let delta_interleave_ratio =
        candidate.cross_unit_interleave_ratio - control.cross_unit_interleave_ratio;
    let delta_live_range_span =
        candidate.max_live_range_span as i64 - control.max_live_range_span as i64;
    let delta_spill_ops = candidate.spill_op_count as i64 - control.spill_op_count as i64;
    let delta_mtregs = match (control.mtregs, candidate.mtregs) {
        (Some(c), Some(n)) => Some(n as i64 - c as i64),
        _ => None,
    };
    let delta_wsm_bytes = match (control.wsm_bytes, candidate.wsm_bytes) {
        (Some(c), Some(n)) => Some(n as i64 - c as i64),
        _ => None,
    };
    let delta_spill_bytes = match (control.spill_bytes, candidate.spill_bytes) {
        (Some(c), Some(n)) => Some(n as i64 - c as i64),
        _ => None,
    };
    let delta_mma_count = match (control.mma_inst_count, candidate.mma_inst_count) {
        (Some(c), Some(n)) => Some(n as i64 - c as i64),
        _ => None,
    };
    let delta_min_gvmcnt_wait_distance = match (
        control.min_gvmcnt_wait_distance,
        candidate.min_gvmcnt_wait_distance,
    ) {
        (Some(c), Some(n)) => Some(n as i64 - c as i64),
        _ => None,
    };

    let ctrl_false_total = control.false_war_count + control.false_waw_count;
    let cand_false_total = candidate.false_war_count + candidate.false_waw_count;
    let false_dep_blocking = ((cand_false_total > ctrl_false_total
        || delta_interleave_ratio > 0.05)
        && cand_false_total >= 2)
        || (!is_recolor && fam.contains("interleave") && cand_false_total >= 2);

    let mut unrealized_reason: Option<String> = None;
    let transformation_realized = if ir_noop {
        unrealized_reason =
            Some("compiler eliminated or normalized the source edit (ir_noop)".into());
        false
    } else if fam.contains("tree-reduce") || fam == "f1" {
        if delta_dep_depth < 0 {
            true
        } else {
            unrealized_reason = Some(format!(
                "dependence chain depth did not decrease (delta={delta_dep_depth:+})"
            ));
            false
        }
    } else if fam.contains("interleave") || fam == "f2" {
        if delta_interleave_ratio > 0.05 {
            true
        } else {
            unrealized_reason = Some(format!(
                "cross-unit interleave ratio did not improve (delta={delta_interleave_ratio:+.2})"
            ));
            false
        }
    } else if fam.contains("critical-chain") || fam == "f3" {
        let ctrl_f3 = control
            .probe_opportunities
            .iter()
            .any(|o| o == "F3_CRITICAL_CHAIN_FIRST");
        let cand_f3 = candidate
            .probe_opportunities
            .iter()
            .any(|o| o == "F3_CRITICAL_CHAIN_FIRST");
        if (ctrl_f3 && !cand_f3) || delta_dep_depth < 0 || delta_interleave_ratio > 0.05 {
            true
        } else {
            unrealized_reason = Some(
                "critical long chain was not hoisted ahead of independent short chains".into(),
            );
            false
        }
    } else if fam.contains("remat")
        || fam.contains("register")
        || fam.contains("spill")
        || fam == "f4"
    {
        if delta_live_range_span < 0
            || delta_spill_ops < 0
            || delta_spill_bytes.unwrap_or(0) < 0
            || delta_mtregs.unwrap_or(0) < 0
            || candidate.unique_phys_regs < control.unique_phys_regs
        {
            true
        } else {
            unrealized_reason =
                Some("live range, spill ops, and register count did not decrease".into());
            false
        }
    } else if fam.contains("pipeline")
        || fam.contains("prefetch")
        || fam.contains("overlap")
        || fam.contains("async")
        || fam == "f5"
    {
        let ctrl_f5 = control
            .probe_opportunities
            .iter()
            .any(|o| o == "F5_LOAD_COMPUTE_OVERLAP");
        let cand_f5 = candidate
            .probe_opportunities
            .iter()
            .any(|o| o == "F5_LOAD_COMPUTE_OVERLAP");
        if (ctrl_f5 && !cand_f5)
            || delta_interleave_ratio > 0.05
            || delta_min_gvmcnt_wait_distance.unwrap_or(0) > 0
            || (candidate.sync_barrier_count < control.sync_barrier_count)
        {
            true
        } else {
            unrealized_reason = Some(
                "load-to-use overlap or barrier reduction was not realized in lowered IR".into(),
            );
            false
        }
    } else if fam.contains("mma") || fam.contains("tensor") {
        if delta_mma_count.unwrap_or(0) > 0 {
            true
        } else {
            unrealized_reason = Some(format!(
                "native MMA instruction count did not increase (delta={:+})",
                delta_mma_count.unwrap_or(0)
            ));
            false
        }
    } else if is_recolor {
        if delta_false_war < 0 || delta_false_waw < 0 {
            true
        } else {
            unrealized_reason = Some(format!(
                "WAR/WAW false dependences did not decrease (delta_war={delta_false_war:+}, delta_waw={delta_false_waw:+})"
            ));
            false
        }
    } else {
        true
    };

    let mut hints = Vec::new();
    if ir_noop {
        hints.push("Source edit produced identical lowered IR; change algorithmic structure or compiler hints rather than re-benchmarking.".into());
    } else if false_dep_blocking {
        hints.push("Post-RA physical register reuse introduces WAR/WAW false dependences; separate temporary registers (recolor) before concluding the schedule failed.".into());
    } else if !transformation_realized {
        hints.push(format!("Intended transformation '{fam}' was not visible in final IR; inspect pass ordering or preconditions."));
    }

    let mut summary = format!(
        "ir-diff({format}, family={fam}): noop={ir_noop} realized={transformation_realized} false_dep_blocking={false_dep_blocking} d_war={delta_false_war:+} d_waw={delta_false_waw:+} d_depth={delta_dep_depth:+} d_interleave={delta_interleave_ratio:+.2} d_span={delta_live_range_span:+} d_spill={delta_spill_ops:+}"
    );
    if let Some(dm) = delta_mtregs {
        summary.push_str(&format!(" d_mtregs={dm:+}"));
    }
    if let Some(dw) = delta_wsm_bytes {
        summary.push_str(&format!(" d_wsm={dw:+}"));
    }
    if let Some(ds) = delta_spill_bytes {
        summary.push_str(&format!(" d_spill_b={ds:+}"));
    }
    if let Some(dmma) = delta_mma_count {
        summary.push_str(&format!(" d_mma={dmma:+}"));
    }
    if let Some(dwait) = delta_min_gvmcnt_wait_distance {
        summary.push_str(&format!(" d_wait={dwait:+}"));
    }

    IrDiffReport {
        format,
        intended_family: fam,
        ir_noop,
        transformation_realized,
        false_dep_blocking,
        delta_false_war,
        delta_false_waw,
        delta_dep_depth,
        delta_interleave_ratio,
        delta_live_range_span,
        delta_spill_ops,
        delta_mtregs,
        delta_wsm_bytes,
        delta_spill_bytes,
        delta_mma_count,
        delta_min_gvmcnt_wait_distance,
        unrealized_reason,
        control,
        candidate,
        summary,
        hints,
    }
}

pub fn diagnose_lowered_ir(ir_text: &str, format_hint: Option<&str>) -> IrDiagReport {
    let format = detect_ir_format(ir_text, format_hint);
    let re_llvm_vec =
        Regex::new(r"<\s*(\d+)\s*x\s*(float|double|half|bfloat|i8|i16|i32|i64)\s*>").unwrap();
    let re_ptx_ld = Regex::new(r"\bld\.global(?:\.[a-z0-9]+)*").unwrap();
    let re_spill_bytes = Regex::new(r"(\d+)\s+bytes?\s+spill\s+(?:stores?|loads?)").unwrap();
    let re_maca_mt = Regex::new(r"(?i)(?:\bused\s+(\d+)\s+mtregisters?\b|\bmt(?:reg(?:isters?)?)?\s*[:=]\s*(\d+)\b|\b(\d+)\s+mt\b)").unwrap();
    let re_maca_st = Regex::new(r"(?i)(?:\b(\d+)\s+stregisters?\b|\bst(?:reg(?:isters?)?)?\s*[:=]\s*(\d+)\b|\b(\d+)\s+st\b)").unwrap();
    let re_maca_wsm = Regex::new(r"(?i)(?:\bwsm\s*[:=]?\s*(\d+)\s*(kib|kb|bytes?|b)?\b|\b(\d+)\s*(kib|kb|bytes?|b)\s+(?:shared(?:\s+mem(?:ory)?)?|wsm|bsm)\b|\bgroup_segment_fixed_size\s*[:=]\s*(\d+)\b)").unwrap();
    let re_maca_stack = Regex::new(r"(?i)(\d+)\s+bytes?\s+stack\s+frame").unwrap();
    let re_maca_mma = Regex::new(r"(?:__builtin_mxc_mma_[A-Za-z0-9_]*|@llvm\.mxc\.mma[A-Za-z0-9_.]*|\bmma_16x16[A-Za-z0-9_]*|\bv_mfma_[A-Za-z0-9_]*|\bv_wmma_[A-Za-z0-9_]*|\bmma\.sync\b)").unwrap();
    let re_maca_async_ld =
        Regex::new(r"(?i)(?:__builtin_mxc_load_global_async(\d*)|\bldg_b(\d+)\b)").unwrap();
    let re_maca_wait =
        Regex::new(r"(?i)(?:__builtin_mxc_arrive_gvmcnt|arrive_gvmcnt|wait_gvmcnt)").unwrap();

    let mut total_ops = 0usize;
    let mut sync_barrier_count = 0usize;
    let mut scalar_op_count = 0usize;
    let mut spill_op_count = 0usize;
    let mut min_vec_bits: Option<u32> = None;
    let mut max_vec_bits: Option<u32> = None;
    let mut mtregs: Option<u64> = None;
    let mut stregs: Option<u64> = None;
    let mut wsm_bytes: Option<u64> = None;
    let mut spill_bytes_total: u64 = 0;
    let mut saw_spill_meta = false;
    let mut mma_hits: u64 = 0;
    let mut pending_async_ld_ops: Vec<usize> = Vec::new();
    let mut wait_distances: Vec<usize> = Vec::new();

    let mut record_bits = |bits: u32| {
        min_vec_bits = Some(min_vec_bits.map_or(bits, |m| m.min(bits)));
        max_vec_bits = Some(max_vec_bits.map_or(bits, |m| m.max(bits)));
    };

    for raw in ir_text.lines() {
        let line = raw.trim();
        let low_pre = line.to_ascii_lowercase();
        if low_pre.starts_with(".vgpr_spill_count:") || low_pre.starts_with("vgpr_spill_count:") {
            if let Some(v) = low_pre
                .split(':')
                .nth(1)
                .and_then(|s| s.trim().parse::<usize>().ok())
            {
                if v > 0 && spill_op_count == 0 {
                    spill_op_count = v;
                }
            }
            continue;
        }
        if low_pre.starts_with(".private_segment_fixed_size:")
            || low_pre.starts_with("private_segment_fixed_size:")
        {
            if let Some(nb) = low_pre
                .split(':')
                .nth(1)
                .and_then(|s| s.trim().parse::<u64>().ok())
            {
                if nb > 0 {
                    saw_spill_meta = true;
                    spill_bytes_total = spill_bytes_total.max(nb);
                    if spill_op_count == 0 {
                        spill_op_count = 1;
                    }
                }
            }
            continue;
        }
        if line.is_empty()
            || line.starts_with("//")
            || line.starts_with(';')
            || line.starts_with('.')
            || line.starts_with('}')
            || line.starts_with('{')
            || line.ends_with(':')
            || line.starts_with("define ")
            || line.starts_with("declare ")
            || line.starts_with("func.func")
        {
            continue;
        }
        let low = line.to_ascii_lowercase();
        for caps in re_spill_bytes.captures_iter(&low) {
            saw_spill_meta = true;
            if let Ok(nb) = caps[1].parse::<u64>() {
                if nb > 0 {
                    spill_op_count += 1;
                    spill_bytes_total = spill_bytes_total.saturating_add(nb);
                }
            }
        }
        if let Some(caps) = re_maca_stack.captures(&low) {
            saw_spill_meta = true;
            if let Ok(nb) = caps[1].parse::<u64>() {
                if nb > 0 {
                    spill_op_count += 1;
                    spill_bytes_total = spill_bytes_total.saturating_add(nb);
                }
            }
        }
        if format == "maca_asm"
            || low.starts_with("maca info")
            || low.contains("mtreg")
            || low.contains("streg")
            || low.contains("wsm")
        {
            if let Some(c) = re_maca_mt.captures(&low) {
                if let Some(v) = c
                    .get(1)
                    .or_else(|| c.get(2))
                    .or_else(|| c.get(3))
                    .and_then(|m| m.as_str().parse::<u64>().ok())
                {
                    mtregs = Some(mtregs.map_or(v, |m| m.max(v)));
                }
            }
            if let Some(c) = re_maca_st.captures(&low) {
                if let Some(v) = c
                    .get(1)
                    .or_else(|| c.get(2))
                    .or_else(|| c.get(3))
                    .and_then(|m| m.as_str().parse::<u64>().ok())
                {
                    stregs = Some(stregs.map_or(v, |m| m.max(v)));
                }
            }
            if let Some(c) = re_maca_wsm.captures(&low) {
                let raw_val = c
                    .get(1)
                    .or_else(|| c.get(3))
                    .or_else(|| c.get(5))
                    .and_then(|m| m.as_str().parse::<u64>().ok());
                let unit = c
                    .get(2)
                    .or_else(|| c.get(4))
                    .map(|m| m.as_str())
                    .unwrap_or("");
                if let Some(v) = raw_val {
                    let bytes = if unit == "kb" || unit == "kib" {
                        v.saturating_mul(1024)
                    } else {
                        v
                    };
                    wsm_bytes = Some(wsm_bytes.map_or(bytes, |m| m.max(bytes)));
                }
            }
        }
        if low.starts_with("maca info")
            || low.starts_with("function properties for ")
            || low.starts_with("resource summary:")
            || low.contains("bytes stack frame")
        {
            continue;
        }
        total_ops += 1;
        mma_hits += re_maca_mma.find_iter(&low).count() as u64;

        if format == "maca_asm" {
            if let Some(caps) = re_maca_async_ld.captures(&low) {
                if let Some(bits) = caps
                    .get(1)
                    .or_else(|| caps.get(2))
                    .and_then(|m| m.as_str().parse::<u32>().ok())
                {
                    if bits > 0 {
                        record_bits(bits);
                    }
                }
                pending_async_ld_ops.push(total_ops);
            }
            if re_maca_wait.is_match(&low) {
                sync_barrier_count += 1;
                if let Some(ld_op_idx) = pending_async_ld_ops.first().copied() {
                    wait_distances.push(total_ops.saturating_sub(ld_op_idx));
                    pending_async_ld_ops.remove(0);
                }
            } else if low.contains("syncthreads")
                || low.contains("barrier")
                || low.contains("arrive_bsmcnt")
                || low.contains("wait_bsmcnt")
                || low.contains("stop_reordering")
                || low.starts_with("snop")
            {
                sync_barrier_count += 1;
            }
            if low.contains("ld_local")
                || low.contains("st_local")
                || low.starts_with("scratch_load")
                || low.starts_with("scratch_store")
            {
                spill_op_count += 1;
            }
            if low.starts_with("s_")
                || low.starts_with("mov ")
                || low.starts_with("add ")
                || low.starts_with("mad ")
            {
                scalar_op_count += 1;
            }
        } else if format == "ptx" {
            if low.contains("bar.sync") || low.contains("barrier.sync") || low.contains("membar") {
                sync_barrier_count += 1;
            }
            if low.contains("ld.local") || low.contains("st.local") {
                spill_op_count += 1;
            }
            if let Some(m) = re_ptx_ld.find(&low) {
                let tok = m.as_str();
                let elem_bits: u32 = if tok.contains("64") {
                    64
                } else if tok.contains("16") {
                    16
                } else if tok.contains(".u8") || tok.contains(".s8") || tok.contains(".b8") {
                    8
                } else {
                    32
                };
                let vec: u32 = if tok.contains(".v4") {
                    4
                } else if tok.contains(".v2") {
                    2
                } else {
                    1
                };
                record_bits(elem_bits * vec);
            }
            if low.starts_with("add.s32")
                || low.starts_with("add.u32")
                || low.starts_with("mad.lo")
                || low.starts_with("mul.lo")
                || low.starts_with("shl.")
                || low.starts_with("shr.")
                || low.starts_with("setp.")
                || low.starts_with("selp.")
                || low.starts_with("bra ")
            {
                scalar_op_count += 1;
            }
        } else {
            if low.contains("s.barrier")
                || low.contains("s_barrier")
                || low.contains("bar.sync")
                || low.contains("syncthreads")
                || low.contains("gpu.barrier")
                || low.contains("fence ")
                || low.contains("set_cross_flag")
                || low.contains("wait_cross_flag")
            {
                sync_barrier_count += 1;
            }
            if (low.contains("alloca ") && (low.contains("spill") || low.contains("addrspace(5)")))
                || low.starts_with("scratch_load")
                || low.starts_with("scratch_store")
                || low.contains("folded spill")
                || low.contains("folded reload")
            {
                spill_op_count += 1;
            }
            if low.contains("load ") || low.contains("tt.load") {
                if let Some(caps) = re_llvm_vec.captures(&low) {
                    if let Ok(n) = caps[1].parse::<u32>() {
                        let eb: u32 = match &caps[2] {
                            "double" | "i64" => 64,
                            "float" | "i32" => 32,
                            "half" | "bfloat" | "i16" => 16,
                            _ => 8,
                        };
                        record_bits(n * eb);
                    }
                } else if low.contains("load float") || low.contains("load i32") {
                    record_bits(32);
                } else if low.contains("load half") || low.contains("load i16") {
                    record_bits(16);
                }
            }
            if low.contains(" add i32")
                || low.contains(" add i64")
                || low.contains(" mul i32")
                || low.contains(" icmp ")
                || low.contains("getelementptr")
                || low.contains("arith.addi")
                || low.contains("arith.muli")
                || low.contains("arith.cmpi")
            {
                scalar_op_count += 1;
            }
        }
    }

    let scalar_op_ratio = if total_ops > 0 {
        scalar_op_count as f64 / total_ops as f64
    } else {
        0.0
    };

    let flow = analyze_ir_flow(ir_text, &format, spill_op_count);
    let mma_inst_count = if format == "maca_asm" || mma_hits > 0 {
        Some(mma_hits)
    } else {
        None
    };
    let spill_bytes = if format == "maca_asm" || saw_spill_meta {
        Some(spill_bytes_total)
    } else {
        None
    };
    let (avg_gvmcnt_wait_distance, min_gvmcnt_wait_distance) = if wait_distances.is_empty() {
        (None, None)
    } else {
        let sum: usize = wait_distances.iter().sum();
        let min_d = wait_distances.iter().copied().min();
        (Some(sum as f64 / wait_distances.len() as f64), min_d)
    };

    let mut hints = Vec::new();
    let dominant_bound = if spill_op_count > 0 {
        hints.push("Reduce tile size / live register pressure or split accumulators to eliminate local spills.".into());
        "REGISTER_OR_SRAM_SPILL"
    } else if format == "maca_asm" && min_gvmcnt_wait_distance.map(|d| d <= 1).unwrap_or(false) {
        hints.push("Async LDG to arrive_gvmcnt wait distance is <= 1 instruction; hoist loads ahead of MMA/VALU work to overlap global latency.".into());
        "WAIT_DISTANCE_TOO_SHORT"
    } else if sync_barrier_count >= 8 || scalar_op_ratio > 0.25 {
        hints.push("Hoist scalar index math, fuse reductions, and reduce barriers/cross-flags.".into());
        "SYNC_OR_SCALAR_STALL"
    } else if min_vec_bits.unwrap_or(128) < 128 {
        hints.push("Widen global loads to 128-bit vectorized transactions (e.g., v4.b32 / float4 / <4 x float>).".into());
        "MEM_UNCOALESCED_LATENCY"
    } else if flow.false_war_count + flow.false_waw_count >= 3 {
        hints.push("Post-RA physical register reuse creates WAR/WAW false dependences; try separate temporaries (whole-value recoloring).".into());
        "POST_RA_FALSE_DEP_STALL"
    } else {
        "HEALTHY"
    }
    .to_string();

    let mut summary = format!(
        "ir({format}): bound={dominant_bound} ops={total_ops} spills={spill_op_count} barriers={sync_barrier_count} scalar_ratio={:.2} min_vec_bits={} war={} waw={} depth={} interleave={:.2}",
        scalar_op_ratio,
        min_vec_bits.map(|v| v.to_string()).unwrap_or_else(|| "n/a".into()),
        flow.false_war_count,
        flow.false_waw_count,
        flow.max_dep_chain_depth,
        flow.cross_unit_interleave_ratio,
    );
    if let Some(m) = mtregs {
        summary.push_str(&format!(" mtregs={m}"));
    }
    if let Some(s) = stregs {
        summary.push_str(&format!(" stregs={s}"));
    }
    if let Some(w) = wsm_bytes {
        summary.push_str(&format!(" wsm={w}B"));
    }
    if let Some(mm) = mma_inst_count {
        summary.push_str(&format!(" mma={mm}"));
    }
    if let Some(d) = min_gvmcnt_wait_distance {
        summary.push_str(&format!(" min_wait={d}"));
    }

    IrDiagReport {
        format,
        total_ops,
        sync_barrier_count,
        min_vec_load_bits: min_vec_bits,
        max_vec_load_bits: max_vec_bits,
        scalar_op_count,
        scalar_op_ratio,
        spill_op_count,
        false_war_count: flow.false_war_count,
        false_waw_count: flow.false_waw_count,
        unique_phys_regs: flow.unique_phys_regs,
        max_dep_chain_depth: flow.max_dep_chain_depth,
        cross_unit_interleave_ratio: flow.cross_unit_interleave_ratio,
        max_live_range_span: flow.max_live_range_span,
        probe_opportunities: flow.probe_opportunities,
        mtregs,
        stregs,
        wsm_bytes,
        spill_bytes,
        mma_inst_count,
        avg_gvmcnt_wait_distance,
        min_gvmcnt_wait_distance,
        dominant_bound,
        summary,
        hints,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_ptxas_output_detects_spills() {
        let log = r#"
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z10attn_fwd_kPf' for 'sm_90'
ptxas info    : Used 168 registers, 16384 bytes smem, 64 bytes lmem, 32 bytes spill stores, 64 bytes spill loads, 384 bytes cmem[0]
ptxas info    : Compiling entry function '_Z9rmsnorm_kPf' for 'sm_90'
ptxas info    : Used 32 registers, 4096 bytes smem, 320 bytes cmem[0]
"#;
        let rep = parse_ptxas_output(log);
        assert_eq!(rep.kernels.len(), 2);
        assert!(rep.has_spills);
        assert_eq!(rep.total_spill_bytes, 96);
        assert_eq!(rep.max_registers_per_thread, Some(168));
        assert!(rep.kernels[0].has_spills);
        assert!(!rep.kernels[1].has_spills);
        assert!(rep.warnings.len() >= 2);

        let split_spill_log = r#"
ptxas info    : Compiling entry function 'k' for 'sm_89'
ptxas info    : Function properties for k
    16 bytes stack frame, 8 bytes spill stores, 4 bytes spill loads
ptxas info    : Used 32 registers, 0 bytes smem, 320 bytes cmem[0]
"#;
        let rep_split = parse_ptxas_output(split_spill_log);
        assert_eq!(rep_split.kernels.len(), 1);
        assert!(rep_split.has_spills);
        assert_eq!(rep_split.total_spill_bytes, 12);
        assert_eq!(rep_split.kernels[0].spill_stores_bytes, 8);
        assert_eq!(rep_split.kernels[0].spill_loads_bytes, 4);
        assert_eq!(rep_split.kernels[0].lmem_bytes, 16);
    }

    #[test]
    fn test_parse_sanitizer_output_clean_and_errors() {
        let r_empty = parse_sanitizer_output("");
        assert!(!r_empty.passed);
        assert_eq!(r_empty.error_count, 1);
        assert!(r_empty
            .hazard_categories
            .contains(&"missing_summary".to_string()));

        let rc_zero = "========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n";
        let r_rc_zero = parse_sanitizer_output(rc_zero);
        assert!(
            r_rc_zero.passed
                && r_rc_zero.error_count == 0
                && r_rc_zero.hazard_categories.is_empty()
        );

        let rc_one = "========= RACECHECK SUMMARY: 1 hazard displayed (1 error, 0 warnings)\n";
        let r_rc_one = parse_sanitizer_output(rc_one);
        assert!(!r_rc_one.passed && r_rc_one.error_count == 1);
        assert!(r_rc_one
            .hazard_categories
            .contains(&"racecheck_hazard".to_string()));

        let clean = "========= COMPUTE-SANITIZER\n========= ERROR SUMMARY: 0 errors\n";
        let r_ok = parse_sanitizer_output(clean);
        assert!(r_ok.passed && r_ok.error_count == 0);

        let bad = r#"
========= COMPUTE-SANITIZER
========= Invalid __global__ read of size 4 bytes
========= Hazard between write and read in shared memory
========= ERROR SUMMARY: 2 errors
"#;
        let r_bad = parse_sanitizer_output(bad);
        assert!(!r_bad.passed);
        assert_eq!(r_bad.error_count, 2);
        assert!(r_bad
            .hazard_categories
            .contains(&"memcheck_oob".to_string()));
        assert!(r_bad
            .hazard_categories
            .contains(&"racecheck_hazard".to_string()));
    }

    #[test]
    fn test_amdahl_rank_orders_by_end_to_end_leverage() {
        let ops = vec![
            AmdahlOpInput {
                name: "bias".into(),
                duration_us: 2.0,
                speedup_cap: Some(4.0),
                launch_floor_us: Some(5.0),
                ..Default::default()
            },
            AmdahlOpInput {
                name: "attn".into(),
                duration_us: 60.0,
                speedup_cap: Some(4.0),
                launch_floor_us: Some(5.0),
                ..Default::default()
            },
            AmdahlOpInput {
                name: "ffn".into(),
                duration_us: 38.0,
                speedup_cap: Some(2.0),
                launch_floor_us: Some(5.0),
                ..Default::default()
            },
        ];
        let rep = amdahl_rank(&ops).unwrap();
        assert!((rep.total_duration_us - 100.0).abs() < 1e-9);
        assert!((rep.patchable_share_pct - 100.0).abs() < 1e-9);
        assert!((rep.non_patchable_share_pct - 0.0).abs() < 1e-9);
        assert_eq!(rep.ranked[0].name, "attn");
        assert!((rep.ranked[0].theoretical_ceiling - 2.5).abs() < 1e-9);
        assert!((rep.ranked[0].capped_ceiling - (1.0 / 0.55)).abs() < 1e-9);
        assert!(rep.ranked[2].below_launch_floor);
    }

    #[test]
    fn test_amdahl_rank_locks_non_patchable_ops() {
        let ops = vec![
            AmdahlOpInput {
                name: "Cijk_gemm".into(),
                duration_us: 70.0,
                speedup_cap: Some(4.0),
                patchable: Some(false),
                non_patchable_kind: Some("tensile_precompiled".into()),
                ..Default::default()
            },
            AmdahlOpInput {
                name: "dsa_kernel".into(),
                duration_us: 30.0,
                speedup_cap: Some(4.0),
                patchable: Some(true),
                source_file: Some("dsa.hip".into()),
                source_line: Some(12),
                ..Default::default()
            },
        ];
        let rep = amdahl_rank(&ops).unwrap();
        assert!((rep.patchable_share_pct - 30.0).abs() < 1e-9);
        assert!((rep.non_patchable_share_pct - 70.0).abs() < 1e-9);
        assert_eq!(rep.ranked[0].name, "dsa_kernel");
        assert!(rep.ranked[0].patchable);
        assert_eq!(rep.ranked[1].name, "Cijk_gemm");
        assert!(!rep.ranked[1].patchable);
        assert!((rep.ranked[1].capped_ceiling - 1.0).abs() < 1e-9);
        assert!((rep.ranked[1].theoretical_ceiling - 1.0).abs() < 1e-9);
        assert!((rep.ranked[1].speedup_cap_used - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_parse_compiler_diag_compresses_and_parses_generic_resources() {
        let stderr = r#"
In file included from kernel.cu:4:
kernel.cu:12:5: error: use of undeclared identifier 'smem_tile'
in instantiation of function template specialization 'foo<16>'
required from here
note: candidate function not viable
kernel.cu:12:5: error: use of undeclared identifier 'smem_tile'
kernel.cu:28:9: fatal error: expected ';' before '}' token
Compiling entry function 'mla_decode_k'
VGPR: 144, SGPR: 48, LDS: 32768 bytes, Scratch: 64
"#;
        let rep = parse_compiler_diag(stderr, 8);
        assert_eq!(rep.total_errors, 2);
        assert_eq!(rep.errors.len(), 2);
        assert!(rep.omitted_lines >= 4);
        assert!(rep.has_spills);
        assert_eq!(rep.max_registers_per_thread, Some(144));
        assert_eq!(rep.generic_resources.len(), 1);
        assert_eq!(rep.generic_resources[0].sgprs, Some(48));
        assert_eq!(rep.generic_resources[0].smem_bytes, 32768);
        assert!(rep.compressed_digest.lines().count() <= 15);
        assert!(rep.compressed_digest.contains("smem_tile"));
        assert!(rep.compressed_digest.contains("resource_warning"));
    }

    #[test]
    fn test_diff_compiler_resources_ptxas_and_generic() {
        let arch = crate::profiler::ArchSpec {
            num_cus: Some(80),
            max_threads_per_cu: Some(2048),
            max_regs_per_cu: Some(65536),
            max_shared_mem_per_cu_bytes: Some(65536),
            max_blocks_per_cu: Some(16),
            ..Default::default()
        };
        let ctrl = "ptxas info : Compiling entry function 'mla_k'\nptxas info : Used 64 registers, 16384 bytes smem, 0 bytes cmem[0]\n";
        let cand = "ptxas info : Compiling entry function 'mla_k'\nptxas info : Used 128 registers, 32768 bytes smem, 64 bytes spill stores, 32 bytes spill loads\n";
        let d = diff_compiler_resources(ctrl, cand, Some(&arch), Some(256), Some(160));
        assert_eq!(d.delta_regs, Some(64));
        assert_eq!(d.delta_smem_bytes, 16384);
        assert_eq!(d.delta_spill_bytes, 96);
        assert!(d.regressed_spill);
        assert!(d.regressed_occupancy);
        assert!(d.summary.contains("REGRESSED"), "{}", d.summary);

        let gen_ctrl = "VGPR: 64, SGPR: 32, AGPR: 16, LDS: 8192 bytes, Scratch: 0\n";
        let gen_cand = "VGPR: 96, SGPR: 32, AGPR: 32, LDS: 16384 bytes, Scratch: 0\n";
        let gd = diff_compiler_resources(gen_ctrl, gen_cand, Some(&arch), Some(128), None);
        assert_eq!(gd.delta_regs, Some(32));
        assert_eq!(gd.delta_smem_bytes, 8192);
        assert!(!gd.regressed_spill);
        let parsed = parse_compiler_diag(gen_cand, 4);
        assert_eq!(parsed.generic_resources[0].agprs, Some(32));
    }

    #[test]
    fn test_parse_mxcc_dlink_asm_and_mma_count() {
        let log = r#"
Compiling entry function 'mla_decode'
resource summary: 96 MT + 40 ST, WSM: 32 KiB, scratch: 0
.text
  __builtin_mxc_mma_16x16x16f16(b, a, acc)
  __builtin_mxc_mma_16x16x16f16(b, a, acc)
"#;
        let rep = parse_compiler_diag(log, 4);
        assert!(!rep.has_spills);
        assert_eq!(rep.max_registers_per_thread, Some(96));
        assert_eq!(rep.generic_resources[0].sgprs, Some(40));
        assert_eq!(rep.generic_resources[0].smem_bytes, 32 * 1024);
        assert_eq!(rep.mma_inst_count, Some(2));
    }

    #[test]
    fn test_parse_amdgpu_metadata_spill_without_vgpr_spill_count() {
        let no_spill = r#"
---
amdhsa.kernels:
  - .group_segment_fixed_size: 65536
    .name: k_mla_ok
    .private_segment_fixed_size: 0
    .sgpr_count: 32
    .vgpr_count: 97
...
"#;
        let rep = parse_compiler_diag(no_spill, 4);
        assert!(!rep.has_spills);
        assert_eq!(rep.max_registers_per_thread, Some(97));
        assert_eq!(rep.generic_resources.len(), 1);
        assert_eq!(rep.generic_resources[0].name, "k_mla_ok");
        assert_eq!(rep.generic_resources[0].sgprs, Some(32));
        assert_eq!(rep.generic_resources[0].smem_bytes, 65536);
        assert_eq!(rep.generic_resources[0].spill_bytes, 0);

        let with_priv_spill = r#"
  - .name: k_mla_spill
    .vgpr_count: 144
    .private_segment_fixed_size: 128
    .group_segment_fixed_size: 8192
"#;
        let rep2 = parse_compiler_diag(with_priv_spill, 4);
        assert!(rep2.has_spills);
        assert_eq!(rep2.generic_resources.len(), 1);
        assert_eq!(rep2.generic_resources[0].spill_bytes, 128);
        assert_eq!(rep2.generic_resources[0].smem_bytes, 8192);
    }

    #[test]
    fn test_diagnose_numerical_failure_categories() {
        let base: Vec<f64> = (0..128).map(|i| ((i as f64) * 0.1).sin() + 1.5).collect();

        // 1. ALL_ZERO_OUTPUT
        let r_zero = diagnose_numerical_failure(&NumericalDiagRequest {
            actual: Some(vec![0.0; 128]),
            expected: Some(base.clone()),
            ..Default::default()
        });
        assert_eq!(r_zero.category, "ALL_ZERO_OUTPUT");

        // 2. NAN_OR_INF
        let mut nan_v = base.clone();
        nan_v[5] = f64::NAN;
        let r_nan = diagnose_numerical_failure(&NumericalDiagRequest {
            actual: Some(nan_v),
            expected: Some(base.clone()),
            ..Default::default()
        });
        assert_eq!(r_nan.category, "NAN_OR_INF");

        // 3. CONSTANT_SCALE_ERROR
        let sc: Vec<f64> = base.iter().map(|v| v * std::f64::consts::LOG2_E).collect();
        let r_sc = diagnose_numerical_failure(&NumericalDiagRequest {
            actual: Some(sc),
            expected: Some(base.clone()),
            ..Default::default()
        });
        assert_eq!(r_sc.category, "CONSTANT_SCALE_ERROR");
        assert!(r_sc.summary.contains("1.4427"), "{}", r_sc.summary);

        // 4. BOUNDARY_TAIL_ERROR
        let mut tail = base.clone();
        for v in &mut tail[96..] {
            *v += 0.5;
        }
        let r_tail = diagnose_numerical_failure(&NumericalDiagRequest {
            actual: Some(tail),
            expected: Some(base.clone()),
            ..Default::default()
        });
        assert_eq!(r_tail.category, "BOUNDARY_TAIL_ERROR");

        // 5. WARP_OR_SPLIT_REDUCTION_ERROR
        let mut warp = base.clone();
        for chunk in warp.chunks_mut(64) {
            for v in &mut chunk[32..] {
                *v += 0.25;
            }
        }
        let r_warp = diagnose_numerical_failure(&NumericalDiagRequest {
            actual: Some(warp),
            expected: Some(base),
            target_warp_size: Some(64),
            ..Default::default()
        });
        assert_eq!(r_warp.category, "WARP_OR_SPLIT_REDUCTION_ERROR");
    }

    #[test]
    fn test_diagnose_lowered_ir_ptx_and_llvm() {
        let ptx_scalar = r#"
.visible .entry k() {
  ld.local.f32 %f1, [%rd1];
  ld.global.b32 %r1, [%rd2];
  bar.sync 0;
  bar.sync 0;
  bar.sync 0;
  bar.sync 0;
  bar.sync 0;
  bar.sync 0;
  bar.sync 0;
  bar.sync 0;
  add.s32 %r2, %r1, 1;
  mad.lo.s32 %r3, %r2, 4, %r1;
  ret;
}
"#;
        let r = diagnose_lowered_ir(ptx_scalar, None);
        assert_eq!(r.format, "ptx");
        assert_eq!(r.spill_op_count, 1);
        assert_eq!(r.sync_barrier_count, 8);
        assert_eq!(r.min_vec_load_bits, Some(32));
        assert_eq!(r.dominant_bound, "REGISTER_OR_SRAM_SPILL");

        let llvm_sync = r#"
define void @k() {
  call void @llvm.amdgcn.s.barrier()
  %v = load <4 x float>, ptr addrspace(1) %p
  %s1 = add i32 %a, %b
  %s2 = add i32 %s1, %c
  %s3 = add i32 %s2, 1
  ret void
}
"#;
        let rl = diagnose_lowered_ir(llvm_sync, None);
        assert_eq!(rl.format, "llvm");
        assert_eq!(rl.sync_barrier_count, 1);
        assert_eq!(rl.max_vec_load_bits, Some(128));
        assert_eq!(rl.dominant_bound, "SYNC_OR_SCALAR_STALL");

        let ptx_uncoal = r#"
.visible .entry k2() {
  ld.global.f16 %h1, [%rd1];
  fma.rn.f16 %h2, %h1, %h1, %h1;
  fma.rn.f16 %h3, %h2, %h1, %h1;
  fma.rn.f16 %h4, %h3, %h1, %h1;
  fma.rn.f16 %h5, %h4, %h1, %h1;
  ret;
}
"#;
        let ru = diagnose_lowered_ir(ptx_uncoal, Some("ptx"));
        assert_eq!(ru.min_vec_load_bits, Some(16));
        assert_eq!(ru.dominant_bound, "MEM_UNCOALESCED_LATENCY");
    }

    #[test]
    fn test_pairv_false_dep_recolor_and_scalar_addr_exclusion() {
        // Venus-style interleaved MIN (VALU) & XOR (BitALU) with WAR reuse of vns0.
        let rvv_war = r#"
vmin.vv vns0, v1, v2
vxor.vv vns1, vns0, v3
vmin.vv vns0, v4, v5
vxor.vv vns2, vns0, v6
"#;
        let rep = diagnose_lowered_ir(rvv_war, None);
        assert_eq!(rep.format, "riscv-v");
        assert!(
            rep.false_war_count >= 1,
            "expected WAR false dep, got {rep:?}"
        );
        assert!(
            rep.cross_unit_interleave_ratio > 0.5,
            "expected interleaved ratio, got {rep:?}"
        );

        // Renaming second write/read to vns9 removes WAR false dependence.
        let rvv_clean = r#"
vmin.vv vns0, v1, v2
vxor.vv vns1, vns0, v3
vmin.vv vns9, v4, v5
vxor.vv vns2, vns9, v6
"#;
        let diff = diff_lowered_ir(rvv_war, rvv_clean, Some("riscv-v"), Some("recolor"));
        assert!(!diff.ir_noop);
        assert!(
            diff.transformation_realized,
            "expected recolor realized: {diff:?}"
        );
        assert!(
            diff.delta_false_war < 0,
            "expected delta_false_war < 0: {diff:?}"
        );

        // Scalar address base register in brackets must not trigger false vector WAR warnings.
        let amdgcn_addr = r#"
global_load_dwordx4 v0, v[10:11], s[4:5]
global_load_dwordx4 v1, v[12:13], s[4:5]
s_add_u32 s4, s4, 16
"#;
        let addr_rep = diagnose_lowered_ir(amdgcn_addr, None);
        assert_eq!(addr_rep.format, "amdgcn");
        assert_eq!(
            addr_rep.unique_phys_regs, 8,
            "expected v0,v1,v10,v11,v12,v13,s4,s5 extracted: {addr_rep:?}"
        );
        assert_eq!(
            addr_rep.false_war_count, 0,
            "scalar base should not trigger WAR: {addr_rep:?}"
        );
        assert_eq!(
            addr_rep.false_waw_count, 0,
            "scalar base should not trigger WAW: {addr_rep:?}"
        );

        let mut maca_regs = Vec::new();
        extract_regs_from_segment("mt[0:3], st[4:5], v[1:2]", "maca_asm", &mut maca_regs);
        assert_eq!(
            maca_regs,
            vec!["mt0", "mt1", "mt2", "mt3", "st4", "st5", "v1", "v2"]
        );
    }

    #[test]
    fn test_maca_dlink_asm_diag_and_diff() {
        let ctrl_asm = r#"
// xcore1500 dlink-asm
maca info : Used 224 MTregisters, 40 STregisters, 64 KiB WSM, 32 bytes spill stores, 32 bytes spill loads
.text
  __builtin_mxc_load_global_async128(dst0, src0)
  __builtin_mxc_arrive_gvmcnt(0)
  __builtin_mxc_mma_16x16x16bf16(mt[0:3], mt[4:7], mt[8:11])
"#;
        let cand_asm = r#"
// xcore1500 dlink-asm
maca info : Used 128 MTregisters, 36 STregisters, 32 KiB WSM, 0 bytes spill stores, 0 bytes spill loads
.text
  __builtin_mxc_load_global_async128(dst0, src0)
  __builtin_mxc_byte_perm(mt12, mt13, st0)
  __builtin_mxc_mma_16x16x16bf16(mt[0:3], mt[4:7], mt[8:11])
  __builtin_mxc_mma_16x16x16bf16(mt[16:19], mt[20:23], mt[24:27])
  __builtin_mxc_arrive_gvmcnt(0)
"#;
        let rep_ctrl = diagnose_lowered_ir(ctrl_asm, None);
        assert_eq!(rep_ctrl.format, "maca_asm");
        assert_eq!(rep_ctrl.mtregs, Some(224));
        assert_eq!(rep_ctrl.stregs, Some(40));
        assert_eq!(rep_ctrl.wsm_bytes, Some(64 * 1024));
        assert_eq!(rep_ctrl.spill_bytes, Some(64));
        assert_eq!(rep_ctrl.mma_inst_count, Some(1));
        assert_eq!(rep_ctrl.min_gvmcnt_wait_distance, Some(1));
        assert_eq!(rep_ctrl.dominant_bound, "REGISTER_OR_SRAM_SPILL");

        let x1020_asm = r#"
// xcore1020 dlink-asm
maca info : Used 96 MTregisters, 32 STregisters, 32 KiB WSM, 0 bytes spill stores, 0 bytes spill loads
.text
  __builtin_mxc_mma_16x16x16bf16(mt[0:3], mt[4:7], mt[8:11])
"#;
        let rep_x1020 = diagnose_lowered_ir(x1020_asm, None);
        assert_eq!(rep_x1020.format, "maca_asm");
        assert_eq!(rep_x1020.mtregs, Some(96));

        let noop = diff_lowered_ir(ctrl_asm, ctrl_asm, Some("maca_asm"), Some("pipeline"));
        assert!(noop.ir_noop && !noop.transformation_realized);

        let diff_pipe = diff_lowered_ir(ctrl_asm, cand_asm, None, Some("pipeline"));
        assert_eq!(diff_pipe.format, "maca_asm");
        assert!(!diff_pipe.ir_noop);
        assert!(diff_pipe.transformation_realized, "{diff_pipe:?}");
        assert_eq!(diff_pipe.delta_mtregs, Some(-96));
        assert_eq!(diff_pipe.delta_wsm_bytes, Some(-32 * 1024));
        assert_eq!(diff_pipe.delta_spill_bytes, Some(-64));
        assert_eq!(diff_pipe.delta_mma_count, Some(1));
        assert_eq!(diff_pipe.delta_min_gvmcnt_wait_distance, Some(3));

        let diff_mma = diff_lowered_ir(ctrl_asm, cand_asm, Some("maca_asm"), Some("mma"));
        assert!(diff_mma.transformation_realized);
    }

    #[test]
    fn test_pairv_ir_noop_and_interleave_diff() {
        let grouped = r#"
v_add_f32 v0, v1, v2
v_add_f32 v3, v4, v5
v_xor_b32 v6, v7, v8
v_xor_b32 v9, v10, v11
"#;
        let noop_diff = diff_lowered_ir(grouped, grouped, Some("amdgcn"), Some("interleave"));
        assert!(noop_diff.ir_noop);
        assert!(!noop_diff.transformation_realized);
        assert!(noop_diff.unrealized_reason.is_some());

        let interleaved = r#"
v_add_f32 v0, v1, v2
v_xor_b32 v6, v7, v8
v_add_f32 v3, v4, v5
v_xor_b32 v9, v10, v11
"#;
        let ok_diff = diff_lowered_ir(grouped, interleaved, Some("amdgcn"), Some("interleave"));
        assert!(!ok_diff.ir_noop);
        assert!(ok_diff.transformation_realized, "{ok_diff:?}");
        assert!(ok_diff.delta_interleave_ratio > 0.5, "{ok_diff:?}");

        // Pure-compute AMDGCN auto-detection without explicit format hint.
        let auto_rep = diagnose_lowered_ir(grouped, None);
        assert_eq!(
            auto_rep.format, "amdgcn",
            "expected auto-detected amdgcn: {auto_rep:?}"
        );
        assert!(
            auto_rep
                .probe_opportunities
                .iter()
                .any(|o| o == "F2_CROSS_UNIT_INTERLEAVE"),
            "{auto_rep:?}"
        );
    }

    #[test]
    fn test_pairv_f1_f3_f4_f5_sass_and_amdgcn_barriers() {
        // F1 + F3 on AMDGCN: short independent chain before a 4-deep v_add_f32 chain, plus s_barrier.
        let amd_chain = r#"
v_xor_b32 v20, v21, v22
v_add_f32 v1, v2, v3
v_add_f32 v4, v1, v5
v_add_f32 v6, v4, v7
v_add_f32 v8, v6, v9
s_barrier
"#;
        let rep = diagnose_lowered_ir(amd_chain, None);
        assert_eq!(rep.format, "amdgcn");
        assert_eq!(
            rep.sync_barrier_count, 1,
            "expected s_barrier counted: {rep:?}"
        );
        assert!(
            rep.probe_opportunities
                .iter()
                .any(|o| o == "F1_DEPENDENCE_DEPTH_REDUCTION"),
            "{rep:?}"
        );
        assert!(
            rep.probe_opportunities
                .iter()
                .any(|o| o == "F3_CRITICAL_CHAIN_FIRST"),
            "{rep:?}"
        );

        // F5 dual-load window + SASS format detection + BAR.SYNC counting.
        let sass_f5 = r#"
LDG.E.128 R2, [UR4]
LDG.E.128 R4, [UR6]
FFMA R10, R2, R3, R5
FFMA R12, R4, R7, R9
FFMA R14, R16, R17, R18
BAR.SYNC 0
"#;
        let srep = diagnose_lowered_ir(sass_f5, None);
        assert_eq!(srep.format, "sass");
        assert_eq!(
            srep.sync_barrier_count, 1,
            "expected BAR.SYNC counted: {srep:?}"
        );
        assert!(
            srep.probe_opportunities
                .iter()
                .any(|o| o == "F5_LOAD_COMPUTE_OVERLAP"),
            "{srep:?}"
        );

        // F4 live range span >= 8 with spill.
        let ptx_f4 = r#"
.visible .entry k_f4() {
  ld.local.f32 %f1, [%rd1];
  add.f32 %f2, %f1, %f3;
  add.f32 %f4, %f5, %f6;
  add.f32 %f7, %f8, %f9;
  add.f32 %f10, %f11, %f12;
  add.f32 %f13, %f14, %f15;
  add.f32 %f16, %f17, %f18;
  add.f32 %f19, %f20, %f21;
  add.f32 %f22, %f23, %f24;
  add.f32 %f25, %f1, %f24;
  ret;
}
"#;
        let frep = diagnose_lowered_ir(ptx_f4, None);
        assert!(frep.max_live_range_span >= 8, "{frep:?}");
        assert!(
            frep.probe_opportunities
                .iter()
                .any(|o| o == "F4_LIVE_RANGE_REMAT"),
            "{frep:?}"
        );

        // Multi-letter register masking for vns0 vs vns9 in non-recolor skeleton diff.
        let rvv_a = "vmin.vv vns0, v1, v2\n";
        let rvv_b = "vmin.vv vns9, v1, v2\n";
        let noop = diff_lowered_ir(rvv_a, rvv_b, Some("riscv-v"), Some("interleave"));
        assert!(
            noop.ir_noop,
            "expected vns0 vs vns9 masked equal for non-recolor family: {noop:?}"
        );
    }

    #[test]
    fn test_parse_maca_rpass_and_cubridge_resource_usage() {
        let stderr = r#"
Function properties for layoutA_gemm_softfp8_kernel: 16 bytes stack frame, 24 bytes spill stores, 24 bytes spill loads
MTregisters=112, STregisters=40, staticMaxWarps=8, group_segment_fixed_size: 32768
"#;
        let rep = parse_compiler_diag(stderr, 8);
        assert!(rep.has_spills, "expected spill detected: {rep:?}");
        assert_eq!(rep.max_registers_per_thread, Some(112), "{rep:?}");
        assert_eq!(rep.generic_resources.len(), 1, "{rep:?}");
        assert_eq!(rep.generic_resources[0].name, "layoutA_gemm_softfp8_kernel");
        assert_eq!(rep.generic_resources[0].spill_bytes, 48);
        assert_eq!(rep.generic_resources[0].registers_per_thread, Some(112));
        assert_eq!(rep.generic_resources[0].sgprs, Some(40));
        assert_eq!(rep.generic_resources[0].smem_bytes, 32768);
        assert_eq!(rep.generic_resources[0].static_max_warps, Some(8));

        let cubridge = r#"
Function properties for soft_fp8_moe_g1_kernel:
0 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads
maca info : Used 252 MTregisters, 28 STregisters, 66560 bytes shared mem, staticMaxWarps: 2
"#;
        let crep = parse_compiler_diag(cubridge, 8);
        assert!(
            crep.ptxas.kernels.is_empty(),
            "MACA MTregisters must not enter ptxas branch: {:?}",
            crep.ptxas
        );
        assert!(crep.has_spills, "{crep:?}");
        assert_eq!(crep.max_registers_per_thread, Some(252), "{crep:?}");
        assert_eq!(crep.generic_resources.len(), 1, "{crep:?}");
        assert_eq!(crep.generic_resources[0].name, "soft_fp8_moe_g1_kernel");
        assert_eq!(crep.generic_resources[0].registers_per_thread, Some(252));
        assert_eq!(crep.generic_resources[0].sgprs, Some(28));
        assert_eq!(crep.generic_resources[0].smem_bytes, 66560);
        assert_eq!(crep.generic_resources[0].spill_bytes, 32);
        assert_eq!(crep.generic_resources[0].static_max_warps, Some(2));
    }
}
