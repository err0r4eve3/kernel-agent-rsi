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
    let re_regs = Regex::new(r"Used\s+(\d+)\s+registers").unwrap();
    let re_smem = Regex::new(r"(\d+)\s+bytes\s+smem").unwrap();
    let re_lmem = Regex::new(r"(\d+)\s+bytes\s+lmem").unwrap();
    let re_spill_store = Regex::new(r"(\d+)\s+bytes\s+spill\s+stores").unwrap();
    let re_spill_load = Regex::new(r"(\d+)\s+bytes\s+spill\s+loads").unwrap();
    let re_cmem = Regex::new(r"(\d+)\s+bytes\s+cmem\[0\]").unwrap();

    let mut kernels: Vec<PtxasKernelInfo> = Vec::new();
    let mut current_name: Option<String> = None;

    for line in stderr.lines() {
        if let Some(caps) = re_compile.captures(line) {
            current_name = Some(caps[1].to_string());
            continue;
        }
        if !line.contains("Used ") || !line.contains("registers") {
            continue;
        }
        let regs = re_regs
            .captures(line)
            .and_then(|c| c[1].parse::<u64>().ok());
        let smem = re_smem
            .captures(line)
            .and_then(|c| c[1].parse::<u64>().ok())
            .unwrap_or(0);
        let lmem = re_lmem
            .captures(line)
            .and_then(|c| c[1].parse::<u64>().ok())
            .unwrap_or(0);
        let spill_s = re_spill_store
            .captures(line)
            .and_then(|c| c[1].parse::<u64>().ok())
            .unwrap_or(0);
        let spill_l = re_spill_load
            .captures(line)
            .and_then(|c| c[1].parse::<u64>().ok())
            .unwrap_or(0);
        let cmem = re_cmem
            .captures(line)
            .and_then(|c| c[1].parse::<u64>().ok())
            .unwrap_or(0);
        let has_spills = spill_s > 0 || spill_l > 0 || lmem > 0;
        let name = current_name
            .take()
            .unwrap_or_else(|| format!("kernel_{}", kernels.len()));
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
pub fn parse_sanitizer_output(output: &str) -> SanitizerReport {
    let re_summary = Regex::new(r"ERROR SUMMARY:\s*(\d+)\s+error").unwrap();
    let mut summary_count: Option<u64> = None;
    let mut cats = BTreeSet::new();
    let mut excerpts = Vec::new();

    for raw in output.lines() {
        let line = raw.trim();
        let low = line.to_ascii_lowercase();
        if let Some(caps) = re_summary.captures(line) {
            summary_count = caps[1].parse::<u64>().ok();
        }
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

    let inferred = summary_count.unwrap_or_else(|| {
        if cats.is_empty() {
            0
        } else {
            cats.len() as u64
        }
    });
    let passed = inferred == 0 && cats.is_empty();
    SanitizerReport {
        passed,
        error_count: inferred,
        hazard_categories: cats.into_iter().collect(),
        excerpts,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AmdahlOpInput {
    pub name: String,
    pub duration_us: f64,
    #[serde(default)]
    pub speedup_cap: Option<f64>,
    #[serde(default)]
    pub launch_floor_us: Option<f64>,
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AmdahlRankReport {
    pub total_duration_us: f64,
    pub ranked: Vec<AmdahlOpRanked>,
}

/// Ranks operators by Amdahl end-to-end speedup leverage (descending capped ceiling).
pub fn amdahl_rank(ops: &[AmdahlOpInput]) -> Result<AmdahlRankReport, String> {
    if ops.is_empty() {
        return Ok(AmdahlRankReport {
            total_duration_us: 0.0,
            ranked: Vec::new(),
        });
    }
    let mut total = 0.0;
    for op in ops {
        if !op.duration_us.is_finite() || op.duration_us < 0.0 {
            return Err(format!(
                "duration_us must be finite and >= 0 for op '{}', got {}",
                op.name, op.duration_us
            ));
        }
        total += op.duration_us;
    }
    if total <= 0.0 {
        return Err("total duration_us must be > 0".into());
    }

    let mut ranked: Vec<AmdahlOpRanked> = ops
        .iter()
        .map(|op| {
            let frac = (op.duration_us / total).clamp(0.0, 1.0);
            let cap = op
                .speedup_cap
                .filter(|v| v.is_finite() && *v > 1.0)
                .unwrap_or(4.0);
            let theoretical = if frac >= 1.0 {
                f64::INFINITY
            } else {
                1.0 / (1.0 - frac)
            };
            let capped = 1.0 / ((1.0 - frac) + frac / cap);
            let below_floor = op
                .launch_floor_us
                .map(|lf| lf.is_finite() && op.duration_us < lf)
                .unwrap_or(false);
            AmdahlOpRanked {
                rank: 0,
                name: op.name.clone(),
                duration_us: op.duration_us,
                share_pct: frac * 100.0,
                theoretical_ceiling: if theoretical.is_finite() {
                    theoretical
                } else {
                    1_000_000.0
                },
                capped_ceiling: capped,
                speedup_cap_used: cap,
                below_launch_floor: below_floor,
            }
        })
        .collect();

    ranked.sort_by(|a, b| {
        b.capped_ceiling
            .total_cmp(&a.capped_ceiling)
            .then_with(|| b.duration_us.total_cmp(&a.duration_us))
    });
    for (i, item) in ranked.iter_mut().enumerate() {
        item.rank = i + 1;
    }

    Ok(AmdahlRankReport {
        total_duration_us: total,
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
        Regex::new(r"^(?:([^:\s][^:]*):(\d+):(?:(\d+):)?\s*)?(fatal error|error):\s*(.+)$").unwrap();
    let re_fn_hdr =
        Regex::new(r"(?:Compiling entry function|kernel|function)\s+['`]?([A-Za-z0-9_:$<>]+)['`]?")
            .unwrap();
    let re_vgpr = Regex::new(r"(?i)\b(?:vgpr[s]?|mtreg[s]?|registers?)\s*[:=]?\s*(\d+)\b").unwrap();
    let re_mt_short = Regex::new(r"\b(\d+)\s+MT\b").unwrap();
    let re_sgpr = Regex::new(r"(?i)\b(?:sgpr[s]?|streg[s]?)\s*[:=]?\s*(\d+)\b").unwrap();
    let re_st_short = Regex::new(r"\b(\d+)\s+ST\b").unwrap();
    let re_agpr = Regex::new(r"(?i)\bagpr[s]?\s*[:=]?\s*(\d+)\b").unwrap();
    let re_lds = Regex::new(
        r"(?i)\b(?:lds|smem|wsm|bsm|shared(?:\s+mem(?:ory)?)?)\s*[:=]?\s*(\d+)\s*(kib|kb|bytes?|b)?\b",
    )
    .unwrap();
    let re_scratch = Regex::new(r"(?i)\b(?:scratch|lmem|spill(?:\s+(?:stores?|loads?|bytes?))?)\s*[:=]?\s*(\d+)\b").unwrap();
    // ROCm .amdgpu_metadata YAML / llvm-readelf --notes fields.
    let re_amd_name = Regex::new(r"^\.?name\s*:\s*'?([^'\s]+)'?$").unwrap();
    let re_amd_vgpr = Regex::new(r"^\.?vgpr_count\s*:\s*(\d+)").unwrap();
    let re_amd_sgpr = Regex::new(r"^\.?sgpr_count\s*:\s*(\d+)").unwrap();
    let re_amd_agpr = Regex::new(r"^\.?agpr_count\s*:\s*(\d+)").unwrap();
    let re_amd_vspill = Regex::new(r"^\.?vgpr_spill_count\s*:\s*(\d+)").unwrap();
    let re_amd_grp = Regex::new(r"^\.?group_segment_fixed_size\s*:\s*(\d+)").unwrap();
    let re_amd_priv = Regex::new(r"^\.?private_segment_fixed_size\s*:\s*(\d+)").unwrap();
    let re_mma_inst = Regex::new(
        r"(?:__builtin_mxc_mma_[A-Za-z0-9_]*|@llvm\.mxc\.mma[A-Za-z0-9_.]*|\bmma_16x16[A-Za-z0-9_]*|\bv_mfma_[A-Za-z0-9_]*|\bmma\.sync\b)",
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
            });
            amd_has_name = true;
            cur_name = Some(c[1].to_string());
            continue;
        }
        if amd_line.starts_with('.') || amd_low.starts_with("vgpr_count:") || amd_low.starts_with("sgpr_count:")
            || amd_low.starts_with("agpr_count:") || amd_low.starts_with("vgpr_spill_count:")
            || amd_low.starts_with("group_segment_fixed_size:") || amd_low.starts_with("private_segment_fixed_size:")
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
                })
            }
            if let Some(c) = re_amd_vgpr.captures(amd_line) {
                if let Ok(v) = c[1].parse::<u64>() {
                    ensure_amd(&mut amd_cur, &cur_name, generic_resources.len()).registers_per_thread = Some(v);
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
        if let Some(c) = re_fn_hdr.captures(line) {
            cur_name = Some(c[1].to_string());
        }
        // Parse non-ptxas resource lines (LLVM/HIP/MACA verbose resource output).
        if !line.contains("Used ")
            && (low.contains("vgpr")
                || low.contains("sgpr")
                || low.contains("agpr")
                || low.contains("mtreg")
                || low.contains("streg")
                || low.contains("lds")
                || low.contains("wsm")
                || low.contains("bsm")
                || low.contains("scratch")
                || line.contains(" MT")
                || line.contains(" ST"))
        {
            let regs = re_vgpr
                .captures(line)
                .or_else(|| re_mt_short.captures(line))
                .and_then(|c| c[1].parse::<u64>().ok());
            let sgprs = re_sgpr
                .captures(line)
                .or_else(|| re_st_short.captures(line))
                .and_then(|c| c[1].parse::<u64>().ok());
            let agprs = re_agpr.captures(line).and_then(|c| c[1].parse::<u64>().ok());
            let smem = re_lds
                .captures(line)
                .and_then(|c| {
                    let v = c[1].parse::<u64>().ok()?;
                    let unit = c.get(2).map(|m| m.as_str().to_ascii_lowercase()).unwrap_or_default();
                    if unit == "kb" || unit == "kib" {
                        Some(v.saturating_mul(1024))
                    } else {
                        Some(v)
                    }
                })
                .unwrap_or(0);
            let spill = re_scratch
                .captures(line)
                .and_then(|c| c[1].parse::<u64>().ok())
                .unwrap_or(0);
            if regs.is_some() || sgprs.is_some() || agprs.is_some() || smem > 0 || spill > 0 {
                generic_resources.push(CompilerResourceInfo {
                    name: cur_name
                        .clone()
                        .unwrap_or_else(|| format!("kernel_{}", generic_resources.len())),
                    registers_per_thread: regs,
                    sgprs,
                    agprs,
                    smem_bytes: smem,
                    spill_bytes: spill,
                });
            }
        }
        if let Some(caps) = re_diag.captures(line) {
            let file = caps.get(1).map(|m| m.as_str().to_string()).unwrap_or_default();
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
            generic_resources.iter().filter(|r| r.spill_bytes > 0).count()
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
    let mut smem = rep.ptxas.kernels.iter().map(|k| k.smem_bytes).max().unwrap_or(0);
    for g in &rep.generic_resources {
        smem = smem.max(g.smem_bytes);
    }
    let spill = rep.ptxas.total_spill_bytes
        + rep.generic_resources.iter().map(|g| g.spill_bytes).sum::<u64>();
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
                if warp64_skew || half_skew || (stride32_err > 1e-2 && stride32_err > other_err * 5.0)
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
                        "Verify FP8/BF16 dequantization block-scale alignment and rounding mode".into(),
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
            hints: vec![
                "Verify launch grid bounds and output writeback index".into(),
            ],
        };
    }
    if low.contains("norm_ratio") || low.contains("scale") {
        return NumericalDiagReport {
            category: "CONSTANT_SCALE_ERROR".into(),
            confidence: "medium".into(),
            summary: "check stderr reports scale/norm ratio drift".into(),
            hints: vec![
                "Check 1/sqrt(d) scaling, LOG2E factor for exp2f, and Split-KV LSE rescaling".into(),
            ],
        };
    }
    if low.contains("tail") || low.contains("boundary") || low.contains("oob") || low.contains("out of range") {
        return NumericalDiagReport {
            category: "BOUNDARY_TAIL_ERROR".into(),
            confidence: "medium".into(),
            summary: "check stderr indicates boundary/tail indexing mismatch".into(),
            hints: vec![
                "Check non-multiple-of-BLOCK_N tail guard and causal/sparse -1 sentinel mask".into(),
            ],
        };
    }
    if low.contains("lse") || low.contains("split") || low.contains("warp") || low.contains("shuffle") || low.contains("reduction") {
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

/// Counter-free static diagnosis for lowered IR (PTX, LLVM IR, TTGIR/MLIR).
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
    pub dominant_bound: String,
    pub summary: String,
    pub hints: Vec<String>,
}

fn detect_ir_format(ir_text: &str, hint: Option<&str>) -> String {
    if let Some(h) = hint.map(|s| s.trim().to_ascii_lowercase()) {
        if !h.is_empty() && h != "auto" {
            return h;
        }
    }
    if ir_text.contains(".visible .entry") || ir_text.contains("ld.global") || ir_text.contains("bar.sync") {
        "ptx".into()
    } else if ir_text.contains("tt.load") || ir_text.contains("tt.store") || ir_text.contains("triton_gpu") {
        "ttgir".into()
    } else {
        "llvm".into()
    }
}

pub fn diagnose_lowered_ir(ir_text: &str, format_hint: Option<&str>) -> IrDiagReport {
    let format = detect_ir_format(ir_text, format_hint);
    let re_llvm_vec = Regex::new(r"<\s*(\d+)\s*x\s*(float|double|half|bfloat|i8|i16|i32|i64)\s*>").unwrap();
    let re_ptx_ld = Regex::new(r"\bld\.global(?:\.[a-z0-9]+)*").unwrap();

    let mut total_ops = 0usize;
    let mut sync_barrier_count = 0usize;
    let mut scalar_op_count = 0usize;
    let mut spill_op_count = 0usize;
    let mut min_vec_bits: Option<u32> = None;
    let mut max_vec_bits: Option<u32> = None;

    let mut record_bits = |bits: u32| {
        min_vec_bits = Some(min_vec_bits.map_or(bits, |m| m.min(bits)));
        max_vec_bits = Some(max_vec_bits.map_or(bits, |m| m.max(bits)));
    };

    for raw in ir_text.lines() {
        let line = raw.trim();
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
        total_ops += 1;

        if format == "ptx" {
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
                || low.contains("syncthreads")
                || low.contains("gpu.barrier")
                || low.contains("fence ")
                || low.contains("set_cross_flag")
                || low.contains("wait_cross_flag")
            {
                sync_barrier_count += 1;
            }
            if low.contains("alloca ") && (low.contains("spill") || low.contains("addrspace(5)")) {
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

    let mut hints = Vec::new();
    let dominant_bound = if spill_op_count > 0 {
        hints.push("Reduce tile size / live register pressure or split accumulators to eliminate local spills.".into());
        "REGISTER_OR_SRAM_SPILL"
    } else if sync_barrier_count >= 8 || scalar_op_ratio > 0.25 {
        hints.push("Hoist scalar index math, fuse reductions, and reduce barriers/cross-flags.".into());
        "SYNC_OR_SCALAR_STALL"
    } else if min_vec_bits.unwrap_or(128) < 128 {
        hints.push("Widen global loads to 128-bit vectorized transactions (e.g., v4.b32 / float4 / <4 x float>).".into());
        "MEM_UNCOALESCED_LATENCY"
    } else {
        "HEALTHY"
    }
    .to_string();

    let summary = format!(
        "ir({format}): bound={dominant_bound} ops={total_ops} spills={spill_op_count} barriers={sync_barrier_count} scalar_ratio={:.2} min_vec_bits={}",
        scalar_op_ratio,
        min_vec_bits.map(|v| v.to_string()).unwrap_or_else(|| "n/a".into())
    );

    IrDiagReport {
        format,
        total_ops,
        sync_barrier_count,
        min_vec_load_bits: min_vec_bits,
        max_vec_load_bits: max_vec_bits,
        scalar_op_count,
        scalar_op_ratio,
        spill_op_count,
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
    }

    #[test]
    fn test_parse_sanitizer_output_clean_and_errors() {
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
        assert!(r_bad.hazard_categories.contains(&"memcheck_oob".to_string()));
        assert!(r_bad.hazard_categories.contains(&"racecheck_hazard".to_string()));
    }

    #[test]
    fn test_amdahl_rank_orders_by_end_to_end_leverage() {
        let ops = vec![
            AmdahlOpInput {
                name: "bias".into(),
                duration_us: 2.0,
                speedup_cap: Some(4.0),
                launch_floor_us: Some(5.0),
            },
            AmdahlOpInput {
                name: "attn".into(),
                duration_us: 60.0,
                speedup_cap: Some(4.0),
                launch_floor_us: Some(5.0),
            },
            AmdahlOpInput {
                name: "ffn".into(),
                duration_us: 38.0,
                speedup_cap: Some(2.0),
                launch_floor_us: Some(5.0),
            },
        ];
        let rep = amdahl_rank(&ops).unwrap();
        assert!((rep.total_duration_us - 100.0).abs() < 1e-9);
        assert_eq!(rep.ranked[0].name, "attn");
        assert!((rep.ranked[0].theoretical_ceiling - 2.5).abs() < 1e-9);
        assert!((rep.ranked[0].capped_ceiling - (1.0 / 0.55)).abs() < 1e-9);
        assert!(rep.ranked[2].below_launch_floor);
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
        let sc: Vec<f64> = base.iter().map(|v| v * 1.442695).collect();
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
}
