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
    let re_vgpr = Regex::new(r"(?i)\b(?:vgpr|mtreg|registers?)\s*[:=]?\s*(\d+)\b").unwrap();
    let re_sgpr = Regex::new(r"(?i)\bsgpr[s]?\s*[:=]?\s*(\d+)\b").unwrap();
    let re_lds = Regex::new(r"(?i)\b(?:lds|smem|shared(?:\s+mem(?:ory)?)?)\s*[:=]?\s*(\d+)\s*(?:bytes?|b)?\b").unwrap();
    let re_scratch = Regex::new(r"(?i)\b(?:scratch|lmem|spill(?:\s+(?:stores?|loads?|bytes?))?)\s*[:=]?\s*(\d+)\b").unwrap();

    let mut generic_resources: Vec<CompilerResourceInfo> = Vec::new();
    let mut errors: Vec<CompilerErrorItem> = Vec::new();
    let mut seen_errors: BTreeSet<String> = BTreeSet::new();
    let mut cur_name: Option<String> = None;
    let mut omitted = 0usize;
    let mut total_errors = 0usize;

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
        if let Some(c) = re_fn_hdr.captures(line) {
            cur_name = Some(c[1].to_string());
        }
        // Parse non-ptxas resource lines (LLVM/HIP/MACA verbose resource output).
        if !line.contains("Used ")
            && (low.contains("vgpr")
                || low.contains("sgpr")
                || low.contains("mtreg")
                || low.contains("lds")
                || low.contains("scratch"))
        {
            let regs = re_vgpr.captures(line).and_then(|c| c[1].parse::<u64>().ok());
            let sgprs = re_sgpr.captures(line).and_then(|c| c[1].parse::<u64>().ok());
            let smem = re_lds
                .captures(line)
                .and_then(|c| c[1].parse::<u64>().ok())
                .unwrap_or(0);
            let spill = re_scratch
                .captures(line)
                .and_then(|c| c[1].parse::<u64>().ok())
                .unwrap_or(0);
            if regs.is_some() || sgprs.is_some() || smem > 0 || spill > 0 {
                generic_resources.push(CompilerResourceInfo {
                    name: cur_name
                        .clone()
                        .unwrap_or_else(|| format!("kernel_{}", generic_resources.len())),
                    registers_per_thread: regs,
                    sgprs,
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
}
