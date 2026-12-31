//! Versioned JSON-lines IPC protocol (`karsi-ipc/v1`) for zero-CGO Go <-> Rust decoupling.

use std::collections::BTreeMap;
use std::io::{BufRead, Write};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

fn default_alpha() -> f64 {
    0.10
}

fn default_delta() -> f64 {
    0.05
}

use crate::diag::{
    amdahl_rank, diagnose_lowered_ir, diagnose_numerical_failure, diff_compiler_resources,
    diff_lowered_ir, parse_compiler_diag, parse_ptxas_output, parse_sanitizer_output,
    AmdahlOpInput, NumericalDiagRequest,
};
use crate::leak::{load_patterns_file, scan_path, selftest_leak_check};
use crate::lint::{
    lint_kb_card, lint_kernel_source, lint_ledger_tsv, lint_memory_note, lint_retro_artifact,
    redact_secrets, selftest_lint, KbLintConfig, MemoryLintConfig, PreflightPolicy,
    RetroLintConfig,
};
use crate::megakernel::{
    plan_schedule_grid, rebase_task_costs, selftest_megakernel, validate_task_schedule,
    CostTableSpec, ScalarCostTable, TaskGraphSpec,
};
use crate::oracle::{
    attention_roofline, byte_floor_check, roofline_check, run_variant_zoo_audit, selftest_ulp_bias,
    selftest_variant_zoo, AttentionWorkloadSpec, OracleGateConfig, ZooVariant,
};
use crate::predicate::{ipc_check_guard_conflicts, ipc_eval_guard, selftest_predicate};
use crate::profiler::{
    align_stage_trace, analyze_profile, selftest_profiler, ArchSpec, ProfileAnalyzeRequest,
    StageTraceAlignRequest,
};
use crate::uq::{
    fit_router, BettingEProcessMonitor, ConformalRiskCalibrator, ShapeEarlyStopper, ShapeRouter,
};
use crate::verdict::{
    evaluate_results, exit_code_for_verdicts, regrade_diff, render_verdict_markdown,
    selftest_verdict_formal, PairedRow, Verdict, VerdictOptions,
};
use crate::IPC_SCHEMA;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IpcRequest {
    #[serde(default = "default_schema")]
    pub schema: String,
    #[serde(default)]
    pub id: Value,
    pub op: String,
    #[serde(default)]
    pub payload: Value,
}

fn default_schema() -> String {
    IPC_SCHEMA.into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IpcResponse {
    pub schema: String,
    pub id: Value,
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl IpcResponse {
    fn ok(id: Value, result: Value) -> Self {
        Self {
            schema: IPC_SCHEMA.into(),
            id,
            ok: true,
            result: Some(result),
            error: None,
        }
    }

    fn err(id: Value, message: impl Into<String>) -> Self {
        Self {
            schema: IPC_SCHEMA.into(),
            id,
            ok: false,
            result: None,
            error: Some(message.into()),
        }
    }
}

pub fn run_full_selftest() -> Value {
    let zoo = selftest_variant_zoo();
    let lint = selftest_lint();
    let mut cal = ConformalRiskCalibrator::new(4, 0.10, 0, 0.0, false, 42)
        .expect("valid calibrator settings");
    for _ in 0..8 {
        cal.update(&[0.0, 0.0, 0.0, 0.0]).expect("losses in [0, 1]");
    }
    let locked = cal.state().k == 0;
    let unlocked = cal
        .update(&[0.0, 0.0, 0.0, 0.0])
        .expect("losses in [0, 1]")
        .k
        == 3;
    let uq_ok = locked && unlocked;
    let profiler_ok = selftest_profiler();
    let verdict_formal_ok = selftest_verdict_formal();
    let ulp_bias_ok = selftest_ulp_bias();
    let megakernel_ok = selftest_megakernel();
    let predicate_ok = selftest_predicate();
    let passed = [
        zoo.passed,
        lint.passed,
        uq_ok,
        profiler_ok,
        verdict_formal_ok,
        ulp_bias_ok,
        megakernel_ok,
        predicate_ok,
    ]
    .into_iter()
    .all(|ok| ok);
    json!({
        "schema": IPC_SCHEMA,
        "passed": passed,
        "zoo": zoo,
        "lint": lint,
        "uq_crc_floor_ok": uq_ok,
        "profiler_ok": profiler_ok,
        "verdict_formal_ok": verdict_formal_ok,
        "ulp_bias_ok": ulp_bias_ok,
        "megakernel_ok": megakernel_ok,
        "predicate_ok": predicate_ok,
    })
}

fn handle_op(op: &str, payload: Value) -> Result<Value, String> {
    match op {
        "selftest" => Ok(run_full_selftest()),

        "verdict" => {
            #[derive(Deserialize)]
            struct In {
                rows: Vec<PairedRow>,
                #[serde(default)]
                options: VerdictOptions,
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let results = evaluate_results(&inp.rows, &inp.options);
            let exit_code = exit_code_for_verdicts(&results);
            let markdown = render_verdict_markdown(&results, "VERDICT");
            Ok(json!({ "verdicts": results, "exit_code": exit_code, "markdown": markdown }))
        }

        "regrade_diff" => {
            #[derive(Deserialize)]
            struct In {
                old: BTreeMap<String, Verdict>,
                new: BTreeMap<String, Verdict>,
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let report = regrade_diff(&inp.old, &inp.new);
            serde_json::to_value(report).map_err(|e| e.to_string())
        }

        "byte_floor" => {
            #[derive(Deserialize)]
            struct In {
                measured_us: f64,
                #[serde(default)]
                required_bytes: u64,
                #[serde(default)]
                read_bytes: Option<u64>,
                #[serde(default)]
                write_bytes: Option<u64>,
                #[serde(default)]
                copy_bandwidth_gbps: f64,
                #[serde(default)]
                pure_read_bandwidth_gbps: Option<f64>,
                #[serde(default)]
                pure_write_bandwidth_gbps: Option<f64>,
                launch_floor_us: f64,
                #[serde(default = "default_tol")]
                tolerance: f64,
            }
            fn default_tol() -> f64 {
                0.05
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let has_dir_bytes = inp.read_bytes.is_some() || inp.write_bytes.is_some();
            let has_dir_bw =
                inp.pure_read_bandwidth_gbps.is_some() || inp.pure_write_bandwidth_gbps.is_some();
            let res = if has_dir_bytes {
                let (rb, wb) = match (inp.read_bytes, inp.write_bytes) {
                    (Some(rb), Some(wb)) => {
                        if inp.required_bytes > 0 && rb.saturating_add(wb) != inp.required_bytes {
                            return Err(format!(
                                "read_bytes ({rb}) + write_bytes ({wb}) != required_bytes ({})",
                                inp.required_bytes
                            ));
                        }
                        (rb, wb)
                    }
                    (Some(rb), None) => {
                        if inp.required_bytes > 0 && rb != inp.required_bytes {
                            return Err(format!(
                                "partial read_bytes ({rb}) provided without write_bytes while required_bytes={} (supply both read_bytes and write_bytes or match required_bytes)",
                                inp.required_bytes
                            ));
                        }
                        (rb, 0)
                    }
                    (None, Some(wb)) => {
                        if inp.required_bytes > 0 && wb != inp.required_bytes {
                            return Err(format!(
                                "partial write_bytes ({wb}) provided without read_bytes while required_bytes={} (supply both read_bytes and write_bytes or match required_bytes)",
                                inp.required_bytes
                            ));
                        }
                        (0, wb)
                    }
                    (None, None) => unreachable!(),
                };
                let r_bw = inp
                    .pure_read_bandwidth_gbps
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(inp.copy_bandwidth_gbps);
                let w_bw = inp
                    .pure_write_bandwidth_gbps
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(inp.copy_bandwidth_gbps);
                crate::oracle::directional_byte_floor_check(
                    inp.measured_us,
                    rb,
                    wb,
                    r_bw,
                    w_bw,
                    inp.launch_floor_us,
                    inp.tolerance,
                )?
            } else if has_dir_bw {
                let ceil_bw = [
                    Some(inp.copy_bandwidth_gbps),
                    inp.pure_read_bandwidth_gbps,
                    inp.pure_write_bandwidth_gbps,
                ]
                .into_iter()
                .flatten()
                .filter(|v| v.is_finite() && *v > 0.0)
                .fold(0.0_f64, f64::max);
                byte_floor_check(
                    inp.measured_us,
                    inp.required_bytes,
                    ceil_bw,
                    inp.launch_floor_us,
                    inp.tolerance,
                )?
            } else {
                byte_floor_check(
                    inp.measured_us,
                    inp.required_bytes,
                    inp.copy_bandwidth_gbps,
                    inp.launch_floor_us,
                    inp.tolerance,
                )?
            };
            serde_json::to_value(res).map_err(|e| e.to_string())
        }

        "roofline" => {
            #[derive(Deserialize)]
            struct In {
                measured_us: f64,
                flops: f64,
                #[serde(default)]
                bytes: f64,
                #[serde(default)]
                read_bytes: Option<f64>,
                #[serde(default)]
                write_bytes: Option<f64>,
                peak_gflops: f64,
                #[serde(default)]
                bandwidth_gbps: f64,
                #[serde(default)]
                pure_read_bandwidth_gbps: Option<f64>,
                #[serde(default)]
                pure_write_bandwidth_gbps: Option<f64>,
                #[serde(default)]
                launch_us: f64,
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let has_dir_bytes = inp.read_bytes.is_some() || inp.write_bytes.is_some();
            let has_dir_bw =
                inp.pure_read_bandwidth_gbps.is_some() || inp.pure_write_bandwidth_gbps.is_some();
            let res = if has_dir_bytes {
                let (rb, wb) = match (inp.read_bytes, inp.write_bytes) {
                    (Some(rb), Some(wb)) => {
                        if inp.bytes > 0.0 && (rb + wb - inp.bytes).abs() > 1.0 {
                            return Err(format!(
                                "read_bytes ({rb}) + write_bytes ({wb}) != bytes ({})",
                                inp.bytes
                            ));
                        }
                        (rb, wb)
                    }
                    (Some(rb), None) => {
                        if inp.bytes > 0.0 && (rb - inp.bytes).abs() > 1.0 {
                            return Err(format!(
                                "partial read_bytes ({rb}) provided without write_bytes while bytes={} (supply both read_bytes and write_bytes or match bytes)",
                                inp.bytes
                            ));
                        }
                        (rb, 0.0)
                    }
                    (None, Some(wb)) => {
                        if inp.bytes > 0.0 && (wb - inp.bytes).abs() > 1.0 {
                            return Err(format!(
                                "partial write_bytes ({wb}) provided without read_bytes while bytes={} (supply both read_bytes and write_bytes or match bytes)",
                                inp.bytes
                            ));
                        }
                        (0.0, wb)
                    }
                    (None, None) => unreachable!(),
                };
                let r_bw = inp
                    .pure_read_bandwidth_gbps
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(inp.bandwidth_gbps);
                let w_bw = inp
                    .pure_write_bandwidth_gbps
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(inp.bandwidth_gbps);
                crate::oracle::directional_roofline_check(
                    inp.measured_us,
                    inp.flops,
                    rb,
                    wb,
                    inp.peak_gflops,
                    r_bw,
                    w_bw,
                    inp.launch_us,
                )?
            } else if has_dir_bw {
                let ceil_bw = [
                    Some(inp.bandwidth_gbps),
                    inp.pure_read_bandwidth_gbps,
                    inp.pure_write_bandwidth_gbps,
                ]
                .into_iter()
                .flatten()
                .filter(|v| v.is_finite() && *v > 0.0)
                .fold(0.0_f64, f64::max);
                roofline_check(
                    inp.measured_us,
                    inp.flops,
                    inp.bytes,
                    inp.peak_gflops,
                    ceil_bw,
                    inp.launch_us,
                )?
            } else {
                roofline_check(
                    inp.measured_us,
                    inp.flops,
                    inp.bytes,
                    inp.peak_gflops,
                    inp.bandwidth_gbps,
                    inp.launch_us,
                )?
            };
            serde_json::to_value(res).map_err(|e| e.to_string())
        }

        "zoo_audit" => {
            #[derive(Deserialize)]
            struct In {
                expected: Vec<f64>,
                #[serde(default)]
                ref_probs: Option<Vec<f64>>,
                variants: Vec<ZooVariant>,
                #[serde(default)]
                config: OracleGateConfig,
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let res = run_variant_zoo_audit(
                &inp.expected,
                inp.ref_probs.as_deref(),
                &inp.variants,
                &inp.config,
            );
            serde_json::to_value(res).map_err(|e| e.to_string())
        }

        "calibrate_crc" => {
            #[derive(Deserialize)]
            struct In {
                losses: Vec<Vec<f64>>,
                #[serde(default = "default_alpha")]
                alpha: f64,
                #[serde(default = "default_true")]
                use_mix: bool,
                #[serde(default = "default_seed")]
                seed: u64,
            }
            fn default_true() -> bool {
                true
            }
            fn default_seed() -> u64 {
                42
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let n_grid = inp
                .losses
                .first()
                .map(Vec::len)
                .filter(|&n| n > 0)
                .ok_or_else(|| "losses must be a nonempty list of nonempty vectors".to_string())?;
            let mut cal =
                ConformalRiskCalibrator::new(n_grid, inp.alpha, 0, 0.0, inp.use_mix, inp.seed)?;
            for vec in &inp.losses {
                cal.update(vec)?;
            }
            serde_json::to_value(cal.state()).map_err(|e| e.to_string())
        }

        "monitor_loss" => {
            #[derive(Deserialize)]
            struct In {
                losses: Vec<f64>,
                #[serde(default = "default_alpha")]
                alpha: f64,
                #[serde(default = "default_delta")]
                delta: f64,
                #[serde(default = "default_one")]
                prior_weight: f64,
                #[serde(default = "default_half")]
                max_bet_alarm: f64,
                #[serde(default = "default_cert")]
                max_bet_cert: f64,
            }
            fn default_one() -> f64 {
                1.0
            }
            fn default_half() -> f64 {
                0.5
            }
            fn default_cert() -> f64 {
                0.8
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let mut mon = BettingEProcessMonitor::new(
                inp.alpha,
                inp.delta,
                inp.prior_weight,
                inp.max_bet_alarm,
                inp.max_bet_cert,
            )?;
            for &x in &inp.losses {
                mon.update(x)?;
            }
            serde_json::to_value(mon.state()).map_err(|e| e.to_string())
        }

        "early_stop" => {
            #[derive(Deserialize)]
            struct In {
                lambda: Option<f64>,
                #[serde(default = "default_k_min")]
                k_min: usize,
                #[serde(default = "default_delta")]
                delta: f64,
                #[serde(default = "default_rule")]
                rule: String,
                #[serde(default = "default_sd")]
                sd_floor: f64,
                #[serde(default = "default_prior_sd")]
                prior_sd: f64,
                #[serde(default)]
                incumbent_mean: Option<f64>,
                pairs: Vec<[Option<f64>; 2]>,
            }
            fn default_k_min() -> usize {
                3
            }
            fn default_rule() -> String {
                "t".into()
            }
            fn default_sd() -> f64 {
                0.10
            }
            fn default_prior_sd() -> f64 {
                0.30
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let mut stopper = ShapeEarlyStopper::new(
                inp.lambda,
                inp.k_min,
                inp.delta,
                &inp.rule,
                inp.sd_floor,
                inp.prior_sd,
                inp.incumbent_mean,
            )?;
            let mut stop_at: Option<usize> = None;
            for (i, &[cand, inc]) in inp.pairs.iter().enumerate() {
                if stopper.update(cand, inc) {
                    stop_at = Some(i + 1);
                    break;
                }
            }
            Ok(json!({ "stopped": stop_at.is_some(), "stop_at": stop_at }))
        }

        "route_fit" => {
            #[derive(Deserialize)]
            struct In {
                features: Vec<Vec<f64>>,
                latencies: Vec<Vec<f64>>,
                budget: usize,
                #[serde(default)]
                fallback: usize,
                #[serde(default = "default_strategy")]
                strategy: String,
            }
            fn default_strategy() -> String {
                "interpolate".into()
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            if inp.latencies.len() != inp.features.len() || inp.latencies.is_empty() {
                return Err("latencies must match features length and be nonempty".into());
            }
            let candidates = inp.latencies[0].len();
            if inp.latencies.iter().any(|r| r.len() != candidates) {
                return Err("latency rows must have equal length".into());
            }
            let lat = &inp.latencies;
            let router = fit_router(
                &inp.features,
                candidates,
                |i, a| lat[i][a],
                inp.budget,
                inp.fallback,
                &inp.strategy,
            )?;
            let mut selected_arms = Vec::with_capacity(inp.features.len());
            let mut portfolio_latency_us = 0.0;
            for (i, feat) in inp.features.iter().enumerate() {
                let arm = router.select(feat, true)?;
                selected_arms.push(arm);
                portfolio_latency_us += lat[i][arm];
            }
            let baseline_latency_us: f64 = lat.iter().map(|r| r[inp.fallback]).sum();
            let mut best_single_latency_us = f64::INFINITY;
            for a in 0..candidates {
                let tot: f64 = lat.iter().map(|r| r[a]).sum();
                if tot < best_single_latency_us {
                    best_single_latency_us = tot;
                }
            }
            let mut out = serde_json::to_value(&router).map_err(|e| e.to_string())?;
            if let Some(obj) = out.as_object_mut() {
                obj.insert("selected_arms".into(), json!(selected_arms));
                obj.insert("portfolio_latency_us".into(), json!(portfolio_latency_us));
                obj.insert(
                    "best_single_latency_us".into(),
                    json!(best_single_latency_us),
                );
                obj.insert("baseline_latency_us".into(), json!(baseline_latency_us));
                obj.insert(
                    "portfolio_speedup_vs_baseline".into(),
                    json!(if portfolio_latency_us > 0.0 {
                        baseline_latency_us / portfolio_latency_us
                    } else {
                        1.0
                    }),
                );
                obj.insert(
                    "portfolio_speedup_vs_best_single".into(),
                    json!(if portfolio_latency_us > 0.0 {
                        best_single_latency_us / portfolio_latency_us
                    } else {
                        1.0
                    }),
                );
            }
            Ok(out)
        }

        "route_select" => {
            #[derive(Deserialize)]
            struct In {
                router: ShapeRouter,
                features: Vec<f64>,
                #[serde(default)]
                extrapolate: bool,
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let selected = inp.router.select(&inp.features, inp.extrapolate)?;
            Ok(json!({ "selected": selected }))
        }

        "attention_roofline" => {
            #[derive(Deserialize)]
            struct In {
                workload: AttentionWorkloadSpec,
                arch_spec: ArchSpec,
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let rep = attention_roofline(&inp.workload, &inp.arch_spec)?;
            serde_json::to_value(rep).map_err(|e| e.to_string())
        }

        "parse_compiler_diag" => {
            #[derive(Deserialize)]
            struct In {
                stderr: String,
                #[serde(default = "default_max_errors")]
                max_errors: usize,
            }
            fn default_max_errors() -> usize {
                8
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            serde_json::to_value(parse_compiler_diag(&inp.stderr, inp.max_errors))
                .map_err(|e| e.to_string())
        }

        "diff_compiler_resources" => {
            #[derive(Deserialize)]
            struct In {
                control_stderr: String,
                candidate_stderr: String,
                #[serde(default)]
                arch_spec: Option<ArchSpec>,
                #[serde(default)]
                threads_per_block: Option<u64>,
                #[serde(default)]
                grid_ctas: Option<u64>,
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            serde_json::to_value(diff_compiler_resources(
                &inp.control_stderr,
                &inp.candidate_stderr,
                inp.arch_spec.as_ref(),
                inp.threads_per_block,
                inp.grid_ctas,
            ))
            .map_err(|e| e.to_string())
        }

        "diagnose_numerical" => {
            let inp: NumericalDiagRequest =
                serde_json::from_value(payload).map_err(|e| e.to_string())?;
            serde_json::to_value(diagnose_numerical_failure(&inp)).map_err(|e| e.to_string())
        }

        "diagnose_ir" => {
            #[derive(Deserialize)]
            struct In {
                ir_text: String,
                #[serde(default)]
                format_hint: Option<String>,
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            serde_json::to_value(diagnose_lowered_ir(
                &inp.ir_text,
                inp.format_hint.as_deref(),
            ))
            .map_err(|e| e.to_string())
        }

        "diag_ir_diff" => {
            #[derive(Deserialize)]
            struct In {
                control_ir: String,
                candidate_ir: String,
                #[serde(default)]
                format_hint: Option<String>,
                #[serde(default)]
                intended_family: Option<String>,
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            serde_json::to_value(diff_lowered_ir(
                &inp.control_ir,
                &inp.candidate_ir,
                inp.format_hint.as_deref(),
                inp.intended_family.as_deref(),
            ))
            .map_err(|e| e.to_string())
        }

        "lint_kernel" => {
            #[derive(Deserialize)]
            struct In {
                source: String,
                #[serde(default)]
                policy: PreflightPolicy,
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            serde_json::to_value(lint_kernel_source(&inp.source, &inp.policy))
                .map_err(|e| e.to_string())
        }

        "lint_memory" => {
            #[derive(Deserialize)]
            struct In {
                content: String,
                #[serde(default)]
                config: MemoryLintConfig,
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            serde_json::to_value(lint_memory_note(&inp.content, &inp.config))
                .map_err(|e| e.to_string())
        }

        "lint_ledger" => {
            #[derive(Deserialize)]
            struct In {
                content: String,
                #[serde(default = "default_dec_len")]
                max_decision_len: usize,
                #[serde(default = "default_cor_len")]
                max_correctness_len: usize,
            }
            fn default_dec_len() -> usize {
                40
            }
            fn default_cor_len() -> usize {
                64
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            serde_json::to_value(lint_ledger_tsv(
                &inp.content,
                inp.max_decision_len,
                inp.max_correctness_len,
            ))
            .map_err(|e| e.to_string())
        }

        "analyze_profile" => {
            let inp: ProfileAnalyzeRequest =
                serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let rep = analyze_profile(&inp)?;
            serde_json::to_value(rep).map_err(|e| e.to_string())
        }

        "align_stage_trace" => {
            let inp: StageTraceAlignRequest =
                serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let rep = align_stage_trace(&inp)?;
            serde_json::to_value(rep).map_err(|e| e.to_string())
        }

        "validate_schedule" => {
            #[derive(Deserialize)]
            struct In {
                graph: TaskGraphSpec,
                queues: Vec<Vec<usize>>,
                #[serde(default)]
                bandwidth_gbps: Option<f64>,
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let rep = validate_task_schedule(&inp.graph, &inp.queues, inp.bandwidth_gbps);
            serde_json::to_value(rep).map_err(|e| e.to_string())
        }

        "plan_schedule_grid" => {
            #[derive(Deserialize)]
            struct In {
                graph: TaskGraphSpec,
                #[serde(default)]
                initial_queues: Option<Vec<Vec<usize>>>,
                #[serde(default)]
                cost_spec: CostTableSpec,
                #[serde(default)]
                bandwidth_gbps: Option<f64>,
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let rep = plan_schedule_grid(
                &inp.graph,
                inp.initial_queues.as_deref(),
                &inp.cost_spec,
                inp.bandwidth_gbps,
            )?;
            serde_json::to_value(rep).map_err(|e| e.to_string())
        }

        "rebase_schedule_costs" => {
            #[derive(Deserialize)]
            struct In {
                old_graph: TaskGraphSpec,
                old_table: ScalarCostTable,
                new_graph: TaskGraphSpec,
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let rep = rebase_task_costs(&inp.old_graph, &inp.old_table, &inp.new_graph)?;
            serde_json::to_value(rep).map_err(|e| e.to_string())
        }

        "parse_ptxas" => {
            #[derive(Deserialize)]
            struct In {
                stderr: String,
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            serde_json::to_value(parse_ptxas_output(&inp.stderr)).map_err(|e| e.to_string())
        }

        "parse_sanitizer" => {
            #[derive(Deserialize)]
            struct In {
                output: String,
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            serde_json::to_value(parse_sanitizer_output(&inp.output)).map_err(|e| e.to_string())
        }

        "amdahl_rank" => {
            #[derive(Deserialize)]
            struct In {
                ops: Vec<AmdahlOpInput>,
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let rep = amdahl_rank(&inp.ops)?;
            serde_json::to_value(rep).map_err(|e| e.to_string())
        }

        "lint_kb" => {
            #[derive(Deserialize)]
            struct In {
                content: String,
                #[serde(default)]
                config: KbLintConfig,
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            serde_json::to_value(lint_kb_card(&inp.content, &inp.config)).map_err(|e| e.to_string())
        }

        "lint_retro" => {
            #[derive(Deserialize)]
            struct In {
                content: String,
                #[serde(default)]
                config: RetroLintConfig,
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            serde_json::to_value(lint_retro_artifact(&inp.content, &inp.config))
                .map_err(|e| e.to_string())
        }

        "redact_secrets" => {
            #[derive(Deserialize)]
            struct In {
                text: String,
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let (redacted, count) = redact_secrets(&inp.text);
            Ok(json!({ "text": redacted, "redacted_count": count }))
        }

        "leak_check" => {
            #[derive(Deserialize)]
            struct In {
                #[serde(default)]
                path: String,
                #[serde(default)]
                patterns_file: Option<String>,
                #[serde(default)]
                selftest: bool,
            }
            let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            if inp.selftest {
                return serde_json::to_value(selftest_leak_check()).map_err(|e| e.to_string());
            }
            let root = if inp.path.is_empty() {
                std::path::PathBuf::from(".")
            } else {
                std::path::PathBuf::from(&inp.path)
            };
            let extra = match inp.patterns_file.as_deref().filter(|s| !s.is_empty()) {
                Some(p) => load_patterns_file(std::path::Path::new(p))?,
                None => Vec::new(),
            };
            let rep = scan_path(&root, &extra)?;
            serde_json::to_value(rep).map_err(|e| e.to_string())
        }

        "eval_guard" => ipc_eval_guard(payload),

        "check_guard_conflicts" => ipc_check_guard_conflicts(payload),

        other => Err(format!("unknown IPC op: {other}")),
    }
}

pub fn dispatch_ipc(req: IpcRequest) -> IpcResponse {
    if req.schema != IPC_SCHEMA {
        return IpcResponse::err(
            req.id,
            format!(
                "unsupported IPC schema '{}' (expected '{IPC_SCHEMA}')",
                req.schema
            ),
        );
    }
    match handle_op(&req.op, req.payload) {
        Ok(res) => IpcResponse::ok(req.id, res),
        Err(msg) => IpcResponse::err(req.id, msg),
    }
}

pub fn serve_jsonl<R: BufRead, W: Write>(reader: R, mut writer: W) -> std::io::Result<()> {
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<IpcRequest>(&line) {
            Ok(req) => dispatch_ipc(req),
            Err(e) => IpcResponse::err(Value::Null, format!("invalid request JSON: {e}")),
        };
        serde_json::to_writer(&mut writer, &resp)?;
        writer.write_all(b"\n")?;
        writer.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_fit_rejects_malformed_inputs_without_panic() {
        let bad_cases = vec![
            json!({ "features": [], "latencies": [], "budget": 1 }),
            json!({ "features": [], "latencies": [[1.0, 2.0]], "budget": 1 }),
            json!({ "features": [[]], "latencies": [[1.0, 2.0]], "budget": 1 }),
            json!({ "features": [[1.0], [2.0]], "latencies": [[1.0, 2.0]], "budget": 1 }),
            json!({ "features": [[1.0], [2.0]], "latencies": [[1.0, 2.0], [1.0]], "budget": 1 }),
            json!({ "features": [[1.0], [2.0]], "latencies": [[], []], "budget": 1 }),
            json!({ "features": [[1.0], [2.0]], "latencies": [[1.0, 2.0], [2.0, 1.0]], "budget": 1, "fallback": 99 }),
        ];
        for (idx, payload) in bad_cases.into_iter().enumerate() {
            let res = handle_op("route_fit", payload);
            assert!(res.is_err(), "case {idx} should return Err, got {res:?}");
        }

        let good = json!({
            "features": [[1.0], [2.0]],
            "latencies": [[1.0, 2.0], [2.0, 1.0]],
            "budget": 2,
            "fallback": 0
        });
        assert!(handle_op("route_fit", good).is_ok());
    }
}
