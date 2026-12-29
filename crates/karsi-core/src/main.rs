use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use karsi_core::diag::{
    amdahl_rank, diagnose_lowered_ir, diff_lowered_ir, parse_compiler_diag, parse_ptxas_output,
    parse_sanitizer_output, AmdahlOpInput,
};
use karsi_core::ipc::{run_full_selftest, serve_jsonl};
use karsi_core::leak::{load_patterns_file, scan_path, selftest_leak_check};
use karsi_core::lint::{
    lint_kb_card, lint_kernel_source, lint_ledger_tsv, lint_memory_note, lint_retro_artifact,
    KbLintConfig, MemoryLintConfig, PreflightPolicy, RetroLintConfig,
};
use karsi_core::megakernel::{validate_task_schedule, TaskGraphSpec};
use karsi_core::oracle::{
    attention_roofline, byte_floor_check, roofline_check, AttentionWorkloadSpec,
};
use karsi_core::profiler::{
    align_stage_trace, analyze_profile, ArchSpec, ProfileAnalyzeRequest, StageTraceAlignRequest,
};
use karsi_core::uq::{BettingEProcessMonitor, ConformalRiskCalibrator};
use karsi_core::verdict::{
    evaluate_results, exit_code_for_verdicts, regrade_diff, render_verdict_markdown, PairedRow,
    Verdict, VerdictOptions,
};
use serde_json::Value;

#[derive(Parser)]
#[command(
    name = "karsi-verify",
    version,
    about = "Deterministic Rust verification, UQ pruning, Variant Zoo oracle, and lint core"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run built-in Variant Zoo, lint, and UQ self-tests.
    Selftest,
    /// Evaluate paired.json into 7-state verdicts.
    Verdict {
        paired_json: PathBuf,
        #[arg(long, default_value_t = 0.5)]
        floor_pct: f64,
        #[arg(long, default_value_t = 3)]
        min_pairs: usize,
        #[arg(long)]
        markdown: bool,
    },
    /// Compare old vs new verdict maps (JSON object {key: VERDICT}).
    RegradeDiff {
        old_json: PathBuf,
        new_json: PathBuf,
    },
    /// Check measured latency against physical byte/launch floor.
    ByteFloor {
        #[arg(long)]
        measured_us: f64,
        #[arg(long)]
        bytes: u64,
        #[arg(long)]
        bandwidth_gbps: f64,
        #[arg(long)]
        launch_us: f64,
        #[arg(long, default_value_t = 0.05)]
        tolerance: f64,
    },
    /// Check measured latency against compute + bandwidth Roofline.
    Roofline {
        #[arg(long)]
        measured_us: f64,
        #[arg(long)]
        flops: f64,
        #[arg(long)]
        bytes: f64,
        #[arg(long)]
        peak_gflops: f64,
        #[arg(long)]
        bandwidth_gbps: f64,
        #[arg(long, default_value_t = 0.0)]
        launch_us: f64,
    },
    /// Calibrate monotone Conformal Risk Control threshold index.
    CalibrateCrc {
        losses_json: PathBuf,
        #[arg(long, default_value_t = 0.10)]
        alpha: f64,
        #[arg(long)]
        no_mix: bool,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Monitor a bounded [0, 1] loss stream via betting E-process.
    MonitorLoss {
        losses_json: PathBuf,
        #[arg(long, default_value_t = 0.10)]
        alpha: f64,
        #[arg(long, default_value_t = 0.05)]
        delta: f64,
    },
    /// Unified mechanical linter for kernel sources, memory notes, and ledgers.
    Lint {
        #[command(subcommand)]
        target: LintCmd,
    },
    /// Scan repository or path for accidental secrets or home paths.
    LeakCheck {
        #[arg(default_value = ".")]
        path: PathBuf,
        #[arg(long)]
        patterns_file: Option<PathBuf>,
        #[arg(long)]
        selftest: bool,
    },
    /// Analyze a normalized profiler payload JSON into karsi-profile/v1 diagnosis.
    AnalyzeProfile { input_json: PathBuf },
    /// Parse `nvcc --ptxas-options=-v` stderr text into structured register/spill info.
    Ptxas { stderr_file: PathBuf },
    /// Parse NVIDIA `compute-sanitizer` output into hazard summary JSON.
    Sanitizer { output_file: PathBuf },
    /// Rank operators by Amdahl end-to-end speedup ceiling.
    Amdahl { ops_json: PathBuf },
    /// Parse generic compiler stderr (ptxas/LLVM/HIP/MACA) into a compressed <=15-line digest.
    CompilerDiag {
        stderr_file: PathBuf,
        #[arg(long, default_value_t = 8)]
        max_errors: usize,
    },
    /// Static counter-free diagnosis of lowered IR (PTX, LLVM IR, TTGIR, AMDGCN, SASS, RISC-V V).
    IrDiag {
        ir_file: PathBuf,
        #[arg(long)]
        format: Option<String>,
    },
    /// Contrastive lowered IR diff verifying PAIR-V realization and post-RA false dependences.
    IrDiff {
        control_file: PathBuf,
        candidate_file: PathBuf,
        #[arg(long)]
        format: Option<String>,
        #[arg(long)]
        family: Option<String>,
    },
    /// Analytical FlashMLA / FlashAttention / sparse attention Roofline and byte-floor check.
    AttentionRoofline {
        workload_json: PathBuf,
        arch_spec_json: PathBuf,
    },
    /// Validate DAG + worker FIFO schedule coverage and deadlock freedom (with optional bandwidth idle model).
    ScheduleCheck {
        schedule_json: PathBuf,
        #[arg(long)]
        bandwidth_gbps: Option<f64>,
    },
    /// Align software stage/role timestamps with single-pass hardware PM bandwidth samples.
    AlignTrace { trace_json: PathBuf },
    /// Run JSON-lines IPC server over stdin/stdout (schema: karsi-ipc/v1).
    Ipc,
}

#[derive(Subcommand)]
enum LintCmd {
    Kernel {
        source: PathBuf,
        #[arg(long)]
        policy: Option<PathBuf>,
    },
    Memory {
        note: PathBuf,
        #[arg(long)]
        config: Option<PathBuf>,
    },
    Ledger {
        ledger: PathBuf,
        #[arg(long, default_value_t = 40)]
        max_decision_len: usize,
        #[arg(long, default_value_t = 64)]
        max_correctness_len: usize,
    },
    Kb {
        card: PathBuf,
        #[arg(long)]
        config: Option<PathBuf>,
    },
    Retro {
        report: PathBuf,
        #[arg(long)]
        config: Option<PathBuf>,
    },
}

fn read_text(path: &PathBuf) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))
}

fn print_json<T: serde::Serialize>(val: &T) -> Result<(), String> {
    let s = serde_json::to_string_pretty(val).map_err(|e| e.to_string())?;
    println!("{s}");
    Ok(())
}

fn run() -> Result<u8, String> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Selftest => {
            let res = run_full_selftest();
            print_json(&res)?;
            let ok = res.get("passed").and_then(Value::as_bool).unwrap_or(false);
            Ok(if ok { 0 } else { 2 })
        }
        Cmd::Verdict {
            paired_json,
            floor_pct,
            min_pairs,
            markdown,
        } => {
            let raw: Value =
                serde_json::from_str(&read_text(&paired_json)?).map_err(|e| e.to_string())?;
            let rows_val = if raw.is_object() && raw.get("rows").is_some() {
                raw["rows"].clone()
            } else {
                raw
            };
            let rows: Vec<PairedRow> =
                serde_json::from_value(rows_val).map_err(|e| e.to_string())?;
            let opts = VerdictOptions {
                floor_pct,
                min_pairs,
                ..Default::default()
            };
            let results = evaluate_results(&rows, &opts);
            if markdown {
                print!("{}", render_verdict_markdown(&results, "VERDICT"));
            } else {
                print_json(&results)?;
            }
            Ok(exit_code_for_verdicts(&results) as u8)
        }
        Cmd::RegradeDiff { old_json, new_json } => {
            let old: BTreeMap<String, Verdict> =
                serde_json::from_str(&read_text(&old_json)?).map_err(|e| e.to_string())?;
            let new: BTreeMap<String, Verdict> =
                serde_json::from_str(&read_text(&new_json)?).map_err(|e| e.to_string())?;
            let report = regrade_diff(&old, &new);
            print_json(&report)?;
            Ok(0)
        }
        Cmd::ByteFloor {
            measured_us,
            bytes,
            bandwidth_gbps,
            launch_us,
            tolerance,
        } => {
            let res = byte_floor_check(measured_us, bytes, bandwidth_gbps, launch_us, tolerance)?;
            print_json(&res)?;
            Ok(if res.suspicious { 2 } else { 0 })
        }
        Cmd::Roofline {
            measured_us,
            flops,
            bytes,
            peak_gflops,
            bandwidth_gbps,
            launch_us,
        } => {
            let res = roofline_check(
                measured_us,
                flops,
                bytes,
                peak_gflops,
                bandwidth_gbps,
                launch_us,
            )?;
            print_json(&res)?;
            Ok(if res.suspicious { 2 } else { 0 })
        }
        Cmd::CalibrateCrc {
            losses_json,
            alpha,
            no_mix,
            seed,
        } => {
            let vecs: Vec<Vec<f64>> =
                serde_json::from_str(&read_text(&losses_json)?).map_err(|e| e.to_string())?;
            let n_grid = vecs
                .first()
                .map(Vec::len)
                .filter(|&n| n > 0)
                .ok_or_else(|| "expected nonempty list of loss vectors".to_string())?;
            let mut cal = ConformalRiskCalibrator::new(n_grid, alpha, 0, 0.0, !no_mix, seed)?;
            for v in &vecs {
                cal.update(v)?;
            }
            print_json(&cal.state())?;
            Ok(0)
        }
        Cmd::MonitorLoss {
            losses_json,
            alpha,
            delta,
        } => {
            let losses: Vec<f64> =
                serde_json::from_str(&read_text(&losses_json)?).map_err(|e| e.to_string())?;
            let mut mon = BettingEProcessMonitor::new(alpha, delta, 1.0, 0.5, 0.8)?;
            for x in losses {
                mon.update(x)?;
            }
            let st = mon.state();
            print_json(&st)?;
            Ok(if st.alarmed { 2 } else { 0 })
        }
        Cmd::Lint { target } => match target {
            LintCmd::Kernel { source, policy } => {
                let pol = match policy {
                    Some(p) => serde_json::from_str(&read_text(&p)?).map_err(|e| e.to_string())?,
                    None => PreflightPolicy::default(),
                };
                let rep = lint_kernel_source(&read_text(&source)?, &pol);
                print_json(&rep)?;
                Ok(if rep.passed { 0 } else { 1 })
            }
            LintCmd::Memory { note, config } => {
                let cfg = match config {
                    Some(p) => serde_json::from_str(&read_text(&p)?).map_err(|e| e.to_string())?,
                    None => MemoryLintConfig::default(),
                };
                let rep = lint_memory_note(&read_text(&note)?, &cfg);
                print_json(&rep)?;
                Ok(if rep.passed { 0 } else { 1 })
            }
            LintCmd::Ledger {
                ledger,
                max_decision_len,
                max_correctness_len,
            } => {
                let rep =
                    lint_ledger_tsv(&read_text(&ledger)?, max_decision_len, max_correctness_len);
                print_json(&rep)?;
                Ok(if rep.passed { 0 } else { 1 })
            }
            LintCmd::Kb { card, config } => {
                let cfg = match config {
                    Some(p) => serde_json::from_str(&read_text(&p)?).map_err(|e| e.to_string())?,
                    None => KbLintConfig::default(),
                };
                let rep = lint_kb_card(&read_text(&card)?, &cfg);
                print_json(&rep)?;
                Ok(if rep.passed { 0 } else { 1 })
            }
            LintCmd::Retro { report, config } => {
                let cfg = match config {
                    Some(p) => serde_json::from_str(&read_text(&p)?).map_err(|e| e.to_string())?,
                    None => RetroLintConfig::default(),
                };
                let rep = lint_retro_artifact(&read_text(&report)?, &cfg);
                print_json(&rep)?;
                Ok(if rep.passed { 0 } else { 1 })
            }
        },
        Cmd::LeakCheck {
            path,
            patterns_file,
            selftest,
        } => {
            if selftest {
                let rep = selftest_leak_check();
                print_json(&rep)?;
                return Ok(if rep.passed { 0 } else { 1 });
            }
            let extra = match patterns_file {
                Some(p) => load_patterns_file(&p)?,
                None => Vec::new(),
            };
            let rep = scan_path(&path, &extra)?;
            print_json(&rep)?;
            Ok(if rep.passed { 0 } else { 1 })
        }
        Cmd::AnalyzeProfile { input_json } => {
            let req: ProfileAnalyzeRequest =
                serde_json::from_str(&read_text(&input_json)?).map_err(|e| e.to_string())?;
            let rep = analyze_profile(&req)?;
            print_json(&rep)?;
            Ok(0)
        }
        Cmd::Ptxas { stderr_file } => {
            let rep = parse_ptxas_output(&read_text(&stderr_file)?);
            print_json(&rep)?;
            Ok(if rep.has_spills { 1 } else { 0 })
        }
        Cmd::Sanitizer { output_file } => {
            let rep = parse_sanitizer_output(&read_text(&output_file)?);
            print_json(&rep)?;
            Ok(if rep.passed { 0 } else { 1 })
        }
        Cmd::Amdahl { ops_json } => {
            let ops: Vec<AmdahlOpInput> =
                serde_json::from_str(&read_text(&ops_json)?).map_err(|e| e.to_string())?;
            let rep = amdahl_rank(&ops)?;
            print_json(&rep)?;
            Ok(0)
        }
        Cmd::CompilerDiag {
            stderr_file,
            max_errors,
        } => {
            let rep = parse_compiler_diag(&read_text(&stderr_file)?, max_errors);
            print_json(&rep)?;
            Ok(if rep.total_errors > 0 || rep.has_spills {
                1
            } else {
                0
            })
        }
        Cmd::IrDiag { ir_file, format } => {
            let rep = diagnose_lowered_ir(&read_text(&ir_file)?, format.as_deref());
            print_json(&rep)?;
            Ok(0)
        }
        Cmd::IrDiff {
            control_file,
            candidate_file,
            format,
            family,
        } => {
            let rep = diff_lowered_ir(
                &read_text(&control_file)?,
                &read_text(&candidate_file)?,
                format.as_deref(),
                family.as_deref(),
            );
            print_json(&rep)?;
            Ok(0)
        }
        Cmd::AttentionRoofline {
            workload_json,
            arch_spec_json,
        } => {
            let w: AttentionWorkloadSpec =
                serde_json::from_str(&read_text(&workload_json)?).map_err(|e| e.to_string())?;
            let a: ArchSpec =
                serde_json::from_str(&read_text(&arch_spec_json)?).map_err(|e| e.to_string())?;
            let rep = attention_roofline(&w, &a)?;
            print_json(&rep)?;
            Ok(if rep.byte_floor.suspicious { 2 } else { 0 })
        }
        Cmd::ScheduleCheck {
            schedule_json,
            bandwidth_gbps,
        } => {
            #[derive(serde::Deserialize)]
            struct In {
                graph: TaskGraphSpec,
                queues: Vec<Vec<usize>>,
                #[serde(default)]
                bandwidth_gbps: Option<f64>,
            }
            let inp: In =
                serde_json::from_str(&read_text(&schedule_json)?).map_err(|e| e.to_string())?;
            let rep = validate_task_schedule(
                &inp.graph,
                &inp.queues,
                bandwidth_gbps.or(inp.bandwidth_gbps),
            );
            print_json(&rep)?;
            Ok(if rep.valid { 0 } else { 1 })
        }
        Cmd::AlignTrace { trace_json } => {
            let req: StageTraceAlignRequest =
                serde_json::from_str(&read_text(&trace_json)?).map_err(|e| e.to_string())?;
            let rep = align_stage_trace(&req)?;
            print_json(&rep)?;
            Ok(0)
        }
        Cmd::Ipc => {
            let stdin = io::stdin();
            let stdout = io::stdout();
            serve_jsonl(stdin.lock(), stdout.lock()).map_err(|e| e.to_string())?;
            Ok(0)
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from(code),
        Err(msg) => {
            eprintln!("karsi-verify error: {msg}");
            ExitCode::from(2)
        }
    }
}
