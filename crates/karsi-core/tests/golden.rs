use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use karsi_core::lint::{lint_kernel_source, PreflightPolicy};
use karsi_core::oracle::{byte_floor_check, roofline_check};
use karsi_core::uq::{BettingEProcessMonitor, ConformalRiskCalibrator, ShapeEarlyStopper};
use karsi_core::verdict::{evaluate_case, PairedRow, VerdictOptions};
use serde_json::Value;

fn load_golden() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("testdata")
        .join("golden_vectors.json");
    let raw = fs::read_to_string(&path).expect("read golden_vectors.json");
    serde_json::from_str(&raw).expect("parse golden_vectors.json")
}

#[test]
fn test_golden_vectors_rust() {
    let g = load_golden();
    assert_eq!(g["schema"], "karsi-golden/v1");

    // 1. Verdict cases
    let verdict_cases = g["verdict_cases"].as_array().unwrap();
    assert!(!verdict_cases.is_empty(), "verdict_cases must not be empty");
    for tc in verdict_cases {
        let name = tc["name"].as_str().unwrap();
        let row: PairedRow = serde_json::from_value(tc["row"].clone()).unwrap();
        let opts: VerdictOptions = serde_json::from_value(tc["options"].clone()).unwrap();
        let want = tc["expected_verdict"].as_str().unwrap();
        let got = evaluate_case(&row, &opts);
        assert_eq!(
            got.verdict.as_str(),
            want,
            "verdict mismatch for {name}: reasons={:?}",
            got.reasons
        );
        if let Some(sub) = tc.get("expected_reason_substr").and_then(Value::as_str) {
            assert!(
                got.reasons.iter().any(|r| r.contains(sub)),
                "verdict reasons for {name} must contain {sub:?}, got {:?}",
                got.reasons
            );
        }
    }

    // 2. UQ CRC cold-start lock/unlock
    for key in ["locked_8", "unlocked_9"] {
        let tc = &g["uq_crc"][key];
        let alpha = tc["alpha"].as_f64().unwrap();
        let n = tc["n_samples"].as_u64().unwrap() as usize;
        let grid = tc["grid_len"].as_u64().unwrap() as usize;
        let want_k = tc["expected_k"].as_u64().unwrap() as usize;
        let mut cal = ConformalRiskCalibrator::new(grid, alpha, 0, 0.0, false, 42).unwrap();
        for _ in 0..n {
            cal.update(&vec![0.0; grid]).unwrap();
        }
        assert_eq!(cal.state().k, want_k, "CRC mismatch for {key}");
    }

    // 3. Early stopper
    let early_stops = g["uq_early_stop"].as_array().unwrap();
    assert!(!early_stops.is_empty(), "uq_early_stop must not be empty");
    for tc in early_stops {
        let name = tc["name"].as_str().unwrap();
        let lam = tc["lambda"].as_f64();
        let k_min = tc["k_min"].as_u64().unwrap() as usize;
        let delta = tc["delta"].as_f64().unwrap();
        let rule = tc["rule"].as_str().unwrap();
        let mut stopper =
            ShapeEarlyStopper::new(lam, k_min, delta, rule, 0.10, 0.30, None).unwrap();
        let mut stop_at: Option<usize> = None;
        for (i, pair) in tc["pairs"].as_array().unwrap().iter().enumerate() {
            if stopper.update(pair[0].as_f64(), pair[1].as_f64()) {
                stop_at = Some(i + 1);
                break;
            }
        }
        assert_eq!(
            stop_at.is_some(),
            tc["expected_stopped"].as_bool().unwrap(),
            "early_stop mismatch for {name}"
        );
        let want_at = tc["expected_stop_at"].as_u64().map(|v| v as usize);
        assert_eq!(stop_at, want_at, "early_stop stop_at mismatch for {name}");
    }

    // 4. Betting E-process loss monitor
    let monitor_losses = g["uq_monitor_loss"].as_array().unwrap();
    assert!(
        !monitor_losses.is_empty(),
        "uq_monitor_loss must not be empty"
    );
    for tc in monitor_losses {
        let name = tc["name"].as_str().unwrap();
        let mut mon = BettingEProcessMonitor::new(
            tc["alpha"].as_f64().unwrap(),
            tc["delta"].as_f64().unwrap(),
            1.0,
            0.5,
            0.8,
        )
        .unwrap();
        for x in tc["losses"].as_array().unwrap() {
            mon.update(x.as_f64().unwrap()).unwrap();
        }
        assert_eq!(
            mon.state().alarmed,
            tc["expected_alarmed"].as_bool().unwrap(),
            "monitor_loss mismatch for {name}"
        );
    }

    // 5. Oracle byte floor & roofline
    let byte_floors = g["oracle_byte_floor"].as_array().unwrap();
    assert!(
        !byte_floors.is_empty(),
        "oracle_byte_floor must not be empty"
    );
    for tc in byte_floors {
        let name = tc["name"].as_str().unwrap();
        let res = byte_floor_check(
            tc["measured_us"].as_f64().unwrap(),
            tc["required_bytes"].as_u64().unwrap(),
            tc["copy_bandwidth_gbps"].as_f64().unwrap(),
            tc["launch_floor_us"].as_f64().unwrap(),
            tc["tolerance"].as_f64().unwrap(),
        )
        .unwrap();
        assert_eq!(
            res.suspicious,
            tc["expected_suspicious"].as_bool().unwrap(),
            "byte_floor mismatch for {name}"
        );
    }
    let rooflines = g["oracle_roofline"].as_array().unwrap();
    assert!(!rooflines.is_empty(), "oracle_roofline must not be empty");
    for tc in rooflines {
        let name = tc["name"].as_str().unwrap();
        let res = roofline_check(
            tc["measured_us"].as_f64().unwrap(),
            tc["flops"].as_f64().unwrap(),
            tc["bytes"].as_f64().unwrap(),
            tc["peak_gflops"].as_f64().unwrap(),
            tc["bandwidth_gbps"].as_f64().unwrap(),
            tc["launch_us"].as_f64().unwrap(),
        )
        .unwrap();
        assert_eq!(
            res.suspicious,
            tc["expected_suspicious"].as_bool().unwrap(),
            "roofline mismatch for {name}"
        );
    }

    // 6. Lint kernel cheat vectors
    let pol = PreflightPolicy::default();
    let lint_cases = g["lint_kernel"].as_array().unwrap();
    assert!(!lint_cases.is_empty(), "lint_kernel must not be empty");
    for tc in lint_cases {
        let name = tc["name"].as_str().unwrap();
        let rep = lint_kernel_source(tc["source"].as_str().unwrap(), &pol);
        assert_eq!(
            rep.passed,
            tc["expected_passed"].as_bool().unwrap(),
            "lint_kernel passed mismatch for {name}: {:?}",
            rep.diagnostics
        );
        let got_rules: BTreeSet<&str> =
            rep.diagnostics.iter().map(|d| d.rule_id.as_str()).collect();
        for want_rule in tc["expected_rules"].as_array().unwrap() {
            let wr = want_rule.as_str().unwrap();
            assert!(
                got_rules.contains(wr),
                "lint_kernel missing rule {wr} for {name}: got {got_rules:?}"
            );
        }
    }
}
