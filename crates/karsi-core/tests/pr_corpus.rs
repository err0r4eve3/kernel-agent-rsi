mod common;

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use karsi_core::lint::{lint_kernel_source, PreflightPolicy};
use serde_json::Value;
use sha2::{Digest, Sha256};

fn corpus_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("testdata")
        .join("verifier_pr_corpus")
}

fn hex_sha256(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

#[test]
fn three_vendor_pr_corpus_integrity_recall_and_throughput() {
    let dir = corpus_dir();
    let manifest_raw = fs::read_to_string(dir.join("manifest.json")).expect("read manifest.json");
    let manifest: Value = serde_json::from_str(&manifest_raw).expect("parse manifest.json");
    assert_eq!(
        manifest["schema"].as_str(),
        Some("karsi-verifier-pr-corpus/v1")
    );

    let files_obj = manifest["files"].as_object().expect("manifest.files");
    let mut all_rows: Vec<Value> = Vec::new();
    let mut seen_ids: BTreeSet<String> = BTreeSet::new();

    for shard_name in ["nvidia_pairs.jsonl", "amd_pairs.jsonl", "metax_pairs.jsonl"] {
        let meta = files_obj
            .get(shard_name)
            .unwrap_or_else(|| panic!("missing {shard_name} in manifest"));
        let raw_bytes = fs::read(dir.join(shard_name)).expect("read shard bytes");
        assert_eq!(
            raw_bytes.len() as u64,
            meta["bytes"].as_u64().expect("meta.bytes"),
            "byte size mismatch for {shard_name}"
        );
        assert_eq!(
            hex_sha256(&raw_bytes),
            meta["sha256"].as_str().expect("meta.sha256"),
            "sha256 mismatch for {shard_name}"
        );

        let text = std::str::from_utf8(&raw_bytes).expect("utf-8 jsonl");
        let shard_vendor = meta["vendor"].as_str().expect("meta.vendor");
        let mut count = 0usize;
        for line in text.lines() {
            assert!(!line.trim().is_empty(), "blank line in {shard_name}");
            let rec: Value = serde_json::from_str(line).expect("valid record json");
            let id = rec["id"].as_str().expect("id").to_string();
            assert!(seen_ids.insert(id.clone()), "duplicate record id {id}");
            assert_eq!(rec["vendor"].as_str(), Some(shard_vendor));

            // Verify deterministic dev/holdout split rule and source provenance fields.
            let id_hash = Sha256::digest(id.as_bytes());
            let h32 = u32::from_be_bytes([id_hash[0], id_hash[1], id_hash[2], id_hash[3]]);
            let want_split = if h32.is_multiple_of(2) {
                "dev"
            } else {
                "holdout"
            };
            assert_eq!(rec["split"].as_str(), Some(want_split));
            assert!(rec["source_url"]
                .as_str()
                .is_some_and(|u| u.starts_with("https://github.com/")));
            assert_eq!(rec["buggy_commit"].as_str().map(str::len), Some(40));
            assert_eq!(rec["fixed_commit"].as_str().map(str::len), Some(40));

            let b_src = rec["before_source"].as_str().expect("before_source");
            let a_src = rec["after_source"].as_str().expect("after_source");
            assert_eq!(
                Some(hex_sha256(b_src.as_bytes()).as_str()),
                rec["before_sha256"].as_str()
            );
            assert_eq!(
                Some(hex_sha256(a_src.as_bytes()).as_str()),
                rec["after_sha256"].as_str()
            );
            all_rows.push(rec);
            count += 1;
        }
        assert_eq!(
            count as u64,
            meta["records"].as_u64().expect("meta.records"),
            "record count mismatch in {shard_name}"
        );
    }

    assert_eq!(
        all_rows.len() as u64,
        manifest["total_pairs"].as_u64().expect("total_pairs")
    );
    assert_eq!(all_rows.len(), 345);

    // Warm the OnceLock regex sets so one-time compilation stays out of the per-kernel timing.
    let _ = lint_kernel_source("def run(x):\n    return x\n", &PreflightPolicy::default());
    let _ = lint_kernel_source(
        "__global__ void k(float* x) { x[0] = 0.0f; }\n",
        &common::corpus_policy("cuda", "cuda_cpp"),
    );

    let t0 = Instant::now();
    let scores: Vec<common::PairScore> = all_rows.iter().map(common::score_pair).collect();
    let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / (scores.len() as f64 * 2.0);
    println!("3-vendor PR corpus: {avg_ms:.3} ms/kernel");

    let labels = common::load_labels();
    for split in ["dev", "holdout"] {
        let part: Vec<common::PairScore> = all_rows
            .iter()
            .zip(&scores)
            .filter(|(r, _)| r["split"] == split)
            .map(|(_, s)| s.clone())
            .collect();
        common::print_ladder(split, &common::tally_ladder(&part, &labels));
    }
    let ladder = common::tally_ladder(&scores, &labels);
    common::print_ladder("v1", &ladder);
    common::dump_scores("v1", &scores);

    assert_eq!(
        ladder[0].new_error_after, 0,
        "fixed upstream PRs must introduce 0 new Severity::Error diagnostics"
    );
    assert!(
        ladder[0].detected > ladder[0].reversed,
        "strict detections ({}) must exceed the reversed control ({})",
        ladder[0].detected,
        ladder[0].reversed
    );
    // Regression floor, not a recall claim: part of this corpus was read while writing rules.
    assert!(
        ladder[2].detected >= 27,
        "single-file defect detections regressed: {} < 27",
        ladder[2].detected
    );
}
