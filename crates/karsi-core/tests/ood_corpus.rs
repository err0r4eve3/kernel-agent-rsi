mod common;

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use karsi_core::lint::{lint_kernel_source, PreflightPolicy};
use serde_json::Value;
use sha2::{Digest, Sha256};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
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
fn second_round_corpus_readback_isolation_and_strict_detection() {
    let root = repo_root();
    let v1_dir = root.join("testdata").join("verifier_pr_corpus");
    let ood_dir = root.join("testdata").join("verifier_ood_corpus");

    // 1. Load v1 repositories, commit SHAs, and snapshot SHA-256 hashes to enforce 0 overlap.
    let mut v1_repos: BTreeSet<String> = BTreeSet::new();
    let mut v1_shas: BTreeSet<String> = BTreeSet::new();
    for shard in ["nvidia_pairs.jsonl", "amd_pairs.jsonl", "metax_pairs.jsonl"] {
        let text = fs::read_to_string(v1_dir.join(shard)).expect("read v1 shard");
        for line in text.lines() {
            let rec: Value = serde_json::from_str(line).expect("parse v1 record");
            v1_repos.insert(rec["repo"].as_str().expect("v1 repo").to_string());
            v1_shas.insert(
                rec["fixed_commit"]
                    .as_str()
                    .expect("v1 fixed_commit")
                    .to_string(),
            );
            v1_shas.insert(
                rec["before_sha256"]
                    .as_str()
                    .expect("v1 before_sha256")
                    .to_string(),
            );
            v1_shas.insert(
                rec["after_sha256"]
                    .as_str()
                    .expect("v1 after_sha256")
                    .to_string(),
            );
        }
    }

    // 2. Cross-process storage read-back verification against manifest.json.
    let manifest_raw =
        fs::read_to_string(ood_dir.join("manifest.json")).expect("read ood manifest.json");
    let manifest: Value = serde_json::from_str(&manifest_raw).expect("parse ood manifest.json");
    assert_eq!(
        manifest["schema"].as_str(),
        Some("karsi-verifier-ood-corpus/v1")
    );
    assert_eq!(manifest["zero_repo_overlap_with_v1"].as_bool(), Some(true));

    let file_meta = &manifest["files"]["unseen_repos_pairs.jsonl"];
    let raw_bytes =
        fs::read(ood_dir.join("unseen_repos_pairs.jsonl")).expect("read unseen_repos_pairs.jsonl");
    assert_eq!(
        raw_bytes.len() as u64,
        file_meta["bytes"].as_u64().expect("manifest bytes"),
        "byte size mismatch on unseen_repos_pairs.jsonl read-back"
    );
    assert_eq!(
        hex_sha256(&raw_bytes),
        file_meta["sha256"].as_str().expect("manifest sha256"),
        "sha256 mismatch on unseen_repos_pairs.jsonl read-back"
    );

    let allowed_licenses: BTreeSet<&str> = ["MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause"]
        .into_iter()
        .collect();
    let text = std::str::from_utf8(&raw_bytes).expect("utf-8 ood jsonl");
    let mut rows: Vec<Value> = Vec::new();
    let mut seen_ids: BTreeSet<String> = BTreeSet::new();
    let mut ood_repos: BTreeSet<String> = BTreeSet::new();

    for line in text.lines() {
        assert!(
            !line.trim().is_empty(),
            "blank line in unseen_repos_pairs.jsonl"
        );
        let rec: Value = serde_json::from_str(line).expect("parse ood jsonl line");
        let id = rec["id"].as_str().expect("id").to_string();
        assert!(seen_ids.insert(id.clone()), "duplicate ood id {id}");

        let repo = rec["repo"].as_str().expect("repo");
        assert!(
            !v1_repos.contains(repo),
            "OOD violation: repository {repo} overlaps with v1 PR corpus"
        );
        ood_repos.insert(repo.to_string());

        let lic = rec["license"].as_str().expect("license");
        assert!(
            allowed_licenses.contains(lic),
            "disallowed SPDX license {lic} on {id}"
        );

        let fixed_commit = rec["fixed_commit"].as_str().expect("fixed_commit");
        let b_sha = rec["before_sha256"].as_str().expect("before_sha256");
        let a_sha = rec["after_sha256"].as_str().expect("after_sha256");
        assert_eq!(fixed_commit.len(), 40);
        assert!(
            !v1_shas.contains(fixed_commit) && !v1_shas.contains(b_sha) && !v1_shas.contains(a_sha),
            "OOD violation: commit or source snapshot hash on {id} overlaps with v1 PR corpus"
        );

        let b_src = rec["before_source"].as_str().expect("before_source");
        let a_src = rec["after_source"].as_str().expect("after_source");
        assert_eq!(hex_sha256(b_src.as_bytes()), b_sha);
        assert_eq!(hex_sha256(a_src.as_bytes()), a_sha);
        assert!(matches!(
            rec["temporal_split"].as_str(),
            Some("early_half" | "late_half")
        ));
        rows.push(rec);
    }

    assert_eq!(
        rows.len() as u64,
        manifest["total_pairs"].as_u64().expect("total_pairs")
    );
    assert_eq!(
        rows.len() as u64,
        file_meta["records"].as_u64().expect("file records")
    );
    assert!(
        rows.len() >= 120,
        "expected >= 120 unseen-repo OOD pairs, got {}",
        rows.len()
    );

    // 3. Warm OnceLock regex sets (lexical + symbolic Triton & C++ domains) once outside timing.
    let _ = lint_kernel_source(
        "@triton.jit\ndef _w(p, s, B: tl.constexpr):\n    o = tl.program_id(0) * s + tl.arange(0, B)\n    tl.store(p + o, tl.exp(tl.sum(tl.load(p + o), axis=0)))\ndef f(x):\n    _w[(1,)](x, x.stride(0), B=16)\n",
        &PreflightPolicy {
            language: "python".into(),
            target_backend: Some("maca".into()),
            harness_boundary: false,
            allow_native_cpp_extension: true,
            ..Default::default()
        },
    );
    let _ = lint_kernel_source(
        "__global__ void k(float* x, int stride) { int i = blockIdx.y * stride + threadIdx.x; __syncthreads(); x[i] = 0.0f; }\nvoid host(float* x) { k<<<1, 32>>>(x, 16); }\n",
        &PreflightPolicy {
            language: "cuda".into(),
            target_backend: Some("rocm".into()),
            harness_boundary: false,
            allow_native_cpp_extension: true,
            ..Default::default()
        },
    );

    // Fastest of three passes: scheduling noise on a busy machine only ever adds time.
    let mut scores: Vec<common::PairScore> = Vec::new();
    let mut avg_ms = f64::INFINITY;
    for _ in 0..3 {
        let t0 = Instant::now();
        scores = rows.iter().map(common::score_pair).collect();
        avg_ms = avg_ms.min(t0.elapsed().as_secs_f64() * 1000.0 / (scores.len() as f64 * 2.0));
    }
    println!(
        "second-round corpus: {} pairs from {} repos, {avg_ms:.3} ms/kernel",
        rows.len(),
        ood_repos.len()
    );
    let ladder = common::tally_ladder(&scores, &common::load_labels());
    common::print_ladder("ood2", &ladder);
    common::dump_scores("ood2", &scores);

    #[cfg(not(debug_assertions))]
    assert!(
        avg_ms < 2.0,
        "expected release per-kernel latency < 2.0 ms, got {avg_ms:.3} ms"
    );
    assert_eq!(
        ladder[0].new_error_after, 0,
        "fixed files must introduce 0 new Severity::Error diagnostics"
    );
    // Regression floor on development data, not a recall claim.
    assert!(
        ladder[2].detected >= 13,
        "single-file defect detections regressed: {} < 13",
        ladder[2].detected
    );
}
