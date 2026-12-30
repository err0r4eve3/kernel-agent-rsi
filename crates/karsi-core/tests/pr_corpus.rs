use std::collections::{BTreeMap, BTreeSet};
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

    // Run full lexical + symbolic verification across all 690 before/after kernel snapshots.
    let mut vendor_stats: BTreeMap<String, (usize, usize, usize, usize)> = BTreeMap::new();
    let mut total_diff = 0usize;
    let mut total_new_err = 0usize;

    // Warm up OnceLock RegexSets once so steady-state per-kernel throughput is not conflated with one-time regex compilation.
    let t_init = Instant::now();
    let _ = lint_kernel_source("def run(x):\n    return x\n", &PreflightPolicy::default());
    let _ = lint_kernel_source(
        "__global__ void k(float* x) { x[0] = 0.0f; }\n",
        &PreflightPolicy {
            language: "cuda".into(),
            harness_boundary: false,
            ..Default::default()
        },
    );
    let cold_init_ms = t_init.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    for r in &all_rows {
        let vendor = r["vendor"].as_str().unwrap().to_string();
        let backend = r["backend"].as_str().unwrap();
        let lang_tag = r["language"].as_str().unwrap();
        let pol_lang = match lang_tag {
            "triton" | "tilelang" => "python",
            "maca_cpp" => "maca",
            "hip_cpp" => "hip",
            _ => "cuda",
        };
        let pol = PreflightPolicy {
            language: pol_lang.into(),
            target_backend: Some(backend.into()),
            target_warp_size: if backend == "maca" { Some(64) } else { None },
            harness_boundary: false,
            banned_private_attrs: false,
            banned_imports: Vec::new(),
            banned_dotted_attrs: Vec::new(),
            allow_dynamic_tokens: vec![
                "getattr".into(),
                "importlib".into(),
                "ctypes".into(),
                "builtins".into(),
                "globals()".into(),
                "locals()".into(),
                "contextlib.suppress".into(),
                "from contextlib import suppress".into(),
            ],
            allow_cuda_tokens: vec![
                "asm volatile".into(),
                "macro token-pasting ##".into(),
                "cudaStreamCreate".into(),
                "hipStreamCreate".into(),
                "mcStreamCreate".into(),
            ],
            allow_native_cpp_extension: true,
            ..Default::default()
        };

        let b_rep = lint_kernel_source(r["before_source"].as_str().unwrap(), &pol);
        let a_rep = lint_kernel_source(r["after_source"].as_str().unwrap(), &pol);

        let b_set: BTreeSet<(&str, &str, &str)> = b_rep
            .diagnostics
            .iter()
            .map(|d| {
                (
                    d.rule_id.as_str(),
                    d.message.split(':').next().unwrap_or(""),
                    d.excerpt.as_str(),
                )
            })
            .collect();
        let a_set: BTreeSet<(&str, &str, &str)> = a_rep
            .diagnostics
            .iter()
            .map(|d| {
                (
                    d.rule_id.as_str(),
                    d.message.split(':').next().unwrap_or(""),
                    d.excerpt.as_str(),
                )
            })
            .collect();

        let st = vendor_stats.entry(vendor).or_insert((0, 0, 0, 0));
        st.0 += 1;
        if !b_rep.diagnostics.is_empty() {
            st.1 += 1;
        }
        if b_set.difference(&a_set).next().is_some()
            || b_rep.diagnostics.len() > a_rep.diagnostics.len()
        {
            st.2 += 1;
            total_diff += 1;
        }
        if a_rep.error_count > b_rep.error_count {
            st.3 += 1;
            total_new_err += 1;
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let avg_ms = elapsed_ms / (all_rows.len() as f64 * 2.0);
    println!(
        "3-vendor PR corpus (690 kernels) verified in {elapsed_ms:.2} ms ({avg_ms:.3} ms/kernel, one-time RegexSet init {cold_init_ms:.2} ms): diff_caught={total_diff}/345, new_err_after={total_new_err}/345"
    );
    for (v, (tot, b_flag, d_hit, n_err)) in &vendor_stats {
        println!(
            "  vendor={v:6} total={tot:3} before_flagged={b_flag:3} diff_caught={d_hit:2} new_err_after={n_err}"
        );
        assert!(*tot >= 80, "expected >= 80 pairs for vendor {v}, got {tot}");
        assert!(
            *d_hit >= 10,
            "expected >= 10 differential bugfixes caught for vendor {v}, got {d_hit}"
        );
    }
    assert_eq!(
        total_new_err, 0,
        "fixed upstream PRs must introduce 0 new Severity::Error diagnostics"
    );
    assert!(
        total_diff >= 85,
        "expected >= 85 differential bugfixes caught across corpus, got {total_diff}"
    );
}
