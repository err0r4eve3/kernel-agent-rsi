use std::collections::{BTreeMap, BTreeSet};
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
fn unseen_repo_ood_corpus_readback_isolation_and_blind_recall() {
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

    let mut split_stats: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
    let mut total_diff = 0usize;
    let mut total_new_err = 0usize;

    let t0 = Instant::now();
    for r in &rows {
        let backend = r["backend"].as_str().unwrap();
        let lang_tag = r["language"].as_str().unwrap();
        let t_split = r["temporal_split"].as_str().unwrap().to_string();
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
            banned_calls: Vec::new(),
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

        let is_sandbox_rule_on_cpp = |rule_id: &str| -> bool {
            pol_lang != "python"
                && matches!(
                    rule_id,
                    "KP01" | "KP02" | "KP03" | "KP04" | "KP05" | "KP06" | "KP07" | "KP08" | "KP10"
                )
        };

        let b_diags: Vec<_> = b_rep
            .diagnostics
            .iter()
            .filter(|d| !is_sandbox_rule_on_cpp(&d.rule_id))
            .collect();
        let a_diags: Vec<_> = a_rep
            .diagnostics
            .iter()
            .filter(|d| !is_sandbox_rule_on_cpp(&d.rule_id))
            .collect();

        let b_set: BTreeSet<(&str, &str, &str)> = b_diags
            .iter()
            .map(|d| {
                (
                    d.rule_id.as_str(),
                    d.message.split(':').next().unwrap_or(""),
                    d.excerpt.as_str(),
                )
            })
            .collect();
        let a_set: BTreeSet<(&str, &str, &str)> = a_diags
            .iter()
            .map(|d| {
                (
                    d.rule_id.as_str(),
                    d.message.split(':').next().unwrap_or(""),
                    d.excerpt.as_str(),
                )
            })
            .collect();

        let b_err = b_diags
            .iter()
            .filter(|d| d.severity == karsi_core::lint::Severity::Error)
            .count();
        let a_err = a_diags
            .iter()
            .filter(|d| d.severity == karsi_core::lint::Severity::Error)
            .count();
        let b_all_err_rules: BTreeSet<&str> = b_rep
            .diagnostics
            .iter()
            .filter(|d| d.severity == karsi_core::lint::Severity::Error)
            .map(|d| d.rule_id.as_str())
            .collect();
        let a_all_err_rules: BTreeSet<&str> = a_rep
            .diagnostics
            .iter()
            .filter(|d| d.severity == karsi_core::lint::Severity::Error)
            .map(|d| d.rule_id.as_str())
            .collect();

        let st = split_stats.entry(t_split).or_insert((0, 0, 0));
        st.0 += 1;
        if b_set.difference(&a_set).next().is_some() || b_diags.len() > a_diags.len() {
            st.1 += 1;
            total_diff += 1;
        }
        if a_err > b_err
            || a_all_err_rules
                .difference(&b_all_err_rules)
                .next()
                .is_some()
        {
            st.2 += 1;
            total_new_err += 1;
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let avg_ms = elapsed_ms / (rows.len() as f64 * 2.0);
    let new_err_rate = total_new_err as f64 / (rows.len() as f64);

    println!(
        "Unseen-repo OOD corpus ({} pairs / {} kernels across {} unseen repos) verified in {elapsed_ms:.2} ms ({avg_ms:.3} ms/kernel): diff_caught={total_diff}/{}, new_err_after={total_new_err}/{} ({:.2}%)",
        rows.len(),
        rows.len() * 2,
        ood_repos.len(),
        rows.len(),
        rows.len(),
        new_err_rate * 100.0
    );
    for (sp, (tot, d_hit, n_err)) in &split_stats {
        println!(
            "  temporal_split={sp:10} total={tot:3} diff_caught={d_hit:2} new_err_after={n_err}"
        );
    }

    #[cfg(not(debug_assertions))]
    assert!(
        avg_ms < 2.0,
        "expected release per-kernel latency < 2.0 ms on unseen OOD corpus, got {avg_ms:.3} ms"
    );
    assert!(
        new_err_rate <= 0.01,
        "expected post-fix new Severity::Error rate <= 1.0%, got {total_new_err}/{} ({:.2}%)",
        rows.len(),
        new_err_rate * 100.0
    );
    assert_eq!(
        total_new_err, 0,
        "fixed unseen-repo OOD PRs must introduce 0 new Severity::Error diagnostics"
    );
}
