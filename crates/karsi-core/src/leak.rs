//! Native Rust secret & home-path leak scanner replacing the legacy Python script.
//!
//! Generic rules run out of the box. Supply private hostnames, usernames, or
//! project terms at runtime via `--patterns-file` (one regex per line, `#`
//! comments ignored).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};

const SKIP_DIRS: [&str; 14] = [
    ".git",
    "node_modules",
    "dist",
    "build",
    "scratch",
    "target",
    "bin",
    ".state",
    "runs",
    "attempts",
    "results",
    ".karsi-campaigns",
    ".karsi-queue",
    ".karsi-rsi-state",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeakHit {
    pub file: String,
    pub line: usize,
    pub rule: String,
    pub excerpt: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeakReport {
    pub passed: bool,
    pub scanned_files: usize,
    pub hit_count: usize,
    pub hits: Vec<LeakHit>,
}

fn generic_rules() -> Vec<(&'static str, Regex)> {
    // Build pattern strings via concat/format where needed so scanning this
    // repository itself never produces false positives.
    let mac_home = format!(r"/{}/[A-Za-z0-9._-]+/", "Users");
    let lin_home = format!(r"/(?:{0}|[a-z]+_{0})/[A-Za-z0-9._-]+(?:/|\b)", "home");
    let gh_tok = format!(r"\b{}_[A-Za-z0-9]{{20,}}\b", "gh[pousr]");
    let oai_key = format!(r"\b{}-[A-Za-z0-9_-]{{20,}}\b", "sk");
    let aws_key = format!(r"\b{}[0-9A-Z]{{16}}\b", "AKIA");
    let slack_tok = format!(r"\b{}-[A-Za-z0-9-]{{16,}}\b", "xox[baprs]");
    let priv_key = format!(r"-----{} [A-Z0-9 ]*{}-----", "BEGIN", "PRIVATE KEY");
    let ssh_pass = format!(r"(?i)\bssh{}\s+-p\b", "pass");

    vec![
        ("macos_home_path", Regex::new(&mac_home).unwrap()),
        ("linux_home_path", Regex::new(&lin_home).unwrap()),
        ("github_token", Regex::new(&gh_tok).unwrap()),
        ("openai_key", Regex::new(&oai_key).unwrap()),
        ("aws_access_key", Regex::new(&aws_key).unwrap()),
        ("slack_token", Regex::new(&slack_tok).unwrap()),
        ("private_key_block", Regex::new(&priv_key).unwrap()),
        ("sshpass_literal", Regex::new(&ssh_pass).unwrap()),
    ]
}

pub fn load_patterns_file(path: &Path) -> Result<Vec<String>, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read patterns file {}: {e}", path.display()))?;
    let mut out = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        out.push(line.to_string());
    }
    Ok(out)
}

fn compile_extra_rules(extra_patterns: &[String]) -> Result<Vec<(String, Regex)>, String> {
    let mut out = Vec::with_capacity(extra_patterns.len());
    for (idx, pat) in extra_patterns.iter().enumerate() {
        let trimmed = pat.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let re = RegexBuilder::new(trimmed)
            .case_insensitive(true)
            .build()
            .map_err(|e| format!("invalid custom pattern {trimmed:?}: {e}"))?;
        out.push((format!("custom_{}", idx + 1), re));
    }
    Ok(out)
}

fn should_skip_dir(path: &Path) -> bool {
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if SKIP_DIRS.contains(&name) {
        return true;
    }
    if let Some(parent_name) = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
    {
        if parent_name == ".karsi" && name != "memory" {
            return true;
        }
        if (parent_name == "memory" || parent_name == ".karsi-memory")
            && (name == "cache" || name == "staging")
        {
            return true;
        }
    }
    false
}

fn collect_files(root: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    if root.is_file() {
        out.push(root.to_path_buf());
        return Ok(());
    }
    let entries = fs::read_dir(root)
        .map_err(|e| format!("failed to read directory {}: {e}", root.display()))?;
    let mut paths: Vec<PathBuf> = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry error in {}: {e}", root.display()))?;
        paths.push(entry.path());
    }
    paths.sort();
    for p in paths {
        let meta = fs::symlink_metadata(&p)
            .map_err(|e| format!("failed to inspect {}: {e}", p.display()))?;
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            if should_skip_dir(&p) {
                continue;
            }
            collect_files(&p, out)?;
        } else if meta.is_file() {
            // In a git worktree, `.git` is a regular pointer file containing a local absolute path.
            if p.file_name().and_then(|s| s.to_str()) == Some(".git") {
                continue;
            }
            out.push(p);
        }
    }
    Ok(())
}

fn redact_leak_excerpt(
    line: &str,
    rules: &[(&'static str, Regex)],
    extra: &[(String, Regex)],
) -> String {
    let mut masked = line.trim().to_string();
    let sshpass_arg_re = Regex::new(&format!(r"(?i)\bssh{}\s+-p\s+\S+", "pass")).unwrap();
    masked = sshpass_arg_re
        .replace_all(&masked, "[REDACTED:sshpass_literal]")
        .into_owned();
    for (name, re) in rules {
        let tag = format!("[REDACTED:{name}]");
        masked = re.replace_all(&masked, tag.as_str()).into_owned();
    }
    for (name, re) in extra {
        let tag = format!("[REDACTED:{name}]");
        masked = re.replace_all(&masked, tag.as_str()).into_owned();
    }
    masked.chars().take(120).collect()
}

pub fn scan_path(root: &Path, extra_patterns: &[String]) -> Result<LeakReport, String> {
    let rules = generic_rules();
    let extra = compile_extra_rules(extra_patterns)?;

    let mut files = Vec::new();
    collect_files(root, &mut files)?;

    let mut hits = Vec::new();
    let mut scanned = 0usize;

    for file_path in &files {
        let bytes = fs::read(file_path)
            .map_err(|e| format!("failed to read {}: {e}", file_path.display()))?;
        // Skip binary files cleanly.
        let text = match std::str::from_utf8(&bytes) {
            Ok(t) => t,
            Err(_) => continue,
        };
        scanned += 1;
        let display_path = file_path.display().to_string();
        for (idx, line) in text.lines().enumerate() {
            let lineno = idx + 1;
            let mut excerpt_cache: Option<String> = None;
            let mut get_excerpt = || -> String {
                if let Some(ex) = &excerpt_cache {
                    return ex.clone();
                }
                let ex = redact_leak_excerpt(line, &rules, &extra);
                excerpt_cache = Some(ex.clone());
                ex
            };
            for (name, re) in &rules {
                if re.is_match(line) {
                    hits.push(LeakHit {
                        file: display_path.clone(),
                        line: lineno,
                        rule: (*name).to_string(),
                        excerpt: get_excerpt(),
                    });
                }
            }
            for (name, re) in &extra {
                if re.is_match(line) {
                    hits.push(LeakHit {
                        file: display_path.clone(),
                        line: lineno,
                        rule: name.clone(),
                        excerpt: get_excerpt(),
                    });
                }
            }
        }
    }

    Ok(LeakReport {
        passed: hits.is_empty(),
        scanned_files: scanned,
        hit_count: hits.len(),
        hits,
    })
}

pub fn selftest_leak_check() -> LeakReport {
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_dir = std::env::temp_dir().join(format!("karsi-leak-selftest-{pid}-{nanos}"));
    let _ = fs::create_dir_all(&tmp_dir);

    let bad_file = tmp_dir.join("leaky.txt");
    let content = [
        format!("home = /{}/alice/work", "Users"),
        format!("token = {}_{}", "ghp", "A".repeat(24)),
        format!("cmd = ssh{} -p hunter2 ssh host", "pass"),
        "internal = INTERNAL_SENTINEL_WORD".to_string(),
    ]
    .join("\n");
    let _ = fs::write(&bad_file, format!("{content}\n"));

    let extra = vec!["INTERNAL_SENTINEL_WORD".to_string()];
    let mut rep = scan_path(&tmp_dir, &extra).unwrap_or(LeakReport {
        passed: false,
        scanned_files: 0,
        hit_count: 0,
        hits: Vec::new(),
    });
    let _ = fs::remove_dir_all(&tmp_dir);

    let hit_rules: BTreeSet<String> = rep.hits.iter().map(|h| h.rule.clone()).collect();
    let expected = [
        "macos_home_path",
        "github_token",
        "sshpass_literal",
        "custom_1",
    ];
    let all_caught = expected.iter().all(|r| hit_rules.contains(*r));
    rep.passed = all_caught;
    rep
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_leak_selftest_catches_all_planted_leaks_and_redacts_excerpts() {
        let rep = selftest_leak_check();
        assert!(
            rep.passed && rep.hit_count == 4,
            "expected all 4 planted leaks caught, got {rep:?}"
        );
        for h in &rep.hits {
            assert!(
                !h.excerpt.contains("alice")
                    && !h.excerpt.contains("AAAA")
                    && !h.excerpt.contains("hunter2")
                    && !h.excerpt.contains("INTERNAL_SENTINEL_WORD"),
                "raw secret leaked in excerpt: {h:?}"
            );
            assert!(
                h.excerpt.contains("[REDACTED:"),
                "expected redaction marker in excerpt: {h:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_scan_path_errors_on_unreadable_file() {
        use std::os::unix::fs::PermissionsExt;
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("karsi-leak-unreadable-{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let locked = tmp.join("secret.txt");
        fs::write(&locked, "clean\n").unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        // When running as root (uid 0), 0o000 may still be readable; skip only in that case.
        let res = scan_path(&tmp, &[]);
        let unreadable_test = fs::read(&locked).is_err();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o644)).unwrap();
        let _ = fs::remove_dir_all(&tmp);
        if unreadable_test {
            assert!(
                res.is_err(),
                "expected scan_path error on unreadable file, got {res:?}"
            );
        }
    }

    #[test]
    fn test_clean_directory_passes() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("karsi-leak-clean-{pid}"));
        let _ = fs::create_dir_all(&tmp);
        let _ = fs::write(tmp.join("ok.md"), "Clean kernel benchmark notes.\n");
        let rep = scan_path(&tmp, &[]).unwrap();
        let _ = fs::remove_dir_all(&tmp);
        assert!(rep.passed && rep.hit_count == 0 && rep.scanned_files == 1);
    }

    #[test]
    fn test_tracked_memory_kb_scanned_while_runtime_cache_skipped() {
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = std::env::temp_dir().join(format!("karsi-leak-memkb-{pid}-{nanos}"));
        let _ = fs::create_dir_all(tmp.join(".karsi/memory/notes"));
        let _ = fs::create_dir_all(tmp.join(".karsi/memory/cache"));
        let _ = fs::create_dir_all(tmp.join(".karsi/campaigns"));
        let _ = fs::create_dir_all(tmp.join(".karsi-memory/evidence"));

        let leak_line = format!("mount = /sw_{}/testuser\n", "home");
        let _ = fs::write(tmp.join(".karsi/memory/notes/host.md"), &leak_line);
        let _ = fs::write(tmp.join(".karsi-memory/evidence/ev.json"), &leak_line);
        // Runtime non-memory and rebuildable cache dirs must remain skipped.
        let _ = fs::write(tmp.join(".karsi/memory/cache/fts.txt"), &leak_line);
        let _ = fs::write(tmp.join(".karsi/campaigns/run.txt"), &leak_line);

        let rep = scan_path(&tmp, &[]).unwrap();
        let _ = fs::remove_dir_all(&tmp);
        assert!(
            !rep.passed && rep.hit_count == 2 && rep.scanned_files == 2,
            "expected exactly 2 tracked memory files scanned and caught, got {rep:?}"
        );
        assert!(rep.hits.iter().all(|h| h.rule == "linux_home_path"));
    }
}
