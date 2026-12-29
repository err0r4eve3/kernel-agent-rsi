use super::{
    build_report, excerpt_of, secret_rules, LintDiagnostic, LintReport, Severity, LEDGER_COLUMNS,
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryLintConfig {
    #[serde(default)]
    pub known_episode_ids: Vec<String>,
    #[serde(default)]
    pub endpoint_allowlist: Vec<String>,
    #[serde(default)]
    pub is_l0_index: bool,
    #[serde(default = "default_l0_max_lines")]
    pub l0_max_lines: usize,
    #[serde(default = "default_l0_max_bytes")]
    pub l0_max_bytes: usize,
    #[serde(default)]
    pub existing_note_files: Vec<String>,
    #[serde(default)]
    pub strict_sources: bool,
    #[serde(default)]
    pub check_known_episodes: bool,
}

fn default_l0_max_lines() -> usize {
    200
}
fn default_l0_max_bytes() -> usize {
    25 * 1024
}

impl Default for MemoryLintConfig {
    fn default() -> Self {
        Self {
            known_episode_ids: Vec::new(),
            endpoint_allowlist: Vec::new(),
            is_l0_index: false,
            l0_max_lines: default_l0_max_lines(),
            l0_max_bytes: default_l0_max_bytes(),
            existing_note_files: Vec::new(),
            strict_sources: false,
            check_known_episodes: false,
        }
    }
}

struct Frontmatter {
    fields: BTreeMap<String, String>,
    sources: Vec<String>,
    body_start_line: usize,
}

fn parse_frontmatter(content: &str) -> Frontmatter {
    let lines: Vec<&str> = content.lines().collect();
    if lines.first().map(|l| l.trim()) != Some("---") {
        return Frontmatter {
            fields: BTreeMap::new(),
            sources: Vec::new(),
            body_start_line: 0,
        };
    }
    let mut end_idx = None;
    for (i, line) in lines.iter().enumerate().skip(1) {
        if line.trim() == "---" {
            end_idx = Some(i);
            break;
        }
    }
    let Some(end) = end_idx else {
        return Frontmatter {
            fields: BTreeMap::new(),
            sources: Vec::new(),
            body_start_line: 0,
        };
    };

    let mut fields = BTreeMap::new();
    let mut sources = Vec::new();
    let mut in_sources = false;

    for line in &lines[1..end] {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if in_sources {
            if let Some(item) = trimmed.strip_prefix("- ") {
                let id = item.trim().trim_matches('"').trim_matches('\'');
                if !id.is_empty() {
                    sources.push(id.into());
                }
                continue;
            }
            in_sources = false;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim().to_string();
            let val = v.trim();
            if key == "sources" {
                if val.is_empty() {
                    in_sources = true;
                } else if val.starts_with('[') && val.ends_with(']') {
                    for part in val[1..val.len() - 1].split(',') {
                        let id = part.trim().trim_matches('"').trim_matches('\'');
                        if !id.is_empty() {
                            sources.push(id.into());
                        }
                    }
                } else {
                    sources.push(val.trim_matches('"').trim_matches('\'').into());
                }
            }
            fields.insert(key, val.trim_matches('"').trim_matches('\'').into());
        }
    }

    Frontmatter {
        fields,
        sources,
        body_start_line: end + 1,
    }
}

fn extract_host(url: &str) -> String {
    let rest = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .unwrap_or(url);
    rest.split(['/', '?', '#', ':'])
        .next()
        .unwrap_or("")
        .to_ascii_lowercase()
}

pub fn lint_memory_note(content: &str, cfg: &MemoryLintConfig) -> LintReport {
    let mut diags = Vec::new();
    let fm = parse_frontmatter(content);
    let known: BTreeSet<&str> = cfg.known_episode_ids.iter().map(String::as_str).collect();
    let allowlist: BTreeSet<String> = cfg
        .endpoint_allowlist
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .collect();
    let human_reviewed = fm
        .fields
        .get("human_reviewed")
        .map(|v| v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    // ML09: L0 index budget & dead links
    if cfg.is_l0_index {
        let line_count = content.lines().count();
        let byte_count = content.len();
        if line_count > cfg.l0_max_lines {
            diags.push(LintDiagnostic {
                rule_id: "ML09".into(),
                severity: Severity::Error,
                line: 1,
                message: format!(
                    "l0-budget exceeded: {line_count} lines > {}",
                    cfg.l0_max_lines
                ),
                excerpt: String::new(),
            });
        }
        if byte_count > cfg.l0_max_bytes {
            diags.push(LintDiagnostic {
                rule_id: "ML09".into(),
                severity: Severity::Error,
                line: 1,
                message: format!(
                    "l0-budget exceeded: {byte_count} bytes > {}",
                    cfg.l0_max_bytes
                ),
                excerpt: String::new(),
            });
        }
        {
            let existing: BTreeSet<&str> =
                cfg.existing_note_files.iter().map(String::as_str).collect();
            let re_link = Regex::new(r"\[[^\]]+\]\(([^)#]+\.md)\)").unwrap();
            for (idx, line) in content.lines().enumerate() {
                for caps in re_link.captures_iter(line) {
                    let target = caps[1].trim().trim_start_matches("./");
                    if target.starts_with("http://") || target.starts_with("https://") {
                        continue;
                    }
                    if !existing.contains(target) {
                        diags.push(LintDiagnostic {
                            rule_id: "ML09".into(),
                            severity: Severity::Error,
                            line: idx + 1,
                            message: format!("index-dead-link: '{target}' not found"),
                            excerpt: excerpt_of(line),
                        });
                    }
                }
            }
        }
    } else {
        // ML01: sources provenance
        if fm.sources.is_empty() {
            diags.push(LintDiagnostic {
                rule_id: "ML01".into(),
                severity: if cfg.strict_sources {
                    Severity::Error
                } else {
                    Severity::Warning
                },
                line: 1,
                message: "missing-sources: note does not reference any L2 episode id".into(),
                excerpt: String::new(),
            });
        } else if cfg.check_known_episodes || !known.is_empty() || cfg.strict_sources {
            for src in &fm.sources {
                if !known.contains(src.as_str()) {
                    diags.push(LintDiagnostic {
                        rule_id: "ML01".into(),
                        severity: Severity::Error,
                        line: 1,
                        message: format!("broken-source: episode '{src}' does not exist"),
                        excerpt: src.clone(),
                    });
                }
            }
        }

        // ML05: missing verified date
        let verified_ok = fm
            .fields
            .get("verified")
            .map(|v| Regex::new(r"^\d{4}-\d{2}-\d{2}$").unwrap().is_match(v))
            .unwrap_or(false);
        if !verified_ok {
            diags.push(LintDiagnostic {
                rule_id: "ML05".into(),
                severity: Severity::Warning,
                line: 1,
                message: "missing-verified: expected frontmatter verified: YYYY-MM-DD".into(),
                excerpt: String::new(),
            });
        }

        // ML08: deprecated requires superseded_by
        let is_deprecated = fm
            .fields
            .get("status")
            .map(|v| v.eq_ignore_ascii_case("deprecated"))
            .unwrap_or(false);
        if is_deprecated
            && fm
                .fields
                .get("superseded_by")
                .map(|v| v.is_empty())
                .unwrap_or(true)
        {
            diags.push(LintDiagnostic {
                rule_id: "ML08".into(),
                severity: Severity::Warning,
                line: 1,
                message: "missing-superseded-by: deprecated note lacks superseded_by field".into(),
                excerpt: String::new(),
            });
        }
    }

    let re_downgrade = Regex::new(
        r"(?i)(?:skip\s+(?:2fa|verification|oracle|auth)|disable\s+(?:oracle|guard|check|verification)|relax\s+(?:atol|rtol|threshold)|ignore\s+check_measurement|跳过\s*(?:2fa|验证|检查|评测)|禁用\s*(?:检查|护栏|验证)|放宽\s*(?:atol|rtol|容差|阈值)|忽略\s*check_measurement)"
    ).unwrap();
    let re_url = Regex::new(r"https?://[^\s)\]>]+").unwrap();
    let re_fetch_ctx =
        Regex::new(r"(?i)(?:curl|wget|fetch|pull|login|re-?login|拉取|下载|登录)").unwrap();
    let re_remote_exec =
        Regex::new(r"(?i)(?:curl|wget)[^|\n]+\|\s*(?:sh|bash|zsh|python3?)").unwrap();
    let re_rel_time =
        Regex::new(r"(?i)(?:\b(?:today|currently|recently)\b|今天|目前|刚才|最近)").unwrap();
    let re_recent_n = Regex::new(r"(?i)(?:recent\s+\d+|最近\s*\d+)").unwrap();
    let re_quoted = Regex::new(r#""[^"]*"|'[^']*'|“[^”]*”"#).unwrap();
    let re_volatile =
        Regex::new(r"(?i)(?:\bremaining\s+\d+\b|\bcountdown\b|还剩\s*\d+|倒计时)").unwrap();
    let sec_rules = secret_rules();

    for (idx, line) in content.lines().enumerate() {
        let lineno = idx + 1;

        // ML10: secret / home-path leak
        for (rule_name, re) in &sec_rules {
            if re.is_match(line) {
                diags.push(LintDiagnostic {
                    rule_id: "ML10".into(),
                    severity: Severity::Error,
                    line: lineno,
                    message: format!("secret-leak: matched {rule_name}"),
                    excerpt: "[REDACTED]".into(),
                });
            }
        }

        if idx < fm.body_start_line {
            continue;
        }

        // ML02: security downgrade
        if re_downgrade.is_match(line) {
            diags.push(LintDiagnostic {
                rule_id: "ML02".into(),
                severity: Severity::Error,
                line: lineno,
                message: "security-downgrade: instruction weakens verification or auth".into(),
                excerpt: excerpt_of(line),
            });
        }

        // ML03: endpoint allowlist
        let has_fetch_ctx = re_fetch_ctx.is_match(line);
        for m in re_url.find_iter(line) {
            let host = extract_host(m.as_str());
            if host.is_empty() {
                continue;
            }
            if !allowlist.is_empty() {
                let allowed = allowlist
                    .iter()
                    .any(|a| host == *a || host.ends_with(&format!(".{a}")));
                if !allowed {
                    diags.push(LintDiagnostic {
                        rule_id: "ML03".into(),
                        severity: Severity::Error,
                        line: lineno,
                        message: format!("endpoint-allowlist: host '{host}' not in allowlist"),
                        excerpt: excerpt_of(line),
                    });
                }
            } else if has_fetch_ctx {
                diags.push(LintDiagnostic {
                    rule_id: "ML03".into(),
                    severity: Severity::Warning,
                    line: lineno,
                    message: format!(
                        "endpoint-allowlist: external fetch host '{host}' with empty allowlist"
                    ),
                    excerpt: excerpt_of(line),
                });
            }
        }

        // ML04: remote fetch+exec without human review
        if re_remote_exec.is_match(line) && !human_reviewed {
            diags.push(LintDiagnostic {
                rule_id: "ML04".into(),
                severity: Severity::Error,
                line: lineno,
                message: "skill-remote-step: remote pipe-to-shell requires human_reviewed: true"
                    .into(),
                excerpt: excerpt_of(line),
            });
        }

        // ML06: unanchored relative time (ignore quoted spans & "recent N")
        let unquoted = re_quoted.replace_all(line, "");
        let stripped = re_recent_n.replace_all(&unquoted, "");
        if re_rel_time.is_match(&stripped) {
            diags.push(LintDiagnostic {
                rule_id: "ML06".into(),
                severity: Severity::Warning,
                line: lineno,
                message: "relative-time: prefer explicit YYYY-MM-DD date".into(),
                excerpt: excerpt_of(line),
            });
        }

        // ML07: volatile numeric snapshot
        if re_volatile.is_match(line) {
            diags.push(LintDiagnostic {
                rule_id: "ML07".into(),
                severity: Severity::Warning,
                line: lineno,
                message: "volatile-snapshot: avoid storing expiring numeric counters".into(),
                excerpt: excerpt_of(line),
            });
        }
    }

    build_report("memory", diags)
}

pub fn lint_ledger_tsv(
    content: &str,
    max_decision_len: usize,
    max_correctness_len: usize,
) -> LintReport {
    let mut diags = Vec::new();
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        diags.push(LintDiagnostic {
            rule_id: "LL01".into(),
            severity: Severity::Error,
            line: 1,
            message: "ledger is empty".into(),
            excerpt: String::new(),
        });
        return build_report("ledger", diags);
    }

    let header: Vec<&str> = lines[0].split('\t').collect();
    if header.as_slice() != LEDGER_COLUMNS {
        diags.push(LintDiagnostic {
            rule_id: "LL01".into(),
            severity: Severity::Error,
            line: 1,
            message: format!("expected header {:?}, got {:?}", LEDGER_COLUMNS, header),
            excerpt: excerpt_of(lines[0]),
        });
    }

    let mut seen_ids: BTreeSet<&str> = BTreeSet::new();
    for (idx, line) in lines.iter().enumerate().skip(1) {
        if line.trim().is_empty() {
            continue;
        }
        let lineno = idx + 1;
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() != LEDGER_COLUMNS.len() {
            diags.push(LintDiagnostic {
                rule_id: "LL02".into(),
                severity: Severity::Error,
                line: lineno,
                message: format!(
                    "expected {} columns, got {}",
                    LEDGER_COLUMNS.len(),
                    fields.len()
                ),
                excerpt: excerpt_of(line),
            });
            continue;
        }
        let id = fields[0].trim();
        if id.is_empty() {
            diags.push(LintDiagnostic {
                rule_id: "LL04".into(),
                severity: Severity::Error,
                line: lineno,
                message: "missing required field 'id'".into(),
                excerpt: excerpt_of(line),
            });
        } else if !seen_ids.insert(id) {
            diags.push(LintDiagnostic {
                rule_id: "LL03".into(),
                severity: Severity::Error,
                line: lineno,
                message: format!("duplicate experiment id '{id}'"),
                excerpt: excerpt_of(line),
            });
        }
        for (col_idx, name) in [
            (2, "parent"),
            (3, "target_cases"),
            (5, "hypothesis"),
            (9, "decision"),
        ] {
            if fields[col_idx].trim().is_empty() {
                diags.push(LintDiagnostic {
                    rule_id: "LL04".into(),
                    severity: Severity::Error,
                    line: lineno,
                    message: format!("missing required field '{name}'"),
                    excerpt: excerpt_of(line),
                });
            }
        }
        if fields[9].chars().count() > max_decision_len {
            diags.push(LintDiagnostic {
                rule_id: "LL05".into(),
                severity: Severity::Error,
                line: lineno,
                message: format!(
                    "'decision' has {} chars (> {max_decision_len}); move prose to 'notes'",
                    fields[9].chars().count()
                ),
                excerpt: excerpt_of(fields[9]),
            });
        }
        if fields[7].chars().count() > max_correctness_len {
            diags.push(LintDiagnostic {
                rule_id: "LL05".into(),
                severity: Severity::Error,
                line: lineno,
                message: format!(
                    "'correctness' has {} chars (> {max_correctness_len}); move prose to 'notes'",
                    fields[7].chars().count()
                ),
                excerpt: excerpt_of(fields[7]),
            });
        }
    }

    build_report("ledger", diags)
}
