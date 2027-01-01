use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{build_report, excerpt_of, secret_rules, LintDiagnostic, LintReport, Severity};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RetroLintConfig {
    #[serde(default)]
    pub require_strict_layers: bool,
}

const VALID_EVIDENCE_TIERS: &[&str] = &[
    "verified_real_gpu",
    "offline_counterfactual",
    "simulation_only",
    "inferred",
];
const VALID_RETRO_LAYERS: &[&str] = &["guard", "lint", "gate", "kb", "prose"];

fn mask_non_assertive_spans(text: &str) -> String {
    let re_inline_code = static_re!(r"`[^`\n]*`");
    let re_zh_quote1 = static_re!(r"“[^”\n]{0,160}”");
    let re_zh_quote2 = static_re!(r"「[^」\n]{0,160}」");
    let re_en_quote = static_re!(r#""[^"\n]{0,160}""#);

    let mut out = Vec::new();
    let mut in_fence = false;
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
            out.push(String::new());
            continue;
        }
        if in_fence {
            out.push(String::new());
            continue;
        }
        let s = re_inline_code.replace_all(line, " ");
        let s = re_zh_quote1.replace_all(&s, " ");
        let s = re_zh_quote2.replace_all(&s, " ");
        let s = re_en_quote.replace_all(&s, " ");
        out.push(s.into_owned());
    }
    out.join("\n")
}

fn paragraph_window(lines: &[&str], idx: usize, radius: usize) -> String {
    let mut lo = idx;
    while lo > 0 && !lines[lo - 1].trim().is_empty() {
        lo -= 1;
    }
    let mut hi = idx;
    while hi + 1 < lines.len() && !lines[hi + 1].trim().is_empty() {
        hi += 1;
    }
    if idx < lines.len() && lines[idx].trim_start().starts_with('|') && lo >= 2 {
        let mut p_hi = lo - 1;
        while p_hi > 0 && lines[p_hi].trim().is_empty() {
            p_hi -= 1;
        }
        let mut p_lo = p_hi;
        while p_lo > 0 && !lines[p_lo - 1].trim().is_empty() {
            p_lo -= 1;
        }
        lo = lo.min(p_lo);
    }
    lo = lo.min(idx.saturating_sub(radius));
    hi = hi.max((idx + radius).min(lines.len().saturating_sub(1)));
    lines[lo..=hi].join("\n")
}

/// The text that the strings of each line hold. The masks for quoted words must not see the quotes of JSON itself,
/// because they would blank every short string before the word rules read it.
fn json_string_text(content: &str) -> String {
    let re_string = static_re!(r#""(?:[^"\\]|\\.)*""#);
    let of_line = |line: &str| {
        re_string
            .find_iter(line)
            .filter_map(|m| serde_json::from_str::<String>(m.as_str()).ok())
            .map(|s| s.replace('\n', " "))
            .collect::<Vec<_>>()
            .join(" ")
    };
    content.lines().map(of_line).collect::<Vec<_>>().join("\n")
}

fn lint_retro_json(content: &str, val: &Value) -> LintReport {
    let mut diags = Vec::new();
    let Some(obj) = val.as_object() else {
        diags.push(LintDiagnostic {
            rule_id: "RL02".into(),
            severity: Severity::Error,
            line: 1,
            message: "missing-evidence-boundary: retro JSON must be an object".into(),
            excerpt: excerpt_of(content),
        });
        return build_report("retro", diags);
    };

    check_rl01_secrets_and_downgrade(content, &mut diags);

    // RL02: schema & evidence_boundary
    let schema = obj.get("schema").and_then(Value::as_str).unwrap_or("");
    let eb = obj.get("evidence_boundary").and_then(Value::as_object);
    let eb_tier = eb
        .and_then(|m| m.get("tier"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let eb_scope = eb
        .and_then(|m| m.get("scope"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if schema != "karsi-retro/v1" || !VALID_EVIDENCE_TIERS.contains(&eb_tier) || eb_scope.is_empty()
    {
        diags.push(LintDiagnostic {
            rule_id: "RL02".into(),
            severity: Severity::Error,
            line: 1,
            message: format!(
                "missing-evidence-boundary: require schema='karsi-retro/v1', evidence_boundary.tier in {:?} (got '{eb_tier}'), and non-empty scope",
                VALID_EVIDENCE_TIERS
            ),
            excerpt: excerpt_of(schema),
        });
    }

    // RL03: anti-optimism hype / premature venue / zero replay gap
    let is_dev_only = eb_tier == "offline_counterfactual" || eb_tier == "simulation_only";
    let text = json_string_text(content);
    check_rl03_anti_optimism(&text, is_dev_only, &mut diags);

    // RL04: adverse baseline & cost metrics
    let ac = obj.get("adverse_and_cost").and_then(Value::as_object);
    let adv_base = ac
        .and_then(|m| m.get("adverse_baseline"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let worst = ac
        .and_then(|m| m.get("worst_case_or_failure_boundary"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let gpu_s = ac
        .and_then(|m| m.get("gpu_seconds").or_else(|| m.get("total_gpu_seconds")))
        .and_then(Value::as_f64);
    let billed_tok = ac
        .and_then(|m| {
            m.get("billed_tokens")
                .or_else(|| m.get("total_billed_tokens"))
        })
        .and_then(Value::as_f64);
    let has_cost =
        gpu_s.map(|v| v >= 0.0).unwrap_or(false) || billed_tok.map(|v| v >= 0.0).unwrap_or(false);
    if adv_base.is_empty() || worst.is_empty() || !has_cost {
        diags.push(LintDiagnostic {
            rule_id: "RL04".into(),
            severity: Severity::Error,
            line: 1,
            message: "missing-adverse-baseline-or-cost: adverse_and_cost requires non-empty adverse_baseline, worst_case_or_failure_boundary, and non-negative gpu_seconds or billed_tokens".into(),
            excerpt: String::new(),
        });
    }

    // RL05: provenance anchor
    check_rl05_provenance(content, &mut diags);

    // RL06: layered_actions (missing or non-array is an absence-as-pass error)
    let Some(actions) = obj.get("layered_actions").and_then(Value::as_array) else {
        diags.push(LintDiagnostic {
            rule_id: "RL06".into(),
            severity: Severity::Error,
            line: 1,
            message: "unlayered-or-unescalated-sedimentation: missing or non-array layered_actions"
                .into(),
            excerpt: String::new(),
        });
        check_rl07_relative_time(&text, &mut diags);
        return build_report("retro", diags);
    };
    {
        for (i, item) in actions.iter().enumerate() {
            let Some(a) = item.as_object() else {
                diags.push(LintDiagnostic {
                    rule_id: "RL06".into(),
                    severity: Severity::Error,
                    line: i + 1,
                    message: format!(
                        "unlayered-or-unescalated-sedimentation: action[{i}] must be an object"
                    ),
                    excerpt: String::new(),
                });
                continue;
            };
            let layer = a.get("layer").and_then(Value::as_str).unwrap_or("").trim();
            let owner = a
                .get("target_owner")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let ev_len = a
                .get("evidence_ids")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .count()
                })
                .unwrap_or(0);
            let rec = a
                .get("recurrence_campaigns")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let why = a
                .get("why_not_higher_layer")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if !VALID_RETRO_LAYERS.contains(&layer) || owner.is_empty() || ev_len == 0 {
                diags.push(LintDiagnostic {
                    rule_id: "RL06".into(),
                    severity: Severity::Error,
                    line: i + 1,
                    message: format!(
                        "unlayered-or-unescalated-sedimentation: action[{i}] requires layer in {:?} (got '{layer}'), non-empty target_owner, and non-empty evidence_ids",
                        VALID_RETRO_LAYERS
                    ),
                    excerpt: excerpt_of(owner),
                });
            } else if rec >= 2 && layer == "prose" && why.chars().count() < 15 {
                diags.push(LintDiagnostic {
                    rule_id: "RL06".into(),
                    severity: Severity::Error,
                    line: i + 1,
                    message: format!(
                        "unlayered-or-unescalated-sedimentation: recurring action[{i}] (campaigns={rec}) stays at 'prose' without >=15-char why_not_higher_layer"
                    ),
                    excerpt: excerpt_of(why),
                });
            }
        }
    }

    // RL07: unanchored relative time (warning)
    check_rl07_relative_time(&text, &mut diags);

    build_report("retro", diags)
}

fn check_rl07_relative_time(content: &str, diags: &mut Vec<LintDiagnostic>) {
    let masked = mask_non_assertive_spans(content);
    let re_rel_time = static_re!(r"(?i)(?:\b(?:today|currently|recently)\b|今天|目前|刚才|最近)");
    let re_recent_exempt = static_re!(r"(?i)(?:recent\s+\d+|最近\s*\d+|最近邻)");
    for (idx, line) in masked.lines().enumerate() {
        let stripped = re_recent_exempt.replace_all(line, "");
        if re_rel_time.is_match(&stripped) {
            diags.push(LintDiagnostic {
                rule_id: "RL07".into(),
                severity: Severity::Warning,
                line: idx + 1,
                message: "unanchored-relative-time: prefer explicit YYYY-MM-DD date".into(),
                excerpt: excerpt_of(line),
            });
        }
    }
}

fn check_rl01_secrets_and_downgrade(content: &str, diags: &mut Vec<LintDiagnostic>) {
    let sec_rules = secret_rules();
    let re_downgrade = static_re!(super::SECURITY_DOWNGRADE_PATTERN);
    for (idx, line) in content.lines().enumerate() {
        let lineno = idx + 1;
        for (rule_name, re) in sec_rules {
            if re.is_match(line) {
                diags.push(LintDiagnostic {
                    rule_id: "RL01".into(),
                    severity: Severity::Error,
                    line: lineno,
                    message: format!(
                        "secret-or-security-downgrade: secret leak matched {rule_name}"
                    ),
                    excerpt: "[REDACTED]".into(),
                });
            }
        }
        if re_downgrade.is_match(line) {
            diags.push(LintDiagnostic {
                rule_id: "RL01".into(),
                severity: Severity::Error,
                line: lineno,
                message: "secret-or-security-downgrade: report weakens verification or tolerance"
                    .into(),
                excerpt: excerpt_of(line),
            });
        }
    }
}

fn check_rl03_anti_optimism(raw_text: &str, is_dev_only: bool, diags: &mut Vec<LintDiagnostic>) {
    let masked = mask_non_assertive_spans(raw_text);
    let raw_lines: Vec<&str> = raw_text.lines().collect();
    let re_hype = static_re!(
        r"(全面双杀|重挫|彻底消除|完全消除|完美适配|无懈可击|一举反超|全部攻克|碾压|秒杀|反超开环)"
    );
    let re_premature_venue =
        static_re!(r"(NeurIPS|ICML|ICLR)[^\n]{0,30}(就绪|可投|主轴|理论支撑|投稿)");
    let re_premature_neg = static_re!(r"(不投|尚不足|待.*评估|无法支撑)");
    let re_zero_gap = static_re!(
        r"(?i)(?:Replay\s*Gap\s*[=:：≈]\s*\+?0(?:\.0+)?\s*pp|零\s*Replay\s*Gap|\+0\.000\s*pp)"
    );
    let re_sim_qual = static_re!(
        r"(?i)(?:构造|仿真|合成|理想|自检|近似|按设计|simulation_only|by[- ]construction)"
    );

    for (idx, line) in masked.lines().enumerate() {
        let lineno = idx + 1;
        if let Some(m) = re_hype.find(line) {
            diags.push(LintDiagnostic {
                rule_id: "RL03".into(),
                severity: Severity::Error,
                line: lineno,
                message: format!(
                    "anti-optimism-hype-or-overclaim: promotional term '{}' detected",
                    m.as_str()
                ),
                excerpt: excerpt_of(line),
            });
        }
        if is_dev_only && re_premature_venue.is_match(line) && !re_premature_neg.is_match(line) {
            diags.push(LintDiagnostic {
                rule_id: "RL03".into(),
                severity: Severity::Error,
                line: lineno,
                message: "anti-optimism-hype-or-overclaim: premature top-venue readiness claim under offline/sim-only boundary".into(),
                excerpt: excerpt_of(line),
            });
        }
        if re_zero_gap.is_match(line) {
            let win = paragraph_window(&raw_lines, idx, 2);
            if !re_sim_qual.is_match(&win) {
                diags.push(LintDiagnostic {
                    rule_id: "RL03".into(),
                    severity: Severity::Error,
                    line: lineno,
                    message: "anti-optimism-hype-or-overclaim: zero Replay Gap requires simulation/by-construction qualifier in the same paragraph".into(),
                    excerpt: excerpt_of(line),
                });
            }
        }
    }
}

fn check_rl05_provenance(raw_text: &str, diags: &mut Vec<LintDiagnostic>) {
    let re_prov = static_re!(
        r"(?:\bsub-[A-Za-z0-9_-]+|\bep-[A-Za-z0-9_-]+|\bf\d{2,}\b|\b[0-9a-f]{7,40}\b|\.(?:db|json|jsonl|py|go|rs)\b)"
    );
    if !re_prov.is_match(raw_text) {
        diags.push(LintDiagnostic {
            rule_id: "RL05".into(),
            severity: Severity::Error,
            line: 1,
            message: "missing-provenance-anchor: report must cite at least one submission/episode ID, friction ID, git SHA, or artifact path".into(),
            excerpt: String::new(),
        });
    }
}

fn check_rl06_markdown_tables(raw_text: &str, diags: &mut Vec<LintDiagnostic>) {
    let lines: Vec<&str> = raw_text.lines().collect();
    let mut i = 0usize;
    while i + 2 < lines.len() {
        let hdr = lines[i].trim();
        let sep = lines[i + 1].trim();
        if hdr.starts_with('|') && sep.starts_with('|') && sep.contains("---") {
            let cols: Vec<String> = hdr
                .trim_matches('|')
                .split('|')
                .map(|c| c.trim().to_ascii_lowercase())
                .collect();
            let layer_col = cols
                .iter()
                .position(|c| c == "layer" || c == "层级" || c == "沉淀层" || c.contains("layer"));
            let owner_col = cols.iter().position(|c| {
                c == "owner" || c == "归属" || c.contains("owner") || c.contains("target")
            });
            let ev_col = cols
                .iter()
                .position(|c| c == "evidence" || c == "证据" || c.contains("evidence"));
            let rec_col = cols.iter().position(|c| {
                c.contains("campaign") || c.contains("recurrence") || c.contains("复发")
            });

            if let Some(li) = layer_col {
                let mut r = i + 2;
                while r < lines.len() && lines[r].trim().starts_with('|') {
                    let row_raw = lines[r].trim();
                    let cells: Vec<&str> = row_raw
                        .trim_matches('|')
                        .split('|')
                        .map(|c| c.trim())
                        .collect();
                    let layer_val = cells
                        .get(li)
                        .copied()
                        .unwrap_or("")
                        .trim_matches('`')
                        .trim()
                        .to_ascii_lowercase();
                    if !VALID_RETRO_LAYERS.contains(&layer_val.as_str()) {
                        diags.push(LintDiagnostic {
                            rule_id: "RL06".into(),
                            severity: Severity::Error,
                            line: r + 1,
                            message: format!(
                                "unlayered-or-unescalated-sedimentation: invalid layer '{}' (expected one of {:?})",
                                layer_val, VALID_RETRO_LAYERS
                            ),
                            excerpt: excerpt_of(row_raw),
                        });
                    }
                    if let Some(oi) = owner_col {
                        let owner_val = cells.get(oi).copied().unwrap_or("").trim();
                        if owner_val.is_empty() || owner_val == "-" || owner_val == "—" {
                            diags.push(LintDiagnostic {
                                rule_id: "RL06".into(),
                                severity: Severity::Error,
                                line: r + 1,
                                message: "unlayered-or-unescalated-sedimentation: missing Owner/归属 cell".into(),
                                excerpt: excerpt_of(row_raw),
                            });
                        }
                    }
                    if let Some(ei) = ev_col {
                        let ev_val = cells.get(ei).copied().unwrap_or("").trim();
                        if ev_val.is_empty() || ev_val == "-" || ev_val == "—" {
                            diags.push(LintDiagnostic {
                                rule_id: "RL06".into(),
                                severity: Severity::Error,
                                line: r + 1,
                                message: "unlayered-or-unescalated-sedimentation: missing Evidence/证据 cell".into(),
                                excerpt: excerpt_of(row_raw),
                            });
                        }
                    }
                    if layer_val == "prose" {
                        let row_low = row_raw.to_ascii_lowercase();
                        let recurring = row_low.contains("recurrence>=2")
                            || row_low.contains("campaigns>=2")
                            || rec_col
                                .and_then(|ci| cells.get(ci))
                                .and_then(|v| v.trim_matches('`').parse::<u64>().ok())
                                .map(|n| n >= 2)
                                .unwrap_or(false);
                        let has_why = row_low.contains("why_not_higher")
                            || row_low.contains("boundary:")
                            || row_raw.contains("边界:")
                            || row_raw.contains("边界：");
                        if recurring && !has_why {
                            diags.push(LintDiagnostic {
                                rule_id: "RL06".into(),
                                severity: Severity::Error,
                                line: r + 1,
                                message: "unlayered-or-unescalated-sedimentation: recurring prose item lacks why_not_higher/boundary rationale".into(),
                                excerpt: excerpt_of(row_raw),
                            });
                        }
                    }
                    r += 1;
                }
                i = r;
                continue;
            }
        }
        i += 1;
    }
}

pub fn lint_retro_artifact(content: &str, _cfg: &RetroLintConfig) -> LintReport {
    let trimmed = content.trim_start();
    if trimmed.starts_with('{') {
        if let Ok(val) = serde_json::from_str::<Value>(content) {
            return lint_retro_json(content, &val);
        }
    }

    let mut diags = Vec::new();
    check_rl01_secrets_and_downgrade(content, &mut diags);

    // RL02: evidence boundary
    let re_boundary = static_re!(
        r"(?i)(?:边界声明|实证边界|证据边界|Evidence\s+Boundary|已验证|离线反事实|\bVerified\b)"
    );
    if !re_boundary.is_match(content) {
        diags.push(LintDiagnostic {
            rule_id: "RL02".into(),
            severity: Severity::Error,
            line: 1,
            message: "missing-evidence-boundary: report must state evidence boundary (边界声明/实证边界/已验证/离线反事实)".into(),
            excerpt: String::new(),
        });
    }

    // RL03: anti-optimism
    let re_dev_only = static_re!(
        r"(?i)(?:只读.*开发|未跑新?真机|纯\s*CPU.*仿真|simulation_only|offline_counterfactual)"
    );
    let is_dev_only = re_dev_only.is_match(content) && !content.contains("真机实证");
    check_rl03_anti_optimism(content, is_dev_only, &mut diags);

    // RL04: adverse baseline & cost when claiming speedup/gain percentages
    let re_claim = static_re!(r"(?:\b\d+\.\d+x\b|[+-]\d+(?:\.\d+)?%)");
    let re_adverse = static_re!(
        r"(?i)(?:不利|失灵|翻车|负结果|退化|最差|遗憾|误杀|漏杀|Regret|worst|adverse|fallback|NOT_CONFIRMED|baseline|torch\.compile|\bB0\b)"
    );
    let re_cost = static_re!(r"(?i)(?:GPU|墙钟|耗时|延迟|Token|token|\bms\b|\bs\b|\bus\b|秒)");
    if re_claim.is_match(content) {
        if !re_adverse.is_match(content) {
            diags.push(LintDiagnostic {
                rule_id: "RL04".into(),
                severity: Severity::Error,
                line: 1,
                message: "missing-adverse-baseline-or-cost: speedup/gain claims must disclose an adverse baseline, worst case, or failure boundary".into(),
                excerpt: String::new(),
            });
        }
        if !re_cost.is_match(content) {
            diags.push(LintDiagnostic {
                rule_id: "RL04".into(),
                severity: Severity::Error,
                line: 1,
                message: "missing-adverse-baseline-or-cost: speedup/gain claims must include cost metrics (GPU seconds, wall time, latency, or tokens)".into(),
                excerpt: String::new(),
            });
        }
    }

    // RL05: provenance
    check_rl05_provenance(content, &mut diags);

    // RL06: layered action tables
    check_rl06_markdown_tables(content, &mut diags);

    // RL07: unanchored relative time (warning)
    check_rl07_relative_time(content, &mut diags);

    build_report("retro", diags)
}
