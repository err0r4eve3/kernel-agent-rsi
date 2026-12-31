use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

use super::{build_report, excerpt_of, secret_rules, LintDiagnostic, LintReport, Severity};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbLintConfig {
    #[serde(default = "default_kb_max_bytes")]
    pub max_bytes: usize,
    #[serde(default = "default_true")]
    pub require_boundary: bool,
    #[serde(default = "default_true")]
    pub strict_distilled_arch: bool,
}

fn default_kb_max_bytes() -> usize {
    12288
}

fn default_true() -> bool {
    true
}

impl Default for KbLintConfig {
    fn default() -> Self {
        Self {
            max_bytes: default_kb_max_bytes(),
            require_boundary: true,
            strict_distilled_arch: true,
        }
    }
}

const VALID_CARD_TYPES: &[&str] = &["technique-card", "anti-strategy", "symptom-card", "doc"];
const VALID_STATUSES: &[&str] = &[
    "measured",
    "measured_single",
    "reference",
    "validated",
    "reference_only_needs_revalidation",
    "stale_pending_probe_reverify",
    "deprecated",
];
const BANNED_ARCH_TAGS: &[&str] = &["generic", "unknown", "any", "all"];
const NON_PORTABLE_PHRASES: &[&str] = &[
    "on this operator",
    "for this kernel",
    "on this task",
    "in this benchmark",
];
const KNOWN_BENCHMARK_IDS: &[&str] = &[
    "fused_qkv_rope",
    "moe_topk_gating_softmax",
    "silu_and_mul",
    "fused_add_rms_norm",
    "causal_conv1d",
    "mla_decode_attention",
    "muse_swa_qknorm_gated_decode",
    "dit_adaln_softcap_gate_residual",
    "ds_fp8_block_scale_moe_h7168",
];

struct ParsedKbCard {
    is_json: bool,
    id: String,
    title: String,
    card_type: String,
    status: String,
    arch: Vec<String>,
    portable_scope: String,
    dsl_or_backend: Vec<String>,
    when_narrow: String,
    when_broad: String,
    boundary: String,
    when_guard: String,
    boundary_guard: String,
    cost_veto: String,
    mechanism: String,
    has_provenance: bool,
    is_distilled: bool,
    is_curated: bool,
    superseded_by: String,
}

fn parse_md_list(raw: &str) -> Vec<String> {
    raw.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(|s| s.trim().trim_matches('"').trim_matches('\'').to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse_md_kb(content: &str) -> ParsedKbCard {
    let mut fields = BTreeMap::<String, String>::new();
    let lines: Vec<&str> = content.lines().collect();
    if lines.first().map(|l| l.trim()) == Some("---") {
        let mut end = None;
        for (i, line) in lines.iter().enumerate().skip(1) {
            if line.trim() == "---" {
                end = Some(i);
                break;
            }
        }
        if let Some(end_idx) = end {
            let mut in_sources = false;
            let mut sources_found = false;
            for line in &lines[1..end_idx] {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                if in_sources {
                    if let Some(item) = trimmed.strip_prefix("- ") {
                        if !item.trim().is_empty() {
                            sources_found = true;
                        }
                        continue;
                    }
                    in_sources = false;
                }
                if let Some((k, v)) = trimmed.split_once(':') {
                    let key = k.trim().to_ascii_lowercase();
                    let val = super::guard_lint::unquote_outer(v).to_string();
                    if key == "sources" {
                        if val.is_empty() {
                            in_sources = true;
                        } else if !parse_md_list(&val).is_empty() {
                            sources_found = true;
                        }
                    }
                    fields.insert(key, val);
                }
            }
            if sources_found {
                fields.insert("_has_sources".into(), "true".into());
            }
        }
    }

    let id = fields.get("id").cloned().unwrap_or_default();
    let title = fields
        .get("title")
        .or_else(|| fields.get("summary"))
        .cloned()
        .unwrap_or_default();
    let card_type = fields
        .get("card_type")
        .or_else(|| fields.get("type"))
        .cloned()
        .unwrap_or_default();
    let status = fields.get("status").cloned().unwrap_or_default();
    let arch = fields
        .get("arch")
        .map(|s| parse_md_list(s))
        .unwrap_or_default();
    let portable_scope = fields.get("portable_scope").cloned().unwrap_or_default();
    let mut dsl_or_backend = Vec::new();
    if let Some(b) = fields.get("backend") {
        if !b.is_empty() {
            dsl_or_backend.push(b.clone());
        }
    }
    if let Some(d) = fields.get("dsl") {
        dsl_or_backend.extend(parse_md_list(d));
    }
    let when_narrow = fields.get("when_narrow").cloned().unwrap_or_default();
    let when_broad = fields.get("when_broad").cloned().unwrap_or_default();
    let boundary = fields.get("boundary").cloned().unwrap_or_default();
    let when_guard = fields.get("when_guard").cloned().unwrap_or_default();
    let boundary_guard = fields.get("boundary_guard").cloned().unwrap_or_default();
    let cost_veto = fields.get("cost_veto").cloned().unwrap_or_default();
    let verified_ok = fields
        .get("verified")
        .map(|v| static_re!(r"^\d{4}-\d{2}-\d{2}$").is_match(v))
        .unwrap_or(false);
    let has_sources = fields
        .get("_has_sources")
        .map(|s| s == "true")
        .unwrap_or(false);
    let is_distilled = id.starts_with("distilled::")
        || fields
            .get("episode_id")
            .map(|s| !s.is_empty())
            .unwrap_or(false);
    let is_curated = fields
        .get("curated")
        .map(|v| v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let superseded_by = fields.get("superseded_by").cloned().unwrap_or_default();

    ParsedKbCard {
        is_json: false,
        id,
        title,
        card_type,
        status,
        arch,
        portable_scope,
        dsl_or_backend,
        when_narrow,
        when_broad,
        boundary,
        when_guard,
        boundary_guard,
        cost_veto,
        mechanism: String::new(),
        has_provenance: verified_ok || has_sources,
        is_distilled,
        is_curated,
        superseded_by,
    }
}

fn str_field(obj: &serde_json::Map<String, Value>, key: &str) -> String {
    obj.get(key)
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

fn str_array_field(obj: &serde_json::Map<String, Value>, key: &str) -> Vec<String> {
    obj.get(key)
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

fn parse_json_kb(val: &Value) -> Option<ParsedKbCard> {
    let obj = val.as_object()?;
    let id = {
        let w = str_field(obj, "wiki_id");
        if !w.is_empty() {
            w
        } else {
            str_field(obj, "id")
        }
    };
    let title = {
        let s = str_field(obj, "index_summary");
        if !s.is_empty() {
            s
        } else {
            let t = str_field(obj, "title");
            if !t.is_empty() {
                t
            } else {
                str_field(obj, "summary")
            }
        }
    };
    let card_type = {
        let t = str_field(obj, "type");
        if !t.is_empty() {
            t
        } else {
            str_field(obj, "card_type")
        }
    };
    let status = str_field(obj, "status");
    let applies = obj.get("applies_to").and_then(Value::as_object);
    let arch = applies
        .map(|a| str_array_field(a, "arch"))
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| str_array_field(obj, "arch"));
    let portable_scope = applies
        .map(|a| str_field(a, "portable_scope"))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| str_field(obj, "portable_scope"));
    let mut dsl_or_backend = applies
        .map(|a| str_array_field(a, "dsl"))
        .unwrap_or_default();
    if dsl_or_backend.is_empty() {
        dsl_or_backend = str_array_field(obj, "dsl");
    }
    let backend = str_field(obj, "backend");
    if !backend.is_empty() {
        dsl_or_backend.push(backend);
    }

    let wc = obj.get("when_conditions").and_then(Value::as_object);
    let when_narrow = wc
        .map(|w| str_field(w, "when_narrow"))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| str_field(obj, "when_narrow"));
    let when_broad = wc
        .map(|w| str_field(w, "when_broad"))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| str_field(obj, "when_broad"));
    let boundary = super::guard_lint::wc_or_root_str(wc, obj, "boundary");
    let when_guard = super::guard_lint::wc_or_root_str(wc, obj, "when_guard");
    let boundary_guard = super::guard_lint::wc_or_root_str(wc, obj, "boundary_guard");
    let cost_veto = wc
        .map(|w| str_field(w, "cost_veto"))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| str_field(obj, "cost_veto"));

    let payload = obj.get("payload").and_then(Value::as_object);
    let mechanism = payload
        .map(|p| str_field(p, "mechanism"))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| str_field(obj, "mechanism"));

    let prov = obj.get("provenance").and_then(Value::as_object);
    let has_prov_anchor = prov
        .map(|p| {
            !str_field(p, "source_ref").is_empty()
                || !str_field(p, "episode_id").is_empty()
                || !str_field(p, "verified").is_empty()
                || !str_field(p, "distilled_at").is_empty()
        })
        .unwrap_or(false);
    let is_curated = obj
        .get("curated")
        .and_then(Value::as_bool)
        .unwrap_or_else(|| {
            prov.and_then(|p| p.get("curated"))
                .and_then(Value::as_bool)
                .unwrap_or(false)
        });
    let has_ep_id = prov
        .map(|p| !str_field(p, "episode_id").is_empty())
        .unwrap_or(false);
    let is_distilled = id.starts_with("distilled::") || has_ep_id;
    let superseded_by = str_field(obj, "superseded_by");

    Some(ParsedKbCard {
        is_json: true,
        id,
        title,
        card_type,
        status,
        arch,
        portable_scope,
        dsl_or_backend,
        when_narrow,
        when_broad,
        boundary,
        when_guard,
        boundary_guard,
        cost_veto,
        mechanism,
        has_provenance: has_prov_anchor,
        is_distilled,
        is_curated,
        superseded_by,
    })
}

pub fn lint_kb_card(content: &str, cfg: &KbLintConfig) -> LintReport {
    let mut diags = Vec::new();
    let trimmed = content.trim_start();
    let parsed = if trimmed.starts_with('{') {
        match serde_json::from_str::<Value>(content) {
            Ok(v) => match parse_json_kb(&v) {
                Some(c) => c,
                None => {
                    diags.push(LintDiagnostic {
                        rule_id: "KL01".into(),
                        severity: Severity::Error,
                        line: 1,
                        message: "missing-identity-or-taxonomy: JSON KB card must be an object"
                            .into(),
                        excerpt: excerpt_of(trimmed),
                    });
                    return build_report("kb", diags);
                }
            },
            Err(e) => {
                diags.push(LintDiagnostic {
                    rule_id: "KL01".into(),
                    severity: Severity::Error,
                    line: 1,
                    message: format!("missing-identity-or-taxonomy: invalid JSON: {e}"),
                    excerpt: excerpt_of(trimmed),
                });
                return build_report("kb", diags);
            }
        }
    } else {
        parse_md_kb(content)
    };

    // KL01: identity, card_type, status
    let type_low = parsed.card_type.trim().to_ascii_lowercase();
    let status_low = parsed.status.trim().to_ascii_lowercase();
    if parsed.id.trim().is_empty()
        || parsed.title.trim().is_empty()
        || !VALID_CARD_TYPES.contains(&type_low.as_str())
        || !VALID_STATUSES.contains(&status_low.as_str())
    {
        diags.push(LintDiagnostic {
            rule_id: "KL01".into(),
            severity: Severity::Error,
            line: 1,
            message: format!(
                "missing-identity-or-taxonomy: require non-empty id/title, card_type in {:?} (got '{}'), status in {:?} (got '{}')",
                VALID_CARD_TYPES, parsed.card_type, VALID_STATUSES, parsed.status
            ),
            excerpt: excerpt_of(&parsed.id),
        });
    }

    let is_doc = type_low == "doc";

    // KL02: arch-scope-isolation
    for a in &parsed.arch {
        let al = a.trim().to_ascii_lowercase();
        if BANNED_ARCH_TAGS.contains(&al.as_str()) {
            diags.push(LintDiagnostic {
                rule_id: "KL02".into(),
                severity: Severity::Error,
                line: 1,
                message: format!("arch-scope-isolation: banned pseudo-arch tag '{a}'"),
                excerpt: a.clone(),
            });
        }
    }
    if !is_doc {
        let has_arch = !parsed.arch.is_empty();
        let is_portable = parsed.portable_scope.eq_ignore_ascii_case("dsl_portable");
        let has_dsl = parsed.dsl_or_backend.iter().any(|d| !d.trim().is_empty());
        if !(has_arch || is_portable && has_dsl) {
            diags.push(LintDiagnostic {
                rule_id: "KL02".into(),
                severity: Severity::Error,
                line: 1,
                message: "arch-scope-isolation: non-doc card requires non-empty arch or explicit portable_scope='dsl_portable' with dsl/backend".into(),
                excerpt: excerpt_of(&parsed.id),
            });
        }
        if cfg.strict_distilled_arch
            && parsed.is_distilled
            && !parsed.is_curated
            && (!has_arch || is_portable)
        {
            diags.push(LintDiagnostic {
                rule_id: "KL02".into(),
                severity: Severity::Error,
                line: 1,
                message: "arch-scope-isolation: distilled single-run card must lock non-empty arch and must not declare dsl_portable".into(),
                excerpt: excerpt_of(&parsed.id),
            });
        }
    }

    // KL03: missing-or-invalid-boundary
    if cfg.require_boundary && !is_doc {
        let eff_bnd = if !parsed.boundary.trim().is_empty() {
            parsed.boundary.trim()
        } else {
            parsed.cost_veto.trim()
        };
        let bnd_len = eff_bnd.chars().count();
        if bnd_len < 15 {
            diags.push(LintDiagnostic {
                rule_id: "KL03".into(),
                severity: Severity::Error,
                line: 1,
                message: "missing-or-invalid-boundary: non-doc card requires boundary or cost_veto (>= 15 chars)".into(),
                excerpt: excerpt_of(eff_bnd),
            });
        } else if (!parsed.when_narrow.trim().is_empty()
            && eff_bnd.eq_ignore_ascii_case(parsed.when_narrow.trim()))
            || (!parsed.when_broad.trim().is_empty()
                && eff_bnd.eq_ignore_ascii_case(parsed.when_broad.trim()))
        {
            diags.push(LintDiagnostic {
                rule_id: "KL03".into(),
                severity: Severity::Error,
                line: 1,
                message: "missing-or-invalid-boundary: boundary must state counter-conditions instead of copying when_narrow/when_broad".into(),
                excerpt: excerpt_of(eff_bnd),
            });
        } else {
            let bnd_low = eff_bnd.to_ascii_lowercase();
            let narrow_low = parsed.when_narrow.to_ascii_lowercase();
            for phrase in NON_PORTABLE_PHRASES {
                if bnd_low.contains(phrase) || narrow_low.contains(phrase) {
                    diags.push(LintDiagnostic {
                        rule_id: "KL03".into(),
                        severity: Severity::Error,
                        line: 1,
                        message: format!(
                            "missing-or-invalid-boundary: non-portable condition phrase '{phrase}'"
                        ),
                        excerpt: excerpt_of(eff_bnd),
                    });
                    break;
                }
            }
        }
    }

    // KL04: vacuous-or-short-mechanism (JSON non-doc cards)
    if parsed.is_json && !is_doc {
        let mech = parsed.mechanism.trim();
        let min_len = if type_low == "anti-strategy" { 40 } else { 25 };
        if mech.chars().count() < min_len {
            diags.push(LintDiagnostic {
                rule_id: "KL04".into(),
                severity: Severity::Error,
                line: 1,
                message: format!(
                    "vacuous-or-short-mechanism: mechanism has {} chars (< {min_len})",
                    mech.chars().count()
                ),
                excerpt: excerpt_of(mech),
            });
        } else if type_low == "anti-strategy" {
            let re_causal = static_re!(
                r"(?i)(?:vgpr|reg|lds|smem|shared|warp|wave|barrier|sync|coalesc|bank|spill|scratch|occupancy|cache|l2|dram|hbm|bandwidth|tl\.|ptx|amdgcn|mma|wmma|compiler|toolchain|overflow|limit|fault|bug|regression|divergen|atomic|ulp|nan|inf|stride|align|launch|dispatch|split|starv)"
            );
            if !re_causal.is_match(mech) {
                diags.push(LintDiagnostic {
                    rule_id: "KL04".into(),
                    severity: Severity::Error,
                    line: 1,
                    message: "vacuous-or-short-mechanism: anti-strategy mechanism lacks hardware/compiler causal root".into(),
                    excerpt: excerpt_of(mech),
                });
            }
        }
    }

    // KL05: secret-or-security-downgrade
    let sec_rules = secret_rules();
    let re_downgrade = static_re!(super::SECURITY_DOWNGRADE_PATTERN);
    for (idx, line) in content.lines().enumerate() {
        let lineno = idx + 1;
        for (rule_name, re) in sec_rules {
            if re.is_match(line) {
                diags.push(LintDiagnostic {
                    rule_id: "KL05".into(),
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
                rule_id: "KL05".into(),
                severity: Severity::Error,
                line: lineno,
                message: "secret-or-security-downgrade: content weakens verification or tolerance"
                    .into(),
                excerpt: excerpt_of(line),
            });
        }
    }

    // KL06: missing-provenance-or-supersede
    if !parsed.has_provenance {
        diags.push(LintDiagnostic {
            rule_id: "KL06".into(),
            severity: Severity::Error,
            line: 1,
            message: "missing-provenance-or-supersede: card lacks provenance anchor (provenance.source_ref/episode_id or frontmatter verified/sources)".into(),
            excerpt: excerpt_of(&parsed.id),
        });
    }
    if status_low == "deprecated" && parsed.superseded_by.trim().is_empty() {
        diags.push(LintDiagnostic {
            rule_id: "KL06".into(),
            severity: Severity::Error,
            line: 1,
            message:
                "missing-provenance-or-supersede: deprecated card requires non-empty superseded_by"
                    .into(),
            excerpt: excerpt_of(&parsed.id),
        });
    }

    // KL07: card-budget-exceeded
    if cfg.max_bytes > 0 && content.len() > cfg.max_bytes {
        diags.push(LintDiagnostic {
            rule_id: "KL07".into(),
            severity: Severity::Error,
            line: 1,
            message: format!(
                "card-budget-exceeded: {} bytes > {}",
                content.len(),
                cfg.max_bytes
            ),
            excerpt: excerpt_of(&parsed.id),
        });
    }

    // KL08: hardcoded-benchmark-id (warning)
    if !is_doc {
        let cond_low = format!("{} {}", parsed.when_narrow, parsed.when_broad).to_ascii_lowercase();
        for bid in KNOWN_BENCHMARK_IDS {
            if cond_low.contains(bid) {
                diags.push(LintDiagnostic {
                    rule_id: "KL08".into(),
                    severity: Severity::Warning,
                    line: 1,
                    message: format!("hardcoded-benchmark-id: condition references '{bid}'; generalize to operator family and physical condition"),
                    excerpt: (*bid).into(),
                });
                break;
            }
        }
    }

    // KL09: formal-guard-syntax-or-vacuity
    super::guard_lint::check_guard_lint(
        "KL09",
        &parsed.when_guard,
        &parsed.boundary_guard,
        &mut diags,
    );

    build_report("kb", diags)
}
