//! Quantifier-free finite-domain and integer-interval guard logic (`karsi-guard/v1`).

mod parser;
mod solver;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use parser::parse_guard_expr;
use solver::{
    closed_symbolic_universe, int_var_bounds, is_int_var, nnf_to_dnf, solve_cube, solve_dnf,
    solve_dnf_with_atoms, state_to_atoms, to_nnf, Atom, Cube, Expr, IntOp,
};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuardState {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub ints: BTreeMap<String, i64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub strs: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GuardEvalRequest {
    #[serde(default)]
    pub when_guard: String,
    #[serde(default)]
    pub boundary_guard: String,
    #[serde(default)]
    pub state: GuardState,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuardEvalResult {
    pub disposition: String,
    #[serde(default, skip_serializing_if = "is_false")]
    pub vacuous: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub witness: Option<GuardState>,
}

fn is_false(b: &bool) -> bool {
    !*b
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GuardedActionItem {
    pub id: String,
    #[serde(default)]
    pub when_guard: String,
    #[serde(default)]
    pub boundary_guard: String,
    #[serde(default)]
    pub action_key: String,
    #[serde(default)]
    pub polarity: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuardConflict {
    pub left_id: String,
    pub right_id: String,
    pub action_key: String,
    pub witness: GuardState,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuardConflictReport {
    pub passed: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vacuous_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parse_errors: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conflicts: Vec<GuardConflict>,
}

#[derive(Debug, Clone)]
pub struct GuardValidation {
    pub satisfiable: bool,
    pub witness: Option<GuardState>,
}

pub(crate) fn validate_symbolic_value(var: &str, val: &str) -> Result<String, String> {
    let norm = val.trim().to_ascii_lowercase();
    if norm.is_empty() {
        return Err(format!("empty value for symbolic variable '{var}'"));
    }
    if let Some(univ) = closed_symbolic_universe(var) {
        if !univ.contains(&norm.as_str()) {
            return Err(format!(
                "unknown value '{norm}' for closed domain '{var}' (expected one of {univ:?})"
            ));
        }
    }
    Ok(norm)
}

fn effective_expr(when_guard: &str, boundary_guard: &str) -> Result<(Expr, Expr), String> {
    let when_expr = parse_guard_expr(when_guard, true)?;
    let bnd_expr = parse_guard_expr(boundary_guard, false)?;
    let eff = Expr::And(
        Box::new(when_expr.clone()),
        Box::new(Expr::Not(Box::new(bnd_expr))),
    );
    Ok((when_expr, eff))
}

pub fn validate_effective_guard(
    when_guard: &str,
    boundary_guard: &str,
) -> Result<GuardValidation, String> {
    let (_, eff) = effective_expr(when_guard, boundary_guard)?;
    let dnf = nnf_to_dnf(&to_nnf(&eff, false))?;
    let witness = solve_dnf(&dnf);
    Ok(GuardValidation {
        satisfiable: witness.is_some(),
        witness,
    })
}

pub fn eval_guard(req: &GuardEvalRequest) -> Result<GuardEvalResult, String> {
    let (when_expr, eff) = effective_expr(&req.when_guard, &req.boundary_guard)?;
    let eff_dnf = nnf_to_dnf(&to_nnf(&eff, false))?;
    if solve_dnf(&eff_dnf).is_none() {
        return Ok(GuardEvalResult {
            disposition: "refuted".into(),
            vacuous: true,
            witness: None,
        });
    }
    let state_atoms = state_to_atoms(&req.state)?;
    let sat_witness = solve_dnf_with_atoms(&eff_dnf, &state_atoms);
    if sat_witness.is_none() {
        return Ok(GuardEvalResult {
            disposition: "refuted".into(),
            vacuous: false,
            witness: None,
        });
    }
    let neg_when_dnf = nnf_to_dnf(&to_nnf(&when_expr, true))?;
    if solve_dnf(&neg_when_dnf).is_some() {
        let neg_eff_dnf = nnf_to_dnf(&to_nnf(&eff, true))?;
        if solve_dnf_with_atoms(&neg_eff_dnf, &state_atoms).is_none() {
            return Ok(GuardEvalResult {
                disposition: "entailed".into(),
                vacuous: false,
                witness: sat_witness,
            });
        }
    }
    Ok(GuardEvalResult {
        disposition: "consistent".into(),
        vacuous: false,
        witness: sat_witness,
    })
}

fn normalize_polarity(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "positive" | "pos" | "+1" | "recommend" | "technique-card" | "symptom-card" => {
            Some("positive")
        }
        "negative" | "neg" | "-1" | "forbid" | "anti-strategy" => Some("negative"),
        _ => None,
    }
}

pub fn check_guard_conflicts(items: &[GuardedActionItem]) -> Result<GuardConflictReport, String> {
    let mut rep = GuardConflictReport {
        passed: true,
        ..Default::default()
    };
    struct CompiledItem {
        id: String,
        action_key: String,
        polarity: Option<&'static str>,
        dnf: Vec<Cube>,
    }
    let mut compiled = Vec::with_capacity(items.len());
    for item in items {
        let id = item.id.trim().to_string();
        match effective_expr(&item.when_guard, &item.boundary_guard)
            .and_then(|(_, eff)| nnf_to_dnf(&to_nnf(&eff, false)))
        {
            Ok(dnf) => {
                if solve_dnf(&dnf).is_none() {
                    rep.passed = false;
                    rep.vacuous_ids.push(id.clone());
                }
                let pol = if item.polarity.trim().is_empty() {
                    None
                } else {
                    match normalize_polarity(&item.polarity) {
                        Some(p) => Some(p),
                        None => {
                            rep.passed = false;
                            rep.parse_errors.insert(
                                id.clone(),
                                format!("invalid polarity '{}'", item.polarity.trim()),
                            );
                            None
                        }
                    }
                };
                compiled.push(CompiledItem {
                    id,
                    action_key: item.action_key.trim().to_ascii_lowercase(),
                    polarity: pol,
                    dnf,
                });
            }
            Err(e) => {
                rep.passed = false;
                rep.parse_errors.insert(id, e);
            }
        }
    }
    for i in 0..compiled.len() {
        let a = &compiled[i];
        if a.action_key.is_empty() || a.polarity.is_none() || a.dnf.is_empty() {
            continue;
        }
        for b in compiled.iter().skip(i + 1) {
            if b.action_key != a.action_key || b.polarity.is_none() || b.polarity == a.polarity {
                continue;
            }
            let mut conflict_witness = None;
            'outer: for ca in &a.dnf {
                for cb in &b.dnf {
                    let mut atoms = Vec::with_capacity(ca.atoms.len() + cb.atoms.len());
                    atoms.extend(ca.atoms.iter().cloned());
                    atoms.extend(cb.atoms.iter().cloned());
                    if let Some(w) = solve_cube(&Cube { atoms }) {
                        conflict_witness = Some(w);
                        break 'outer;
                    }
                }
            }
            if let Some(witness) = conflict_witness {
                rep.passed = false;
                rep.conflicts.push(GuardConflict {
                    left_id: a.id.clone(),
                    right_id: b.id.clone(),
                    action_key: a.action_key.clone(),
                    witness,
                });
            }
        }
    }
    Ok(rep)
}

pub fn ipc_eval_guard(payload: Value) -> Result<Value, String> {
    let inp: GuardEvalRequest = serde_json::from_value(payload).map_err(|e| e.to_string())?;
    serde_json::to_value(eval_guard(&inp)?).map_err(|e| e.to_string())
}

pub fn ipc_check_guard_conflicts(payload: Value) -> Result<Value, String> {
    #[derive(Deserialize)]
    struct In {
        items: Vec<GuardedActionItem>,
    }
    let inp: In = serde_json::from_value(payload).map_err(|e| e.to_string())?;
    serde_json::to_value(check_guard_conflicts(&inp.items)?).map_err(|e| e.to_string())
}

pub fn selftest_predicate() -> bool {
    let mut s_attn = GuardState::default();
    s_attn.strs.insert("op_class".into(), "attention".into());
    s_attn.strs.insert("arch".into(), "gfx1100".into());
    s_attn.ints.insert("n_spills".into(), 2500);

    let Ok(r1) = eval_guard(&GuardEvalRequest {
        when_guard: "arch == 'gfx1100' && op_class == 'attention' && n_spills >= 256".into(),
        boundary_guard: "op_class == 'norm_elem'".into(),
        state: s_attn,
    }) else {
        return false;
    };
    if r1.disposition != "entailed" || r1.vacuous {
        return false;
    }

    let mut s_norm = GuardState::default();
    s_norm.strs.insert("op_class".into(), "norm_elem".into());
    let Ok(r2) = eval_guard(&GuardEvalRequest {
        when_guard: "op_class == 'attention' && n_spills >= 256".into(),
        boundary_guard: String::new(),
        state: s_norm,
    }) else {
        return false;
    };
    if r2.disposition != "refuted" {
        return false;
    }

    let Ok(conf) = check_guard_conflicts(&[
        GuardedActionItem {
            id: "a".into(),
            when_guard: "arch == 'gfx1100' && n_spills >= 128".into(),
            boundary_guard: String::new(),
            action_key: "loop_unroll".into(),
            polarity: "positive".into(),
        },
        GuardedActionItem {
            id: "b".into(),
            when_guard: "arch in ['gfx1100', 'sm_80'] && n_spills >= 512".into(),
            boundary_guard: String::new(),
            action_key: "loop_unroll".into(),
            polarity: "negative".into(),
        },
    ]) else {
        return false;
    };
    let _ = (is_int_var, int_var_bounds, Atom::negate, IntOp::negate);
    !conf.passed && conf.conflicts.len() == 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supervaluation_handles_tautology_partial_and_closed_domains() {
        let mut st = GuardState::default();
        st.strs.insert("op_class".into(), "attention".into());
        let res = eval_guard(&GuardEvalRequest {
            when_guard: "op_class == 'attention' && n_spills >= 256".into(),
            boundary_guard: String::new(),
            state: st.clone(),
        })
        .expect("eval ok");
        assert_eq!(res.disposition, "consistent");

        let taut = eval_guard(&GuardEvalRequest {
            when_guard: "n_spills >= 256 || n_spills < 256".into(),
            boundary_guard: String::new(),
            state: st,
        })
        .expect("taut ok");
        assert_eq!(taut.disposition, "consistent");

        let vac = validate_effective_guard(
            "backend != 'cuda' && backend != 'rocm' && backend != 'maca' && backend != 'cpu'",
            "",
        )
        .expect("closed domain parse");
        assert!(!vac.satisfiable);

        let neg_spill = validate_effective_guard("n_spills < 0", "").expect("neg spill parse");
        assert!(!neg_spill.satisfiable);
    }

    #[test]
    fn conflict_check_distinguishes_overlap_from_partitioned_boundaries() {
        let clean = check_guard_conflicts(&[
            GuardedActionItem {
                id: "cg-stream".into(),
                when_guard: "backend == 'rocm'".into(),
                boundary_guard: "op_class == 'conv_stencil'".into(),
                action_key: "cache_cg_read".into(),
                polarity: "positive".into(),
            },
            GuardedActionItem {
                id: "cg-conv-ban".into(),
                when_guard: "backend == 'rocm' && op_class == 'conv_stencil'".into(),
                boundary_guard: String::new(),
                action_key: "cache_cg_read".into(),
                polarity: "negative".into(),
            },
        ])
        .expect("clean partition");
        assert!(clean.passed, "expected no conflict: {clean:?}");

        let clash = check_guard_conflicts(&[
            GuardedActionItem {
                id: "cg-stream-unbounded".into(),
                when_guard: "backend == 'rocm'".into(),
                boundary_guard: String::new(),
                action_key: "cache_cg_read".into(),
                polarity: "positive".into(),
            },
            GuardedActionItem {
                id: "cg-conv-ban".into(),
                when_guard: "backend == 'rocm' && op_class == 'conv_stencil'".into(),
                boundary_guard: String::new(),
                action_key: "cache_cg_read".into(),
                polarity: "negative".into(),
            },
        ])
        .expect("clash check");
        assert!(!clash.passed);
        assert_eq!(clash.conflicts.len(), 1);
        assert_eq!(
            clash.conflicts[0]
                .witness
                .strs
                .get("op_class")
                .map(String::as_str),
            Some("conv_stencil")
        );
    }
}
