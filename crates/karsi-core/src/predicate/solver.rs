use std::collections::{BTreeMap, BTreeSet};

use super::{validate_symbolic_value, GuardState};

const MAX_DNF_CUBES: usize = 256;
const INT_DOM_MAX: i64 = 1_000_000_000_000;
const INT_DOM_MIN_SIGNED: i64 = -1_000_000_000_000;

pub(super) fn is_nonneg_int_var(name: &str) -> bool {
    matches!(
        name,
        "wave_width"
            | "n_spills"
            | "n_regs"
            | "lds_bytes"
            | "slower_streak"
            | "fail_streak"
            | "ablate_count"
    )
}

pub(super) fn is_int_var(name: &str) -> bool {
    is_nonneg_int_var(name) || name.starts_with("const.")
}

pub(super) fn int_var_bounds(name: &str) -> (i64, i64) {
    if is_nonneg_int_var(name) {
        (0, INT_DOM_MAX)
    } else {
        (INT_DOM_MIN_SIGNED, INT_DOM_MAX)
    }
}

pub(super) fn closed_symbolic_universe(name: &str) -> Option<&'static [&'static str]> {
    match name {
        "backend" => Some(&["cpu", "cuda", "maca", "rocm"]),
        "op_class" => Some(&[
            "attention",
            "conv_stencil",
            "gemm_moe",
            "norm_elem",
            "other",
            "quant",
            "routing_topk",
            "scan_recurrence",
        ]),
        "topo" => Some(&[
            "dynamic_loop",
            "other",
            "persistent",
            "single_cta",
            "split_kv",
            "static_unroll",
            "two_pass",
        ]),
        "bottleneck" => Some(&[
            "compute_mma",
            "launch_overhead",
            "lds_occupancy",
            "memory_bw",
            "none",
            "precision_fail",
            "register_spill",
        ]),
        "stride_regime" => Some(&[
            "contiguous",
            "inner_strided",
            "outer_strided",
            "ragged_paged",
        ]),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum IntOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl IntOp {
    pub(super) fn negate(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Lt => Self::Ge,
            Self::Le => Self::Gt,
            Self::Gt => Self::Le,
            Self::Ge => Self::Lt,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Atom {
    IntCmp {
        var: String,
        op: IntOp,
        val: i64,
    },
    IntIn {
        var: String,
        vals: BTreeSet<i64>,
        negated: bool,
    },
    SymIn {
        var: String,
        vals: BTreeSet<String>,
        negated: bool,
    },
}

impl Atom {
    pub(super) fn negate(&self) -> Self {
        match self {
            Self::IntCmp { var, op, val } => Self::IntCmp {
                var: var.clone(),
                op: op.negate(),
                val: *val,
            },
            Self::IntIn { var, vals, negated } => Self::IntIn {
                var: var.clone(),
                vals: vals.clone(),
                negated: !negated,
            },
            Self::SymIn { var, vals, negated } => Self::SymIn {
                var: var.clone(),
                vals: vals.clone(),
                negated: !negated,
            },
        }
    }
}

#[derive(Debug, Clone)]
pub(super) enum Expr {
    Bool(bool),
    Atom(Atom),
    Not(Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
}

#[derive(Debug, Clone, Default)]
pub(super) struct Cube {
    pub(super) atoms: Vec<Atom>,
}

struct IntDomain {
    lo: i64,
    hi: i64,
    allowed: Option<BTreeSet<i64>>,
    excluded: BTreeSet<i64>,
}

struct SymDomain {
    allowed: Option<BTreeSet<String>>,
    excluded: BTreeSet<String>,
}

pub(super) fn solve_cube(cube: &Cube) -> Option<GuardState> {
    let mut ints: BTreeMap<String, IntDomain> = BTreeMap::new();
    let mut syms: BTreeMap<String, SymDomain> = BTreeMap::new();

    for atom in &cube.atoms {
        match atom {
            Atom::IntCmp { var, op, val } => {
                let (lo0, hi0) = int_var_bounds(var);
                let dom = ints.entry(var.clone()).or_insert_with(|| IntDomain {
                    lo: lo0,
                    hi: hi0,
                    allowed: None,
                    excluded: BTreeSet::new(),
                });
                match op {
                    IntOp::Eq => {
                        dom.lo = dom.lo.max(*val);
                        dom.hi = dom.hi.min(*val);
                    }
                    IntOp::Ne => {
                        dom.excluded.insert(*val);
                    }
                    IntOp::Ge => dom.lo = dom.lo.max(*val),
                    IntOp::Gt => {
                        if *val == i64::MAX {
                            return None;
                        }
                        dom.lo = dom.lo.max(*val + 1);
                    }
                    IntOp::Le => dom.hi = dom.hi.min(*val),
                    IntOp::Lt => {
                        if *val == i64::MIN {
                            return None;
                        }
                        dom.hi = dom.hi.min(*val - 1);
                    }
                }
                if dom.lo > dom.hi {
                    return None;
                }
            }
            Atom::IntIn { var, vals, negated } => {
                let (lo0, hi0) = int_var_bounds(var);
                let dom = ints.entry(var.clone()).or_insert_with(|| IntDomain {
                    lo: lo0,
                    hi: hi0,
                    allowed: None,
                    excluded: BTreeSet::new(),
                });
                if *negated {
                    dom.excluded.extend(vals.iter().copied());
                } else if let Some(cur) = &mut dom.allowed {
                    cur.retain(|x| vals.contains(x));
                    if cur.is_empty() {
                        return None;
                    }
                } else {
                    dom.allowed = Some(vals.clone());
                }
            }
            Atom::SymIn { var, vals, negated } => {
                let dom = syms.entry(var.clone()).or_insert_with(|| SymDomain {
                    allowed: closed_symbolic_universe(var).map(|u| {
                        u.iter()
                            .map(|s| (*s).to_string())
                            .collect::<BTreeSet<String>>()
                    }),
                    excluded: BTreeSet::new(),
                });
                if *negated {
                    dom.excluded.extend(vals.iter().cloned());
                } else if let Some(cur) = &mut dom.allowed {
                    cur.retain(|x| vals.contains(x));
                    if cur.is_empty() {
                        return None;
                    }
                } else {
                    dom.allowed = Some(vals.clone());
                }
            }
        }
    }

    let mut witness = GuardState::default();
    for (var, dom) in ints {
        if let Some(allowed) = dom.allowed {
            let pick = allowed
                .into_iter()
                .find(|v| *v >= dom.lo && *v <= dom.hi && !dom.excluded.contains(v))?;
            witness.ints.insert(var, pick);
        } else {
            let mut cur = dom.lo;
            let mut found = None;
            while cur <= dom.hi {
                if !dom.excluded.contains(&cur) {
                    found = Some(cur);
                    break;
                }
                if cur == i64::MAX {
                    break;
                }
                cur += 1;
            }
            witness.ints.insert(var, found?);
        }
    }

    for (var, dom) in syms {
        if let Some(allowed) = dom.allowed {
            let pick = allowed.into_iter().find(|v| !dom.excluded.contains(v))?;
            witness.strs.insert(var, pick);
        } else {
            let mut idx = 0usize;
            let pick = loop {
                let cand = format!("v{idx}");
                if !dom.excluded.contains(&cand) {
                    break cand;
                }
                idx += 1;
            };
            witness.strs.insert(var, pick);
        }
    }
    Some(witness)
}

pub(super) fn to_nnf(expr: &Expr, neg: bool) -> Expr {
    match expr {
        Expr::Bool(b) => Expr::Bool(if neg { !*b } else { *b }),
        Expr::Atom(a) => Expr::Atom(if neg { a.negate() } else { a.clone() }),
        Expr::Not(inner) => to_nnf(inner, !neg),
        Expr::And(l, r) => {
            if neg {
                Expr::Or(Box::new(to_nnf(l, true)), Box::new(to_nnf(r, true)))
            } else {
                Expr::And(Box::new(to_nnf(l, false)), Box::new(to_nnf(r, false)))
            }
        }
        Expr::Or(l, r) => {
            if neg {
                Expr::And(Box::new(to_nnf(l, true)), Box::new(to_nnf(r, true)))
            } else {
                Expr::Or(Box::new(to_nnf(l, false)), Box::new(to_nnf(r, false)))
            }
        }
    }
}

pub(super) fn nnf_to_dnf(expr: &Expr) -> Result<Vec<Cube>, String> {
    match expr {
        Expr::Bool(true) => Ok(vec![Cube::default()]),
        Expr::Bool(false) => Ok(Vec::new()),
        Expr::Atom(a) => {
            let c = Cube {
                atoms: vec![a.clone()],
            };
            Ok(if solve_cube(&c).is_some() {
                vec![c]
            } else {
                Vec::new()
            })
        }
        Expr::Not(inner) => nnf_to_dnf(&to_nnf(inner, true)),
        Expr::Or(l, r) => {
            let mut out = nnf_to_dnf(l)?;
            let right = nnf_to_dnf(r)?;
            if out.len() + right.len() > MAX_DNF_CUBES {
                return Err(format!("guard DNF expansion exceeds {MAX_DNF_CUBES} cubes"));
            }
            out.extend(right);
            Ok(out)
        }
        Expr::And(l, r) => {
            let left = nnf_to_dnf(l)?;
            if left.is_empty() {
                return Ok(Vec::new());
            }
            let right = nnf_to_dnf(r)?;
            if right.is_empty() {
                return Ok(Vec::new());
            }
            let mut out = Vec::new();
            for cl in &left {
                for cr in &right {
                    let mut atoms = Vec::with_capacity(cl.atoms.len() + cr.atoms.len());
                    atoms.extend(cl.atoms.iter().cloned());
                    atoms.extend(cr.atoms.iter().cloned());
                    let merged = Cube { atoms };
                    if solve_cube(&merged).is_some() {
                        if out.len() >= MAX_DNF_CUBES {
                            return Err(format!(
                                "guard DNF expansion exceeds {MAX_DNF_CUBES} cubes"
                            ));
                        }
                        out.push(merged);
                    }
                }
            }
            Ok(out)
        }
    }
}

pub(super) fn solve_dnf(cubes: &[Cube]) -> Option<GuardState> {
    cubes.iter().find_map(solve_cube)
}

pub(super) fn state_to_atoms(state: &GuardState) -> Result<Vec<Atom>, String> {
    let mut atoms = Vec::with_capacity(state.ints.len() + state.strs.len());
    for (k, v) in &state.ints {
        let var = k.trim().to_ascii_lowercase();
        if var.is_empty() {
            continue;
        }
        if !is_int_var(&var) {
            return Err(format!(
                "state provides integer for non-integer variable '{var}'"
            ));
        }
        atoms.push(Atom::IntCmp {
            var,
            op: IntOp::Eq,
            val: *v,
        });
    }
    for (k, v) in &state.strs {
        let var = k.trim().to_ascii_lowercase();
        let val_trim = v.trim();
        if var.is_empty() || val_trim.is_empty() {
            continue;
        }
        if is_int_var(&var) {
            return Err(format!(
                "state provides string for integer variable '{var}'"
            ));
        }
        let norm = validate_symbolic_value(&var, val_trim)?;
        let mut vals = BTreeSet::new();
        vals.insert(norm);
        atoms.push(Atom::SymIn {
            var,
            vals,
            negated: false,
        });
    }
    Ok(atoms)
}

pub(super) fn solve_dnf_with_atoms(cubes: &[Cube], extra: &[Atom]) -> Option<GuardState> {
    for c in cubes {
        let mut atoms = Vec::with_capacity(c.atoms.len() + extra.len());
        atoms.extend(c.atoms.iter().cloned());
        atoms.extend(extra.iter().cloned());
        if let Some(w) = solve_cube(&Cube { atoms }) {
            return Some(w);
        }
    }
    None
}
