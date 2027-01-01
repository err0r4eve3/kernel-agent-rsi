//! A reference model turns the shape rules into errors, so a shape that it leaves out must stay out of the signature.

use super::super::{lint_kernel_source, LintReport, PreflightPolicy, Severity};
use super::{DimSpec, OperatorSig};

const HEAD: &str = "import torch\nimport torch.nn as nn\n\nclass Model(nn.Module):\n";

/// Reads `q` as `[batch, heads, dim]` and addresses it with its own strides.
const KERNEL_3D: &str = "\
import torch
import triton
import triton.language as tl

@triton.jit
def _scale(q_ptr, out_ptr, sq0, sq1, sq2, H, D, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    v = tl.load(q_ptr + b * sq0 + h * sq1 + offs * sq2, mask=offs < D, other=0.0)
    tl.store(out_ptr + (b * H + h) * D + offs, v * 2.0, mask=offs < D)

def run(q):
    b, h, d = q.shape
    out = torch.empty((b, h, d), device=q.device, dtype=q.dtype)
    _scale[(b, h)](q, out, q.stride(0), q.stride(1), q.stride(2), h, d, BLOCK=triton.next_power_of_2(d))
    return out
";

fn lint(reference: &str) -> LintReport {
    let policy = PreflightPolicy {
        operator_reference_py: Some(reference.to_string()),
        ..Default::default()
    };
    lint_kernel_source(KERNEL_3D, &policy)
}

fn errors(rep: &LintReport) -> Vec<String> {
    let of_error = rep
        .diagnostics
        .iter()
        .filter(|d| d.severity == Severity::Error);
    of_error
        .map(|d| format!("{} {}", d.rule_id, d.message))
        .collect()
}

fn axes(names: &[&str]) -> Vec<DimSpec> {
    names.iter().map(|n| DimSpec::Axis(n.to_string())).collect()
}

#[test]
fn a_shape_that_the_reference_leaves_out_rejects_no_kernel() {
    // mla_decode_attention states no shape. Its kernels were measured as 3-D tensors, and a guessed
    // rank of 2 called `q.stride(2)` out of range in 21 of them.
    let silent = format!(
        "{HEAD}    def forward(self, q: torch.Tensor) -> torch.Tensor:\n        return q * 2.0\n"
    );
    assert!(OperatorSig::from_atrex_reference("op", &silent).is_none());
    assert_eq!(errors(&lint(&silent)), Vec::<String>::new());
}

#[test]
fn a_stated_shape_still_rejects_an_access_outside_it() {
    let stated = |dims: &str| {
        format!("{HEAD}    def forward(\n        self,\n        q: torch.Tensor,  # [{dims}] bf16\n    ) -> torch.Tensor:\n        return q * 2.0\n")
    };
    assert_eq!(errors(&lint(&stated("B, H, D"))), Vec::<String>::new());
    let out_of_range = errors(&lint(&stated("N, D")));
    assert!(
        out_of_range
            .iter()
            .any(|e| e.starts_with("KP41") && e.contains("q.stride(2)")),
        "a 2-D input has no stride(2): {out_of_range:?}"
    );
}

#[test]
fn a_shape_comes_from_a_comment_or_a_full_unpack_of_the_input_itself() {
    let sig = |body: &str| {
        let src = format!("{HEAD}    def forward(self, x: torch.Tensor, gate: torch.Tensor):\n{body}        return x\n");
        OperatorSig::from_atrex_reference("op", &src)
    };
    let both = sig("        b, n, d = x.shape\n        m, k = gate.shape\n")
        .expect("both shapes are stated");
    assert_eq!(both.input_names, ["x", "gate"]);
    assert_eq!(
        both.input_shapes,
        [axes(&["b", "n", "d"]), axes(&["m", "k"])]
    );

    for (why, body) in [
        ("gate has no shape", "        b, n, d = x.shape\n"),
        ("a starred unpack gives no rank", "        b, n, d = x.shape\n        m, *rest = gate.shape\n"),
        (
            "the unpack reads a new tensor of the same name",
            "        b, n, d = x.shape\n        gate = gate.unsqueeze(1)\n        m, one, k = gate.shape\n",
        ),
    ] {
        assert!(sig(body).is_none(), "{why}");
    }
}

#[test]
fn an_output_rank_is_kept_only_when_every_step_to_it_is_known() {
    let outputs = |body: &str| {
        let src = format!(
            "{HEAD}    def forward(self, x: torch.Tensor):\n        b, n, d = x.shape\n{body}"
        );
        OperatorSig::from_atrex_reference("op", &src)
            .expect("x is stated")
            .output_shapes
    };
    let known = outputs("        y = x.float() * 2.0\n        return y.to(x.dtype)\n");
    assert_eq!(known.iter().map(Vec::len).collect::<Vec<_>>(), [3]);
    assert_eq!(outputs("        return x.reshape(b * n, d)\n")[0].len(), 2);
    for unknown in [
        "        return torch.einsum('bnd->bn', x)\n",
        "        y = x\n        if b > 1:\n            y = x.sum(-1)\n        return y\n",
        "        y = x.sum(-1)\n        return y + 1.0\n",
        "        return (x, x)\n",
    ] {
        assert!(outputs(unknown).is_empty(), "{unknown}");
    }
}

#[test]
fn a_load_is_checked_wherever_it_stands_in_a_kernel() {
    let stated = format!("{HEAD}    def forward(\n        self,\n        q: torch.Tensor,  # [B, D] bf16\n    ) -> torch.Tensor:\n        return q * 2.0\n");
    let policy = PreflightPolicy {
        operator_reference_py: Some(stated),
        ..Default::default()
    };
    let kernel = |body: &str| {
        format!(
            "import torch\nimport triton\nimport triton.language as tl\n\n@triton.jit\ndef _scale(q_ptr, out_ptr, D, BLOCK: tl.constexpr):\n    b = tl.program_id(0)\n    offs = tl.arange(0, BLOCK)\n{body}\ndef run(q):\n    b, d = q.shape\n    out = torch.empty((b, d), device=q.device, dtype=q.dtype)\n    _scale[(b,)](q, out, d, BLOCK=triton.next_power_of_2(d))\n    return out\n"
        )
    };
    let errors_of = |body: &str| errors(&lint_kernel_source(&kernel(body), &policy));
    // Every form takes the rows of `q` as contiguous.
    for body in [
        "    v = tl.load(q_ptr + b * D + offs, mask=offs < D, other=0.0)\n    tl.store(out_ptr + b * D + offs, v, mask=offs < D)\n",
        "    tl.store(out_ptr + b * D + offs, 2.0 * tl.load(q_ptr + b * D + offs, mask=offs < D, other=0.0), mask=offs < D)\n",
        "    v = tl.exp(tl.load(q_ptr + b * D + offs, mask=offs < D, other=0.0))\n    tl.store(out_ptr + b * D + offs, v, mask=offs < D)\n",
        "    v = _square(tl.load(q_ptr + b * D + offs, mask=offs < D, other=0.0))\n    tl.store(out_ptr + b * D + offs, v, mask=offs < D)\n",
        "    v = tl.load(q_ptr + b * D + offs, offs < D, 0.0).sum()\n    tl.store(out_ptr + b * D + offs, v, offs < D)\n",
        "    v = tl.load(q_ptr + b * D + offs, mask=offs < D, other=0.0) if BLOCK > 1 else 0.0\n    tl.store(out_ptr + b * D + offs, v, mask=offs < D)\n",
        "    k = 0\n    while k < tl.load(out_ptr):\n        v = tl.load(q_ptr + b * D + offs, mask=offs < D, other=0.0)\n        k += 1\n",
    ] {
        let found = errors_of(body);
        assert!(
            found.iter().any(|e| e.starts_with("KP43") && e.contains("`q`")),
            "the load of `q` was not seen: {found:?} in\n{body}"
        );
    }
    // A mask by position bounds the access as a named one does.
    let masked = "    v = tl.load(out_ptr + b * D + offs, offs < D, 0.0)\n    tl.store(out_ptr + b * D + offs, v, offs < D)\n";
    assert_eq!(errors_of(masked), Vec::<String>::new());
}
