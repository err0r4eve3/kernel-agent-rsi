//! KP41 `host-stride-dim-oob`: report a rank conclusion only when the host code fixes the rank.
//! Every silent case comes from a kernel that ran correctly on a GPU and was rejected by a guess.

use super::{lint_kernel_source, PreflightPolicy};

/// Lines of `body` (1 = its first line) on which a stride read is reported as out of range.
fn oob_lines(params: &str, body: &str) -> Vec<usize> {
    let head = format!(
        "import torch\nimport triton\nimport triton.language as tl\n\n\
         @triton.jit\ndef k(x_ptr, y_ptr, a, b, c, d):\n    tl.store(y_ptr, tl.load(x_ptr) + a + b + c + d)\n\n\
         def run({params}):\n"
    );
    let first = head.lines().count();
    let body: String = body
        .trim_matches('\n')
        .lines()
        .fold(String::new(), |acc, l| acc + "    " + l + "\n");
    let rep = lint_kernel_source(&(head + &body), &PreflightPolicy::default());
    rep.diagnostics
        .iter()
        .filter(|d| d.message.contains("host-stride-dim-oob"))
        .map(|d| d.line - first)
        .collect()
}

#[test]
fn rank_of_an_annotated_tensor_is_a_guess() {
    // mrope (sm_89, 7.22x): the reads themselves are the only evidence for the rank.
    let body = "
sc_a, sc_b, sc_c = cos.stride(0), cos.stride(1), cos.stride(2)
out = torch.empty_like(q)
k[(1,)](q, out, sc_a, sc_b, sc_c, out.stride(1))
return out";
    assert!(oob_lines("q: torch.Tensor, cos: torch.Tensor", body).is_empty());

    // reshape_and_cache (gfx1100): `empty_like` copies the rank of a tensor used as 4-D later.
    let body = "
pages = cache.shape[0]
out = torch.empty_like(cache)
k[(pages,)](cache, out, out.stride(0), out.stride(1), out.stride(2), out.stride(3))
return out";
    assert!(oob_lines("cache: torch.Tensor", body).is_empty());

    // sm_80 mixture of experts: a bit-cast view keeps the unknown rank.
    let body = "
w_u8 = w.view(torch.uint8)
k[(1,)](w_u8, x, w_u8.stride(0), w_u8.stride(1), w_u8.stride(2), 0)
return x";
    assert!(oob_lines("x: torch.Tensor, w: torch.Tensor", body).is_empty());
}

#[test]
fn rank_that_the_host_code_fixes_is_checked() {
    let unpack = "
t, h, d = x.shape
out = torch.empty_like(x)
k[(t,)](x, out, h, d, x.stride(3), 0)
return out";
    assert_eq!(oob_lines("x: torch.Tensor", unpack), [3]);

    for (alloc, bad) in [
        ("torch.empty((t, h), device=x.device)", true),
        ("torch.empty(t, h, device=x.device)", true),
        ("torch.empty(size=(t, h), device=x.device)", true),
        ("torch.zeros(t * h, device=x.device)", true),
        ("torch.empty((*x.shape[:-1], h), device=x.device)", false),
        ("torch.empty(shape, device=x.device)", false),
        ("torch.empty(*shape, h, device=x.device)", false),
    ] {
        let body = format!(
            "t, h, d = x.shape\nout = {alloc}\nk[(t,)](x, out, h, d, out.stride(2), 0)\nreturn out"
        );
        let want: &[usize] = if bad { &[3] } else { &[] };
        assert_eq!(oob_lines("x: torch.Tensor, shape", &body), want, "{alloc}");
    }
}

#[test]
fn unpack_that_leaves_the_rank_open_proves_nothing() {
    for unpack in [
        // `*rest` takes any number of dimensions.
        "t, *rest = x.shape",
        // A test chose this path, so another rank is legal elsewhere.
        "if x.dim() == 2:\n    t, h = x.shape\nelse:\n    t = 1",
        // `x` is no longer the parameter.
        "x = x.reshape(shape)\nt, h = x.shape",
    ] {
        let body = format!("{unpack}\nk[(1,)](x, y, x.stride(2), 0, 0, 0)\nreturn y");
        assert!(
            oob_lines("x: torch.Tensor, y: torch.Tensor, shape", &body).is_empty(),
            "{unpack}"
        );
    }
    // `(n,) = x.shape` is one dimension, not two.
    let one = "(n,) = x.shape\nk[(n,)](x, y, x.stride(1), 0, 0, 0)\nreturn y";
    assert_eq!(oob_lines("x: torch.Tensor, y: torch.Tensor", one), [2]);
}

#[test]
fn paths_with_different_ranks_are_checked_where_they_meet() {
    // r1B-dsa: `parts` is 2-D when `splits == 1`. The first launch reads axis 2 on both paths and
    // raises IndexError on that one; the second launch runs only when `parts` is 3-D.
    let body = "
t, h = x.shape
out = torch.empty((t, h), device=x.device)
if splits == 1:
    parts = out
else:
    parts = torch.empty((t, splits, h), device=x.device)
k[(t,)](x, parts, parts.stride(0), parts.stride(1), parts.stride(2), 0)
if splits > 1:
    k[(t,)](parts, out, parts.stride(0), parts.stride(1), parts.stride(2), 0)
return out";
    assert_eq!(oob_lines("x: torch.Tensor, splits", body), [7]);

    // The same defect with the short tensor in the `else` path, and a read that the test guards.
    let body = "
t, h = x.shape
if splits > 1:
    parts = torch.empty((t, splits, h), device=x.device)
else:
    parts = torch.empty((1,), device=x.device)
k[(t,)](x, parts, parts.stride(2) if splits > 1 else 0, 0, 0, 0)
k[(t,)](x, parts, parts.stride(2), 0, 0, 0)
return parts";
    assert_eq!(oob_lines("x: torch.Tensor, splits", body), [7]);

    // A path that returns does not reach the later reads.
    let body = "
t, h, d = x.shape
if flat:
    x = x.reshape(-1)
    return x
k[(t,)](x, y, x.stride(0), x.stride(1), x.stride(2), 0)
return y";
    assert!(oob_lines("x: torch.Tensor, y: torch.Tensor, flat", body).is_empty());
}
