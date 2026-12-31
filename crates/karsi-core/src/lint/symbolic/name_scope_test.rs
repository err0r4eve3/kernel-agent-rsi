//! `KP21 undefined-name`. The reported cases have the shape of kernels that failed on a GPU with
//! `NameError`, and the silent ones the shape of code that runs.

use super::check_undefined_names;
use crate::lint::{lint_kernel_source, PreflightPolicy};

/// The reported names, sorted, each with its line.
fn undefined(source: &str) -> Vec<(usize, String)> {
    let source = source.trim_start_matches('\n');
    let raw: Vec<&str> = source.lines().collect();
    let mut diags = Vec::new();
    check_undefined_names(source, &raw, &mut diags);
    let mut out: Vec<(usize, String)> = diags
        .iter()
        .map(|d| {
            (
                d.line,
                d.message.split('`').nth(1).unwrap_or("").to_string(),
            )
        })
        .collect();
    out.sort();
    out
}

fn names(source: &str) -> Vec<String> {
    undefined(source).into_iter().map(|(_, n)| n).collect()
}

/// `body` inside a `@triton.jit` function.
fn jit(body: &str) -> String {
    let body: String = body
        .trim_matches('\n')
        .lines()
        .map(|l| format!("    {l}\n"))
        .collect();
    format!(
        "import triton\nimport triton.language as tl\n\n\
         @triton.jit\ndef k(x_ptr, y_ptr, n, FLAG: tl.constexpr, N: tl.constexpr):\n{body}"
    )
}

#[test]
fn a_name_that_nothing_binds_is_an_error() {
    // rope: the constant lost its definition when the kernel was split.
    let src = "
import torch
import triton
import triton.language as tl

HALF = 256

@triton.jit
def k(x_ptr, n):
    offs = tl.arange(0, d512)
    tl.store(x_ptr + offs, tl.load(x_ptr + offs) * n)

def run(x):
    k[(cnt,)](x, HALF)
    return x
";
    assert_eq!(undefined(src), [(9, "d512".into()), (13, "cnt".into())]);

    let rep = lint_kernel_source(src, &PreflightPolicy::default());
    let found = rep
        .diagnostics
        .iter()
        .filter(|d| d.rule_id == "KP21" && d.message.contains("undefined-name"));
    assert_eq!(found.count(), 2, "{:?}", rep.diagnostics);
    assert!(!rep.passed);
}

#[test]
fn triton_drops_the_names_of_a_compiled_block() {
    // gated decode: `q` and `hs` belong to the loop over device values.
    let looped = "
o = tl.zeros((N, N), dtype=tl.float32)
for k0 in tl.range(0, N, 8):
    q = tl.load(x_ptr + k0)
    o += q
tl.store(y_ptr, o * q)";
    assert_eq!(undefined(&jit(looped)), [(10, "q".into())]);

    // rope: `x1` exists in one branch of an `if` on a device value.
    let branch = "
pid = tl.program_id(0)
has_next = pid + 1 < n
if has_next:
    x1 = tl.load(x_ptr + pid)
if has_next:
    tl.store(y_ptr, x1)";
    assert_eq!(undefined(&jit(branch)), [(11, "x1".into())]);

    let while_loop = "
i = tl.program_id(0)
while i < n:
    v = tl.load(x_ptr + i)
    i += 1
tl.store(y_ptr, v)";
    assert_eq!(names(&jit(while_loop)), ["v"]);
}

#[test]
fn triton_reads_a_name_before_its_first_assignment() {
    // chunk attention: the offsets are assigned in a later loop.
    let src = jit("
h = tl.load(x_ptr + offs_v)
for v0 in tl.static_range(0, N, 8):
    offs_v = v0 + tl.arange(0, 8)
    tl.store(y_ptr + offs_v, h)");
    let raw: Vec<&str> = src.lines().collect();
    let mut diags = Vec::new();
    check_undefined_names(&src, &raw, &mut diags);
    assert_eq!(diags.len(), 1, "{diags:?}");
    assert!(
        diags[0]
            .message
            .contains("before its first assignment at line 8"),
        "{diags:?}"
    );
}

#[test]
fn a_block_that_triton_expands_keeps_its_names() {
    for body in [
        // Both branches bind the name.
        "
pid = tl.program_id(0)
if pid < n:
    v = tl.load(x_ptr)
else:
    v = tl.load(y_ptr)
tl.store(y_ptr, v)",
        // The bound is a constant, so the compiler picks the branch.
        "
if FLAG:
    v = tl.load(x_ptr)
if FLAG:
    tl.store(y_ptr, v)",
        // `n` may be None or 1, which Triton turns into a constant.
        "
if n == 1:
    v = tl.load(x_ptr)
tl.store(y_ptr, v)",
        "
for i in tl.static_range(N):
    v = tl.load(x_ptr + i)
tl.store(y_ptr, v)",
        // A static loop reads what its previous pass bound.
        "
for i in tl.static_range(N):
    if i > 0:
        tl.store(y_ptr, v)
    v = tl.load(x_ptr + i)",
        "
v = tl.load(x_ptr)
for i in range(4):
    v = v + tl.load(x_ptr + i)
tl.store(y_ptr, v)",
        // The statements after `;` belong to the block of the header.
        "
for i in range(4): a = tl.load(x_ptr + i); tl.store(y_ptr + i, a)
if tl.program_id(0) < n: b = tl.load(x_ptr); tl.store(y_ptr, b)
while tl.program_id(0) < n: c = tl.load(x_ptr); tl.store(y_ptr, c)",
        // The variable of a static loop is a constant, also when its name held a device value.
        "
i = tl.program_id(0)
for i in tl.static_range(N):
    if i == 0:
        v = tl.load(x_ptr)
    tl.store(y_ptr, v)",
        // The code after `return` in the same block is not compiled.
        "
tl.store(y_ptr, tl.load(x_ptr))
return
tl.store(y_ptr, gone)",
    ] {
        assert_eq!(names(&jit(body)), [""; 0], "{body}");
    }
}

#[test]
fn an_if_with_a_constant_and_a_device_part_can_drop_one_branch_only() {
    // `FLAG and <device>`: the then branch is compiled or skipped, never expanded.
    let then_only = "
pid = tl.program_id(0)
if FLAG and pid < n:
    v = tl.load(x_ptr)
tl.store(y_ptr, v)";
    assert_eq!(names(&jit(then_only)), ["v"]);

    // With FLAG off the compiler expands the else branch.
    let else_only = "
pid = tl.program_id(0)
if FLAG and pid < n:
    pass
else:
    v = tl.load(x_ptr)
if not FLAG:
    tl.store(y_ptr, v)";
    assert_eq!(names(&jit(else_only)), [""; 0]);
}

#[test]
fn python_scopes_are_followed() {
    for (code, expected) in [
        ("def f(a, *b, c=1, **d):\n    return a, b, c, d", ""),
        (
            "def f():\n    def g():\n        return late\n    late = 1\n    return g",
            "",
        ),
        (
            "def f(xs):\n    return [x + y for x, y in xs if x], {k: v for k, v in xs}",
            "",
        ),
        (
            "def f(xs):\n    return sorted(xs, key=lambda x, i=0, *r: x[i])",
            "",
        ),
        (
            "def f():\n    return lambda text, title='': text + title",
            "",
        ),
        (
            "def f():\n    for g in lambda a: a.b, lambda c: c.d:\n        g(1)",
            "",
        ),
        (
            "def f():\n    global made\n    made = 1\ndef g():\n    return made",
            "",
        ),
        (
            "def f(p):\n    with open(p) as h, p as (a, b):\n        return h, a, b",
            "",
        ),
        (
            "def f(p):\n    try:\n        return p\n    except ValueError as e:\n        raise e",
            "",
        ),
        (
            "def f(n):\n    while (m := n - 1) > 0:\n        n = m\n    return m",
            "",
        ),
        (
            "def f(o):\n    o.a, o.b[0], (c, *d) = 1, 2, (3, 4)\n    return c, d",
            "",
        ),
        ("def f[T](x: T) -> T:\n    return x", ""),
        ("def f(a, b={1: 2}): c = a; return b, c", ""),
        (
            "def f(a):\n    if a: b = 1; a += b\n    else: b = 2; a -= b\n    return a, b",
            "",
        ),
        ("def f(a): c = a; return gone", "gone"),
        (
            "def f(a):\n    format = a; other = format\n    return other",
            "",
        ),
        (
            "class A[T, *Ts](dict[T, int]):\n    def f(self):\n        return T, Ts",
            "",
        ),
        (
            "class A:\n    MODE = 1\n    def f(self, m=MODE):\n        return m",
            "",
        ),
        (
            "class A:\n    MODE = 1\n    def f(self):\n        return MODE",
            "MODE",
        ),
        ("def f(x, m=MISSING):\n    return m", "MISSING"),
        ("def f(x):\n    return x.shape, x.missing(dim=1)", ""),
        ("def f(x):\n    return missing(x, dim=1)", "missing"),
        ("def f(x):\n    y: missing = x\n    return y", ""),
        ("def f(x):\n    total += x", ""),
        ("lazy from a import b\ndef f():\n    return b", ""),
    ] {
        let source = format!("import torch\n{code}\n");
        assert_eq!(names(&source).join(" "), expected, "{code}");
    }
}

#[test]
fn a_read_that_catches_its_name_error_is_not_reported() {
    let source = |handler: &str| {
        format!("import torch\ndef f():\n    try:\n        return fast(1)\n    except ValueError:\n        return 0\n    {handler}:\n        return 1\n")
    };
    for handler in [
        "except NameError",
        "except (KeyError, NameError)",
        "except Exception as e",
        "except",
    ] {
        assert_eq!(names(&source(handler)), [""; 0], "{handler}");
    }
    assert_eq!(names(&source("except KeyError")), ["fast"]);
    // The body of a function runs after the `try` is over.
    let nested =
        "import torch\ntry:\n    def f():\n        return fast(1)\nexcept Exception:\n    pass\n";
    assert_eq!(names(nested), ["fast"]);
}

#[test]
fn text_that_is_not_code_is_not_read() {
    for code in [
        "s = f\"{9 * \"a\"} {d[\"k\"]!r:>{4}} {{word}}\"",
        "s = f'{x[\"a b\"]}' 'more words'",
        "s = \"a string that goes on \\\n    with words, and (a bracket\"",
        "s = '''it\\'''s here'''\nt = 1",
        "s = r'\\'",
        "\"\"\"Docstring with words.\n\nMore (words.\n\"\"\"",
        "x = 1  # words, more words",
    ] {
        let source = format!(
            "import torch\nd = x = {{}}\n{code}\ndef f():\n    return s if d else x\ns = 1\n"
        );
        assert_eq!(names(&source), [""; 0], "{code}");
    }
}

#[test]
fn a_file_with_its_own_namespace_is_skipped() {
    for (what, code) in [
        (
            "star import",
            "from torch import *\ndef f():\n    return arange(3)\n",
        ),
        ("fragment", "def f():\n    return tl.arange(0, 3)\n"),
        (
            "template slot",
            "import torch\nBK = {{BK}}\ndef f():\n    return missing\n",
        ),
        (
            "exec",
            "import torch\nexec(open('x').read())\ndef f():\n    return missing\n",
        ),
        (
            "globals",
            "import torch\nglobals()['missing'] = 1\ndef f():\n    return missing\n",
        ),
        (
            "match",
            "import torch\ndef f(x):\n    match x:\n        case [a, b]:\n            return a\n",
        ),
        (
            "open bracket",
            "import torch\ndef f():\n    return (missing\n",
        ),
        (
            "walrus in a string",
            "import torch\ndef f():\n    print(f\"{(a := 1)}\")\n    return a\n",
        ),
    ] {
        assert_eq!(names(code), [""; 0], "{what}");
    }
    let deep: String = (0..200)
        .map(|i| format!("{}if x:\n", " ".repeat(i)))
        .collect();
    assert_eq!(names(&format!("import torch\nx = 1\n{deep}")), [""; 0]);
}

#[test]
fn a_name_is_reported_once_per_function() {
    let src = "import torch\ndef f():\n    return gone + gone\ndef g():\n    y = gone\n    return gone + y\n";
    assert_eq!(undefined(src), [(3, "gone".into()), (5, "gone".into())]);
}
