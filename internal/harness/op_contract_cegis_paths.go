package harness

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// HostDim is one input dimension of a host witness: axis Axis of positional argument Arg has size Value.
type HostDim struct {
	Name  string `json:"name"`
	Param string `json:"param"`
	Arg   int    `json:"arg"`
	Axis  int    `json:"axis"`
	Value int    `json:"value"`
}

// HostBranchWitness is the smallest shape found that makes the entry function take one side of a branch.
type HostBranchWitness struct {
	Line      int       `json:"line"`
	Condition string    `json:"condition"`
	Taken     bool      `json:"taken"`
	Dims      []HostDim `json:"dims"`
	// BeyondProbe means no shape with every dimension at most 33 takes this side, so the small built-in probes miss it.
	BeyondProbe bool `json:"beyond_probe"`
}

// String formats the witness as `line 165 (num_splits == 1) is false at batch_size=1, num_kv_indices=64`.
func (w HostBranchWitness) String() string {
	dims := make([]string, 0, len(w.Dims))
	for _, d := range w.Dims {
		dims = append(dims, fmt.Sprintf("%s=%d", d.Name, d.Value))
	}
	return fmt.Sprintf("line %d (%s) is %t at %s", w.Line, w.Condition, w.Taken, strings.Join(dims, ", "))
}

// beyondProbeWitnesses keeps the witnesses that the small built-in probes cannot reach.
func beyondProbeWitnesses(all []HostBranchWitness) []HostBranchWitness {
	var out []HostBranchWitness
	for _, w := range all {
		if w.BeyondProbe {
			out = append(out, w)
		}
	}
	return out
}

// HostBranchWitnesses finds, for each shape-dependent branch of the Python entry function, the smallest input
// shape that takes each side. It only parses the source, so it needs neither torch nor a GPU.
func HostBranchWitnesses(ctx context.Context, python, sourcePath, workDir string) ([]HostBranchWitness, error) {
	abs, err := filepath.Abs(sourcePath)
	if err != nil {
		return nil, err
	}
	script := filepath.Join(workDir, "cegis_host_paths.py")
	if err := proc.WriteFileAtomic(script, []byte(cegisHostPathScript), 0o755); err != nil {
		return nil, err
	}
	if python = strings.TrimSpace(python); python == "" {
		python = "python3"
	}
	res, err := proc.RunIsolated(ctx, proc.RunOptions{
		Command: []string{python, script, abs},
		Dir:     workDir,
		Env:     []string{"KARSI_MICRO_PROBE=1"},
		Timeout: time.Duration(cegisShrinkTimeoutMs) * time.Millisecond,
	})
	if err != nil || res.ExitCode != 0 {
		return nil, errors.Join(fmt.Errorf("host path analysis of %s exited %d: %s", filepath.Base(sourcePath), res.ExitCode,
			verify.ClipTail(strings.TrimSpace(string(res.Stderr)), 180)), err)
	}
	var out []HostBranchWitness
	if err := json.Unmarshal(res.Stdout, &out); err != nil {
		return nil, fmt.Errorf("decode host path analysis: %w", err)
	}
	return out, nil
}

// cegisHostPathScript runs the entry function on integers only. Every value that does not follow from an input
// dimension is UNK, and a branch counts only when its condition is known.
const cegisHostPathScript = `import ast
import itertools
import json
import math
import pathlib
import sys

UNK = object()
PROBE_MAX = 33
MAX_RUNS = 40000
MAX_FREE_DIMS = 3
BASE_SIZES = [1, 2, 3, 4, 8, 16, 17, 32, 33, 64, 128, 256, 512, 1024, 4096]


class Infeasible(Exception):
    """The entry function rejects this shape."""


class Returned(Exception):
    """The entry function returned."""


class Tensor:
    def __init__(self, param):
        self.param = param


class Shape(Tensor):
    pass


def find_entry(tree):
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "run":
            return node, False
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Model":
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name == "forward":
                    return sub, True
    return None, False


def assigned_names(stmts):
    out = set()
    for stmt in stmts:
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                out.add(sub.id)
    return out


BIN = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Div: lambda a, b: a / b,
    ast.Mod: lambda a, b: a % b,
    ast.BitAnd: lambda a, b: a & b,
    ast.BitOr: lambda a, b: a | b,
}
CMP = {
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
}
FUNCS = {"min": min, "max": max, "int": int, "float": float, "abs": abs, "bool": bool, "ceil": math.ceil, "floor": math.floor}


def known(v):
    return isinstance(v, (int, float, str, tuple)) and not (isinstance(v, tuple) and any(not known(x) for x in v))


class Host:
    def __init__(self, tree, fn, method):
        self.fn = fn
        args = [a.arg for a in fn.args.posonlyargs + fn.args.args]
        self.params = args[1:] if method else args
        self.rank = {}
        self.names = {}
        self.module = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                    and isinstance(node.value, ast.Constant) and isinstance(node.value.value, (int, float)):
                self.module[node.targets[0].id] = node.value.value
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                tgt, param = node.targets[0], self.shape_of(node.value)
                if isinstance(tgt, ast.Tuple) and param and not any(isinstance(e, ast.Starred) for e in tgt.elts):
                    self.rank[param] = len(tgt.elts)
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                tgt, param = node.targets[0], self.shape_of(node.value)
                if isinstance(tgt, ast.Tuple) and param in self.rank:
                    for i, e in enumerate(tgt.elts):
                        if isinstance(e, ast.Name):
                            self.names.setdefault((param, i), e.id)
                elif isinstance(tgt, ast.Name) and self.dim_of(node.value):
                    self.names.setdefault(self.dim_of(node.value), tgt.id)
        self.assign, self.env, self.trace = {}, {}, set()

    def shape_of(self, node):
        if isinstance(node, ast.Attribute) and node.attr == "shape":
            node = node.value
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "size" and not node.args:
            node = node.func.value
        else:
            return None
        return node.id if isinstance(node, ast.Name) and node.id in self.params else None

    def key(self, param, axis):
        if axis < 0 and param in self.rank:
            axis += self.rank[param]
        return (param, axis)

    def dim_of(self, node):
        """Return the (param, axis) that x.shape[i] or x.size(i) reads."""
        if isinstance(node, ast.Subscript):
            param, idx = self.shape_of(node.value), node.slice
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "size" and len(node.args) == 1:
            owner = node.func.value
            param, idx = (owner.id if isinstance(owner, ast.Name) and owner.id in self.params else None), node.args[0]
        else:
            return None
        try:
            axis = ast.literal_eval(idx)
        except ValueError:
            return None
        return self.key(param, axis) if param and isinstance(axis, int) else None

    # Which dimensions can a value depend on? Flow-insensitive, with the conditions that guard an assignment.
    def dependencies(self):
        deps = {name: {key} for key, name in self.names.items()}

        def of(expr):
            out = set()
            for sub in ast.walk(expr):
                key = self.dim_of(sub)
                if key:
                    out.add(key)
                elif isinstance(sub, ast.Name):
                    out |= deps.get(sub.id, set())
            return out

        def visit(stmts, control):
            for stmt in stmts:
                if isinstance(stmt, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and stmt.value is not None:
                    if not (isinstance(stmt, ast.Assign) and self.shape_of(stmt.value)):
                        for name in assigned_names([stmt]):
                            deps[name] = deps.get(name, set()) | of(stmt.value) | control
                elif isinstance(stmt, ast.If):
                    inner = control | of(stmt.test)
                    visit(stmt.body, inner)
                    visit(stmt.orelse, inner)
                elif isinstance(stmt, (ast.With, ast.For, ast.While)):
                    visit(stmt.body, control)

        while True:
            before = {k: set(v) for k, v in deps.items()}
            visit(self.fn.body, set())
            if before == deps:
                return of

    def eval(self, node):
        if isinstance(node, ast.Constant):
            return node.value if isinstance(node.value, (int, float, str)) else UNK
        key = self.dim_of(node)
        if key and isinstance(self.env.get(key[0]), Tensor):
            return self.assign.get(key, UNK)
        if isinstance(node, ast.Name):
            return self.env.get(node.id, self.module.get(node.id, UNK))
        if isinstance(node, ast.Tuple):
            return tuple(self.eval(e) for e in node.elts)
        if self.shape_of(node):
            owner = self.env.get(self.shape_of(node))
            return Shape(owner.param) if isinstance(owner, Tensor) else UNK
        if isinstance(node, ast.IfExp):
            test = self.eval(node.test)
            if not known(test):
                return UNK
            self.trace.add((node.test.lineno, node.test.col_offset, bool(test)))
            return self.eval(node.body if test else node.orelse)
        if isinstance(node, ast.UnaryOp):
            v = self.eval(node.operand)
            if not known(v) or isinstance(v, (str, tuple)):
                return UNK
            return (not v) if isinstance(node.op, ast.Not) else (-v if isinstance(node.op, ast.USub) else UNK)
        if isinstance(node, ast.BoolOp):
            stop, result = isinstance(node.op, ast.Or), not isinstance(node.op, ast.Or)
            for sub in node.values:
                v = self.eval(sub)
                if not known(v):
                    result = UNK
                elif bool(v) == stop:
                    return stop
            return result
        if isinstance(node, ast.BinOp):
            a, b = self.eval(node.left), self.eval(node.right)
            fn = BIN.get(type(node.op))
            if fn is None or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
                return UNK
            return fn(a, b)
        if isinstance(node, ast.Compare):
            left, result = self.eval(node.left), True
            for op, rhs in zip(node.ops, node.comparators):
                right = self.eval(rhs)
                if type(op) not in CMP or not known(left) or not known(right):
                    result = UNK
                elif not CMP[type(op)](left, right):
                    return False
                left = right
            return result
        if isinstance(node, ast.Call):
            vals = [self.eval(a) for a in node.args]
            for kw in node.keywords:
                self.eval(kw.value)
            name = node.func.id if isinstance(node.func, ast.Name) else (
                node.func.attr if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "math" else "")
            if name in FUNCS and vals and not node.keywords and all(isinstance(v, (int, float)) for v in vals):
                return FUNCS[name](*vals)
        return UNK

    def bind(self, tgt, value):
        if isinstance(tgt, ast.Name):
            self.env[tgt.id] = value
        elif isinstance(tgt, (ast.Tuple, ast.List)):
            plain = not any(isinstance(e, ast.Starred) for e in tgt.elts)
            if plain and isinstance(value, Shape):
                value = tuple(self.assign.get((value.param, i), UNK) for i in range(len(tgt.elts)))
            if plain and isinstance(value, tuple) and len(value) == len(tgt.elts):
                for e, v in zip(tgt.elts, value):
                    self.bind(e, v)
            else:
                self.forget(assigned_names([tgt]))

    def forget(self, names):
        for name in names:
            self.env[name] = UNK

    def run_block(self, stmts):
        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                v = self.eval(stmt.value)
                for tgt in stmt.targets:
                    self.bind(tgt, v)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                self.bind(stmt.target, self.eval(stmt.value))
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                self.env[stmt.target.id] = self.eval(ast.BinOp(left=ast.Name(id=stmt.target.id, ctx=ast.Load()), op=stmt.op, right=stmt.value))
            elif isinstance(stmt, ast.If):
                test = self.eval(stmt.test)
                if known(test):
                    self.trace.add((stmt.test.lineno, stmt.test.col_offset, bool(test)))
                    self.run_block(stmt.body if test else stmt.orelse)
                else:
                    self.forget(assigned_names([stmt]))
            elif isinstance(stmt, ast.Assert):
                test = self.eval(stmt.test)
                if known(test) and not test:
                    raise Infeasible
            elif isinstance(stmt, ast.Raise):
                raise Infeasible
            elif isinstance(stmt, ast.Return):
                if stmt.value is not None:
                    self.eval(stmt.value)
                raise Returned
            elif isinstance(stmt, ast.With):
                self.run_block(stmt.body)
            elif isinstance(stmt, ast.Expr):
                self.eval(stmt.value)
            elif isinstance(stmt, (ast.For, ast.While, ast.Try)):
                self.forget(assigned_names([stmt]))

    def run(self, assign):
        """Return the branch sides that this shape takes, or an empty set when the function rejects it."""
        self.assign, self.trace = assign, set()
        self.env = {p: Tensor(p) for p in self.params}
        try:
            self.run_block(self.fn.body)
        except Returned:
            pass
        except (Infeasible, ArithmeticError, TypeError, ValueError):
            return set()
        return self.trace

    def implied(self, assign):
        """Add the dimensions that an equality assertion fixes, such as len_indptr == batch_size + 1."""
        out = dict(assign)
        by_name = {name: key for key, name in self.names.items()}
        checks = [s.test for s in ast.walk(self.fn) if isinstance(s, ast.Assert) and isinstance(s.test, ast.Compare)
                  and len(s.test.ops) == 1 and isinstance(s.test.ops[0], ast.Eq)]
        self.run(out)
        for test in checks:
            for a, b in ((test.left, test.comparators[0]), (test.comparators[0], test.left)):
                key = self.dim_of(a) or (by_name.get(a.id) if isinstance(a, ast.Name) else None)
                value = self.eval(b)
                if key and key not in out and isinstance(value, int) and value > 0:
                    out[key] = value
        return out


def sizes(fn, module, arity):
    consts = {n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and type(n.value) is int}
    consts |= {v for v in module.values() if type(v) is int}
    out = set(BASE_SIZES if arity < 3 else BASE_SIZES[::2])
    for c in consts:
        if 2 <= c <= 8192:
            out |= {c, c + 1} if arity > 2 else {c - 1, c, c + 1, 2 * c, 4 * c}
    return sorted(out)


def analyze(source):
    tree = ast.parse(source)
    fn, method = find_entry(tree)
    if fn is None:
        return []
    host = Host(tree, fn, method)
    of = host.dependencies()
    branches = {}
    for node in ast.walk(fn):
        if isinstance(node, (ast.If, ast.IfExp)):
            dims = tuple(sorted(of(node.test)))
            if 0 < len(dims) <= MAX_FREE_DIMS:
                branches[(node.test.lineno, node.test.col_offset)] = (dims, ast.unparse(node.test))
    runs, best = 0, {}
    groups = sorted({dims for dims, _ in branches.values()}, key=lambda d: (len(d), d))
    for dims in groups:
        grid = sizes(fn, host.module, len(dims))
        limit = max(4, int((MAX_RUNS / len(groups)) ** (1.0 / len(dims))))
        if len(grid) > limit:
            grid = grid[:limit]
        for combo in sorted(itertools.product(grid, repeat=len(dims)), key=lambda c: (sum(c), c)):
            runs += 1
            for side in host.run(dict(zip(dims, combo))):
                if side not in best and branches.get(side[:2], (None,))[0] == dims:
                    best[side] = combo
    out = []
    for side in sorted(best):
        dims, text = branches[side[:2]]
        combo = list(best[side])
        beyond = not all(v <= PROBE_MAX for v in combo)
        if beyond:  # The grid is coarse, so walk each size down to the first one that still takes this side.
            for i in sorted(range(len(dims)), key=lambda k: -combo[k]):
                for v in range(1, combo[i]):
                    trial = combo[:i] + [v] + combo[i + 1:]
                    if side in host.run(dict(zip(dims, trial))):
                        combo = trial
                        break
            beyond = not all(v <= PROBE_MAX for v in combo)
        shape = host.implied(dict(zip(dims, combo)))
        out.append({
            "line": side[0], "condition": text, "taken": side[2], "beyond_probe": beyond,
            "dims": [{"name": host.names.get(k, f"{k[0]}.shape[{k[1]}]"), "param": k[0], "arg": host.params.index(k[0]),
                      "axis": k[1], "value": v} for k, v in sorted(shape.items(), key=lambda kv: (kv[0] not in dims, kv[0]))],
        })
    return out


if __name__ == "__main__":
    print(json.dumps(analyze(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))))
`
