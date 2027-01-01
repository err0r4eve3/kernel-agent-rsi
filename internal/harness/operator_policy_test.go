package harness

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestPolicyWithControlContextBlocksCrossStrideAndOutputRankInT0(t *testing.T) {
	dir := t.TempDir()
	defnJSON := `{
  "name": "gqa_test_op",
  "axes": {
    "M": {"type": "var"},
    "D": {"type": "const", "value": 64}
  },
  "inputs": {
    "k": {"shape": ["M", "D"], "dtype": "bfloat16"},
    "v": {"shape": ["M", "D"], "dtype": "bfloat16"}
  },
  "outputs": {
    "out": {"shape": ["M", "D"], "dtype": "bfloat16"}
  },
  "reference": "def run(k, v):\n    return k + v\n"
}`
	if err := os.WriteFile(filepath.Join(dir, "definition.json"), []byte(defnJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	ctrlSrc := "import torch\ndef run(k, v):\n    return k + v\n"
	ctrlPath := filepath.Join(dir, "control.py")
	if err := os.WriteFile(ctrlPath, []byte(ctrlSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	pol := PolicyWithControlContext(nil, ctrlPath, []byte(ctrlSrc))
	if pol == nil || pol.OperatorDefinitionJSON == "" || pol.DestinationPassingStyle {
		t.Fatalf("expected auto-discovered non-DPS FlashInfer definition, got %+v", pol)
	}

	c, err := verify.NewClient("")
	if err != nil {
		t.Skipf("karsi-verify binary unavailable: %v", err)
	}
	defer c.Close()

	badCand := `import torch
import triton
import triton.language as tl

@triton.jit
def _mix_k(k_ptr, v_ptr, out_ptr, ks0, M, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    kv = tl.load(k_ptr + pid * ks0 + offs)
    vv = tl.load(v_ptr + pid * ks0 + offs)
    tl.store(out_ptr + pid * 64 + offs, kv + vv)

def run(k, v):
    M = k.shape[0]
    out = torch.empty((M, 64), device=k.device, dtype=k.dtype)
    _mix_k[(M,)](k, v, out, k.stride(0), M, BLOCK_D=64)
    return out.unsqueeze(0)
`
	rep, err := c.LintKernel(badCand, pol)
	if err != nil {
		t.Fatalf("LintKernel failed: %v", err)
	}
	if rep.Passed || rep.ErrorCount < 2 {
		t.Fatalf("expected strict T0 rejection with >=2 errors (KP41 + KP43), got %+v", rep)
	}
	var sawKP41, sawKP43 bool
	for _, d := range rep.Diagnostics {
		if d.RuleID == "KP41" && strings.EqualFold(d.Severity, "error") {
			sawKP41 = true
		}
		if d.RuleID == "KP43" && strings.EqualFold(d.Severity, "error") {
			sawKP43 = true
		}
	}
	if !sawKP41 || !sawKP43 {
		t.Fatalf("expected KP41 and KP43 Error diagnostics, got %+v", rep.Diagnostics)
	}

	goodCand := `import torch
import triton
import triton.language as tl

@triton.jit
def _ok_k(k_ptr, v_ptr, out_ptr, ks0, vs0, M, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    kv = tl.load(k_ptr + pid * ks0 + offs)
    vv = tl.load(v_ptr + pid * vs0 + offs)
    tl.store(out_ptr + pid * 64 + offs, kv + vv)

def run(k, v):
    M = k.shape[0]
    out = torch.empty((M, 64), device=k.device, dtype=k.dtype)
    _ok_k[(M,)](k, v, out, k.stride(0), v.stride(0), M, BLOCK_D=64)
    return out
`
	okRep, err := c.LintKernel(goodCand, pol)
	if err != nil {
		t.Fatalf("LintKernel clean failed: %v", err)
	}
	if !okRep.Passed || okRep.ErrorCount != 0 {
		t.Fatalf("expected clean candidate to pass strict T0, got %+v", okRep)
	}
}

// TestPolicyWithControlContextKnowsDataDependentShapes replays moe_align_block_size-wave4b: the
// baseline sizes its output with torch.nonzero, so the 97.5x kernel that reads the total on the host
// is legal. mla_paged_decode has a baseline that syncs too, but its output shape is fixed.
func TestPolicyWithControlContextKnowsDataDependentShapes(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Skipf("karsi-verify binary unavailable: %v", err)
	}
	defer c.Close()
	const cand = `import torch
import triton
import triton.language as tl

@triton.jit
def _count(ids_ptr, out_ptr):
    tl.store(out_ptr, tl.load(ids_ptr))

def run(ids):
    padded = torch.empty((8,), dtype=torch.int32, device=ids.device)
    _count[(1,)](ids, padded)
    total = int(padded.sum().item())
    return torch.empty((total,), dtype=torch.int32, device=ids.device)
`
	for name, tc := range map[string]struct {
		control string
		passes  bool
	}{
		"nonzero":           {"def run(ids):\n    return torch.nonzero(ids == 3, as_tuple=False).flatten()\n", true},
		"mask method":       {"def run(ids, m):\n    return ids.masked_select(m)\n", true},
		"loop bound":        {"def run(ids, ptr):\n    return ids[int(ptr[0].item()):int(ptr[1].item())].sum()\n", false},
		"nonzero commented": {"def run(ids):\n    return ids  # not torch.nonzero(ids)\n", false},
	} {
		pol := PolicyWithControlContext(nil, filepath.Join(t.TempDir(), "control.py"), []byte(tc.control))
		rep, err := LintKernelWithRules(c, cand, pol, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		if rep.Passed != tc.passes {
			t.Errorf("%s: passed=%v, want %v: %+v", name, rep.Passed, tc.passes, rep.Diagnostics)
		}
		if !strings.Contains(fmt.Sprint(rep.Diagnostics), "graph-capture-host-sync") {
			t.Errorf("%s: the host read must stay visible: %+v", name, rep.Diagnostics)
		}
	}

	own := &verify.PreflightPolicy{TargetBackend: "rocm"}
	got := PolicyWithControlContext(own, "control.py", []byte("x = torch.nonzero(y)\n"))
	if !got.DataDependentShapes || got.TargetBackend != "rocm" || own.DataDependentShapes {
		t.Fatalf("the caller's policy must be copied, not changed: got %+v, own %+v", got, own)
	}
}

// A campaign judges with a sealed copy of its baseline, which has no neighbours. The files of the judge name the
// operator there: a FlashInfer adapter passes `--definition <operator>.json`, an Atrex adapter lists reference.py.
func TestPolicyWithControlContextReadsTheSchemaFromTheJudge(t *testing.T) {
	dir := t.TempDir()
	write := func(name, content string) string {
		t.Helper()
		p := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	definition := func(name string) string {
		return `{"name":"` + name + `","inputs":{"k":{"shape":["M"]}},"outputs":{"out":{"shape":["M"]}}}`
	}
	const model = "class Model(nn.Module):\n    def forward(self, x):\n        return x\n"
	sealed := write("sealed/root.py", "def run(k):\n    return k\n")
	paged := write("defs/mla_paged_decode.json", definition("mla_paged_decode"))
	paged2 := write("copy/mla_paged_decode.json", definition("mla_paged_decode"))
	norm := write("defs/rmsnorm.json", definition("rmsnorm"))
	shapes := write("problem/shapes.json", `{"inputs":["x","cond"],"outputs":1}`)
	reference := write("problem/reference.py", model)
	script := write("judge.py", "# class Model: def forward(\n")

	for name, tc := range map[string]struct {
		control, controlSrc string
		judge               []string
		definition          string
		reference           string
	}{
		"definition of the judge":           {control: sealed, judge: []string{script, paged, shapes}, definition: "mla_paged_decode"},
		"the same definition twice":         {control: sealed, judge: []string{paged, paged2}, definition: "mla_paged_decode"},
		"two operators":                     {control: sealed, judge: []string{paged, norm}},
		"reference of the judge":            {control: sealed, judge: []string{script, shapes, reference}, reference: model},
		"the baseline is the reference":     {control: sealed, controlSrc: model, judge: []string{script}, reference: model},
		"no file of the judge has a schema": {control: sealed, judge: []string{script, shapes, filepath.Join(dir, "gone.json")}},
	} {
		if tc.controlSrc == "" {
			tc.controlSrc = "def run(k):\n    return k\n"
		}
		pol := PolicyWithControlContext(nil, tc.control, []byte(tc.controlSrc), tc.judge...)
		if pol == nil {
			pol = &verify.PreflightPolicy{}
		}
		if (tc.definition == "") != (pol.OperatorDefinitionJSON == "") || !strings.Contains(pol.OperatorDefinitionJSON, tc.definition) || pol.OperatorReferencePy != tc.reference {
			t.Errorf("%s: definition %q, reference %q", name, pol.OperatorDefinitionJSON, pol.OperatorReferencePy)
		}
	}

	own := &verify.PreflightPolicy{OperatorDefinitionJSON: definition("rmsnorm")}
	if got := PolicyWithControlContext(own, sealed, []byte("def run(k):\n    return k\n"), paged); got.OperatorDefinitionJSON != own.OperatorDefinitionJSON {
		t.Errorf("the schema of the caller must win: %q", got.OperatorDefinitionJSON)
	}
}
