package search

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// TestT0PolicyKeepsTheHardwarePolicyBesideOperatorContext covers a campaign with a definition.json:
// the operator context made the policy non-nil, so hardware/policies was skipped without a word.
func TestT0PolicyKeepsTheHardwarePolicyBesideOperatorContext(t *testing.T) {
	root := t.TempDir()
	write := func(rel, body string) string {
		p := filepath.Join(root, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	write("hardware/profiles/x.json", "{}")
	write("hardware/policies/rocm-gfx1100.json", `{"target_backend":"rocm","strict_portability":true}`)
	write("op/definition.json", `{"name":"op","inputs":{"x":{"shape":["N"],"dtype":"int32"}},"outputs":{"y":{"shape":["M"],"dtype":"int32"}}}`)
	control := "def run(x):\n    return torch.nonzero(x)\n"
	path := write("op/control.py", control)

	pol := t0Policy(nil, filepath.Join(root, "hardware"), "gfx1100", path, []byte(control))
	if pol == nil || !pol.StrictPortability || pol.OperatorDefinitionJSON == "" || !pol.DataDependentShapes {
		t.Fatalf("policy = %+v; want the hardware policy, the definition, and the shape fact", pol)
	}

	own := &verify.PreflightPolicy{Language: "triton"}
	pol = t0Policy(own, filepath.Join(root, "hardware"), "gfx1100", path, []byte(control))
	if pol.StrictPortability || pol.Language != "triton" || pol.OperatorDefinitionJSON == "" {
		t.Fatalf("policy = %+v; a policy that the campaign names replaces the hardware one", pol)
	}
	if pol = t0Policy(nil, filepath.Join(root, "hardware"), "unknown", filepath.Join(root, "k.py"), nil); pol != nil {
		t.Fatalf("policy = %+v; want nil without any source", pol)
	}
}
