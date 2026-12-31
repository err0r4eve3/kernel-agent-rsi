package harness

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func newTestVerifier(t *testing.T) *verify.Client {
	t.Helper()
	c, err := verify.NewClient("")
	if err != nil {
		t.Skipf("karsi-verify binary unavailable: %v", err)
	}
	t.Cleanup(func() { _ = c.Close() })
	return c
}

// Rules of 2026-12-26 and 2026-12-30 rejected the best kernel of three operators, and no test noticed.
func TestT0AgreesWithKnownGPUResults(t *testing.T) {
	kernels, err := loadKnownKernels()
	if err != nil {
		t.Fatal(err)
	}
	client := newTestVerifier(t)
	faster, broken := 0, 0
	for _, k := range kernels {
		if verify.OutcomeOf(k.Verdict, "") == verify.OutcomeFaster {
			faster++
		} else if broken++; !verify.IsBrokenSource(k.Verdict, "") || len(k.Errors) == 0 {
			t.Errorf("%s: a kernel with verdict %s belongs here only with the T0 error that explains it", k.ID, k.Verdict)
		}
		pol, spec, err := t0Setting(filepath.Join("..", "..", "hardware"), k.Arch)
		if err != nil {
			t.Fatal(err)
		}
		if k.DataDependentShapes {
			pol = PolicyWithControlContext(pol, "", []byte("torch.nonzero(x)\n"))
		}
		rep, err := LintKernelWithRules(client, k.Source, pol, spec, nil)
		if err != nil {
			t.Fatalf("%s: %v", k.ID, err)
		}
		for _, d := range rep.Diagnostics {
			if strings.EqualFold(d.Severity, "error") && k.Errors[T0ErrorKey(d)] == "" {
				t.Errorf("T0 rejects %s, which was %s at %.2fx on %s: line %d: %s %s\nIf the kernel is right, fix the rule; if it has this defect, add the error with the reason to testdata/verifier_champions",
					k.ID, k.Verdict, k.Speedup, k.Arch, d.Line, d.RuleID, d.Message)
			}
		}
		found := t0ErrorKeys(rep.Diagnostics)
		for want, why := range k.Errors {
			if strings.TrimSpace(why) == "" {
				t.Errorf("%s: %q has no reason", k.ID, want)
			}
			if !slices.Contains(found, want) {
				t.Errorf("T0 no longer reports %q for %s (%s); it reports %q", want, k.ID, why, found)
			}
		}
	}
	if faster < 60 || broken < 6 {
		t.Errorf("%d faster and %d broken kernels; the corpus only grows", faster, broken)
	}
}

func TestNewRuleMustNotRejectAKnownFasterKernel(t *testing.T) {
	rule := VerifierRule{ID: "ER-NO-FENCE", Pattern: `\btorch\.empty\(`, Description: "x", Severity: "error"}
	hits, skipped, err := checkNewRules([]VerifierRule{rule}, nil)
	if err != nil || len(skipped) > 0 {
		t.Fatal(skipped, err)
	}
	if !slices.ContainsFunc(hits, func(h string) bool { return strings.HasPrefix(h, "champion:") }) {
		t.Fatalf("a rule against torch.empty passed: %v", hits)
	}
	if hits, _, err = checkNewRules([]VerifierRule{rule}, []VerifierRule{rule}); err != nil || len(hits) > 0 {
		t.Fatalf("a rule that is live already is not judged again: %v, %v", hits, err)
	}
	rule.Backends = []string{"maca"}
	if hits, _, err = checkNewRules([]VerifierRule{rule}, nil); err != nil || slices.ContainsFunc(hits, func(h string) bool { return strings.Contains(h, "gfx1100") }) {
		t.Fatalf("a rule for MACA was tried on a ROCm kernel: %v, %v", hits, err)
	}
	// A broken kernel is no reason to refuse a rule.
	rule = VerifierRule{ID: "ER-NAME", Pattern: `\b_LOG2E\b`, Severity: "error"}
	if hits, _, err = checkNewRules([]VerifierRule{rule}, nil); err != nil || slices.ContainsFunc(hits, func(h string) bool { return strings.Contains(h, "918698e7a186") }) {
		t.Fatalf("a kernel that does not compile vouched for its code: %v, %v", hits, err)
	}
}

func TestAuditT0ListsFasterKernelsThatT0Rejects(t *testing.T) {
	client := newTestVerifier(t)
	const good = "import torch\n\ndef run(x):\n    return x + 1\n"
	const bad = "import torch\n\ndef run(x):\n    return missing(x)\n"
	const explained = "import torch\n\ndef run(x):\n    return x.to(torch.device('cuda'))\n"
	const sized = "import torch\n\ndef run(x):\n    out = torch.empty((4,), device=x.device)\n    n = int(out.sum().item())\n    return torch.empty((n,), device=x.device)\n"
	const nonzero = "import torch\n\ndef run(x):\n    return torch.nonzero(x)\n"

	dir := t.TempDir()
	var steps, runs []string
	add := func(op, run, verdict, src, base string, speedup float64) {
		blob := func(src string) (sha, rel string) {
			sum := sha256.Sum256([]byte(src))
			sha = hex.EncodeToString(sum[:])
			rel = filepath.Join("blobs", "sha256", sha[:2], sha+".py")
			p := filepath.Join(dir, datarsi.VisibilityPublic, rel)
			if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(p, []byte(src), 0o644); err != nil {
				t.Fatal(err)
			}
			return sha, rel
		}
		sha, rel := blob(src)
		psha, prel := blob(base)
		row, _ := json.Marshal(datarsi.CorpusStep{StepID: run + "-s1", RunID: run, OperatorID: op, ArchTag: "sm_89", Verdict: verdict,
			SourceSHA256: sha, BlobRelPath: rel, ParentSHA256: psha, ParentBlobRelPath: prel, SpeedupVsBase: speedup})
		steps = append(steps, string(row))
		row, _ = json.Marshal(datarsi.CorpusRun{RunID: run, BaselineSHA256: psha})
		runs = append(runs, string(row))
	}
	add("op_a", "r1", "GAIN", good, good, 2)
	add("op_a", "r2", "GAIN", bad, good, 3)
	add("op_a", "r3", "PASS_FASTER", bad, good, 4)
	add("op_a", "r4", "INCORRECT", bad+"\n", good, 5)
	add("silu_and_mul", "r5", "GAIN", explained, good, 6)
	add("op_a", "r6", "GAIN", explained+"\n", good, 1.5)
	add("moe", "r7", "GAIN", sized, nonzero, 9)
	for name, rows := range map[string][]string{datarsi.CorpusStepsFile: steps, datarsi.CorpusRunsFile: runs} {
		if err := os.WriteFile(filepath.Join(dir, datarsi.VisibilityPublic, name), []byte(strings.Join(rows, "\n")+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	got, err := AuditT0(client, dir, filepath.Join("..", "..", "hardware"))
	if err != nil {
		t.Fatal(err)
	}
	if got.FasterKernels != 5 || got.Explained != 1 || len(got.Rejected) != 2 {
		t.Fatalf("audit = %+v; want 5 distinct faster kernels, 1 explained and 2 unexplained rejections", got)
	}
	if r := got.Rejected[0]; r.StepID != "r3-s1" || r.Speedup != 4 || !slices.Equal(r.Errors, []string{"KP21 undefined-name"}) {
		t.Errorf("first rejection = %+v; want the fastest one of the kernel with the undefined name", r)
	}
	if r := got.Rejected[1]; r.StepID != "r6-s1" {
		t.Errorf("second rejection = %+v; a reason for silu_and_mul must not excuse another operator", r)
	}
}
