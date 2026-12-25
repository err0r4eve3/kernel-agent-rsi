package search

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestEligibleForGateRetest(t *testing.T) {
	// Guardrail-rejected submission should wake up under a relaxed non-guardrail gate when gain >= floor.
	prev := store.Submission{
		DedupKey:   "score|sha1|root|[]",
		ResultJSON: `{"verdict":"GUARDRAIL_REJECT","gain_pct":1.2}`,
	}
	if !eligibleForGateRetest(prev, "geomean:default:0.50", 0.5) {
		t.Fatalf("expected guardrail-rejected candidate with 1.2%% gain to wake under default gate")
	}
	if eligibleForGateRetest(prev, "geomean:guardrail:0.50", 0.5) {
		t.Fatalf("must not wake under the same guardrail rule")
	}
	// Exact same explicit gate signature must never bypass dedup.
	sameGate := store.Submission{
		DedupKey:   "score|sha1|root|[]|gate=geomean:default:0.50",
		ResultJSON: `{"verdict":"NO_GAIN","gain_pct":0.1}`,
	}
	if eligibleForGateRetest(sameGate, "geomean:default:0.50", 0.5) {
		t.Fatalf("must not bypass dedup when gate signature matches")
	}
	// Different explicit gate signature wakes up.
	if !eligibleForGateRetest(sameGate, "geomean:default:0.40", 0.4) {
		t.Fatalf("expected candidate measured under 0.50 gate to wake under 0.40 gate")
	}
}

func TestRestoreParentRestoresRootAndRejectsSymlink(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	root := filepath.Join(dir, "karsi-root")
	work := filepath.Join(dir, "work")
	if err := os.MkdirAll(work, 0o755); err != nil {
		t.Fatal(err)
	}
	baselineSrc := "__global__ void base_kernel() {}\n"
	basePath := filepath.Join(dir, "base.cu")
	if err := os.WriteFile(basePath, []byte(baselineSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(dir, "spec.json")
	specBytes, _ := json.Marshal(adapter.CmdAdapterSpec{BenchCmd: []string{"true"}})
	if err := os.WriteFile(specPath, specBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	svc := &CampaignService{
		Root: root,
		Prepare: func(tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				Optimize: OptimizeConfig{
					ControlPath: basePath,
					Cases:       []int{1},
					ArchSpec:    &verify.ArchSpec{Name: "maca"},
				},
				AdapterSpec: specPath,
			}, []string{specPath}, nil
		},
		Connect: func(spec CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := spec.Optimize
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{"true"}}
			return cfg, func() {}, nil
		},
		WorkerCmd: []string{"true"},
	}
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "restore-test", AdapterSpec: specPath}); err != nil {
		t.Fatalf("Start: %v", err)
	}
	draft := filepath.Join(work, "draft.cu")
	if err := os.WriteFile(draft, []byte("// broken draft\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	// Reject symlink target.
	link := filepath.Join(work, "link.cu")
	if err := os.Symlink(draft, link); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.RestoreParent(ctx, tools.CampaignRestoreArgs{Campaign: "restore-test", Path: link, Parent: "root"}); err == nil {
		t.Fatalf("expected symlink refusal")
	}
	// Reject mismatched extension.
	wrongExt := filepath.Join(work, "draft.py")
	if err := os.WriteFile(wrongExt, []byte("x = 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.RestoreParent(ctx, tools.CampaignRestoreArgs{Campaign: "restore-test", Path: wrongExt, Parent: "root"}); err == nil {
		t.Fatalf("expected extension mismatch refusal")
	}
	// Restore root baseline atomically.
	out, err := svc.RestoreParent(ctx, tools.CampaignRestoreArgs{Campaign: "restore-test", Path: draft, Parent: "root"})
	if err != nil {
		t.Fatalf("RestoreParent: %v", err)
	}
	m := out.(map[string]any)
	if m["restored_parent"] != "root" {
		t.Fatalf("unexpected restored_parent: %+v", m)
	}
	got, _ := os.ReadFile(draft)
	if string(got) != baselineSrc {
		t.Fatalf("got %q, want %q", string(got), baselineSrc)
	}
	// Silence unused import if ledger contract changes.
	_ = campaign.PurposeQuick
}
