package search

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestRejectAblationDraftAllowsUnlaunchedTritonKernel(t *testing.T) {
	v, err := verify.NewClient("")
	if err != nil {
		t.Skipf("karsi-verify binary not available: %v", err)
	}
	defer v.Close()
	// Exact W6L-muse ablation pattern: stage-2 combine kernel defined, launch stubbed out.
	src := `import torch
import triton
import triton.language as tl

@triton.jit
def _stage1_kernel(x_ptr, y_ptr, N: tl.constexpr):
    i = tl.arange(0, N)
    tl.store(y_ptr + i, tl.load(x_ptr + i))

@triton.jit
def _stage2_combine(y_ptr, out_ptr, N: tl.constexpr):
    i = tl.arange(0, N)
    tl.store(out_ptr + i, tl.load(y_ptr + i))

def run(x):
    y = torch.empty_like(x)
    _stage1_kernel[(1,)](x, y, N=64)
    # _stage2_combine[(1,)](y, y, N=64)  # ablated
    return y
`
	r := &optimizeRun{
		ext: ".py",
		cfg: OptimizeConfig{Verifier: v},
	}
	if rej := r.rejectDraft(src); rej == nil {
		t.Fatalf("expected normal rejectDraft to block unlaunched @triton.jit kernel (KP21)")
	}
	if rej := r.rejectAblationDraft(src); rej != nil {
		t.Fatalf("expected rejectAblationDraft to allow unlaunched @triton.jit kernel during ablation, got %+v", rej)
	}
	// Broken delimiter syntax must still be rejected even during ablation.
	broken := src + "\ndef broken(:\n"
	if rej := r.rejectAblationDraft(broken); rej == nil {
		t.Fatalf("expected rejectAblationDraft to reject broken delimiter syntax")
	}
}

func TestIsAncestorInArchiveSuppressesFalseRestoreFriction(t *testing.T) {
	arch := &Archive{
		byID: map[string]*Candidate{
			"root":  {ID: "root", ParentID: ""},
			"s0002": {ID: "s0002", ParentID: "root"},
			"s0004": {ID: "s0004", ParentID: "s0002"},
			"s0007": {ID: "s0007", ParentID: "s0004"},
			"s0010": {ID: "s0010", ParentID: "s0007"},
			"s0005": {ID: "s0005", ParentID: "s0002"},
		},
	}
	if !isAncestorInArchive(arch, "s0004", "s0010") {
		t.Fatalf("expected s0004 to be recognized as ancestor of s0010")
	}
	if isAncestorInArchive(arch, "s0007", "s0005") {
		t.Fatalf("expected sibling s0005 not to be a descendant of s0007")
	}
	if isAncestorInArchive(arch, "s0010", "s0004") {
		t.Fatalf("expected older parent s0004 not to be a descendant of s0010")
	}
}

func TestMatchesAblateSubmissionDetectsDirtyWorkspace(t *testing.T) {
	ctx := context.Background()
	db, err := store.Open(filepath.Join(t.TempDir(), "test.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c1", Name: "dsa", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "c1", BaselineSHA256: "abc"}); err != nil {
		t.Fatal(err)
	}
	ablateSrc := "# ablated kernel draft\n"
	cleanSrc := "# clean parent kernel\n"
	if _, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID:           "c1-s0009",
		CampaignID:   "c1",
		DedupKey:     "k1",
		Purpose:      campaign.PurposeAblate,
		ParentID:     "root",
		SourceSHA256: hashContent(ablateSrc),
		SourceExt:    ".py",
		State:        store.SubmissionDone,
	}); err != nil {
		t.Fatal(err)
	}
	if !matchesAblateSubmission(ctx, db, "c1", ablateSrc) {
		t.Fatalf("expected matchesAblateSubmission to detect prior ablation draft")
	}
	if matchesAblateSubmission(ctx, db, "c1", cleanSrc) {
		t.Fatalf("expected matchesAblateSubmission to return false for clean parent")
	}
}
