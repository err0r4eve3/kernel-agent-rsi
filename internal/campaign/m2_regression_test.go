package campaign

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestS06_SubmitAndMarkSettlingDoNotSwallowErrors(t *testing.T) {
	ctx := context.Background()
	tmp := t.TempDir()
	db, err := store.Open(filepath.Join(tmp, "campaign.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	basePath := filepath.Join(tmp, "base.c")
	candPath := filepath.Join(tmp, "cand.c")
	sealPath := filepath.Join(tmp, "seal.txt")
	_ = os.WriteFile(basePath, []byte("int base(void) { return 0; }\n"), 0o644)
	_ = os.WriteFile(candPath, []byte("int cand(void) { return 1; }\n"), 0o644)
	_ = os.WriteFile(sealPath, []byte("seal"), 0o644)

	campDir := filepath.Join(tmp, "camp")
	l, err := StartLedger(ctx, db, StartOptions{
		ID:           "camp-s06",
		Dir:          campDir,
		BaselinePath: basePath,
		SealFiles:    []string{sealPath},
	})
	if err != nil {
		t.Fatal(err)
	}

	// Block settling directory creation by placing a regular file at l.Dir/settling.
	if err := os.WriteFile(filepath.Join(campDir, "settling"), []byte("blocker"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := l.markSettling("sub-1", "job-1"); err == nil {
		t.Fatalf("expected markSettling error when settling path is blocked by file")
	}

	// Submit the candidate (uses clean settling path after removing blocker), then verify RunWorker
	// aborts BEFORE marking the submission done if markSettling fails.
	_ = os.Remove(filepath.Join(campDir, "settling"))
	l.WorkerCmd = []string{"true"}
	t.Cleanup(func() {
		_ = l.Stop(context.Background(), "cleanup")
		if q, qerr := l.queue(); qerr == nil {
			_, _ = q.Drain(2*time.Second, 20*time.Millisecond)
		}
	})
	sub, _, err := l.Submit(ctx, SubmitRequest{
		Path:    candPath,
		Purpose: PurposeQuick,
		Cases:   []int{1},
	})
	if err != nil {
		t.Fatalf("Submit failed: %v", err)
	}
	// Put blocker back so RunWorker's markSettling fails after evalOne succeeds.
	if err := os.WriteFile(filepath.Join(campDir, "settling"), []byte("blocker"), 0o644); err != nil {
		t.Fatal(err)
	}
	err = l.RunWorker(ctx, "job-w1", func(ctx context.Context, s store.Submission, sourcePath string) (Evaluation, error) {
		return Evaluation{
			SubmissionOutcome: store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: `{"verdict":"GAIN"}`},
			OnAccepted:        func(context.Context) {},
		}, nil
	})
	if err == nil {
		t.Fatalf("expected RunWorker error when markSettling fails")
	}
	got, err := db.GetSubmission(ctx, sub.ID)
	if err != nil {
		t.Fatal(err)
	}
	if got.State == store.SubmissionDone {
		t.Fatalf("submission must not be marked done when markSettling failed")
	}
}
