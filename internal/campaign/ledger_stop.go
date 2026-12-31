package campaign

import (
	"context"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/queue"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// Stop voids queued and currently running submissions (so user-initiated stops never charge infra GPU ms)
// and terminates active worker jobs.
func (l *Ledger) Stop(ctx context.Context, reason string) error {
	return l.stopSubmissions(ctx, reason, false)
}

// StopSearch voids queued and running non-confirmation search submissions while keeping any active
// PurposeConfirm re-test running so repeated campaign_finish(stop=true) calls join the in-flight re-test.
func (l *Ledger) StopSearch(ctx context.Context, reason string) error {
	return l.stopSubmissions(ctx, reason, true)
}

func (l *Ledger) stopSubmissions(ctx context.Context, reason string, preserveConfirm bool) error {
	if strings.TrimSpace(reason) == "" {
		reason = "stopped"
	}
	settleCtx := context.WithoutCancel(ctx)
	open, err := l.DB.ListSubmissions(settleCtx, l.ID, "")
	if err != nil {
		return err
	}
	keepJobs := make(map[string]bool)
	var keepPrefixes []string
	for _, s := range open {
		if s.State == store.SubmissionQueued || s.State == store.SubmissionRunning {
			if preserveConfirm && s.Purpose == store.PurposeConfirm {
				if s.WorkerJob != "" {
					keepJobs[s.WorkerJob] = true
				}
				keepPrefixes = append(keepPrefixes, s.ID+"-w")
				continue
			}
			if _, err := l.DB.FinishSubmission(settleCtx, s.ID, store.SubmissionOutcome{State: store.SubmissionVoid, Reason: reason}); err != nil {
				return err
			}
		}
	}
	q, err := l.queue()
	if err != nil {
		return err
	}
	st, err := q.Tick()
	if err != nil {
		return err
	}
	for _, j := range st.Jobs {
		if (j.State == queue.StateRunning || j.State == queue.StateQueued) && !isPreservedConfirmJob(j.ID, keepJobs, keepPrefixes) {
			if err := q.Kill(j.ID); err != nil {
				return err
			}
		}
	}
	if len(keepJobs) == 0 && len(keepPrefixes) == 0 {
		if _, cerr := l.DB.CloseStaleSchedulerJobs(settleCtx, l.ID, reason); cerr != nil {
			return cerr
		}
	}
	return l.Pump(settleCtx)
}

func isPreservedConfirmJob(jobID string, keepJobs map[string]bool, keepPrefixes []string) bool {
	if keepJobs[jobID] {
		return true
	}
	for _, pref := range keepPrefixes {
		if strings.HasPrefix(jobID, pref) {
			return true
		}
	}
	return false
}
