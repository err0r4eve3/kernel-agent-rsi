package search

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

const (
	sessionAttributionFile = "active_context_refs.json"
	stateLockWait          = 30 * time.Second
	maxPendingRefs         = 16
)

// workerAttribution is what one agent has read since its last settled submission.
type workerAttribution struct {
	PendingRefs []string        `json:"pending_refs,omitempty"`
	ReadKBCards map[string]bool `json:"read_kb_cards,omitempty"`
}

// sessionAttributionState is shared by every process of a campaign: the MCP server of each agent, the
// evaluation worker and the launcher. The embedded part belongs to an agent without a worker ID.
type sessionAttributionState struct {
	workerAttribution
	Workers map[string]*workerAttribution `json:"workers,omitempty"`
	// SourceWorkers names every worker that submitted a source, so that its settlement clears their refs.
	SourceWorkers      map[string][]string `json:"source_workers,omitempty"`
	CreditedSHAs       map[string]bool     `json:"credited_shas,omitempty"`
	BestGainPct        float64             `json:"best_gain_pct,omitempty"`
	HasBestGain        bool                `json:"has_best_gain,omitempty"`
	QuickTentativeRefs map[string][]string `json:"quick_tentative_refs,omitempty"`
	// AppliedDeliveries names the pending settlements that this state already includes.
	AppliedDeliveries map[string]bool `json:"applied_deliveries,omitempty"`
}

func (st *sessionAttributionState) worker(id string) *workerAttribution {
	w := &st.workerAttribution
	if id != "" {
		if st.Workers == nil {
			st.Workers = make(map[string]*workerAttribution)
		}
		if st.Workers[id] == nil {
			st.Workers[id] = &workerAttribution{}
		}
		w = st.Workers[id]
	}
	if w.ReadKBCards == nil {
		w.ReadKBCards = make(map[string]bool)
	}
	return w
}

// consume drops the settled refs of a source from each worker that submitted it. What a worker read later
// stays pending.
func (st *sessionAttributionState) consume(sourceSHA string, refs []string) {
	owners := st.SourceWorkers[sourceSHA]
	if len(owners) == 0 {
		owners = []string{""}
	}
	for _, id := range owners {
		w := st.worker(id)
		w.PendingRefs = slices.DeleteFunc(w.PendingRefs, func(r string) bool { return slices.Contains(refs, r) })
	}
	delete(st.SourceWorkers, sourceSHA)
}

func loadSessionAttribution(campaignDir string) (sessionAttributionState, error) {
	var st sessionAttributionState
	p := filepath.Join(campaignDir, sessionAttributionFile)
	b, err := os.ReadFile(p)
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return st, err
	}
	if err == nil {
		if uerr := json.Unmarshal(b, &st); uerr != nil {
			if werr := os.WriteFile(p+".corrupt", b, 0o644); werr != nil {
				return st, errors.Join(uerr, werr)
			}
			st = sessionAttributionState{}
		}
	}
	if st.SourceWorkers == nil {
		st.SourceWorkers = make(map[string][]string)
	}
	if st.CreditedSHAs == nil {
		st.CreditedSHAs = make(map[string]bool)
	}
	if st.QuickTentativeRefs == nil {
		st.QuickTentativeRefs = make(map[string][]string)
	}
	return st, nil
}

// updateSessionAttribution runs fn on the current state and stores the result. One file lock covers the
// whole read-modify-write, because several processes update the file.
func updateSessionAttribution(ctx context.Context, campaignDir string, fn func(st *sessionAttributionState)) error {
	if campaignDir == "" {
		return errors.New("session attribution: no campaign directory")
	}
	p := filepath.Join(campaignDir, sessionAttributionFile)
	return withStateLock(ctx, p, func() error {
		st, err := loadSessionAttribution(campaignDir)
		if err != nil {
			return err
		}
		fn(&st)
		b, err := json.Marshal(st)
		if err != nil {
			return err
		}
		return proc.WriteFileAtomic(p, b, 0o644)
	})
}

// withStateLock holds <path>.lock while fn reads and replaces path.
func withStateLock(ctx context.Context, path string, fn func() error) error {
	lctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), stateLockWait)
	defer cancel()
	unlock, err := proc.LockFile(lctx, path+".lock")
	if err != nil {
		return fmt.Errorf("lock %s: %w", filepath.Base(path), err)
	}
	defer unlock()
	return fn()
}

func appendRefs(dst []string, refs ...string) []string {
	for _, r := range refs {
		if r = strings.TrimSpace(r); r != "" && !slices.Contains(dst, r) {
			dst = append(dst, r)
		}
	}
	return dst
}

func addPendingSessionRefs(ctx context.Context, campaignDir, worker string, refs ...string) error {
	if len(refs) == 0 {
		return nil
	}
	return updateSessionAttribution(ctx, campaignDir, func(st *sessionAttributionState) {
		w := st.worker(worker)
		for _, ref := range refs {
			if id, ok := strings.CutPrefix(strings.TrimSpace(ref), "kb:"); ok && id != "" {
				w.ReadKBCards[id] = true
			}
		}
		w.PendingRefs = trimPendingRefs(appendRefs(w.PendingRefs, refs...))
	})
}

// trimPendingRefs keeps the newest references. One that can score outlives the ones that are only an audit trail,
// so a few searches do not push out the note that the agent opened.
func trimPendingRefs(refs []string) []string {
	for len(refs) > maxPendingRefs {
		i := slices.IndexFunc(refs, func(r string) bool { return len(adoptedRefs(nil, []string{r})) == 0 })
		refs = slices.Delete(refs, max(i, 0), max(i, 0)+1)
	}
	return refs
}

// contextRefsForSubmission returns the cited refs plus everything this worker read since its last settled
// submission. The caller stores them with the submission, and settlement uses only that stored list.
func contextRefsForSubmission(ctx context.Context, campaignDir, worker, sourceSHA string, explicit []string) ([]string, error) {
	refs := appendRefs(nil, explicit...)
	err := updateSessionAttribution(ctx, campaignDir, func(st *sessionAttributionState) {
		refs = appendRefs(refs, st.worker(worker).PendingRefs...)
		// Two workers may submit the same source: at once, or again after a noisy verdict.
		if worker != "" && sourceSHA != "" {
			st.SourceWorkers[sourceSHA] = appendRefs(st.SourceWorkers[sourceSHA], worker)
		}
	})
	return refs, err
}

func clearPendingSessionRefs(ctx context.Context, campaignDir, worker string) error {
	return updateSessionAttribution(ctx, campaignDir, func(st *sessionAttributionState) {
		st.worker(worker).PendingRefs = nil
	})
}

// recordSessionRefs notes what this agent has read. A failure costs the credit of these refs, not the call.
func (s *CampaignService) recordSessionRefs(ctx context.Context, campaignDir string, refs ...string) {
	if err := addPendingSessionRefs(ctx, campaignDir, s.WorkerID, refs...); err != nil {
		fmt.Fprintf(os.Stderr, "campaign %s: context refs were not kept: %v\n", filepath.Base(campaignDir), err)
	}
}

// recordShownCard notes a card whose text a hint already shows. The agent does not need the hint again, but only
// opening or citing the card makes it an adopted one.
func (s *CampaignService) recordShownCard(ctx context.Context, campaignDir, cardID string) {
	err := updateSessionAttribution(ctx, campaignDir, func(st *sessionAttributionState) {
		w := st.worker(s.WorkerID)
		w.ReadKBCards[cardID] = true
		w.PendingRefs = trimPendingRefs(appendRefs(w.PendingRefs, "kb"+hitSuffix+cardID))
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "campaign %s: context refs were not kept: %v\n", filepath.Base(campaignDir), err)
	}
}

func recalledSessionRefs(lh *longHorizonEngine) []string {
	refs := slices.Clone(lh.lastRecalledBulletIDs)
	for _, pid := range lh.lastRecalledPairIDs {
		if pid > 0 {
			refs = append(refs, fmt.Sprintf("pair:%d", pid))
		}
	}
	for _, eid := range lh.lastRecalledExpIDs {
		if eid = strings.TrimSpace(eid); eid != "" {
			refs = append(refs, "exp:"+eid)
		}
	}
	return refs
}
