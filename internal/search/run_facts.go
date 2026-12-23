package search

import (
	"context"
	"fmt"
	"math"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/orchestrate"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// caseInfoTimeout bounds case_info_cmd, which only reads workload files.
const caseInfoTimeout = 60 * time.Second

// evaluationLines states what the search selects by, how it times, and when a result counts as correct.
func (r *optimizeRun) evaluationLines() []string {
	obj := "objective: total_time (sum of case latencies, lower is better)"
	if objectiveName(r.cfg.ObjectiveMode) == "geomean" {
		obj = "objective: geomean of per-case speedups"
	}
	if len(r.cfg.CaseWeights) > 0 {
		var ws []string
		for _, cid := range r.cfg.Cases {
			if w, ok := r.cfg.CaseWeights[cid]; ok && w > 0 {
				ws = append(ws, fmt.Sprintf("%d:%g", cid, w))
			}
		}
		if len(ws) > 0 {
			obj += "; case weights " + strings.Join(ws, " ") + " (others 1)"
		}
	}
	lines := []string{obj}
	switch {
	case r.cfg.TimingMode == "warm":
		lines = append(lines, "timing: warm caches")
	case r.cfg.FlushBytes > 0:
		lines = append(lines, fmt.Sprintf("timing: cold, %d MiB flushed before every sample", r.cfg.FlushBytes>>20))
	}
	if r.cfg.Adapter != nil || r.cfg.T1Resident != nil {
		lines = append(lines, "correctness: the harness check must pass; when it writes oracle samples, the framework also requires "+funnel.OracleLimits())
	}
	return lines
}

// caseLines describes the shape of every case. case_info_cmd wins, because the harness knows its own
// workloads; then case_workloads; then the raw case_features.
func (r *optimizeRun) caseLines(ctx context.Context) []string {
	if len(r.cfg.CaseInfoCmd) > 0 {
		if lines, err := r.runCaseInfoCmd(ctx); err == nil && len(lines) > 0 {
			return lines
		} else if err != nil {
			r.recordFailureDigest("case_info_cmd: " + err.Error())
		}
	}
	var out []string
	for i, cid := range r.cfg.Cases {
		switch {
		case i < len(r.cfg.CaseWorkloads):
			out = append(out, fmt.Sprintf("case %d: %s", cid, describeWorkload(r.cfg.CaseWorkloads[i])))
		case i < len(r.cfg.CaseFeatures):
			out = append(out, fmt.Sprintf("case %d: features %v", cid, r.cfg.CaseFeatures[i]))
		}
	}
	return out
}

func (r *optimizeRun) runCaseInfoCmd(ctx context.Context) ([]string, error) {
	ids := make([]string, len(r.cfg.Cases))
	for i, cid := range r.cfg.Cases {
		ids[i] = strconv.Itoa(cid)
	}
	args := make([]string, len(r.cfg.CaseInfoCmd))
	for i, a := range r.cfg.CaseInfoCmd {
		args[i] = strings.ReplaceAll(a, "{cases}", strings.Join(ids, ","))
	}
	res, err := proc.RunIsolated(ctx, proc.RunOptions{Command: args, Env: adapter.HeldEnv(ctx), Timeout: caseInfoTimeout, GuardOrphans: true})
	if err != nil {
		return nil, fmt.Errorf("%w: %s", err, trimMax(string(res.Stderr), 300))
	}
	var lines []string
	for _, ln := range strings.Split(string(res.Stdout), "\n") {
		if ln = strings.TrimSpace(ln); ln != "" {
			lines = append(lines, ln)
		}
	}
	return lines, nil
}

func describeWorkload(w verify.AttentionWorkloadSpec) string {
	s := fmt.Sprintf("%s batch=%d heads_q=%d heads_kv=%d seq_q=%d seq_kv=%d head_dim_qk=%d head_dim_v=%d dtype_bytes=%d",
		w.OpType, w.Batch, w.NumHeadsQ, w.NumHeadsKV, w.SeqQ, w.SeqKV, w.HeadDimQK, w.HeadDimV, w.DtypeBytes)
	for _, o := range []struct {
		name string
		v    *uint64
	}{{"top_k", w.TopK}, {"head_dim_rope", w.HeadDimRoPE}, {"kv_dtype_bytes", w.KVDtypeBytes}, {"rope_dtype_bytes", w.RoPEDtypeBytes}, {"num_splits", w.NumSplits}} {
		if o.v != nil {
			s += fmt.Sprintf(" %s=%d", o.name, *o.v)
		}
	}
	if w.Causal {
		s += " causal"
	}
	return s
}

// initEpisodePrefix keeps episode IDs unique in a memory store that outlives the run. Candidate IDs
// restart at it00 without a state file, and the append-only store rejects an ID it already has.
func (r *optimizeRun) initEpisodePrefix() {
	r.episodePrefix = "opt-"
	if r.cfg.MemoryStore == nil {
		return
	}
	eps, err := r.cfg.MemoryStore.ListEpisodes()
	if err != nil {
		return
	}
	for _, ep := range eps {
		if strings.HasPrefix(ep.ID, "opt-") {
			r.episodePrefix = "opt-" + strconv.FormatInt(r.runStart.UnixMilli(), 36) + "-"
			return
		}
	}
}

// maxHistoryPerOutcome bounds the earlier gains, and separately the earlier failures, in the prompt.
const maxHistoryPerOutcome = 3

// historyLines lists what earlier runs measured on this control file, newest first. Screening episodes
// share few words with a kernel, so text search alone misses them; it is only the fallback. The brief
// already carries the text search, but a PrefixSession never sends the brief.
func (r *optimizeRun) historyLines(query string) []string {
	if r.cfg.MemoryStore == nil {
		return nil
	}
	var out []string
	if eps, err := r.cfg.MemoryStore.ListEpisodes(); err == nil {
		control := filepath.Base(r.cfg.ControlPath)
		left := map[bool]int{true: maxHistoryPerOutcome, false: maxHistoryPerOutcome}
		for i := len(eps) - 1; i >= 0; i-- {
			ep := eps[i]
			gain := ep.Verdict == "GAIN"
			if ep.Parent != control || ep.Diff == "" || left[gain] == 0 {
				continue
			}
			left[gain]--
			out = append(out, fmt.Sprintf("%s (%s) on cases %v: %s; diff: %s", ep.Verdict, ep.Family, ep.Cases, trimMax(ep.Summary, 160), diffBody(ep.Diff)))
		}
	}
	if len(out) > 0 || !r.usesPrefixSession() {
		return out
	}
	hits, err := r.cfg.MemoryStore.Recall(query, 4)
	if err != nil {
		return nil
	}
	for _, h := range hits {
		out = append(out, fmt.Sprintf("[%s] %s: %s", h.ID, trimMax(h.Title, 80), trimMax(h.Snippet, 400)))
	}
	return out
}

// diffBody keeps only the changed lines of a unified diff, on one line.
func diffBody(diff string) string {
	var keep []string
	for _, ln := range strings.Split(diff, "\n") {
		if strings.HasPrefix(ln, "---") || strings.HasPrefix(ln, "+++") || (!strings.HasPrefix(ln, "+") && !strings.HasPrefix(ln, "-")) {
			continue
		}
		keep = append(keep, ln)
	}
	return trimMax(strings.Join(keep, " | "), 320)
}

// usesPrefixSession reports whether requests are built from a PrefixSession instead of the brief.
func (r *optimizeRun) usesPrefixSession() bool {
	if r.cfg.EnablePrefixSession != nil {
		return *r.cfg.EnablePrefixSession
	}
	_, ok := r.cfg.Proposer.(*OpenAICompatProposer)
	return ok
}

// toolTrial is one draft that the model measured during a tool-loop proposal.
type toolTrial struct {
	source  string
	outcome string
}

// trialLog collects the measured drafts of one proposal, so that the next proposal can learn from the
// drafts that were not submitted.
type trialLog struct{ trials []toolTrial }

func (l *trialLog) wrap(fn func(context.Context, string, []int) (any, error)) func(context.Context, string, []int) (any, error) {
	if fn == nil {
		return nil
	}
	return func(ctx context.Context, src string, cases []int) (any, error) {
		out, err := fn(ctx, src, cases)
		if m, ok := out.(map[string]any); ok && err == nil {
			for i, t := range l.trials { // keep one entry per draft: the latest measurement
				if t.source == src {
					l.trials = append(l.trials[:i], l.trials[i+1:]...)
					break
				}
			}
			l.trials = append(l.trials, toolTrial{source: src, outcome: describeQuickEval(m)})
		}
		return out, err
	}
}

// lines renders the drafts other than the parent and the submitted one.
func (l *trialLog) lines(parentID, parent, submitted string) []string {
	var out []string
	for _, t := range l.trials {
		h := orchestrate.CanonicalSourceHash(t.source)
		if h == orchestrate.CanonicalSourceHash(parent) || (submitted != "" && h == orchestrate.CanonicalSourceHash(submitted)) {
			continue
		}
		diff, _, _ := compactParentDiff(parent, t.source)
		out = append(out, fmt.Sprintf("draft of %s: %s\n%s", parentID, t.outcome, clipBlock(diff, maxTrialDiffBytes)))
	}
	return out
}

func describeQuickEval(m map[string]any) string {
	if passed, _ := m["passed"].(bool); !passed {
		why := ""
		if errs, ok := m["errors"].([]string); ok && len(errs) > 0 {
			why = errs[0]
		} else if s, ok := m["error"].(string); ok {
			why = s
		} else if s, ok := m["error_stage"].(string); ok {
			why = s
		}
		return "FAILED " + trimMax(why, 200)
	}
	per, _ := m["per_case"].(map[string]any)
	ids := make([]int, 0, len(per))
	for k := range per {
		if n, err := strconv.Atoi(k); err == nil {
			ids = append(ids, n)
		}
	}
	sort.Ints(ids)
	var parts []string
	for _, id := range ids {
		if e, ok := per[strconv.Itoa(id)].(map[string]any); ok {
			if sp, ok := e["speedup"].(float64); ok {
				parts = append(parts, fmt.Sprintf("%d:%.2fx", id, sp))
			}
		}
	}
	s := "correct"
	if sp, ok := m["objective_speedup"].(float64); ok && !math.IsNaN(sp) {
		s += fmt.Sprintf(", %v speedup %.3fx", m["objective"], sp)
	}
	if len(parts) > 0 {
		s += " [" + trimMax(strings.Join(parts, " "), 160) + "]"
	}
	if all, _ := m["all_cases"].(bool); !all {
		s += " (some cases only)"
	}
	return s
}
