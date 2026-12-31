package search

import (
	"bytes"
	"encoding/json"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

// An agent pays for every reply once in full and again, at the cache price, in each later turn. The AgentView
// methods leave out what the same reply or the request already says. The ledger, the CLI and Go callers keep
// the full reply, and no field changes its meaning.

const agentRubricEvidence = 4

// AgentView is the reply of campaign_submit and campaign_result on the wire.
func (r SubmissionReply) AgentView() any {
	r.SubmissionView = r.SubmissionView.agentView()
	r.Hypothesis = "" // the agent wrote it in the request
	r.Budget = r.Budget.agentView()
	if r.NextState != nil {
		ns := *r.NextState
		if ns.ParentID != r.ID {
			ns.ParentPath = "" // not a new parent: the reply that made it one, or campaign_next, gave the path
		}
		ns.ArchivePivot = ns.ArchivePivot.agentView(r.NextStep)
		ns.RoutedTier = "" // for the launcher, which reads route_state.json
		r.NextState = &ns
	}
	return r
}

// AgentView is the reply of campaign_start and campaign_next on the wire. Lagging cases are IDs, as they are in
// next_state, because their rows are in cases.
func (v CampaignNextView) AgentView() any {
	wire := struct {
		CampaignNextView
		LaggingCases []int `json:"lagging_cases,omitempty"`
	}{CampaignNextView: v}
	for _, c := range v.LaggingCases {
		wire.LaggingCases = append(wire.LaggingCases, c.Case)
	}
	wire.Budget = v.Budget.agentView()
	wire.ArchivePivot = v.ArchivePivot.agentView(v.NextStep)
	wire.Recent, wire.InFlight = agentViews(v.Recent), agentViews(v.InFlight)
	wire.BehavioralRubrics = make([]rsi.BehavioralRubric, len(v.BehavioralRubrics))
	for i, r := range v.BehavioralRubrics {
		r.Applicability = "" // it applies, or it would not be in the reply
		r.EvidenceIDs = r.EvidenceIDs[max(0, len(r.EvidenceIDs)-agentRubricEvidence):]
		wire.BehavioralRubrics[i] = r
	}
	return wire
}

var (
	_ tools.AgentViewer = SubmissionReply{}
	_ tools.AgentViewer = CampaignNextView{}
)

func agentViews(in []SubmissionView) []SubmissionView {
	out := make([]SubmissionView, len(in))
	for i, s := range in {
		out[i] = s.agentView()
	}
	return out
}

func (s SubmissionView) agentView() SubmissionView {
	s.SourceSHA256 = "" // no tool takes it; submissions go by ID
	s.Result = agentResult(s.Result)
	return s
}

func (b CampaignBudget) agentView() CampaignBudget {
	if b.RawWallSeconds == b.WallSecondsUsed {
		b.RawWallSeconds = 0
	}
	return b
}

// agentView drops the path, because campaign_restore_parent and parent= take the ID, and a reason that next_step
// gives too.
func (p *ArchivePivotSuggestion) agentView(nextStep string) *ArchivePivotSuggestion {
	if p == nil {
		return nil
	}
	c := *p
	c.SourcePath = ""
	if strings.Contains(nextStep, c.Why) {
		c.Why = ""
	}
	return &c
}

// agentResult removes the second copy of a number from a quick result. A failed case keeps its row.
func agentResult(raw json.RawMessage) json.RawMessage {
	raw = plainJSON(raw)
	var doc map[string]json.RawMessage
	if len(raw) == 0 || json.Unmarshal(raw, &doc) != nil {
		return raw
	}
	// full_report_path points inside .karsi/, which workspace sandbox hooks block; errors and worst_cases are inline.
	hadFullReport := doc["full_report_path"] != nil
	delete(doc, "full_report_path")
	if doc["case_us"] == nil {
		if !hadFullReport {
			return raw
		}
		return mustRaw(doc, raw)
	}
	if bytes.Equal(doc["geomean_speedup"], doc["objective_speedup"]) {
		delete(doc, "geomean_speedup")
	}
	if doc["weighted_sol_pct"] != nil {
		delete(doc, "weighted_sol")
	}
	if doc["all_cases"] != nil {
		delete(doc, "subset_only") // its opposite
	}
	if string(doc["passed"]) == "true" {
		delete(doc, "gate")
	}
	var buckets []map[string]json.RawMessage
	if json.Unmarshal(doc["buckets"], &buckets) == nil {
		for _, b := range buckets {
			if b["sol_pct"] != nil {
				delete(b, "weighted_sol")
			}
		}
		doc["buckets"] = mustRaw(buckets, doc["buckets"])
	}
	var worst []map[string]json.RawMessage
	if json.Unmarshal(doc["worst_cases"], &worst) == nil {
		// speedups and case_us list every case, so a row is news only when it failed or says more than they do.
		plain := string(doc["passed"]) == "true" && doc["speedups"] != nil && string(doc["verdict"]) != `"PASS_SLOWER_ON_TAIL"`
		for _, w := range worst {
			if bytes.Equal(w["gpu_event_us"], w["us"]) {
				delete(w, "gpu_event_us")
			}
			for k := range w {
				plain = plain && slices.Contains([]string{"id", "correct", "us", "speedup"}, k)
			}
		}
		if plain {
			delete(doc, "worst_cases")
		} else {
			doc["worst_cases"] = mustRaw(worst, doc["worst_cases"])
		}
	}
	return mustRaw(doc, raw)
}

var htmlEscapes = map[string]byte{"003c": '<', "003e": '>', "0026": '&'}

// plainJSON undoes the HTML escapes that the ledger stored. A backslash that belongs to the text stays.
func plainJSON(raw json.RawMessage) json.RawMessage {
	if !bytes.Contains(raw, []byte(`\u00`)) {
		return raw
	}
	out := make([]byte, 0, len(raw))
	for i := 0; i < len(raw); i++ {
		if raw[i] != '\\' || i+1 >= len(raw) {
			out = append(out, raw[i])
			continue
		}
		if raw[i+1] == 'u' && i+6 <= len(raw) {
			if c, ok := htmlEscapes[string(raw[i+2:i+6])]; ok {
				out = append(out, c)
				i += 5
				continue
			}
		}
		out = append(out, raw[i], raw[i+1])
		i++
	}
	return out
}

func mustRaw(v any, fallback json.RawMessage) json.RawMessage {
	b, err := tools.MarshalPlain(v)
	if err != nil {
		return fallback
	}
	return b
}
