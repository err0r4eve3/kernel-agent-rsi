package datarsi

import (
	"cmp"
	"fmt"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// recurringCampaigns is how many campaigns must hit a friction before it deserves an enforced rule.
const (
	recurringCampaigns             = 2
	frictionScreenCostCeilingRatio = 1.03
)

// FrictionGroup is one workflow problem across all audited campaigns.
type FrictionGroup struct {
	Signature              string                `json:"signature"`
	PatternKey             string                `json:"pattern_key,omitempty"`
	Source                 string                `json:"source"`
	Kind                   string                `json:"kind"`
	TargetAltitude         string                `json:"target_altitude,omitempty"`
	TraceVerified          bool                  `json:"trace_verified"`
	TraceMismatchCount     int                   `json:"trace_mismatch_count,omitempty"`
	EfficiencyGateRequired bool                  `json:"efficiency_gate_required,omitempty"`
	EfficiencyGatePassed   *bool                 `json:"efficiency_gate_passed,omitempty"`
	EfficiencyGateReason   string                `json:"efficiency_gate_reason,omitempty"`
	Text                   string                `json:"text"`
	Hits                   int64                 `json:"hits"`
	Open                   bool                  `json:"open"`
	Campaigns              []string              `json:"campaigns,omitempty"`
	Submissions            []string              `json:"submissions,omitempty"`
	Causes                 []string              `json:"reported_causes,omitempty"` // what agents said about it
	Rubric                 *rsi.BehavioralRubric `json:"rubric,omitempty"`
	Escalation             *FrameworkRSIAction   `json:"escalation,omitempty"`
	campaigns              map[string]bool       // ledger and campaign: two ledgers may use one campaign ID
}

type frictionGroups map[string]*FrictionGroup

func verifyFrictionTrace(f store.Friction, subByID map[string]store.Submission) bool {
	if len(f.Submissions) == 0 || subByID == nil {
		return true
	}
	if f.Source == store.FrictionEngine && strings.HasPrefix(f.Signature, "slow-failure:") {
		for _, sid := range f.Submissions {
			sub, ok := subByID[sid]
			if !ok {
				return true
			}
			if sub.NetEvalDuration() >= store.SlowFailureNetThreshold {
				return true
			}
		}
		return false
	}
	if f.Source != store.FrictionAgent {
		return true
	}
	for _, sid := range f.Submissions {
		sub, ok := subByID[sid]
		if !ok || (f.CampaignID != "" && sub.CampaignID != "" && sub.CampaignID != f.CampaignID) {
			return false
		}
		if !sub.Terminal() || sub.State == store.SubmissionVoid {
			return false
		}
	}
	return true
}

func (gs frictionGroups) add(ledger string, rows []store.Friction, knownSubs ...map[string]store.Submission) {
	var subIndex map[string]store.Submission
	if len(knownSubs) > 0 {
		subIndex = knownSubs[0]
	}
	byID := make(map[int64]*FrictionGroup, len(rows))
	for _, f := range rows {
		verified := verifyFrictionTrace(f, subIndex)
		key := f.Source + "\x00" + f.Signature
		g := gs[key]
		if g == nil {
			pkey := f.PatternKey
			if pkey == "" {
				pkey = store.DerivePatternKey(f.Kind, f.Tool, f.Signature, f.Text, "")
			}
			g = &FrictionGroup{
				Signature:      f.Signature,
				PatternKey:     pkey,
				Source:         f.Source,
				Kind:           f.Kind,
				TargetAltitude: store.DefaultFrictionAltitude(f.Kind, f.Signature),
				TraceVerified:  verified,
				campaigns:      make(map[string]bool),
			}
			gs[key] = g
		}
		byID[f.ID] = g
		if g.Text == "" || verified {
			g.Text = f.Text
		}
		if !verified {
			g.TraceMismatchCount++
			g.TraceVerified = false
			continue
		}
		g.Hits += f.Hits
		g.Open = g.Open || f.Status == "open"
		if id := ledger + "\x00" + f.CampaignID; f.CampaignID != "" && !g.campaigns[id] {
			g.campaigns[id] = true
			g.Campaigns = append(g.Campaigns, f.CampaignID)
		}
		g.Submissions = append(g.Submissions, f.Submissions...)
		g.TraceVerified = g.TraceMismatchCount == 0
	}
	for _, f := range rows {
		if g := byID[f.AboutID]; g != nil && f.Source == store.FrictionAgent {
			tag := ""
			if !verifyFrictionTrace(f, subIndex) {
				tag = " [unverified-trace]"
			}
			g.Causes = append(g.Causes, f.Text+" ["+f.Evidence+"]"+tag)
		}
	}
}

// sorted returns the groups, the most widespread first. A problem that is open, trace-verified, and recurs
// across campaigns gets an altitude-routed proposal gated by EfficiencyGate.
func (gs frictionGroups) sorted() []FrictionGroup {
	reg := &rsi.EnforcerRegistry{Entries: make(map[string]rsi.EnforcerEntry)}
	for key, g := range gs {
		if g.Open && g.TraceVerified {
			reg.Entries[key] = rsi.EnforcerEntry{RuleID: key, Title: g.Text, Tier: rsi.TierProse, EvidenceEpisodes: g.Campaigns}
		}
	}
	for _, e := range reg.FindEscalationCandidates(recurringCampaigns) {
		g := gs[e.RuleID]
		evidence := g.Submissions
		if len(evidence) == 0 {
			evidence = g.Campaigns
		}
		evidence = evidence[:min(len(evidence), 8)]
		r := frictionRubric(g, evidence)
		if rsi.ValidateBehavioralRubric(r) != nil {
			continue
		}
		g.Rubric = &r
		g.EfficiencyGateRequired = true
		alt := g.TargetAltitude
		if alt == "" {
			alt = store.DefaultFrictionAltitude(g.Kind, g.Signature)
		}
		g.Escalation = &FrameworkRSIAction{
			Layer: string(rsi.TierGuard), Category: "recurring-friction", TargetOwner: "framework:" + alt, EvidenceIDs: evidence,
			Summary: fmt.Sprintf("[altitude=%s] Fix at tool Poka-Yoke or strongest layer (guard > lint > gate > prose); replay %s as failing regression fixture and pass EfficiencyGate (<=%.2fx tokens, no Caveman paradox). Boundary: %s",
				alt, evidence[0], frictionScreenCostCeilingRatio, r.Boundary),
		}
	}
	out := make([]FrictionGroup, 0, len(gs))
	for _, g := range gs {
		out = append(out, *g)
	}
	slices.SortFunc(out, func(a, b FrictionGroup) int {
		return cmp.Or(cmp.Compare(len(b.Campaigns), len(a.Campaigns)), cmp.Compare(b.Hits, a.Hits), cmp.Compare(a.Source+a.Signature, b.Source+b.Signature))
	})
	return out
}

// frictionRubric states the wanted behavior for a kind of friction, and when the rule must not fire.
func frictionRubric(g *FrictionGroup, evidence []string) rsi.BehavioralRubric {
	r := rsi.BehavioralRubric{ID: "friction:" + g.Signature, EvidenceIDs: evidence}
	name, _, _ := strings.Cut(g.Signature, ":")
	switch {
	case g.Source == store.FrictionAgent:
		r.Behavior = "Remove the reported workflow obstacle instead of leaving each session to work around it"
		r.Applicability = "Agents of several campaigns reported the same obstacle with verified trace evidence"
		r.Boundary = "The reported cause is a fault of the submitted kernel, or its trace evidence cannot be reproduced"
	case name == "slow-failure":
		r.Behavior = "Run the cheap checks that can reject a kernel before slow setup work"
		r.Applicability = "Failures of the same kind keep arriving after a long evaluation"
		r.Boundary = "The time went into the kernel itself, for example a hang or a large reference computation"
	case name == "noisy-timing":
		r.Behavior = "Stabilize the measurement before asking an agent to judge or repeat a kernel"
		r.Applicability = "Timing verdicts stay inconclusive across campaigns on the same setup"
		r.Boundary = "The change is smaller than the noise floor of a healthy device"
	case name == "t0-repeat":
		r.Behavior = "State the violated static rule and a legal alternative at the first rejection"
		r.Applicability = "Static rules reject consecutive submissions of one agent"
		r.Boundary = "The agent repeats an edit that the rule correctly forbids and already explained"
	case name == "quick-score-flip":
		r.Behavior = "Let the quick check fail for whatever later fails the full judgement"
		r.Applicability = "Quick winners lose in the full judgement with unchanged source"
		r.Boundary = "The loss comes from cases that the quick run was told to leave out"
	case name == "stuck-loop":
		r.Behavior = "Interrupt identical resubmissions or A-B-A-B source oscillation and redirect to a distinct mechanism family"
		r.Applicability = "An agent resubmits unchanged source hashes or alternates between two prior hashes without gain"
		r.Boundary = "Intentional calibration reruns or fresh-seed confirmation checks issued by the engine"
	case name == "infra":
		r.Behavior = "Detect the broken environment before a submission is accepted"
		r.Applicability = "Evaluations fail for the same environment reason"
		r.Boundary = "The device was taken away on purpose, for example by a reboot or another user"
	default:
		r.Behavior = "Make the tool accept the call or name the exact correct call in its error"
		r.Applicability = "Agents of several campaigns get the same tool error"
		r.Boundary = "The error guards a sealed file, an allowed root or a budget"
	}
	return r
}

func renderFrictions(sb *strings.Builder, groups []FrictionGroup) {
	if len(groups) == 0 {
		return
	}
	cell := func(s string, n int) string {
		return strings.ReplaceAll(strings.ReplaceAll(clipText(s, n), "|", "\\|"), "\n", " ")
	}
	sb.WriteString("\n## 3. Workflow Frictions\n\n| Friction | Pattern | Altitude | Source | Kind | Campaigns | Hits | TraceVerified | Open | Reported causes | Proposal |\n|---|---|---|---|---|---:|---:|---|---|---|---|\n")
	for _, g := range groups {
		proposal := ""
		if g.Escalation != nil {
			proposal = g.Escalation.Summary
		}
		alt := g.TargetAltitude
		if alt == "" {
			alt = store.DefaultFrictionAltitude(g.Kind, g.Signature)
		}
		fmt.Fprintf(sb, "| %s | `%s` | `%s` | `%s` | `%s` | %d | %d | %v | %v | %s | %s |\n",
			cell(g.Text, 160), cell(g.PatternKey, 64), alt, g.Source, g.Kind, len(g.Campaigns), g.Hits, g.TraceVerified, g.Open, cell(strings.Join(g.Causes, "; "), 240), cell(proposal, 400))
	}
}
