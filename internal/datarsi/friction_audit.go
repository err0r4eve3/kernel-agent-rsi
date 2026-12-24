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
const recurringCampaigns = 2

// FrictionGroup is one workflow problem across all audited campaigns.
type FrictionGroup struct {
	Signature   string                `json:"signature"`
	Source      string                `json:"source"`
	Kind        string                `json:"kind"`
	Text        string                `json:"text"`
	Hits        int64                 `json:"hits"`
	Open        bool                  `json:"open"`
	Campaigns   []string              `json:"campaigns,omitempty"`
	Submissions []string              `json:"submissions,omitempty"`
	Causes      []string              `json:"reported_causes,omitempty"` // what agents said about it
	Rubric      *rsi.BehavioralRubric `json:"rubric,omitempty"`
	Escalation  *FrameworkRSIAction   `json:"escalation,omitempty"`
	campaigns   map[string]bool       // ledger and campaign: two ledgers may use one campaign ID
}

type frictionGroups map[string]*FrictionGroup

func (gs frictionGroups) add(ledger string, rows []store.Friction) {
	byID := make(map[int64]*FrictionGroup, len(rows))
	for _, f := range rows {
		key := f.Source + "\x00" + f.Signature
		g := gs[key]
		if g == nil {
			g = &FrictionGroup{Signature: f.Signature, Source: f.Source, Kind: f.Kind, campaigns: make(map[string]bool)}
			gs[key] = g
		}
		byID[f.ID] = g
		g.Text = f.Text
		g.Hits += f.Hits
		g.Open = g.Open || f.Status == "open"
		if id := ledger + "\x00" + f.CampaignID; f.CampaignID != "" && !g.campaigns[id] {
			g.campaigns[id] = true
			g.Campaigns = append(g.Campaigns, f.CampaignID)
		}
		g.Submissions = append(g.Submissions, f.Submissions...)
	}
	for _, f := range rows {
		if g := byID[f.AboutID]; g != nil && f.Source == store.FrictionAgent {
			g.Causes = append(g.Causes, f.Text+" ["+f.Evidence+"]")
		}
	}
}

// sorted returns the groups, the most widespread first. A problem that is open and recurs across campaigns
// gets a proposal. The proposal changes nothing: a rule still has to pass its own gate.
func (gs frictionGroups) sorted() []FrictionGroup {
	reg := &rsi.EnforcerRegistry{Entries: make(map[string]rsi.EnforcerEntry)}
	for key, g := range gs {
		if g.Open {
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
		g.Escalation = &FrameworkRSIAction{
			Layer: string(rsi.TierGuard), Category: "recurring-friction", TargetOwner: "framework", EvidenceIDs: evidence,
			Summary: fmt.Sprintf("Fix or enforce at the strongest layer that fits (guard > lint > gate). First add a regression fixture that replays %s and fails today. Boundary: %s",
				evidence[0], r.Boundary),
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
		r.Applicability = "Agents of several campaigns reported the same obstacle with evidence"
		r.Boundary = "The reported cause is a fault of the submitted kernel, or its evidence cannot be reproduced"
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
	sb.WriteString("\n## 3. Workflow Frictions\n\n| Friction | Source | Kind | Campaigns | Hits | Open | Reported causes | Proposal |\n|---|---|---|---:|---:|---|---|---|\n")
	for _, g := range groups {
		proposal := ""
		if g.Escalation != nil {
			proposal = g.Escalation.Summary
		}
		fmt.Fprintf(sb, "| %s | `%s` | `%s` | %d | %d | %v | %s | %s |\n",
			cell(g.Text, 160), g.Source, g.Kind, len(g.Campaigns), g.Hits, g.Open, cell(strings.Join(g.Causes, "; "), 240), cell(proposal, 400))
	}
}
