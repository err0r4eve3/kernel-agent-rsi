package mcp

import (
	"slices"
	"strings"
)

// instructionLine is one line of the handshake instructions. It is left out when the server does not list every
// tool that it names.
type instructionLine struct {
	tools []string
	text  string
}

var instructionLines = []instructionLine{
	{nil, "kernel-agent-rsi judges GPU kernels and keeps every result in a ledger. Only ledger numbers count."},
	{[]string{"campaign_start"}, "Start: campaign_start(baseline, adapter_spec, cases) locks the baseline and the judge. Use campaign_next to go on with a campaign that is already active."},
	{[]string{"campaign_next"}, "Overview: campaign_next gives the parent source, hardware_facts, recommended_kb_cards, prior_experience and failed_directions. Read these before the first edit."},
	{[]string{"recall"}, "Before a new idea: recall(query=<mechanism>) finds notes, episodes and past attempts of this run root and other machines, quick tests that failed included. recall(id=...) opens one."},
	{[]string{"kb_search", "kb_get"}, "Technique and chip limits: kb_search, then kb_get(id)."},
	{[]string{"hw_get"}, "Measured limits and cliffs of the campaign's chip: hw_get() without arguments."},
	{[]string{"campaign_submit"}, "Loop: campaign_submit(path, parent, edits, hypothesis, family, purpose=\"quick\", auto_promote=true), then use next_state of the reply. Put the IDs of what you applied in evidence_refs."},
	{[]string{"diag_compiler", "diag_resource_diff", "diag_ir", "lint_and_check_patch"}, "When a build fails, registers spill or a gain is missing: diag_compiler, diag_resource_diff, diag_ir. They take \"root\", \"best\" or a submission ID as path. Check a risky patch with lint_and_check_patch."},
	{[]string{"campaign_finish"}, "End: campaign_finish re-tests the best candidate. Report only that gain."},
	{[]string{"campaign_friction"}, "Report a defect of the workflow once with campaign_friction."},
}

// instructions tells a client that has no skill or prompt of this project in which order to use the tools.
func (s *Server) instructions() string {
	var listed []string
	for _, d := range s.toolDefs() {
		if name, ok := d["name"].(string); ok {
			listed = append(listed, name)
		}
	}
	var out []string
	for _, l := range instructionLines {
		if !slices.ContainsFunc(l.tools, func(t string) bool { return !slices.Contains(listed, t) }) {
			out = append(out, l.text)
		}
	}
	return strings.Join(out, "\n")
}
