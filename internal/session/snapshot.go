package session

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

const (
	cliFallbackMarker            = "\nIf campaign_ MCP tools are missing, use CLI:"
	MaxInlineSnapshotSourceBytes = 6144
	maxSnapshotReadBytes         = 1024 * 1024
)

// AssembleWorkerPrompt keeps the campaign-specific CLI fallback line after the shared snapshot
// so multi-start campaigns share >92% of the full Turn-1 prompt prefix in upstream KV caches.
func AssembleWorkerPrompt(base, snapshot string) string {
	snap := strings.TrimSpace(snapshot)
	if snap == "" {
		return base
	}
	if before, after, ok := strings.Cut(base, cliFallbackMarker); ok {
		return strings.TrimRight(before, "\n") + "\n\n" + snap + cliFallbackMarker + after + "\n"
	}
	return strings.TrimRight(base, "\n") + "\n\n" + snap + "\n"
}

// BuildWorkerSessionSnapshot places all shared campaign facts and the parent source (or symbol outline when >6 KiB)
// first, appending per-worker shard ownership or multi-start structure assignments at the tail so parallel workers
// share an identical Turn-1 KV-cache prefix.
func BuildWorkerSessionSnapshot(workspace string, st search.CampaignNextView, stagedPath string, workerID, totalWorkers int, focusCases []int, bucketLabel string, structureSeed ...string) (string, bool) {
	rawSrc := strings.TrimSpace(st.Parent.Source)
	if rawSrc == "" && st.Parent.SourcePath != "" {
		if info, err := os.Stat(st.Parent.SourcePath); err == nil && !info.IsDir() && info.Size() <= maxSnapshotReadBytes {
			if b, rerr := os.ReadFile(st.Parent.SourcePath); rerr == nil {
				rawSrc = strings.TrimSpace(string(b))
			}
		}
	}
	oversized := len(rawSrc) > MaxInlineSnapshotSourceBytes

	var sb strings.Builder
	sb.WriteString("## Campaign Snapshot (Ready-to-Edit — Skip Startup campaign_next / workloads.json Reads)\n")
	if stagedPath != "" {
		rel := filepath.Base(stagedPath)
		if oversized {
			fmt.Fprintf(&sb, "- PRIMARY Action Fusion (oversized parent >6 KiB): ./%s is synced to parent %s (%d bytes; symbol outline below). Inspect the symbol outline below, read only the target editable symbol span via read_hashlines(path=%q, start_line=..., end_line=...) (or Read with offset/limit), then call campaign_submit(path=%q, parent=%q, purpose=\"quick\", auto_promote=true, wait_seconds=240, edits=[{search, replace}]) (or hashline_edits / compact SEARCH/REPLACE patch; never full-file rewrites on non-root parents).\n", rel, st.Parent.ID, len(rawSrc), "./"+rel, "./"+rel, st.Parent.ID)
		} else {
			fmt.Fprintf(&sb, "- PRIMARY 1-turn Action Fusion: ./%s is synced to parent %s. Prefer campaign_submit(path=%q, parent=%q, purpose=\"quick\", auto_promote=true, wait_seconds=240, edits=[{search, replace}]) (or compact SEARCH/REPLACE patch) in a single turn — do NOT split Read+Edit+submit or emit full-file Write echoes on non-root parents (0-quota rejected; mismatches return nearest_snippet; runtime int tensors have no static values in workloads.json).\n", rel, st.Parent.ID, "./"+rel, st.Parent.ID)
		}
	} else {
		fmt.Fprintf(&sb, "- Current parent: %s (source_path=%s, gain=%.1f%%)\n", st.Parent.ID, st.Parent.SourcePath, st.Parent.GainPct)
	}
	if st.Arch != "" {
		fmt.Fprintf(&sb, "- Target arch: %s | objective: %s", st.Arch, st.ObjectiveMode)
		if st.Budget.MaxSubmissions != nil {
			fmt.Fprintf(&sb, " | quota: %d/%d submissions used", st.Budget.SubmissionsUsed, *st.Budget.MaxSubmissions)
		}
		sb.WriteString("\n")
	}
	for _, hf := range st.HardwareFacts {
		fmt.Fprintf(&sb, "- Hardware: %s\n", hf)
	}
	activeProfile := strings.TrimSpace(st.BestProfile)
	if activeProfile == "" {
		activeProfile = strings.TrimSpace(st.Parent.Profile)
	}
	if activeProfile == "" {
		activeProfile = strings.TrimSpace(st.BaselineProfile)
	}
	if activeProfile != "" {
		sb.WriteString("- Active Profiler Hotspot (anchor optimizations here):\n")
		for _, pl := range strings.Split(activeProfile, "\n") {
			if pl = strings.TrimSpace(pl); pl != "" {
				fmt.Fprintf(&sb, "  %s\n", pl)
			}
		}
	}
	if strings.TrimSpace(st.BaselineIRPath) != "" {
		fmt.Fprintf(&sb, "- Lowered IR of the baseline: call diag_ir(path=%q) on demand\n", st.BaselineIRPath)
	}
	if strings.TrimSpace(st.ParentIRPath) != "" {
		fmt.Fprintf(&sb, "- Lowered IR of the current parent: call diag_ir(path=%q) on demand\n", st.ParentIRPath)
	}
	if len(st.Headroom) > 0 {
		sb.WriteString("- Roofline Headroom:\n")
		for _, hl := range st.Headroom[:min(4, len(st.Headroom))] {
			fmt.Fprintf(&sb, "  %s\n", hl)
		}
	}
	if len(st.GroundedSpans) > 0 {
		sb.WriteString("- Grounded Edit Targets (line-anchored):\n")
		for _, sp := range st.GroundedSpans {
			fmt.Fprintf(&sb, "  [%s:%d-%d] %s (%s) -> %s\n", sp.File, sp.StartLine, sp.EndLine, sp.Symbol, sp.Target, sp.Action)
		}
	}
	if rawSrc != "" {
		if !patch.HasDeviceKernel(rawSrc) {
			sb.WriteString("- First-turn instruction (parent has no device kernel): write and submit a complete GPU device kernel (e.g. @triton.jit / __global__) replacing the reference compute body in one design pass rather than a minimal tweak.\n")
		} else {
			sb.WriteString("- First-turn instruction (parent already has a device kernel): pick ONE bottleneck and submit the smallest edit that tests it.\n")
		}
	}
	if len(st.JudgeContract) > 0 {
		sb.WriteString("- Judge Contract (measured by evaluator):\n")
		for _, jc := range st.JudgeContract {
			fmt.Fprintf(&sb, "  %s\n", jc)
		}
	}
	if len(st.Workloads) > 0 {
		sb.WriteString("- Workloads:\n")
		for _, w := range st.Workloads {
			fmt.Fprintf(&sb, "  %s\n", w)
		}
	}
	if len(st.T0Redlines) > 0 {
		sb.WriteString("- T0 Redlines:\n")
		for _, rl := range st.T0Redlines {
			fmt.Fprintf(&sb, "  %s\n", rl)
		}
	}
	if len(st.RecommendedKBCards) > 0 {
		sb.WriteString("- Recommended KB cards (call kb_get(id) ONLY if needed):\n")
		for _, kc := range st.RecommendedKBCards {
			fmt.Fprintf(&sb, "  %s\n", kc)
		}
	}
	if len(st.MemoryRoutes) > 0 {
		sb.WriteString("- Memory routes (recall opens them on demand):\n")
		for _, mr := range st.MemoryRoutes {
			fmt.Fprintf(&sb, "  %s\n", mr)
		}
	}
	if strings.TrimSpace(st.PriorExperience) != "" {
		fmt.Fprintf(&sb, "- Prior experience: %s\n", st.PriorExperience)
	}
	if len(st.FailedDirections) > 0 {
		sb.WriteString("- Failed directions (avoid repeating CLOSED_REFUTED on same parent):\n")
		for _, fd := range st.FailedDirections[:min(6, len(st.FailedDirections))] {
			fmt.Fprintf(&sb, "  %s [%s] cases=%v\n", fd.Family, fd.Status, fd.Cases)
		}
	}
	if len(st.RegressedCases) > 0 {
		var rcParts []string
		for _, rc := range st.RegressedCases[:min(4, len(st.RegressedCases))] {
			rcParts = append(rcParts, fmt.Sprintf("case %d trails %s (%.3fx)", rc.Case, rc.FasterCandidateID, rc.RatioToArchiveBest))
		}
		fmt.Fprintf(&sb, "- Regressed shapes (run campaign_sweep(mode=\"synthesize\", promote=true) on demand): %s\n", strings.Join(rcParts, "; "))
	}
	if hints := tools.ClampHints(st.ToolHints()); len(hints) > 0 {
		sb.WriteString("- Engine hints (act on demand):\n")
		for _, h := range hints {
			fmt.Fprintf(&sb, "  %s\n", h)
		}
	}
	if workspace != "" {
		if info, err := os.Stat(filepath.Join(workspace, "NOTES.md")); err == nil && info.Size() > 0 {
			sb.WriteString("- Workspace NOTES.md exists: read it if resuming prior session notes.\n")
		}
	}
	if rawSrc != "" {
		ext := strings.TrimPrefix(filepath.Ext(st.Parent.SourcePath), ".")
		if ext == "" {
			ext = "python"
		}
		if !oversized {
			fmt.Fprintf(&sb, "\nCurrent parent source (`%s`):\n```%s\n%s\n```\n", st.Parent.ID, ext, rawSrc)
		} else {
			fileName := filepath.Base(stagedPath)
			if fileName == "" || fileName == "." {
				fileName = filepath.Base(st.Parent.SourcePath)
			}
			if fileName == "" || fileName == "." {
				fileName = "kernel.py"
			}
			tools.RenderOversizedSnapshotOutline(&sb, st.Parent.ID, fileName, ext, rawSrc, MaxInlineSnapshotSourceBytes)
		}
	}
	if totalWorkers > 1 && workerID > 0 {
		labelTxt := ""
		if strings.TrimSpace(bucketLabel) != "" {
			labelTxt = " [" + bucketLabel + "]"
		}
		fmt.Fprintf(&sb, "\n- Parallel bucket specialist (worker %d/%d%s): you physically own bucket cases %v (quick auto-scopes to your shard; peer-only quick calls are rejected at 0 quota). Keep all cases numerically valid, read next_state.team_delta / next_state.owned_bucket_best_id, stay on your own shard best parent, and complementary shard winners auto-synthesize mid-flight and at finish.\n",
			workerID, totalWorkers, labelTxt, focusCases)
	}
	if len(structureSeed) > 0 && strings.TrimSpace(structureSeed[0]) != "" {
		fmt.Fprintf(&sb, "\n- Assigned Parallel Structure (explore this architecture first rather than defaulting to the baseline layout): %s\n", strings.TrimSpace(structureSeed[0]))
	}
	return sb.String(), oversized
}
