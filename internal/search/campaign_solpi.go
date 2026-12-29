package search

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

func sameCleanPath(a, b string) bool {
	if a == "" || b == "" {
		return false
	}
	aa, err1 := filepath.Abs(a)
	ab, err2 := filepath.Abs(b)
	if err1 != nil || err2 != nil {
		return filepath.Clean(a) == filepath.Clean(b)
	}
	if ra, err := filepath.EvalSymlinks(aa); err == nil {
		aa = ra
	}
	if rb, err := filepath.EvalSymlinks(ab); err == nil {
		ab = rb
	}
	return filepath.Clean(aa) == filepath.Clean(ab)
}

// applyFusedSubmitEdits executes SoL-Pi Action Fusion inside campaign_submit:
// when edits or patch (SEARCH/REPLACE blocks) are provided, it validates and atomically writes
// candPath before evaluation. Any parse, target-mismatch (with nearest_snippet), no-op, whole-file
// echo (on non-root parents), or delimiter-balance failure returns an error before o.Submit runs,
// mutating no file and charging 0 submission quota.
func applyFusedSubmitEdits(candPath, parentID, parentPath, parentSrc string, edits []patch.EditOp, rawPatch string, protectedPaths ...string) (applied int, appliedFrom, method, hypothesis, economyHint string, err error) {
	var allOps []patch.EditOp
	if len(edits) > 0 {
		allOps = append(allOps, edits...)
	}
	if strings.TrimSpace(rawPatch) != "" {
		prop, perr := patch.ParseTextEditProposal(rawPatch)
		if perr == nil {
			allOps = append(allOps, prop.Edits...)
			method = prop.Method
			hypothesis = prop.Hypothesis
		} else if strings.Contains(perr.Error(), "unexpected content outside SEARCH/REPLACE block") {
			ops, serr := patch.ParseSearchReplaceBlocks(rawPatch)
			if serr != nil {
				return 0, "", "", "", "", fmt.Errorf("invalid inline patch: %w", perr)
			}
			allOps = append(allOps, ops...)
		} else {
			return 0, "", "", "", "", fmt.Errorf("invalid inline patch: %w", perr)
		}
	}
	if len(allOps) == 0 {
		return 0, "", "", "", "", nil
	}
	for i, op := range allOps {
		if op.Search != "" && op.Search == op.Replace {
			return 0, "", "", "", "", fmt.Errorf("edit[%d]: no-op edit (search equals replace)", i)
		}
	}
	for _, prot := range append([]string{parentPath}, protectedPaths...) {
		if sameCleanPath(candPath, prot) {
			return 0, "", "", "", "", fmt.Errorf("refusing to overwrite sealed parent/baseline source %q in place; pass a workspace copy path", candPath)
		}
	}
	if info, lerr := os.Lstat(candPath); lerr == nil && info.Mode()&os.ModeSymlink != 0 {
		return 0, "", "", "", "", fmt.Errorf("refusing to apply fused edits to symlink %q", candPath)
	}
	if parentSrc == "" && parentPath != "" {
		if raw, rerr := os.ReadFile(parentPath); rerr == nil {
			parentSrc = string(raw)
		}
	}
	if parentID != "" && parentID != "root" && parentSrc != "" {
		echo := patch.AnalyzeEditEcho(allOps, parentSrc)
		if echo.HardReject {
			return 0, "", "", "", "", fmt.Errorf("fused edit rejected at 0 quota: %s", echo.Reason)
		}
		if echo.ShouldWarn {
			economyHint = echo.Reason
		}
	}

	var nextSrc string
	var applyErr error
	var candText string
	if candRaw, rerr := os.ReadFile(candPath); rerr == nil && len(candRaw) > 0 {
		candText = string(candRaw)
		if out, aerr := patch.ApplyEdits(candText, allOps); aerr == nil {
			nextSrc = out
			appliedFrom = "workspace"
		} else {
			applyErr = aerr
		}
	}
	if appliedFrom == "" && parentPath != "" {
		if parentSrc == "" {
			parentRaw, perr := os.ReadFile(parentPath)
			if perr != nil {
				if applyErr != nil {
					return 0, "", "", "", "", fmt.Errorf("fused edits failed on %s: %w", filepath.Base(candPath), applyErr)
				}
				return 0, "", "", "", "", fmt.Errorf("read parent source for fused edits: %w", perr)
			}
			parentSrc = string(parentRaw)
		}
		out, aerr := patch.ApplyEdits(parentSrc, allOps)
		if aerr != nil {
			diagBase := parentSrc
			if candText != "" {
				diagBase = candText
			}
			snip := patch.NearestSnippet(diagBase, allOps[0].Search, 4)
			if applyErr != nil {
				if snip != "" {
					return 0, "", "", "", "", fmt.Errorf("fused edits failed on workspace file (%v) and parent snapshot (%w)\nnearest_snippet:\n%s", applyErr, aerr, snip)
				}
				return 0, "", "", "", "", fmt.Errorf("fused edits failed on workspace file (%v) and parent snapshot (%w)", applyErr, aerr)
			}
			if snip != "" {
				return 0, "", "", "", "", fmt.Errorf("fused edits failed on parent snapshot: %w\nnearest_snippet:\n%s", aerr, snip)
			}
			return 0, "", "", "", "", fmt.Errorf("fused edits failed on parent snapshot: %w", aerr)
		}
		nextSrc = out
		appliedFrom = "parent"
	}
	if parentID != "" && parentID != "root" && parentSrc != "" && nextSrc == parentSrc {
		return 0, "", "", "", "", fmt.Errorf("fused edits produced source identical to parent %s (no-op rewrite; 0 quota charged)", parentID)
	}

	ext := strings.ToLower(filepath.Ext(candPath))
	if parentID != "" && parentID != "root" && parentSrc != "" && ext == ".py" &&
		patch.HasTritonJITWithoutLoops(parentSrc) && patch.HasTritonJITWithoutLoops(nextSrc) &&
		patch.CanonicalTritonEquivHash(nextSrc) == patch.CanonicalTritonEquivHash(parentSrc) {
		return 0, "", "", "", "", fmt.Errorf("fused edits changed only dead num_stages/comments on loop-free @triton.jit parent %s (compiles to identical machine code; 0 quota charged) — add a pipelined tile loop or tune BLOCK/num_warps instead", parentID)
	}
	if ext != ".json" && ext != ".md" && ext != ".txt" {
		if berr := patch.CheckDelimiterBalance(nextSrc); berr != nil {
			return 0, "", "", "", "", fmt.Errorf("fused edits broke delimiter balance: %w", berr)
		}
	}

	if err := proc.WriteFileAtomic(candPath, []byte(nextSrc), 0o644); err != nil {
		return 0, "", "", "", "", err
	}
	return len(allOps), appliedFrom, method, hypothesis, economyHint, nil
}

const (
	teamInboxFilename = "team_inbox.json"
	maxTeamInboxItems = 40
	maxTeamDeltaBatch = 3
)

var teamInboxMu sync.Mutex

type teamInboxEvent struct {
	Seq        int    `json:"seq"`
	Workspace  string `json:"workspace"`
	WorkerID   string `json:"worker_id,omitempty"`
	Submission string `json:"submission"`
	Kind       string `json:"kind"` // "new_best" | "specialist" | "auto_synth" | "anti_strategy"
	Text       string `json:"text"`
	CreatedAt  string `json:"created_at"`
}

type teamInboxState struct {
	NextSeq        int               `json:"next_seq"`
	BestID         string            `json:"best_id,omitempty"`
	BestGain       float64           `json:"best_gain_pct,omitempty"`
	Events         []teamInboxEvent  `json:"events,omitempty"`
	Cursors        map[string]int    `json:"cursors,omitempty"`
	SeenAnti       map[string]bool   `json:"seen_anti,omitempty"`
	SeenSpecialist map[string]bool   `json:"seen_specialist,omitempty"`
	SubWorkspace   map[string]string `json:"sub_workspace,omitempty"`
	SubWorker      map[string]string `json:"sub_worker,omitempty"`
}

func normalizeWorkspaceKey(candPath string) string {
	if strings.TrimSpace(candPath) == "" {
		return ""
	}
	dir := filepath.Dir(candPath)
	if abs, err := filepath.Abs(dir); err == nil {
		dir = abs
	}
	if realDir, err := filepath.EvalSymlinks(dir); err == nil {
		dir = realDir
	}
	return filepath.Clean(dir)
}

func loadTeamInboxLocked(campaignDir string) teamInboxState {
	st := teamInboxState{
		NextSeq:        1,
		Cursors:        make(map[string]int),
		SeenAnti:       make(map[string]bool),
		SeenSpecialist: make(map[string]bool),
		SubWorkspace:   make(map[string]string),
		SubWorker:      make(map[string]string),
	}
	if campaignDir == "" {
		return st
	}
	b, err := os.ReadFile(filepath.Join(campaignDir, teamInboxFilename))
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return st
	}
	if len(b) > 0 {
		_ = json.Unmarshal(b, &st)
	}
	if st.NextSeq <= 0 {
		st.NextSeq = 1
	}
	if st.Cursors == nil {
		st.Cursors = make(map[string]int)
	}
	if st.SeenAnti == nil {
		st.SeenAnti = make(map[string]bool)
	}
	if st.SeenSpecialist == nil {
		st.SeenSpecialist = make(map[string]bool)
	}
	if st.SubWorkspace == nil {
		st.SubWorkspace = make(map[string]string)
	}
	if st.SubWorker == nil {
		st.SubWorker = make(map[string]string)
	}
	return st
}

func lockTeamInbox(campaignDir string) func() {
	teamInboxMu.Lock()
	if campaignDir == "" {
		return func() { teamInboxMu.Unlock() }
	}
	_ = os.MkdirAll(campaignDir, 0o755)
	unlockFile, err := proc.LockFile(context.Background(), filepath.Join(campaignDir, "team_inbox.lock"))
	if err != nil {
		return func() { teamInboxMu.Unlock() }
	}
	return func() {
		unlockFile()
		teamInboxMu.Unlock()
	}
}

func countWorkerOpenExplorations(campaignDir, workerID string, subs []store.Submission) (count int, oldestID string) {
	wid := strings.TrimSpace(workerID)
	if campaignDir == "" || wid == "" || len(subs) == 0 {
		return 0, ""
	}
	unlock := lockTeamInbox(campaignDir)
	st := loadTeamInboxLocked(campaignDir)
	unlock()
	for _, sub := range subs {
		if sub.Terminal() {
			continue
		}
		if sub.Purpose != campaign.PurposeQuick && sub.Purpose != campaign.PurposeAblate {
			continue
		}
		if st.SubWorker[sub.ID] == wid {
			if oldestID == "" {
				oldestID = sub.ID
			}
			count++
		}
	}
	return count, oldestID
}

func registerSubmissionIntent(campaignDir, workerID, candPath string, sub store.Submission, created bool) {
	if campaignDir == "" || sub.ID == "" {
		return
	}
	ws := normalizeWorkspaceKey(candPath)
	campNorm := normalizeWorkspaceKey(filepath.Join(campaignDir, "_"))
	isInternal := ws != "" && campNorm != "" && (ws == campNorm || strings.HasPrefix(ws, campNorm+string(filepath.Separator)))
	wid := strings.TrimSpace(workerID)

	unlock := lockTeamInbox(campaignDir)
	defer unlock()
	st := loadTeamInboxLocked(campaignDir)
	dirty := false
	if ws != "" && !isInternal && (created || st.SubWorkspace[sub.ID] == "") && st.SubWorkspace[sub.ID] != ws {
		st.SubWorkspace[sub.ID] = ws
		dirty = true
	}
	if wid != "" && (created || st.SubWorker[sub.ID] == "") && st.SubWorker[sub.ID] != wid {
		st.SubWorker[sub.ID] = wid
		dirty = true
	}
	if created && !sub.Terminal() && wid != "" && sub.Purpose != store.PurposeConfirm {
		evWS := ws
		if isInternal {
			evWS = ""
		}
		if evWS != "" {
			text := fmt.Sprintf(
				"[TeamIntent] Peer(w%s) queued %s (%s) on parent=%s family=%s (%s) — avoid duplicating.",
				wid, sub.ID, sub.Purpose, nonEmpty(sub.ParentID, "root"),
				nonEmpty(sub.Family, "general"), compactRecentField(sub.Hypothesis, 64, "..."),
			)
			if len(text) > 240 {
				text = text[:237] + "..."
			}
			st.Events = append(st.Events, teamInboxEvent{
				Seq:        st.NextSeq,
				Workspace:  evWS,
				WorkerID:   wid,
				Submission: sub.ID,
				Kind:       "team_intent",
				Text:       text,
				CreatedAt:  time.Now().UTC().Format(time.RFC3339),
			})
			st.NextSeq++
			if len(st.Events) > maxTeamInboxItems {
				st.Events = st.Events[len(st.Events)-maxTeamInboxItems:]
			}
			dirty = true
		}
	}
	if dirty {
		saveTeamInboxLocked(campaignDir, st)
	}
}

func saveTeamInboxLocked(campaignDir string, st teamInboxState) {
	if campaignDir == "" {
		return
	}
	b, err := json.Marshal(st)
	if err != nil {
		return
	}
	if werr := proc.WriteFileAtomic(filepath.Join(campaignDir, teamInboxFilename), b, 0o644); werr != nil {
		fmt.Fprintf(os.Stderr, "warning: save team inbox %s: %v\n", campaignDir, werr)
	}
}

// recordAndCollectTeamDelta implements SoL-Pi Swarm's tool-return piggyback inbox across
// parallel workspaces sharing a campaign ledger: peer breakthroughs, complementary specialists,
// auto-synthesized routers, and hard anti-strategies are delivered inline on the next
// campaign_submit response without extra polling turns or SQLite schema migrations.
func recordAndCollectTeamDelta(campaignDir, workerID, candPath string, sub store.Submission, pol harness.HintPolicy, out *SubmissionReply) {
	if campaignDir == "" || out == nil {
		return
	}
	ws := normalizeWorkspaceKey(candPath)
	campNorm := normalizeWorkspaceKey(filepath.Join(campaignDir, "_"))
	unlock := lockTeamInbox(campaignDir)
	defer unlock()

	st := loadTeamInboxLocked(campaignDir)
	isInternalCampPath := ws != "" && campNorm != "" && (ws == campNorm || strings.HasPrefix(ws, campNorm+string(filepath.Separator)))
	if isInternalCampPath {
		// Internal auto_promote (<campaignDir>/sources/*) and sweep (<campaignDir>/sweeps/*) paths
		// belong to the originating parent's workspace rather than a synthetic peer workspace.
		ws = ""
		if sub.ParentID != "" && sub.ParentID != "root" {
			ws = st.SubWorkspace[sub.ParentID]
		}
		if ws == "" && len(st.Cursors) == 1 {
			for k := range st.Cursors {
				ws = k
			}
		}
	}
	if ws == "" && sub.ID != "" {
		ws = st.SubWorkspace[sub.ID]
	}
	if ws == "" {
		return
	}
	if sub.ID != "" && st.SubWorkspace[sub.ID] != ws {
		st.SubWorkspace[sub.ID] = ws
	}
	dirty := false
	now := time.Now().UTC().Format(time.RFC3339)
	wid := strings.TrimSpace(workerID)
	appendEv := func(kind, text string) {
		if len(text) > 240 {
			text = text[:237] + "..."
		}
		st.Events = append(st.Events, teamInboxEvent{
			Seq:        st.NextSeq,
			Workspace:  ws,
			WorkerID:   wid,
			Submission: sub.ID,
			Kind:       kind,
			Text:       text,
			CreatedAt:  now,
		})
		st.NextSeq++
		if len(st.Events) > maxTeamInboxItems {
			st.Events = st.Events[len(st.Events)-maxTeamInboxItems:]
		}
		dirty = true
	}

	if sub.Terminal() && sub.State == store.SubmissionDone {
		verdict, _, diag := parseSubmissionDiag(sub)
		if verdict == "" && sub.ZeroGPUT0 {
			verdict = "REJECTED_T0"
		}
		if sub.Purpose == campaign.PurposeScore && verdict == "GAIN" && out.NextState != nil && out.NextState.BestID != "" {
			if out.NextState.BestID != st.BestID || out.NextState.BestGainPct > st.BestGain+0.05 {
				st.BestID = out.NextState.BestID
				st.BestGain = out.NextState.BestGainPct
				appendEv("new_best", teamBestMessage(campaignDir, wid, st.BestID, st.BestGain, sub.Family))
			}
		}
		headroomFloor := pol.SynthHeadroomPct
		if headroomFloor <= 0 {
			headroomFloor = 1.5
		}
		isShardWin := out.NextState != nil && out.NextState.OwnedBucketBestID != "" && out.NextState.OwnedBucketBestID == sub.ID
		isCompWin := out.NextState != nil && len(out.NextState.ComplementaryWinCases) > 0 && out.NextState.SynthesisHeadroomPct >= headroomFloor
		if (isShardWin || isCompWin) && !st.SeenSpecialist[sub.ID] {
			st.SeenSpecialist[sub.ID] = true
			if isShardWin {
				appendEv("specialist", fmt.Sprintf(
					"[TeamSpecialist] Peer(w%s) set shard %v best %s (+%.1f%% on shard); complementary winners auto-synthesize.",
					wid, out.NextState.OwnedBucketCases, sub.ID, out.NextState.OwnedBucketGainPct,
				))
			} else {
				appendEv("specialist", fmt.Sprintf(
					"[TeamSpecialist] Peer %s beat best on case(s) %v (+%.1f%% synthesis headroom); merge via campaign_sweep(mode=\"synthesize\", promote=true).",
					sub.ID, out.NextState.ComplementaryWinCases, out.NextState.SynthesisHeadroomPct,
				))
			}
		}
		if out.NextState != nil && out.NextState.AutoSynthesizedID != "" && !st.SeenSpecialist["synth:"+out.NextState.AutoSynthesizedID] {
			st.SeenSpecialist["synth:"+out.NextState.AutoSynthesizedID] = true
			appendEv("auto_synth", fmt.Sprintf(
				"[TeamAutoSynth] Merged complementary shard winners into %s; keep pushing your owned shard.",
				out.NextState.AutoSynthesizedID,
			))
		}
		if isKernelRepairFailure(verdict, "", diag) {
			antiKey := verdict + "|" + strings.ToLower(strings.TrimSpace(sub.Family))
			if !st.SeenAnti[antiKey] {
				st.SeenAnti[antiKey] = true
				appendEv("anti_strategy", fmt.Sprintf(
					"[TeamGuard] Peer hit %s on family=%q (%s) — avoid repeating.",
					verdict, nonEmpty(sub.Family, "general"), compactRecentField(diag, 88, "..."),
				))
			}
		}
	}

	lastSeen, initialized := st.Cursors[ws]
	if !initialized {
		// A newly joining workspace receives existing team findings from peers immediately.
		lastSeen = 0
	}
	var unread []string
	maxSeq := lastSeen
	for _, ev := range st.Events {
		if ev.Seq > maxSeq {
			maxSeq = ev.Seq
		}
		if ev.Seq > lastSeen && ev.Workspace != ws {
			unread = append(unread, ev.Text)
		}
	}
	if maxSeq != lastSeen || !initialized {
		st.Cursors[ws] = maxSeq
		dirty = true
	}
	if dirty {
		saveTeamInboxLocked(campaignDir, st)
	}
	if len(unread) == 0 {
		return
	}
	if len(unread) > maxTeamDeltaBatch {
		unread = unread[len(unread)-maxTeamDeltaBatch:]
	}
	if out.NextState == nil {
		out.NextState = &SubmissionNextState{ParentID: nonEmpty(sub.ParentID, "root")}
	}
	out.NextState.TeamDelta = unread
	out.hints = tools.ClampHints(append([]string{unread[len(unread)-1]}, out.hints...))
}

func isKernelRepairFailure(verdict, stage, diag string) bool {
	switch verdict {
	case "REJECTED_T0", "COMPILE_ERROR", "FAIL_COMPILE", "INCORRECT", "FAIL_CHECK", "REJECTED_BY_EDIT_RULES":
		return true
	case "EVALUATION_ERROR":
		sl := strings.ToLower(stage + " " + diag)
		return strings.Contains(sl, "compile") || strings.Contains(sl, "syntax") ||
			strings.Contains(sl, "mismatch") || strings.Contains(sl, "check") || strings.Contains(sl, "lint")
	}
	return false
}
func countTrailingRepairFails(subs []store.Submission) int {
	n := 0
	for i := len(subs) - 1; i >= 0; i-- {
		s := subs[i]
		if !s.Terminal() || s.Purpose == store.PurposeConfirm || s.Purpose == campaign.PurposeAblate {
			continue
		}
		verdict, stage, diag := parseSubmissionDiag(s)
		if verdict == "" && (stage == "lint" || stage == "lock" || s.ZeroGPUT0) {
			verdict = "REJECTED_T0"
		}
		if isKernelRepairFailure(verdict, stage, diag) {
			n++
		} else {
			return n
		}
	}
	return n
}

func computeCampaignRouteState(campaignID string, allSubs []store.Submission, current store.Submission, pol harness.HintPolicy) gateway.RouteState {
	trailingBarren := computeTrailingBarren(allSubs)
	repairFails := countTrailingRepairFails(allSubs)
	verdict, stage, _ := parseSubmissionDiag(current)
	if verdict == "" && (stage == "lint" || stage == "lock" || current.ZeroGPUT0) {
		verdict = "REJECTED_T0"
	}

	maxRepairs := pol.MaxFailedRepairs
	if maxRepairs <= 0 {
		maxRepairs = 3
	}
	pivotTurns := pol.StagnationPivotTurns
	if pivotTurns <= 0 {
		pivotTurns = 2
	}

	phase := "explore"
	tier := "strong"
	switch {
	case repairFails >= maxRepairs:
		phase = "plateau_escape"
		tier = "strong"
	case repairFails > 0:
		phase = "routine_repair"
		tier = "fast"
	case trailingBarren >= pivotTurns:
		phase = "plateau_escape"
		tier = "strong"
	case verdict == "PASS_FASTER" || verdict == "PASS_SLOWER_THAN_PARENT" || verdict == "PASS_SLOWER_ON_TAIL":
		phase = "routine_repair"
		tier = "fast"
	default:
		phase = "explore"
		tier = "strong"
	}
	return gateway.RouteState{
		Schema:                 "karsi-route-state/v1",
		Campaign:               campaignID,
		Phase:                  phase,
		RecommendedTier:        tier,
		TrailingBarren:         trailingBarren,
		ConsecutiveRepairFails: repairFails,
		LastVerdict:            verdict,
		UpdatedAt:              time.Now().UTC().Format(time.RFC3339),
	}
}
