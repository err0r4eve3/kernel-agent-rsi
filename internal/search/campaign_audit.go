package search

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// AuditCheck summarizes one logical-chain verification invariant.
type AuditCheck struct {
	Name   string `json:"name"`
	Passed bool   `json:"passed"`
	Detail string `json:"detail"`
}

// CampaignAuditReport summarizes end-to-end auditability across all 10 logical chains of a campaign.
type CampaignAuditReport struct {
	Campaign string       `json:"campaign"`
	State    string       `json:"state"`
	Passed   bool         `json:"passed"`
	Warnings []string     `json:"warnings,omitempty"`
	Checks   []AuditCheck `json:"checks"`
}

// resolveSealedAuditPath remaps campaign-owned sealed paths onto the audited campDir so cloned or
// relocated roots verify their own artifacts instead of an older directory on disk.
// When an external sealed file happens to sit under a directory sharing campaignID's name
// (e.g. specs_run/ms1-cdro/adapter.json), prefer the existing absolute path if campDir/sub does not exist.
func resolveSealedAuditPath(root, campDir, campaignID, relPath string) (target string, campaignLocal bool) {
	cleanRel := strings.TrimPrefix(filepath.ToSlash(filepath.Clean(filepath.FromSlash(relPath))), "/")
	rawAbs := "/" + filepath.FromSlash(cleanRel)
	if campaignID != "" {
		if strings.HasPrefix(cleanRel, campaignID+"/") {
			sub := strings.TrimPrefix(cleanRel, campaignID+"/")
			return filepath.Join(campDir, filepath.FromSlash(sub)), true
		}
		marker := "/" + campaignID + "/"
		if idx := strings.LastIndex(cleanRel, marker); idx >= 0 {
			sub := cleanRel[idx+len(marker):]
			remapped := filepath.Join(campDir, filepath.FromSlash(sub))
			if st, err := os.Stat(remapped); err == nil && st.Mode().IsRegular() {
				return remapped, true
			}
			rawRoot := "/" + filepath.FromSlash(cleanRel[:idx])
			_, foreignDBErr := os.Stat(store.CampaignsDBPath(rawRoot))
			isCanonicalLocal := strings.HasPrefix(sub, "sources/") || sub == "report.json" || sub == "workloads.json" || sub == "verifier_rules.json"
			if !isCanonicalLocal && foreignDBErr != nil {
				if st, err := os.Stat(rawAbs); err == nil && st.Mode().IsRegular() {
					return rawAbs, false
				}
			}
			return remapped, true
		}
	}
	inRoot := filepath.Join(root, filepath.FromSlash(cleanRel))
	if st, err := os.Stat(inRoot); err == nil && st.Mode().IsRegular() {
		return inRoot, false
	}
	return rawAbs, false
}

// Audit verifies that every logical chain of campaignID (contract, seal, source lineage DAG,
// workspace restores, scheduler/probe receipts, session token parity, reviews, DataRSI multi-step
// trajectories, attribution settlement, and close-reason integrity) is intact and auditable.
func (s *CampaignService) Audit(ctx context.Context, campaignID string) (CampaignAuditReport, error) {
	db, err := s.openDBReadOnly()
	if err != nil {
		// Fall back to regular open when DB does not exist yet.
		db, err = s.openDB()
		if err != nil {
			return CampaignAuditReport{}, err
		}
	}
	defer db.Close()

	if strings.TrimSpace(campaignID) == "" {
		ids, lerr := db.ListCampaignIDs(ctx)
		if lerr != nil || len(ids) == 0 {
			return CampaignAuditReport{}, fmt.Errorf("no campaigns found in %s", s.Root)
		}
		campaignID = ids[len(ids)-1]
	}

	c, err := db.GetCampaign(ctx, campaignID)
	if err != nil {
		return CampaignAuditReport{}, err
	}
	contract, err := db.GetCampaignContract(ctx, campaignID)
	if err != nil {
		return CampaignAuditReport{}, err
	}
	campDir := filepath.Join(s.Root, campaignID)
	subs, err := db.ListSubmissions(ctx, campaignID, "")
	if err != nil {
		return CampaignAuditReport{}, err
	}

	rep := CampaignAuditReport{
		Campaign: campaignID,
		State:    c.State,
		Passed:   true,
	}
	addCheck := func(name string, passed bool, detail string) {
		if !passed {
			rep.Passed = false
		}
		rep.Checks = append(rep.Checks, AuditCheck{Name: name, Passed: passed, Detail: detail})
	}

	// A check that cannot read its rows has verified nothing, so it fails and names the error.
	addReadFailure := func(name string, err error) { addCheck(name, false, "cannot read the ledger: "+err.Error()) }

	// 1. Contract & surface version lock.
	contractOK := contract.BaselineSHA256 != "" && contract.ConfigJSON != "" && contract.ConfigJSON != "{}"
	addCheck("contract_and_surface", contractOK, fmt.Sprintf("baseline_sha=%s harness_version=%q surface_hash=%q verifier_rules_sha=%q",
		shortSHA(contract.BaselineSHA256), contract.HarnessVersionID, shortSHA(contract.SurfaceHash), shortSHA(contract.VerifierRulesSHA256)))

	// 2. Sealed manifests non-empty & verifiable; campaign-local files are remapped to campDir and must exist.
	sealed, serr := db.ListSealedManifests(ctx, campaignID)
	if serr != nil || len(sealed) == 0 {
		addCheck("sealed_manifests", false, fmt.Sprintf("sealed_manifests rows=%d err=%v", len(sealed), serr))
	} else {
		tampered := 0
		missingLocal := 0
		verifiedOnDisk := 0
		for _, sm := range sealed {
			targetPath, campaignLocal := resolveSealedAuditPath(s.Root, campDir, campaignID, sm.RelPath)
			b, rerr := os.ReadFile(targetPath)
			if rerr != nil {
				if campaignLocal {
					missingLocal++
				}
				continue
			}
			verifiedOnDisk++
			if hashContent(string(b)) != sm.SHA256 {
				tampered++
			}
		}
		passed := tampered == 0 && missingLocal == 0 && verifiedOnDisk > 0
		addCheck("sealed_manifests", passed, fmt.Sprintf("pinned=%d verified_on_disk=%d missing_local=%d tampered=%d", len(sealed), verifiedOnDisk, missingLocal, tampered))
	}

	// Helper to verify source availability (either in SQLite campaign_sources mirror or campaign sources/ dir).
	mirroredBySHA := map[string]string{}
	msrcs, merr := db.ListCampaignSources(ctx, campaignID)
	for _, ms := range msrcs {
		mirroredBySHA[ms.SHA256] = ms.Content
	}
	verifySourceSHA := func(sha, ext string) bool {
		if sha == "" {
			return false
		}
		if content, ok := mirroredBySHA[sha]; ok {
			return hashContent(content) == sha
		}
		if ext != "" {
			if b, rerr := os.ReadFile(filepath.Join(campDir, "sources", sha+ext)); rerr == nil {
				return hashContent(string(b)) == sha
			}
		}
		matches, _ := filepath.Glob(filepath.Join(campDir, "sources", sha+"*"))
		for _, mp := range matches {
			if b, rerr := os.ReadFile(mp); rerr == nil && hashContent(string(b)) == sha {
				return true
			}
		}
		return false
	}

	// 3. Complete source & lineage DAG closure (baseline -> submissions -> confirm -> multi-parent synthesis).
	var lineageIssues []string
	if merr != nil {
		lineageIssues = append(lineageIssues, "cannot read campaign_sources: "+merr.Error())
	}
	if !verifySourceSHA(contract.BaselineSHA256, "") {
		lineageIssues = append(lineageIssues, "baseline source missing or hash mismatch")
	}
	knownNodes := map[string]string{"root": contract.BaselineSHA256}
	knownPruned := make(map[string]string)
	for _, sub := range subs {
		if sub.PrunedSourceSHA256 != "" {
			knownPruned[sub.ID+dropoutSuffix] = sub.PrunedSourceSHA256
		}
		if sub.Purpose == store.PurposeConfirm {
			var out ConfirmOutcome
			if json.Unmarshal([]byte(sub.ResultJSON), &out) == nil {
				for _, t := range out.Retested {
					if t.PrunedFrom != "" && t.Confirmed && t.SourceSHA != "" && knownPruned[t.ID] == "" {
						knownPruned[t.ID] = t.SourceSHA
					}
				}
			}
		}
	}
	for _, sub := range subs {
		if !verifySourceSHA(sub.SourceSHA256, sub.SourceExt) {
			lineageIssues = append(lineageIssues, fmt.Sprintf("%s source %s unverifiable", sub.ID, shortSHA(sub.SourceSHA256)))
		}
		expectedParentSHA := ""
		switch {
		case sub.ParentID == "":
			lineageIssues = append(lineageIssues, fmt.Sprintf("%s missing parent_id", sub.ID))
		case knownNodes[sub.ParentID] != "":
			expectedParentSHA = knownNodes[sub.ParentID]
		case strings.HasSuffix(sub.ParentID, dropoutSuffix):
			baseParent := strings.TrimSuffix(sub.ParentID, dropoutSuffix)
			if knownNodes[baseParent] == "" {
				lineageIssues = append(lineageIssues, fmt.Sprintf("%s references unknown parent_id %s", sub.ID, sub.ParentID))
			} else if knownPruned[sub.ParentID] == "" {
				lineageIssues = append(lineageIssues, fmt.Sprintf("%s references unrecorded pruned parent_id %s", sub.ID, sub.ParentID))
			} else {
				expectedParentSHA = knownPruned[sub.ParentID]
			}
		default:
			lineageIssues = append(lineageIssues, fmt.Sprintf("%s references unknown parent_id %s", sub.ID, sub.ParentID))
		}
		if sub.ParentSHA256 == "" {
			lineageIssues = append(lineageIssues, fmt.Sprintf("%s (%s) has empty parent_sha256", sub.ID, sub.Purpose))
		} else if !verifySourceSHA(sub.ParentSHA256, sub.SourceExt) {
			lineageIssues = append(lineageIssues, fmt.Sprintf("%s parent_sha256 %s unverifiable", sub.ID, shortSHA(sub.ParentSHA256)))
		} else if expectedParentSHA != "" && sub.ParentSHA256 != expectedParentSHA {
			lineageIssues = append(lineageIssues, fmt.Sprintf("%s parent_sha256 %s does not match parent %s (%s)", sub.ID, shortSHA(sub.ParentSHA256), sub.ParentID, shortSHA(expectedParentSHA)))
		}
		for _, cp := range sub.ConstituentParents {
			if cp.ParentID == "" {
				lineageIssues = append(lineageIssues, fmt.Sprintf("%s constituent parent missing parent_id", sub.ID))
				continue
			}
			if cp.SourceSHA256 == "" || !verifySourceSHA(cp.SourceSHA256, sub.SourceExt) {
				lineageIssues = append(lineageIssues, fmt.Sprintf("%s constituent parent %s (%s) unverifiable", sub.ID, cp.ParentID, shortSHA(cp.SourceSHA256)))
				continue
			}
			switch {
			case knownNodes[cp.ParentID] != "":
				if cp.SourceSHA256 != knownNodes[cp.ParentID] {
					lineageIssues = append(lineageIssues, fmt.Sprintf("%s constituent parent %s sha256 %s does not match %s", sub.ID, cp.ParentID, shortSHA(cp.SourceSHA256), shortSHA(knownNodes[cp.ParentID])))
				}
			case strings.HasSuffix(cp.ParentID, dropoutSuffix):
				baseParent := strings.TrimSuffix(cp.ParentID, dropoutSuffix)
				if knownNodes[baseParent] == "" || knownPruned[cp.ParentID] == "" {
					lineageIssues = append(lineageIssues, fmt.Sprintf("%s constituent parent %s unknown or unrecorded", sub.ID, cp.ParentID))
				} else if cp.SourceSHA256 != knownPruned[cp.ParentID] {
					lineageIssues = append(lineageIssues, fmt.Sprintf("%s constituent parent %s sha256 %s does not match pruned %s", sub.ID, cp.ParentID, shortSHA(cp.SourceSHA256), shortSHA(knownPruned[cp.ParentID])))
				}
			case strings.Contains(cp.ParentID, ":"):
				sibCamp, sibSub, _ := strings.Cut(cp.ParentID, ":")
				sib, serr := db.GetSubmission(ctx, sibSub)
				if serr != nil || sib.CampaignID != sibCamp || sib.SourceSHA256 != cp.SourceSHA256 {
					lineageIssues = append(lineageIssues, fmt.Sprintf("%s constituent sibling parent %s (%s) does not match sibling ledger", sub.ID, cp.ParentID, shortSHA(cp.SourceSHA256)))
				}
			case cp.ParentID == "seed" || strings.HasPrefix(cp.ParentID, "knob"):
				// Sweep-local trial specialists are already verified via verifySourceSHA above.
			default:
				lineageIssues = append(lineageIssues, fmt.Sprintf("%s references unknown constituent parent_id %s", sub.ID, cp.ParentID))
			}
		}
		if sub.PrunedSourceSHA256 != "" && !verifySourceSHA(sub.PrunedSourceSHA256, sub.SourceExt) {
			lineageIssues = append(lineageIssues, fmt.Sprintf("%s pruned_source_sha256 %s unverifiable", sub.ID, shortSHA(sub.PrunedSourceSHA256)))
		}
		knownNodes[sub.ID] = sub.SourceSHA256
	}
	addCheck("source_lineage_dag", len(lineageIssues) == 0,
		nonEmpty(strings.Join(lineageIssues, "; "), fmt.Sprintf("verified %d submission(s) + baseline (mirrored=%d)", len(subs), len(mirroredBySHA))))

	// 4. Workspace restore events auditability.
	wsEvents, werr := db.ListWorkspaceEvents(ctx, campaignID)
	wsOK := true
	var wsDetail string
	for _, ev := range wsEvents {
		if ev.RestoredSHA256 == "" || !verifySourceSHA(ev.RestoredSHA256, "") {
			wsOK = false
			wsDetail = fmt.Sprintf("workspace event #%d restored_sha256 %s unverifiable", ev.ID, shortSHA(ev.RestoredSHA256))
			break
		}
	}
	if wsDetail == "" {
		wsDetail = fmt.Sprintf("events=%d", len(wsEvents))
	}
	if werr != nil {
		addReadFailure("workspace_events", werr)
	} else {
		addCheck("workspace_events", wsOK, wsDetail)
	}

	// 5. Scheduler receipts & probe events closure.
	if rc, rerr := db.CountCampaignReceipts(ctx, campaignID); rerr != nil {
		addReadFailure("scheduler_and_probes", rerr)
	} else {
		campProbes := rc.ProbeEvents
		if contract.HarnessVersionID == "" { // a legacy campaign wrote its probes without a campaign ID
			campProbes += rc.UnscopedProbes
		}
		hangingJobs := 0
		if c.State == "closed" {
			hangingJobs = rc.OpenJobs
		}
		schedOK := hangingJobs == 0 && (len(subs) == 0 || (rc.Jobs > 0 && rc.SkippedPreflight == 0 && campProbes > 0))
		detail := fmt.Sprintf("jobs=%d hanging=%d skipped_preflight=%d unguarded_preflight=%d probe_events=%d",
			rc.Jobs, hangingJobs, rc.SkippedPreflight, rc.NonePreflight, campProbes)
		if rc.NonePreflight > 0 {
			warnMsg := fmt.Sprintf("scheduler_and_probes: %d job(s) ran with preflight_status=none (no host or GPU probe checked the machine first)", rc.NonePreflight)
			rep.Warnings = append(rep.Warnings, warnMsg)
			detail += "; warning: some jobs ran without a host or GPU probe"
		}
		addCheck("scheduler_and_probes", schedOK, detail)
	}

	// 6. Session tokens: every working session is counted, the two ledgers agree, and neither is below
	// what the gateway saw.
	eff := ComputeCampaignEfficiency(campDir, subs)
	tAudits, aerr := datarsi.AuditCampaignTrajectories(ctx, db, db.Path(), campaignID)
	var trajBilled float64
	if aerr == nil && len(tAudits) > 0 && tAudits[0].Tokens != nil {
		trajBilled = tAudits[0].Tokens.BilledEquivalentTokens
	}
	meter, merr := campaignGatewayMeter(campDir)
	tokenParityOK, tokenDetail := auditSessionTokens(eff, trajBilled, meter)
	if running, _ := filepath.Glob(filepath.Join(campDir, "sessions", "active-session*.json")); !tokenParityOK && c.State == "active" && len(running) > 0 {
		tokenParityOK, tokenDetail = true, "not final, a session is still running: "+tokenDetail
	}
	if err := cmp.Or(aerr, merr); err != nil {
		tokenParityOK, tokenDetail = false, fmt.Sprintf("%s; read error: %v", tokenDetail, err)
	}
	addCheck("session_token_parity", tokenParityOK, tokenDetail)

	// 7. Close reason integrity (0 submissions must not close as "finished").
	closeReason := ""
	if c.CloseReason != nil {
		closeReason = *c.CloseReason
	}
	closeOK := !(c.State == "closed" && len(subs) == 0 && closeReason == "finished")
	addCheck("close_reason_integrity", closeOK, fmt.Sprintf("state=%s submissions=%d close_reason=%q", c.State, len(subs), closeReason))

	// 8. Reviews closure on closed campaigns (aligned with rawReport's latest confirm).
	reviews, rverr := db.ListReviews(ctx, campaignID)
	if rverr != nil {
		addReadFailure("reviews_closure", rverr)
	} else {
		gate, gerr := db.LatestCloseGateClaim(ctx, campaignID, "")
		conf, cerr := latestCompletedConfirm(subs)
		switch {
		case gerr != nil:
			addReadFailure("reviews_closure", gerr)
		case cerr != nil:
			addReadFailure("reviews_closure", cerr)
		default:
			hasStop := slices.ContainsFunc(reviews, func(r store.Review) bool { return r.Kind == "stop" && r.TargetID == campaignID })
			ok, detail := consistentClosure(c, conf, gate)
			addCheck("reviews_closure", c.State != "closed" || (hasStop && ok), fmt.Sprintf("stop=%v %s", hasStop, detail))
		}
	}

	// 9. DataRSI trajectory 1:1 closure & multi-step TurnIndex monotonicity on closed campaigns.
	trajs, terr := datarsi.ListTrajectories(ctx, db, campaignID)
	trajBySub := make(map[string]datarsi.Trajectory, len(trajs))
	turnByEp := make(map[string]int, len(trajs))
	for _, tr := range trajs {
		key := tr.SubmissionID
		if key == "" {
			key = tr.EpisodeID
		}
		trajBySub[key] = tr
		turnByEp[tr.EpisodeID] = tr.TurnIndex
	}
	var trajIssues []string
	needTrajectories := false
	if c.State == "closed" {
		for _, sub := range subs {
			if !sub.Terminal() || sub.Purpose == store.PurposeConfirm || sub.Purpose == campaign.PurposeAblate {
				continue
			}
			needTrajectories = true
			tr, ok := trajBySub[sub.ID]
			if !ok {
				trajIssues = append(trajIssues, fmt.Sprintf("missing trajectory for %s", sub.ID))
				continue
			}
			if sub.ParentID != "" && sub.ParentID != "root" {
				if pTurn, pok := turnByEp[sub.ParentID]; pok && tr.TurnIndex <= pTurn {
					trajIssues = append(trajIssues, fmt.Sprintf("%s turn_index=%d <= parent %s turn_index=%d", sub.ID, tr.TurnIndex, sub.ParentID, pTurn))
				}
			}
		}
	}
	if terr != nil && needTrajectories { // the tables do not exist before the first campaign closes
		addReadFailure("datarsi_trajectory_closure", terr)
	} else {
		addCheck("datarsi_trajectory_closure", len(trajIssues) == 0,
			nonEmpty(strings.Join(trajIssues, "; "), fmt.Sprintf("trajectories=%d", len(trajs))))
	}

	// 10. Attribution settlement on closed campaigns.
	unsettled := 0
	if c.State == "closed" {
		for _, sub := range subs {
			if sub.State != store.SubmissionDone || sub.Purpose != campaign.PurposeScore {
				continue
			}
			v := resultVerdict(sub)
			if !settles(v) {
				continue
			}
			if sub.SettledAt == "" {
				unsettled++
			}
		}
	}
	undelivered := 0
	if c.State == "closed" {
		pending, perr := db.PendingAttributions(ctx, c.ID)
		if perr != nil {
			addReadFailure("attribution_settlement", perr)
		}
		undelivered = len(pending)
	}
	addCheck("attribution_settlement", unsettled+undelivered == 0,
		fmt.Sprintf("unsettled_scored_submissions=%d undelivered_outcomes=%d", unsettled, undelivered))

	// 11. Diagnostic IR event log readability (closes write/read loop on diag_ir_events.jsonl).
	diagIRPath := filepath.Join(campDir, "diag_ir_events.jsonl")
	diagIRCount := 0
	diagIROK := true
	diagIRDetail := "events=0"
	if raw, rerr := os.ReadFile(diagIRPath); rerr == nil {
		for _, ln := range strings.Split(strings.TrimSpace(string(raw)), "\n") {
			if strings.TrimSpace(ln) == "" {
				continue
			}
			var ev map[string]any
			if jerr := json.Unmarshal([]byte(ln), &ev); jerr != nil {
				diagIROK = false
				diagIRDetail = fmt.Sprintf("corrupt diag_ir_events.jsonl line: %v", jerr)
				break
			}
			diagIRCount++
		}
		if diagIROK {
			diagIRDetail = fmt.Sprintf("events=%d", diagIRCount)
		}
	} else if !os.IsNotExist(rerr) {
		diagIROK = false
		diagIRDetail = fmt.Sprintf("cannot read diag_ir_events.jsonl: %v", rerr)
	}
	addCheck("diag_ir_events", diagIROK, diagIRDetail)

	return rep, nil
}

func shortSHA(s string) string {
	if len(s) > 12 {
		return s[:12]
	}
	return s
}

func (s *CampaignService) openDBReadOnly() (*store.DB, error) {
	return store.OpenReadOnly(store.CampaignsDBPath(s.Root))
}

// A rejected re-test with no stored champion is a valid close. A missing
// decision or a stale champion is not, even if a manual review agreed.
func consistentClosure(c store.Campaign, conf *ConfirmOutcome, gate *store.Review) (bool, string) {
	stored := ""
	if c.ChampionNodeID != nil {
		stored = *c.ChampionNodeID
	}
	target := ""
	if conf != nil && conf.Verdict == "CONFIRMED" {
		target = conf.Champion
		if target == "" {
			return false, "confirmed re-test has no target"
		}
	}
	if target == "" {
		return stored == "" && gate == nil, fmt.Sprintf("no confirmed re-test, stored=%q claim=%v", stored, gate != nil)
	}
	if gate == nil || gate.TargetID != target {
		return false, fmt.Sprintf("missing matching closing decision for %q", target)
	}
	accepted := gate.Confirms(target)
	rejected := !gate.Passed && (gate.Verdict == "NOT_SUPPORTED" || gate.Verdict == "INVALID_INPUT")
	return (accepted && stored == target) || (rejected && stored == ""), fmt.Sprintf("target=%q verdict=%q passed=%v stored=%q", target, gate.Verdict, gate.Passed, stored)
}

// campaignGatewayMeter sums every gateway log of the campaign, one per worker.
func campaignGatewayMeter(campDir string) (GatewayMeter, error) {
	paths, err := store.GatewayAuditPaths(campDir)
	if err != nil {
		return GatewayMeter{}, err
	}
	var all []gateway.AuditEvent
	for _, p := range paths {
		evs, err := gateway.ReadAuditLog(p)
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return GatewayMeter{}, fmt.Errorf("gateway log %s: %w", filepath.Base(p), err)
		}
		all = append(all, evs...)
	}
	return MeterGatewayEvents(all), nil
}

// auditSessionTokens fails when tokens were spent that the campaign ledger does not show.
func auditSessionTokens(eff *CampaignEfficiency, trajBilled float64, meter GatewayMeter) (bool, string) {
	seen := meter.Billed()
	if eff == nil || eff.SessionsRun == 0 {
		if seen > 0 || trajBilled > 0 || meter.Unmetered > 0 || meter.Interrupted > 0 {
			return false, fmt.Sprintf("no sessions recorded, but tokens/requests exist (trajectory_billed=%.1f gateway_billed=%.1f unmetered=%d interrupted=%d)", trajBilled, seen, meter.Unmetered, meter.Interrupted)
		}
		return true, "no sessions recorded"
	}
	billed := eff.BilledEquivalentTokens
	detail := fmt.Sprintf("sessions=%d efficiency_billed=%.1f trajectory_billed=%.1f gateway_billed=%.1f", eff.SessionsRun, billed, trajBilled, seen)
	if eff.InterruptedRequests > 0 {
		detail += fmt.Sprintf("; lower bound: %d interrupted request(s) have no token count", eff.InterruptedRequests)
	}
	var bad []string
	if eff.UnmeteredSessions > 0 {
		bad = append(bad, fmt.Sprintf("%d session(s) worked but have zero tokens", eff.UnmeteredSessions))
	}
	if eff.UnmeteredRequests > 0 {
		bad = append(bad, fmt.Sprintf("%d complete model repl(ies) carried no token count", eff.UnmeteredRequests))
	}
	if math.Abs(billed-trajBilled) >= 0.5 {
		bad = append(bad, "the two ledgers disagree")
	}
	if billed < 0.98*seen {
		bad = append(bad, "the ledger is below the gateway count")
	}
	if len(bad) > 0 {
		return false, strings.Join(bad, "; ") + "; " + detail
	}
	return true, detail
}
