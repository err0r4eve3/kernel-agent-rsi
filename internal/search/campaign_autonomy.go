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

	"github.com/err0r4eve3/kernel-agent-rsi/internal/bench"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// AutonomousCloseReceipt records the unattended post-campaign verification, dataset archival,
// benchmark index refresh, and self-linted retro artifacts generated at the end of campaign run.
type AutonomousCloseReceipt struct {
	AuditPassed         bool   `json:"audit_passed"`
	AuditChecks         int    `json:"audit_checks"`
	CloseEpochSettled   bool   `json:"close_epoch_settled"`
	ContractPath        string `json:"contract_path,omitempty"`
	ContractSHA256      string `json:"contract_sha256,omitempty"`
	DatasetDir          string `json:"dataset_dir,omitempty"`
	BenchmarkSuiteBuilt bool   `json:"benchmark_suite_built,omitempty"`
	RetroPacketPath     string `json:"retro_packet_path,omitempty"`
	RetroReportPath     string `json:"retro_report_path,omitempty"`
	RetroLintPassed     bool   `json:"retro_lint_passed"`
	// ContractVerified is false when the probes of the contract never ran on this control, for example without a GPU.
	ContractVerified bool     `json:"contract_verified"`
	Warnings         []string `json:"warnings,omitempty"` // every step that failed, with its reason
}

// Err is the only judge of an unattended close: any step that failed or left no evidence makes it non-nil.
func (r AutonomousCloseReceipt) Err() error {
	var missing []string
	for _, step := range []struct {
		name string
		ok   bool
	}{
		{"audit", r.AuditPassed},
		{"close_epoch", r.CloseEpochSettled},
		{"dataset", r.DatasetDir != "" && r.BenchmarkSuiteBuilt},
		{"retro_lint", r.RetroLintPassed},
	} {
		if !step.ok {
			missing = append(missing, step.name)
		}
	}
	if len(missing) == 0 && len(r.Warnings) == 0 {
		return nil
	}
	return fmt.Errorf("autonomous close verification failed (steps %v): %s", missing, strings.Join(r.Warnings, "; "))
}

var autonomyEnterLockTimeout = 30 * time.Second

// PrepareAutonomousRun runs pre-session host/exclusive-GPU preflight through internal/probe and
// internal/scheduler, and warms up the operator contract. release gives the GPU back. It runs the exit command
// once, and only that call returns its error.
func (s *CampaignService) PrepareAutonomousRun(ctx context.Context, campaignID, baseURL, model string) (release func() error, contractPath string, err error) {
	release = func() error { return nil }
	if s == nil {
		return release, "", nil
	}
	o, closeDB, err := s.open(ctx, campaignID)
	if err != nil {
		return release, "", err
	}
	targetID := o.ID
	hg := o.spec.Optimize.HostGuard
	device := 0
	if len(o.spec.Optimize.DeviceIndices) > 0 {
		device = o.spec.Optimize.DeviceIndices[0]
	}

	if hg != nil && (hg.MinFreeMemMB > 0 || hg.MaxRunnableProcs > 0 || len(hg.ExclusiveEnterCmd) > 0) {
		pReg := probe.NewRegistry().WithStore(o.DB).WithCampaign(targetID, "")
		var preflightIDs []string
		if hg.MinFreeMemMB > 0 || hg.MaxRunnableProcs > 0 {
			pReg.Register(probe.HostProbe{Config: probe.HostConfig{
				ID:               "host",
				MinFreeMemMB:     hg.MinFreeMemMB,
				MaxRunnableProcs: hg.MaxRunnableProcs,
			}})
			preflightIDs = append(preflightIDs, "host")
		} else {
			pReg.Register(probe.NewFuncProbe(scheduler.AutonomyReadinessProbeID, probe.KindEnvironment, func(context.Context) probe.Report {
				return probe.Report{Status: probe.StatusPass, Metrics: map[string]any{"exclusive_hook": len(hg.ExclusiveEnterCmd) > 0}}
			}))
			preflightIDs = append(preflightIDs, scheduler.AutonomyReadinessProbeID)
		}
		entered := false
		sched := scheduler.New(pReg, o.DB)
		_, serr := sched.Submit(ctx, scheduler.WorkItem{
			ID:             fmt.Sprintf("%s-autonomy-enter-%d", targetID, time.Now().UTC().UnixNano()),
			CampaignID:     targetID,
			Kind:           scheduler.ResourceGPU,
			Slot:           scheduler.SlotForDevice(device),
			LockTimeout:    autonomyEnterLockTimeout,
			LockWaitPrefix: fmt.Sprintf("%s-autonomy-lock-%d", targetID, time.Now().UTC().UnixNano()),
			Preflight:      preflightIDs,
			Execute: func(sctx context.Context) error {
				if len(hg.ExclusiveEnterCmd) == 0 {
					return nil
				}
				res, rerr := proc.RunIsolated(sctx, proc.RunOptions{
					Command: hg.ExclusiveEnterCmd,
					Env:     []string{"KARSI_EXCLUSIVE_HOOK=enter"},
					Timeout: 60 * time.Second,
				})
				if rerr != nil || res.ExitCode != 0 {
					return fmt.Errorf("exclusive_enter_cmd %v failed (exit=%d err=%v): %s",
						hg.ExclusiveEnterCmd, res.ExitCode, rerr, strings.TrimSpace(string(res.Stderr)))
				}
				entered = true
				return nil
			},
		})
		if len(hg.ExclusiveExitCmd) > 0 {
			exitCmd := append([]string(nil), hg.ExclusiveExitCmd...)
			var once sync.Once
			release = func() (rerr error) {
				once.Do(func() {
					res, xerr := proc.RunIsolated(context.WithoutCancel(ctx), proc.RunOptions{
						Command: exitCmd,
						Env:     []string{"KARSI_EXCLUSIVE_HOOK=exit"},
						Timeout: 60 * time.Second,
					})
					if xerr != nil || res.ExitCode != 0 {
						rerr = fmt.Errorf("exclusive_exit_cmd %v failed (exit=%d err=%v): %s",
							exitCmd, res.ExitCode, xerr, strings.TrimSpace(string(res.Stderr)))
						// The receipt on disk is already written, and a later finish cannot see this failure.
						o2, close2, oerr := s.open(context.WithoutCancel(ctx), targetID)
						if oerr != nil {
							rerr = errors.Join(rerr, oerr)
							return
						}
						recordEngineRSIFailure(ctx, o2.DB, o2.ID, "autonomy:exclusive_exit_failed", rerr)
						close2()
					}
				})
				return rerr
			}
		}
		if serr != nil {
			closeDB()
			if entered { // the hook ran, and only the bookkeeping after it failed
				serr = errors.Join(serr, release())
			}
			return func() error { return nil }, "", serr
		}
	}
	closeDB()

	if _, cPath, cerr := s.EnsureCampaignContract(ctx, targetID, baseURL, model); cerr == nil {
		contractPath = cPath
	} else {
		// best-effort: non-fatal friction recording after optional contract warmup
		if o2, close2, oerr := s.open(ctx, targetID); oerr == nil {
			recordEngineRSIFailure(context.WithoutCancel(ctx), o2.DB, o2.ID, "contract:auto_extract_failed", cerr)
			close2()
		}
	}
	return release, contractPath, nil
}

var sharedAutonomyVerifier = sync.OnceValues(func() (*verify.Client, error) {
	return verify.NewClient("")
})

// SettleAutonomousClose completes unattended post-campaign verification, dataset & benchmark manifest
// indexing, and RL01-RL07 self-linted retro packet emission after Finish closes a campaign.
func (s *CampaignService) SettleAutonomousClose(ctx context.Context, campaignID string) (AutonomousCloseReceipt, error) {
	var rec AutonomousCloseReceipt
	if s == nil {
		return rec, nil
	}
	settleCtx := context.WithoutCancel(ctx)
	auditRep, aerr := s.Audit(settleCtx, campaignID)
	if aerr != nil {
		return rec, fmt.Errorf("autonomous close audit: %w", aerr)
	}
	rec.AuditPassed = auditRep.Passed
	rec.AuditChecks = len(auditRep.Checks)
	if !auditRep.Passed {
		for _, chk := range auditRep.Checks {
			if !chk.Passed {
				rec.Warnings = append(rec.Warnings, fmt.Sprintf("audit[%s]: %s", chk.Name, chk.Detail))
			}
		}
	}

	o, closeDB, oerr := s.open(settleCtx, campaignID)
	if oerr != nil {
		return rec, oerr
	}
	campDir := o.Dir
	arch := campaignArchName(o.spec.Optimize)
	task := holdoutTask(o.spec.Optimize)
	if task == "" {
		task = verify.CanonicalTaskName(o.spec.Optimize.ControlPath)
	}
	if task == "" {
		task = verify.CanonicalTaskName(o.baseline)
	}
	if _, serr := os.Stat(filepath.Join(campDir, closeEpochMarker)); serr == nil {
		rec.CloseEpochSettled = true
	} else {
		rec.Warnings = append(rec.Warnings, closeEpochFailures(settleCtx, o)...)
	}
	controlPath, controlSHA := o.spec.Optimize.ControlPath, o.contract.BaselineSHA256
	closeDB()

	if task != "" && !store.IsDisabledPath(s.Root) {
		loaded, cp, lerr := harness.DiscoverOperatorContract(s.Root, controlPath, task)
		if lerr != nil {
			rec.Warnings = append(rec.Warnings, fmt.Sprintf("the operator contract was not enforced: %v", lerr))
		}
		if lerr == nil && loaded != nil {
			rec.ContractPath = cp
			rec.ContractVerified = loaded.ControlVerifiedSHA != "" && loaded.ControlVerifiedSHA == controlSHA
			if bySHA, _, serr := harness.LoadOperatorContractBySHA(s.Root, loaded.SHA256); serr == nil && bySHA != nil {
				rec.ContractSHA256 = bySHA.SHA256
			}
		}
	}

	// Refresh unified dataset integrity & 3-track benchmark manifest. The close epoch must have written the dataset.
	// BuildBenchmarkSuite already runs VerifyCorpusIntegrity upfront, avoiding duplicate blob hashing.
	if strings.TrimSpace(s.Root) != "" && !store.IsDisabledPath(s.Root) {
		dsDir := store.DatasetDir(s.Root)
		if _, serr := os.Stat(filepath.Join(dsDir, "CATALOG.json")); serr == nil {
			rec.DatasetDir = dsDir
			unlock, berr := datarsi.LockDataset(settleCtx, dsDir)
			if berr == nil {
				_, berr = bench.BuildBenchmarkSuite(bench.BenchmarkSuiteConfig{
					DatasetDir: dsDir,
					OutDir:     filepath.Join(dsDir, "benchmarks"),
				})
				unlock()
			}
			if berr == nil {
				rec.BenchmarkSuiteBuilt = true
			} else {
				rec.Warnings = append(rec.Warnings, "benchmark_suite: "+berr.Error())
			}
		} else {
			rec.Warnings = append(rec.Warnings, "dataset_missing: "+serr.Error())
		}
	}

	// Generate RL01-RL07 self-linted retro report under <campaignDir>/retro/ (outside sealed_manifests).
	if strings.TrimSpace(s.Root) != "" && !store.IsDisabledPath(s.Root) && strings.TrimSpace(campDir) != "" {
		vc, verr := sharedAutonomyVerifier()
		if verr != nil {
			rec.Warnings = append(rec.Warnings, "retro_verifier: "+verr.Error())
		} else {
			retroDir := filepath.Join(campDir, "retro")
			pkt, _, rerr := datarsi.RunRetroPipeline(settleCtx, datarsi.RetroPipelineConfig{
				DBPaths:          []string{store.CampaignsDBPath(s.Root)},
				CampaignID:       campaignID,
				ArchTag:          arch,
				OutDir:           retroDir,
				EnforcerRegistry: store.EnforcersPath(s.Root),
				Strict:           true,
				Verifier:         vc,
			})
			if rerr == nil {
				rec.RetroPacketPath = filepath.Join(retroDir, "retro-packet.json")
				rec.RetroReportPath = filepath.Join(retroDir, "retro-report.md")
				rec.RetroLintPassed = pkt.LintReport != nil && pkt.LintReport.Passed
			} else {
				rec.Warnings = append(rec.Warnings, "retro_pipeline: "+rerr.Error())
			}
		}
	}
	if strings.TrimSpace(campDir) != "" {
		raw, werr := json.MarshalIndent(rec, "", "  ")
		receiptDir := filepath.Join(campDir, "retro")
		if werr == nil {
			werr = os.MkdirAll(receiptDir, 0o755)
		}
		if werr == nil {
			werr = proc.WriteFileAtomic(filepath.Join(receiptDir, "autonomy-receipt.json"), append(raw, '\n'), 0o644)
		}
		if werr != nil {
			rec.Warnings = append(rec.Warnings, "autonomy_receipt_write: "+werr.Error())
		}
	}
	return rec, nil
}

// closeEpochFailures tells why the close epoch of o left no marker.
func closeEpochFailures(ctx context.Context, o *openCampaign) []string {
	frictions, err := o.DB.ListFrictions(ctx, o.ID)
	if err != nil {
		return []string{"close_epoch: not settled, and the friction ledger is unreadable: " + err.Error()}
	}
	var out []string
	for _, f := range frictions {
		if f.Source == store.FrictionEngine && f.Status == "open" && strings.HasPrefix(f.Signature, "rsi:") {
			out = append(out, "close_epoch["+f.Signature+"]: "+f.Text)
		}
	}
	if len(out) == 0 {
		out = []string{"close_epoch: not settled, and no reason was recorded"}
	}
	return out
}

// loadCachedAutonomousClose reads the receipt of a close that passed. A failed close is settled again.
func loadCachedAutonomousClose(campDir string) (*AutonomousCloseReceipt, bool) {
	if strings.TrimSpace(campDir) == "" {
		return nil, false
	}
	raw, err := os.ReadFile(filepath.Join(campDir, "retro", "autonomy-receipt.json"))
	if err != nil || len(raw) == 0 {
		return nil, false
	}
	var rec AutonomousCloseReceipt
	if json.Unmarshal(raw, &rec) != nil || rec.Err() != nil {
		return nil, false
	}
	return &rec, true
}
