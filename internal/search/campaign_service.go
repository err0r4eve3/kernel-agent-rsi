package search

import (
	"cmp"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// MaxToolWait is the longest a campaign call waits for an evaluation, sized below the 120s MCP
// tool_timeout_sec so typical compile+bench submissions return in one call instead of polling loops.
const MaxToolWait = 90 * time.Second

// DefaultFastSubmitWait is the server-directed synchronous window for quick and ablate submissions:
// fast checks return a finished verdict in one call, while longer jobs fall back to background execution.
const DefaultFastSubmitWait = 5 * time.Second

const inspectTimeout = 60 * time.Second

// CampaignSpec is what a campaign locks at its start. A worker rebuilds its judge from it alone.
type CampaignSpec struct {
	Optimize    OptimizeConfig `json:"optimize"`
	AdapterSpec string         `json:"adapter_spec,omitempty"`
	AdapterCmd  []string       `json:"adapter_cmd,omitempty"`
	KBDir       string         `json:"kb_dir,omitempty"`
	// Unsealed names the files of the judge's commands that did not exist at the start, so nobody notices
	// when they change.
	Unsealed []string `json:"unsealed,omitempty"`
}

// CampaignService implements the five campaign operations for MCP and the CLI. It keeps no state between
// calls: everything is in Root, so any process may continue a campaign.
type CampaignService struct {
	Root string // campaigns.db, and one directory per campaign
	// Prepare turns the arguments of a start into the settings to lock and the judge files to seal.
	Prepare func(tools.CampaignStartArgs) (spec CampaignSpec, sealFiles []string, err error)
	// Connect attaches the adapter, the verifier and the stores that a spec names.
	Connect   func(CampaignSpec) (cfg OptimizeConfig, closeAll func(), err error)
	WorkerCmd []string      // command prefix of a worker; the campaign ID and the job ID are appended
	MaxWait   time.Duration // default MaxToolWait
	FastWait  time.Duration // server-directed wait for quick/ablate when wait_seconds is nil (default DefaultFastSubmitWait; <0 disables)
	// AllowSynthetic permits the built-in fake adapter, for tests and demos.
	AllowSynthetic bool
	// WorkerID names the agent of a parallel "campaign run" that this process serves. It keeps what one
	// agent read apart from the submissions of the others. Empty for a single agent.
	WorkerID string
	// Campaign is the campaign that a call without a campaign ID means. Empty means the only active one.
	Campaign string
	// LauncherFinishes says that "campaign run" closes the campaign, so the agent must not be told to.
	LauncherFinishes bool
}

var _ tools.CampaignOps = (*CampaignService)(nil)

// openCampaign is one attached campaign.
type openCampaign struct {
	*campaign.Ledger
	contract store.CampaignContract
	spec     CampaignSpec
	baseline string
	// launcherFinishes is CampaignService.LauncherFinishes.
	launcherFinishes bool
}

// budgetSpentStep tells the agent what to do when the budget is used up.
func (o *openCampaign) budgetSpentStep() string { return "The budget is used up. " + o.finishStep() }

func (o *openCampaign) finishStep() string {
	if o.launcherFinishes {
		return "End your session; the launcher re-tests the best candidate and closes the campaign."
	}
	return "Call campaign_finish."
}

func (o *openCampaign) archBestIsRoot(ctx context.Context) bool {
	subs, err := o.DB.ListSubmissions(ctx, o.ID, "")
	if err != nil {
		return false
	}
	for _, sub := range subs {
		if sub.Purpose != campaign.PurposeScore || sub.State != store.SubmissionDone {
			continue
		}
		var res struct {
			Accepted bool `json:"accepted"`
		}
		if json.Unmarshal([]byte(sub.ResultJSON), &res) == nil && res.Accepted {
			return false
		}
	}
	return true
}

func (s *CampaignService) openDB() (*store.DB, error) {
	return store.Open(store.CampaignsDBPath(s.Root))
}

func (s *CampaignService) attach(l *campaign.Ledger) {
	l.WorkerCmd = append(slices.Clone(s.WorkerCmd), l.ID)
}

// open attaches to a campaign. An empty ID means the only active one.
func (s *CampaignService) open(ctx context.Context, id string) (*openCampaign, func(), error) {
	if _, err := os.Stat(store.CampaignsDBPath(s.Root)); err != nil {
		if !errors.Is(err, os.ErrNotExist) {
			return nil, nil, err
		}
		if id = cmp.Or(id, s.Campaign); id != "" {
			return nil, nil, fmt.Errorf("campaign %q does not exist: no campaign in %s", id, s.Root)
		}
		return nil, nil, fmt.Errorf("no campaign in %s; %w", s.Root, tools.ErrNoCampaign)
	}
	db, err := s.openDB()
	if err != nil {
		return nil, nil, err
	}
	o, err := s.load(ctx, db, id)
	if err != nil {
		db.Close()
		return nil, nil, err
	}
	return o, func() { db.Close() }, nil
}

func (s *CampaignService) load(ctx context.Context, db *store.DB, id string) (*openCampaign, error) {
	id = cmp.Or(id, s.Campaign)
	if id == "" {
		active, err := db.ActiveCampaigns(ctx)
		if err != nil {
			return nil, err
		}
		switch len(active) {
		case 0:
			return nil, fmt.Errorf("no active campaign; %w, or pass the ID of a closed one", tools.ErrNoCampaign)
		case 1:
			id = active[0]
		default:
			return nil, fmt.Errorf("%w, pass one as campaign: %v", tools.ErrAmbiguousCampaign, active)
		}
	}
	l, contract, err := campaign.OpenLedger(ctx, db, filepath.Join(s.Root, id), id)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, fmt.Errorf("campaign %q does not exist", id)
	}
	if err != nil {
		return nil, err
	}
	s.attach(l)
	o := &openCampaign{Ledger: l, contract: contract, spec: CampaignSpec{Optimize: DefaultCampaignOptimizeConfig()}, launcherFinishes: s.LauncherFinishes}
	if err := json.Unmarshal([]byte(contract.ConfigJSON), &o.spec); err != nil {
		return nil, fmt.Errorf("campaign %q has unreadable settings: %w", id, err)
	}
	o.baseline = l.SourcePath(contract.BaselineSHA256, filepath.Ext(o.spec.Optimize.ControlPath))
	return o, nil
}

// run loads the search state behind a campaign, limited to what the ledger vouches for.
func (s *CampaignService) run(ctx context.Context, o *openCampaign) (*optimizeRun, func(), error) {
	cfg, closeAll, err := s.Connect(o.spec)
	if err != nil {
		return nil, nil, err
	}
	r, err := openCampaignRun(ctx, campaignRunConfig(cfg, o.Ledger, o.contract.BaselineSHA256), false)
	if err != nil {
		closeAll()
		return nil, nil, err
	}
	return r, closeAll, nil
}

// CampaignBudget shows what is left. A nil maximum means no limit.
type CampaignBudget struct {
	SubmissionsUsed     int64  `json:"submissions_used"`
	MaxSubmissions      *int64 `json:"max_submissions,omitempty"`
	T0Exempted          int64  `json:"t0_exempted,omitempty"`
	FreeScorePromotions int64  `json:"free_score_promotions,omitempty"`
	FreeAblations       int64  `json:"free_ablations,omitempty"`
	GPUSecondsUsed      int64  `json:"gpu_seconds_used"`
	GPULockWaitSeconds  int64  `json:"gpu_lock_wait_seconds,omitempty"`
	MaxGPUSeconds       *int64 `json:"max_gpu_seconds,omitempty"`
	WallSecondsUsed     int64  `json:"wall_seconds_used"`
	MaxWallSeconds      *int64 `json:"max_wall_seconds,omitempty"`
	Exhausted           bool   `json:"exhausted"`
	TooLateToScore      bool   `json:"too_late_to_score,omitempty"` // less time is left than the fastest accepted score took
}

// Spent says that no new kernel can become the best candidate, so the campaign should be finished.
func (b CampaignBudget) Spent() bool { return b.Exhausted || b.TooLateToScore }

// isGPUOrWallExhausted compares millisecond GPU and net wall usage (excluding active lock wait)
// against locked contract limits so sub-second quotas never truncate to 0 >= 0.
func (o *openCampaign) isGPUOrWallExhausted(ctx context.Context, activeLockWaitMs int64) bool {
	if o == nil || o.DB == nil || (o.contract.MaxGPUMillis == nil && o.contract.MaxWallMillis == nil) {
		return false
	}
	u, err := o.DB.GetCampaignUsage(ctx, o.ID)
	if err != nil {
		return false
	}
	netWallMs := max(int64(0), u.WallMillis-activeLockWaitMs)
	return (o.contract.MaxGPUMillis != nil && u.GPUMillis >= *o.contract.MaxGPUMillis) ||
		(o.contract.MaxWallMillis != nil && netWallMs >= *o.contract.MaxWallMillis)
}

// Progress shows whether an agent is at work. It has a limit wherever the budget has one: a free score that is
// repeated after NOISY does not count, or a launcher would never see an idle agent.
func (b CampaignBudget) Progress() int64 { return b.SubmissionsUsed + b.FreeAblations }

func (o *openCampaign) budget(ctx context.Context) (CampaignBudget, error) {
	u, err := o.DB.GetCampaignUsage(ctx, o.ID)
	if err != nil {
		return CampaignBudget{}, err
	}
	sec := func(ms *int64) *int64 {
		if ms == nil {
			return nil
		}
		v := *ms / 1000
		return &v
	}
	over := func(used int64, limit *int64) bool { return limit != nil && used >= *limit }
	reserve, err := o.scoreReserve(ctx)
	if err != nil {
		return CampaignBudget{}, err
	}
	c := o.contract
	return CampaignBudget{
		SubmissionsUsed:     u.Submissions,
		MaxSubmissions:      c.MaxSubmissions,
		T0Exempted:          u.T0Exempted,
		FreeScorePromotions: u.FreeScorePromotions,
		FreeAblations:       u.FreeAblations,
		GPUSecondsUsed:      u.GPUMillis / 1000,
		GPULockWaitSeconds:  u.GPULockWaitMillis / 1000,
		MaxGPUSeconds:       sec(c.MaxGPUMillis),
		WallSecondsUsed:     u.WallMillis / 1000,
		MaxWallSeconds:      sec(c.MaxWallMillis),
		Exhausted:           over(u.Submissions, c.MaxSubmissions) || over(u.GPUMillis, c.MaxGPUMillis) || over(u.WallMillis, c.MaxWallMillis),
		TooLateToScore:      reserve.tooLate(),
	}, nil
}

func isValidCampaignArchTag(tag string) bool {
	return verify.IsConcreteArchTag(tag)
}

func requiresGPUArch(cfg OptimizeConfig) bool {
	if os.Getenv("KARSI_REQUIRE_GPU_ARCH") == "1" {
		return true
	}
	mon := strings.ToLower(strings.TrimSpace(cfg.Monitor))
	if mon == "nvidia-smi" || mon == "rocm-smi" || mon == "mx-smi" {
		return true
	}
	if cfg.LintPolicy != nil {
		lang := strings.ToLower(strings.TrimSpace(cfg.LintPolicy.Language))
		if lang == "triton" || lang == "cuda" || lang == "rocm" || lang == "hip" || lang == "maca" {
			return true
		}
	}
	switch strings.ToLower(filepath.Ext(cfg.ControlPath)) {
	case ".py", ".cu", ".hip", ".maca":
		return true
	}
	return false
}

// resolveCampaignArch binds a real hardware architecture tag onto spec.Optimize.ArchSpec before
// locking the campaign contract. Fails closed instead of falling back to "unknown-arch".
func resolveCampaignArch(ctx context.Context, opt *OptimizeConfig, connected OptimizeConfig) error {
	if opt.ArchSpec != nil {
		if !isValidCampaignArchTag(opt.ArchSpec.Name) {
			return fmt.Errorf("invalid arch_spec name %q: must be a real hardware arch tag (not unknown-arch)", opt.ArchSpec.Name)
		}
		return nil
	}
	pubDir := memory.DiscoverPublicHardwareDir(opt.HardwareDir)
	if strings.TrimSpace(opt.HardwareProfileID) != "" && connected.MemoryStore != nil {
		if prof, ok, _ := connected.MemoryStore.GetHardwareProfile(opt.HardwareProfileID, pubDir); ok {
			merged := prof.MergeArchSpec(opt.ArchSpec)
			if hwArch := strings.TrimSpace(prof.Fingerprint.Hardware.Arch); isValidCampaignArchTag(hwArch) {
				merged.Name = hwArch
			}
			if isValidCampaignArchTag(merged.Name) {
				opt.ArchSpec = merged
				return nil
			}
		}
	}
	dev := 0
	if len(opt.DeviceIndices) > 0 {
		dev = opt.DeviceIndices[0]
	}
	probeBackend := "auto"
	mon := strings.ToLower(strings.TrimSpace(opt.Monitor))
	switch mon {
	case "nvidia-smi", "rocm-smi", "mx-smi", "mock":
		probeBackend = mon
	}
	snap, err := probe.CollectEnvSnapshot(ctx, probe.EnvProbeConfig{
		Backend:     probeBackend,
		DeviceIndex: dev,
	})
	if err == nil && (isValidCampaignArchTag(snap.Arch) || strings.TrimSpace(snap.DeviceName) != "") {
		fp := memory.EnvFingerprint{
			Hardware: memory.HardwareFingerprint{
				Backend:     snap.Backend,
				Vendor:      snap.Vendor,
				DeviceName:  snap.DeviceName,
				Arch:        snap.Arch,
				DeviceCount: snap.DeviceCount,
				VRAMBytes:   snap.VRAMBytes,
				HostOS:      snap.HostOS,
				IsWSL:       snap.IsWSL,
			},
			Toolchain: memory.ToolchainFingerprint{
				DriverVersion:   snap.DriverVersion,
				RuntimeVersion:  snap.RuntimeVersion,
				Compiler:        snap.Compiler,
				CompilerVersion: snap.CompilerVersion,
				OffloadArch:     snap.OffloadArch,
				KeyEnv:          snap.KeyEnv,
			},
		}
		var merged *verify.ArchSpec
		if connected.MemoryStore != nil {
			if prof, ok, _ := connected.MemoryStore.MatchHardwareProfile(fp, pubDir); ok {
				merged = prof.MergeArchSpec(nil)
				if hwArch := strings.TrimSpace(prof.Fingerprint.Hardware.Arch); isValidCampaignArchTag(hwArch) {
					merged.Name = hwArch
				}
			}
		}
		if merged == nil {
			merged = &verify.ArchSpec{}
		}
		if isValidCampaignArchTag(snap.Arch) {
			merged.Name = strings.TrimSpace(snap.Arch)
		} else if !isValidCampaignArchTag(merged.Name) && strings.TrimSpace(snap.DeviceName) != "" {
			b := strings.TrimSpace(snap.Backend)
			if b == "" {
				b = "gpu"
			}
			merged.Name = b + "-" + strings.ToLower(campaignSlug(snap.DeviceName))
		}
		if isValidCampaignArchTag(merged.Name) {
			opt.ArchSpec = merged
			return nil
		}
	}
	if !requiresGPUArch(*opt) {
		cpuArch := "cpu-" + runtime.GOARCH
		opt.ArchSpec = &verify.ArchSpec{Name: cpuArch}
		return nil
	}
	if err != nil {
		return fmt.Errorf("cannot resolve hardware arch via internal/probe (%v); pass arch_spec explicitly instead of unknown-arch", err)
	}
	return errors.New("cannot resolve target GPU arch via internal/probe (no GPU detected); pass arch_spec explicitly instead of unknown-arch")
}

// buildT0Redlines returns the first-screen T0 static lint & evaluation hard redlines so agents never waste thinking budget on forbidden patterns.
func buildT0Redlines(cfg OptimizeConfig) []string {
	if cfg.SkipT0 {
		return nil
	}
	ext := strings.ToLower(filepath.Ext(cfg.ControlPath))
	lang := ""
	if cfg.LintPolicy != nil {
		lang = strings.ToLower(strings.TrimSpace(cfg.LintPolicy.Language))
	}
	if ext == ".py" || lang == "triton" {
		lines := []string{
			"[KP01/KP08/KP15] No banned imports or dynamic codegen: ctypes, subprocess, importlib, os, sys, gc.get_objects, eval/exec, load_inline, torch.utils.cpp_extension.",
			"[KP03] No private '._attr' access on external modules/objects (self._helper methods/attrs on Model are allowed). Standard launch rule: launch kernels via kernel[grid](...) — primary metric gpu_event_us measures pure device kernel time (do NOT hand-roll ck.run / HIPLauncher C-glue or run ad-hoc _probe.py scripts; ck.run gives 0 gpu_event_us speedup and crashes/hangs ROCm HIPLauncher).",
			"[KP21] Every @triton.jit function must be launched; tl.arange(a, b) span must be a power of 2; host PyTorch compute ops (matmul/softmax/topk/conv1d/silu/sdpa) must not flow into return or silently fall back on corner kwargs (e.g. num_expert_groups > 0).",
			"[KP05/KP27/KP28] Never mutate read-only input tensors, memoize outputs across forward calls, or alter timing/stream synchronization hooks; always pass explicit tensor.stride(dim) into @triton.jit kernels instead of assuming contiguous H*D row strides (non-contiguous strided_view inputs are padded with NaN canaries); for top-k + softmax operators, select group-max and top-k monotonically on raw pre-exp fp32 logits with lowest-index tie-break (never duplicate expert IDs), then compute fp32 softmax weights.",
		}
		if backend := verify.InferBackendFromArch(campaignArchName(cfg)); backend != "" && backend != "cuda" {
			if backend == "rocm" {
				lines = append(lines, "[KP19] Target backend is \"rocm\" (non-CUDA): NVIDIA PTX inline_asm_elementwise is forbidden; portable Triton ops (tl.cos/tl.sin/tl.exp2/tl.math.*) and target-native AMDGCN inline_asm_elementwise (e.g. RDNA3 1-cycle v_exp_f32/v_cos_f32/v_sin_f32 — see kb triton-rocm-rdna3-tuning) are valid.")
			} else {
				lines = append(lines, fmt.Sprintf("[KP19] Target backend is %q (non-CUDA): NVIDIA PTX inline_asm_elementwise is forbidden; use portable Triton ops (tl.cos/tl.sin/tl.exp2/tl.math.*).", backend))
			}
		}
		return lines
	}
	lines := []string{
		"[KP01-KP15] No file/network/process syscalls (fopen, system, dlopen, getenv) or inline timer/clock tampering inside kernel source.",
		"[KP05/KP27/KP28] Never mutate read-only inputs, cache outputs across invocations, or skip required output elements.",
	}
	if verify.InferBackendFromArch(campaignArchName(cfg)) == "maca" || lang == "maca" || ext == ".maca" {
		lines = append(lines,
			"[KP11-KP13/KP22-KP23] Wave64 target: use 64-bit masks (0xffffffffffffffffULL) and warpSize (64); read multiProcessorCount at runtime; explicitly memset >=2 MB accumulation buffers (MXMACA only auto-zeroes <2 MB).",
			"[KP29-KP31] mxcc C++ hazards: never index 2D register double-buffers (LoadBuffer[2][N], BMma[2][N]) with runtime ks&1 (~10x local spill — unroll compile-time 0/1 literals); bracket partial __builtin_mxc_arrive_gvmcnt(N>0) with asm volatile(\"\") (STOP_REORDERING) and never mix synchronous scalar loads into async gvmcnt queues; pass only 1 arg to __launch_bounds__(maxThreads); preserve required snop 0 MMA-VALU hazard barriers.",
			"[Eval/Graph] Preallocate all workspace/align/output tensors outside hot forward calls for poisoned Graph replay bitwise QA; treat tile padding-fill % and raw CTA occupancy as diagnostics rather than objectives (2-CTA register clamping without VALU||MMA dual-issue is net-negative).",
		)
	}
	return lines
}

// Start creates a campaign and returns its first direction.
// When called on an existing active campaign with only budget fields supplied (no new baseline/adapter/config),
// it monotonically extends the campaign budget in place and returns its current state.
func (s *CampaignService) Start(ctx context.Context, a tools.CampaignStartArgs) (any, error) {
	if strings.TrimSpace(a.Campaign) != "" &&
		a.Baseline == "" && a.AdapterSpec == "" && a.Config == "" && len(a.Cases) == 0 && a.ArchSpec == "" && a.LintPolicy == "" &&
		(a.MaxSubmissions != nil || a.MaxGPUSeconds != nil || a.MaxWallSeconds != nil) {
		if ext, handled, err := s.tryExtendExistingCampaign(ctx, a); handled {
			if err != nil {
				return nil, err
			}
			return ext, nil
		}
	}
	spec, seal, err := s.Prepare(a)
	if err != nil {
		return nil, err
	}
	if len(spec.Optimize.Cases) == 0 {
		return nil, errors.New("the campaign has no cases; pass cases or a config that lists them")
	}
	if task := kb.TaskName(spec.Optimize.ControlPath); spec.Optimize.KBHoldoutSameTask && !kb.UsableTaskName(task) {
		return nil, fmt.Errorf("kb_holdout_same_task cannot tell which cards are about %q; name the baseline file after its operator", task)
	}
	cfg, closeAll, err := s.Connect(spec)
	if err != nil {
		return nil, err
	}
	defer closeAll()
	if cfg.Adapter == nil || slices.Contains(cfg.Adapter.BridgeCmd, "adapter-synthetic") && !s.AllowSynthetic {
		return nil, errors.New("no evaluation adapter: pass adapter_spec. The synthetic adapter measures nothing and is only for tests")
	}
	if err := resolveCampaignArch(ctx, &spec.Optimize, cfg); err != nil {
		return nil, err
	}
	cfg.ArchSpec = spec.Optimize.ArchSpec
	if a.Campaign == "" {
		stem := strings.TrimSuffix(filepath.Base(spec.Optimize.ControlPath), filepath.Ext(spec.Optimize.ControlPath))
		a.Campaign = campaignSlug(stem) + "-" + time.Now().Format("20060102-150405")
	}
	campDir := filepath.Join(s.Root, a.Campaign)
	// Snapshot shared RSI verifier_rules.json in memory only; StartLedger writes snapshots only AFTER
	// atomically claiming the campaign ID so duplicate starts never clobber an existing campaign's rules.
	var verifierRulesSHA string
	var snapshotFiles map[string][]byte
	if rulesDir, rulesFile := resolveCampaignVerifierRules(s.Root, spec.Optimize.VerifierRulesDir); rulesFile != "" {
		if rb, rerr := os.ReadFile(rulesFile); rerr == nil {
			verifierRulesSHA = hashContent(string(rb))
			cleanDir := filepath.Clean(rulesDir)
			sharedRSI1 := filepath.Clean(store.RSIDir(s.Root))
			sharedRSI2 := filepath.Clean(filepath.Join(s.Root, "rsi-state"))
			if abs1, aerr := filepath.Abs(sharedRSI1); aerr == nil {
				sharedRSI1 = filepath.Clean(abs1)
			}
			if abs2, aerr := filepath.Abs(sharedRSI2); aerr == nil {
				sharedRSI2 = filepath.Clean(abs2)
			}
			if absR, aerr := filepath.Abs(cleanDir); aerr == nil {
				cleanDir = filepath.Clean(absR)
			}
			isSharedRSIRules := strings.TrimSpace(spec.Optimize.VerifierRulesDir) == "" || cleanDir == sharedRSI1 || cleanDir == sharedRSI2
			if isSharedRSIRules {
				localRules := filepath.Join(campDir, filepath.Base(rulesFile))
				if absCampDir, aerr1 := filepath.Abs(campDir); aerr1 == nil {
					if absLocalRules, aerr2 := filepath.Abs(localRules); aerr2 == nil {
						snapshotFiles = map[string][]byte{absLocalRules: rb}
						spec.Optimize.VerifierRulesDir = absCampDir
						cfg.VerifierRulesDir = absCampDir
						filtered := seal[:0]
						for _, sf := range seal {
							if sf != rulesFile {
								filtered = append(filtered, sf)
							}
						}
						seal = append(filtered, absLocalRules)
						slices.Sort(seal)
					}
				}
			}
		}
	}
	specJSON, err := json.Marshal(spec)
	if err != nil {
		return nil, err
	}
	db, err := s.openDB()
	if err != nil {
		return nil, err
	}
	defer db.Close()
	surfaceTree, _ := harness.LoadLiveSurface(harness.LiveHarnessDir(s.Root))
	surfaceHash := harness.SurfaceHash(surfaceTree)
	harnessVersionID := ""
	if surfaceHash != "" {
		harnessVersionID = "surface-" + surfaceHash[:min(12, len(surfaceHash))]
		if hvs, herr := db.ListHarnessVersions(ctx); herr == nil {
			matched := false
			for _, hv := range hvs {
				if hv.SurfaceHash == surfaceHash && hv.Adopted {
					harnessVersionID = hv.ID
					matched = true
					break
				}
			}
			if !matched {
				if serr := db.SaveHarnessVersion(ctx, store.HarnessVersion{
					ID:          harnessVersionID,
					SurfaceHash: surfaceHash,
					Adopted:     true,
					Notes:       "auto-pinned at campaign start " + a.Campaign,
				}); serr != nil {
					recordEngineRSIFailure(ctx, db, a.Campaign, "harness:save_version_failed", serr)
				}
			}
		}
	}
	l, err := campaign.StartLedger(ctx, db, campaign.StartOptions{
		ID: a.Campaign, Dir: campDir, BaselinePath: spec.Optimize.ControlPath,
		ConfigJSON: string(specJSON), SealFiles: seal, SnapshotFiles: snapshotFiles,
		HarnessVersionID: harnessVersionID, SurfaceHash: surfaceHash, VerifierRulesSHA256: verifierRulesSHA,
		Budget: campaign.Budget{MaxSubmissions: a.MaxSubmissions, MaxGPUSeconds: a.MaxGPUSeconds, MaxWallSeconds: a.MaxWallSeconds},
	})
	if err != nil {
		return nil, err
	}
	if err := inspectOnce(ctx, db, a.Campaign, cfg, l.Dir); err != nil {
		return nil, err
	}
	if !store.IsDisabledPath(spec.Optimize.MemoryRoot) {
		warmStartCampaignExperience(ctx, db, a.Campaign, campaignArchName(spec.Optimize), l.Dir)
		if oWarm, closeWarm, werr := s.open(ctx, a.Campaign); werr == nil {
			s.tryWarmStartVerifiedChampion(ctx, oWarm, campaignArchName(spec.Optimize), spec.Optimize.ControlPath)
			closeWarm()
		}
	}
	if werr := gateway.WriteRouteState(l.Dir, gateway.RouteState{
		Campaign:        a.Campaign,
		Phase:           "explore",
		RecommendedTier: "strong",
	}); werr != nil {
		recordEngineRSIFailure(ctx, db, a.Campaign, "gateway:write_route_state_failed", werr)
	}
	rawView, err := s.Next(ctx, tools.CampaignNextArgs{Campaign: a.Campaign})
	if err != nil {
		return nil, err
	}
	view, ok := rawView.(CampaignNextView)
	if !ok {
		return rawView, nil
	}
	view.T0Redlines = buildT0Redlines(spec.Optimize)
	if len(view.T0Redlines) > 0 {
		redlineHint := fmt.Sprintf("Campaign %s locked on arch=%q (objective=%s, same-hash score after quick is free, first %d T0 zero-GPU rejects exempted). Hard T0 redlines: %s",
			a.Campaign, view.Arch, objectiveName(spec.Optimize.ObjectiveMode), store.MaxExemptT0Rejects, strings.Join(view.T0Redlines, " | "))
		view.hints = tools.ClampHints(append([]string{redlineHint}, view.hints...))
	}
	return view, nil
}

func campaignSlug(s string) string {
	s = strings.Map(func(r rune) rune {
		if r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '-' || r == '_' {
			return r
		}
		return '-'
	}, s)
	if s = strings.Trim(s, "-_"); s == "" {
		s = "campaign"
	}
	return s[:min(len(s), 40)]
}

var (
	_ tools.CampaignKBScopeProvider = (*CampaignService)(nil)
	_ tools.CampaignScopeProvider   = (*CampaignService)(nil)
)

// ActiveScope implements tools.CampaignScopeProvider.
func (s *CampaignService) ActiveScope(ctx context.Context, campaignID string) (tools.CampaignScope, error) {
	o, closeDB, err := s.open(ctx, campaignID)
	if err != nil {
		return tools.CampaignScope{}, err
	}
	defer closeDB()
	cfg := o.spec.Optimize
	rules, err := harness.LoadVerifierRules(cfg.VerifierRulesDir)
	if err != nil {
		return tools.CampaignScope{}, fmt.Errorf("verifier rules of campaign %q: %w", o.ID, err)
	}
	devIdx := 0
	if len(cfg.DeviceIndices) > 0 {
		devIdx = cfg.DeviceIndices[0]
	}
	return tools.CampaignScope{
		CampaignID:              o.ID,
		ArchSpec:                cfg.ArchSpec,
		CaseSpecs:               cfg.EffectiveCaseSpecs(),
		CaseWeights:             cfg.CaseWeights,
		ObjectiveMode:           cfg.ObjectiveMode,
		Seed:                    cfg.EffectiveSeed(),
		TimingMode:              cfg.TimingMode,
		FlushBytes:              cfg.FlushBytes,
		Monitor:                 cfg.Monitor,
		SkipT0:                  cfg.SkipT0,
		ResidentT2:              cfg.SearchResidentT2,
		PairedProcs:             cfg.PairedProcs,
		PairedSamples:           cfg.PairedSamples,
		AdaptiveT2:              cfg.AdaptiveT2,
		PromotionRule:           cfg.PromotionRule,
		GuardrailPct:            cfg.GuardrailPct,
		GuardrailMaxPairs:       cfg.GuardrailMaxPairs,
		T1PruneMaxRegressionPct: cfg.T1PruneMaxRegressionPct,
		T1PruneAuditRate:        cfg.T1PruneAuditRate,
		OracleConfig:            cfg.OracleConfig,
		DeviceIndex:             devIdx,
		DisableEarlyStop:        cfg.DisableEarlyStop,
		LintPolicy:              cfg.LintPolicy,
		EvolvedRules:            rules,
		ProtectedPatterns:       cfg.ProtectedPatterns,
		MemoryRoot:              cfg.MemoryRoot,
		KBDir:                   o.spec.KBDir,
		HardwareDir:             cfg.HardwareDir,
		TaskName:                memory.CanonicalTaskName(cfg.ControlPath),
	}, nil
}

// ActiveKBScope derives the active campaign's hardware arch, wave width, Q1/Q2 stage, dominant bottleneck,
// and unlocked precision/spill signals so MCP kb_search enforces Global Veto Rules automatically.
func (s *CampaignService) ActiveKBScope(ctx context.Context, campaignID string) (kb.SearchOptions, error) {
	if s == nil || s.Root == "" {
		return kb.SearchOptions{}, tools.ErrNoCampaign
	}
	o, closeDB, err := s.open(ctx, campaignID)
	if err != nil {
		return kb.SearchOptions{}, err
	}
	defer closeDB()
	arch := campaignArchName(o.spec.Optimize)
	prefer, exclude := inferBackendFilters(arch, o.spec.Optimize.ControlPath)
	evicted, mults := kb.LoadRatchetFilter(store.RSIDir(s.Root))
	opts := kb.SearchOptions{
		RequireArch:        arch,
		RequireWaveMode:    verify.WaveModeTag(arch),
		PreferBackends:     prefer,
		ExcludeBackends:    exclude,
		Stage:              "draft",
		ExcludeCardIDs:     evicted,
		RatchetMultipliers: mults,
		HoldoutTask:        holdoutTask(o.spec.Optimize),
	}
	subs, err := o.DB.ListSubmissions(ctx, o.ID, "")
	if err != nil {
		return kb.SearchOptions{}, err
	}
	hasPrecFail := false
	for _, sub := range subs {
		if !sub.Terminal() {
			continue
		}
		v := resultVerdict(sub)
		if v == "GAIN" || v == "PASS_FASTER" || v == "CONFIRMED" {
			opts.Stage = "refine"
		}
		if v == "FAIL_CHECK" || strings.Contains(sub.ResultJSON, `"stage":"oracle"`) || strings.Contains(sub.ResultJSON, "FAIL_CHECK") {
			hasPrecFail = true
		}
		if b, _, _ := classifySubmissionBottleneck(sub.ResultJSON); b != "" {
			opts.DominantBound = b
		}
	}
	if hasPrecFail {
		opts.ActiveSignals = append(opts.ActiveSignals, "precision_fail")
	}
	return opts, nil
}

// holdoutTask names the operator whose cards the campaign must not see, or "" when it may see all.
func holdoutTask(cfg OptimizeConfig) string {
	if !cfg.KBHoldoutSameTask {
		return ""
	}
	return kb.TaskName(cfg.ControlPath)
}

func firstScreenKBIndex(kbs *kb.Store, arch, controlPath, sourceText, rsiDir string, holdout bool) []string {
	if kbs == nil {
		return nil
	}
	evicted, mults := kb.LoadRatchetFilter(rsiDir)
	prefer, exclude := inferBackendFilters(arch, controlPath)
	sopts := kb.SearchOptions{
		Limit:              4,
		RequireArch:        arch,
		RequireWaveMode:    verify.WaveModeTag(arch),
		PreferBackends:     prefer,
		ExcludeBackends:    exclude,
		Stage:              "draft",
		ExcludeCardIDs:     evicted,
		RatchetMultipliers: mults,
	}
	if holdout {
		sopts.HoldoutTask = kb.TaskName(controlPath)
	}
	hits := kbs.SelectLayeredEcosystemCards(arch, controlPath, sourceText, sopts)
	if len(hits) == 0 {
		stem := strings.TrimSuffix(filepath.Base(controlPath), filepath.Ext(controlPath))
		q := strings.ReplaceAll(strings.ReplaceAll(stem, "_", " "), "-", " ")
		if strings.TrimSpace(q) == "" || strings.EqualFold(q, "reference") || strings.EqualFold(q, "baseline") || strings.EqualFold(q, "kernel") {
			if dirBase := filepath.Base(filepath.Dir(controlPath)); dirBase != "" && dirBase != "." {
				q = strings.ReplaceAll(strings.ReplaceAll(dirBase, "_", " "), "-", " ")
			}
		}
		hits = kbs.SearchWithOptions(q, sopts)
		if len(hits) == 0 && arch != "" {
			hits = kbs.SearchWithOptions(arch+" triton fusion", sopts)
		}
	}
	var out []string
	seen := make(map[string]bool)
	for _, h := range hits {
		if seen[h.ID] {
			continue
		}
		seen[h.ID] = true
		out = append(out, kb.FormatIndexLine(h))
		if len(out) >= 4 {
			break
		}
	}
	return out
}

func (s *CampaignService) fastWait() time.Duration {
	if s.FastWait < 0 {
		return 0
	}
	if s.FastWait == 0 {
		return DefaultFastSubmitWait
	}
	return s.FastWait
}

func (s *CampaignService) wait(seconds *int) time.Duration {
	limit := s.MaxWait
	if limit <= 0 {
		limit = MaxToolWait
	}
	if seconds == nil {
		return limit
	}
	return min(limit, time.Duration(max(0, *seconds))*time.Second)
}

// RestoreParent atomically overwrites a working kernel file with the baseline ("root"),
// current best/recommended parent ("best" or ""), or a specific archived candidate ID (0 quota).
func (s *CampaignService) RestoreParent(ctx context.Context, a tools.CampaignRestoreArgs) (any, error) {
	if strings.TrimSpace(a.Path) == "" {
		return nil, errors.New("path is required")
	}
	if info, err := os.Lstat(a.Path); err == nil && info.Mode()&os.ModeSymlink != 0 {
		return nil, fmt.Errorf("refusing to overwrite symlink %q", a.Path)
	}
	o, closeDB, err := s.open(ctx, a.Campaign)
	if err != nil {
		return nil, err
	}
	defer closeDB()
	if err := o.Pump(ctx); err != nil {
		return nil, err
	}
	c, err := o.DB.GetCampaign(ctx, o.ID)
	if err != nil {
		return nil, err
	}
	if c.State != "active" {
		return nil, fmt.Errorf("campaign %q is %s (must be active to restore workspace)", o.ID, c.State)
	}
	if err := o.VerifySealed(ctx); err != nil {
		return nil, err
	}
	if got, want := filepath.Ext(a.Path), filepath.Ext(o.baseline); got != want {
		return nil, fmt.Errorf("the target file must be a %q file like the baseline, not %q", want, got)
	}
	arch, err := loadLedgerSanitizedArchive(ctx, o)
	if err != nil {
		return nil, fmt.Errorf("campaign state is unreadable: %w", err)
	}
	target := strings.TrimSpace(a.Parent)
	if target == "" || strings.EqualFold(target, "best") {
		if arch != nil {
			if best := arch.Best(); best != nil && best.ID != "" {
				target = best.ID
			} else {
				target = "root"
			}
		} else {
			target = "root"
		}
	}
	parentID, parentPath, err := findParent(arch, o.baseline, target)
	if err != nil {
		return nil, err
	}
	src, err := os.ReadFile(parentPath)
	if err != nil {
		return nil, err
	}
	prevSHA := ""
	if prevBytes, perr := os.ReadFile(a.Path); perr == nil && len(prevBytes) > 0 {
		prevSHA = hashContent(string(prevBytes))
	}
	if err := proc.WriteFileAtomic(a.Path, src, 0o644); err != nil {
		return nil, err
	}
	restoredSHA := hashContent(string(src))
	absTarget, _ := filepath.Abs(a.Path)
	if absTarget == "" {
		absTarget = a.Path
	}
	eventID, werr := o.DB.RecordWorkspaceEvent(ctx, store.WorkspaceEvent{
		CampaignID:       o.ID,
		TargetPath:       absTarget,
		PrevSHA256:       prevSHA,
		RestoredParentID: parentID,
		RestoredSHA256:   restoredSHA,
	})
	if werr != nil {
		recordEngineRSIFailure(ctx, o.DB, o.ID, "workspace:record_restore_failed", werr)
	}
	if cerr := clearPendingSessionRefs(ctx, o.Dir, s.WorkerID); cerr != nil {
		recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:session_attribution_failed", cerr)
	}
	return map[string]any{
		"campaign":        o.ID,
		"path":            a.Path,
		"restored_parent": parentID,
		"source_sha256":   restoredSHA,
		"prev_sha256":     prevSHA,
		"event_id":        eventID,
		"bytes":           len(src),
	}, nil
}

// Result reads a submission, by default the latest one.
func (s *CampaignService) Result(ctx context.Context, a tools.CampaignResultArgs) (any, error) {
	o, closeDB, err := s.open(ctx, a.Campaign)
	if err != nil {
		return nil, err
	}
	defer closeDB()
	if a.Submission == "" {
		subs, err := o.DB.ListSubmissions(ctx, o.ID, "")
		if err != nil {
			return nil, err
		}
		if len(subs) == 0 {
			return nil, errors.New("this campaign has no submission yet")
		}
		a.Submission = subs[len(subs)-1].ID
	}
	sub, err := o.Wait(ctx, a.Submission, s.wait(a.WaitSeconds))
	if errors.Is(err, sql.ErrNoRows) {
		return nil, fmt.Errorf("submission %q does not exist in campaign %q", a.Submission, o.ID)
	}
	if err != nil {
		return nil, err
	}
	out, err := o.reply(ctx, sub)
	s.finalizeSubmissionReply(ctx, o, sub, "", &out)
	return out, err
}

// CampaignReport is the reply of Finish.
