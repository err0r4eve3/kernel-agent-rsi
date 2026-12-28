package search

import (
	"cmp"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/codeslice"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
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
	t := strings.ToLower(strings.TrimSpace(tag))
	return t != "" && t != "unknown" && t != "unknown-arch" && t != "none"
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
	if err := os.MkdirAll(campDir, 0o755); err != nil {
		return nil, err
	}
	// Snapshot shared RSI verifier_rules.json into the campaign directory before sealing so post-campaign
	// rule evolution on a sibling campaign never mutates a sealed file of an active campaign, while keeping
	// any explicitly configured external verifier_rules_dir sealed directly against tampering.
	var verifierRulesSHA string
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
				if werr := os.WriteFile(localRules, rb, 0o644); werr == nil {
					absCampDir, _ := filepath.Abs(campDir)
					absLocalRules, _ := filepath.Abs(localRules)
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
		ConfigJSON: string(specJSON), SealFiles: seal,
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

// CampaignParent is the source to edit next.
type CampaignParent struct {
	ID         string  `json:"id"`
	SourcePath string  `json:"source_path"` // read-only: copy it, then edit the copy
	Source     string  `json:"source,omitempty"`
	GainPct    float64 `json:"gain_vs_baseline_pct"`
	Profile    string  `json:"profile,omitempty"` // taken when the engine scored it
}

// CampaignDirection is the suggestion of the search policy.
type CampaignDirection struct {
	Family      string `json:"family"`
	TargetCases []int  `json:"target_cases"`
	Why         string `json:"why"`
}

// CampaignCase shows how far a case has come.
type CampaignCase struct {
	Case       int     `json:"case"`
	BaselineUs float64 `json:"baseline_us,omitempty"`
	BestUs     float64 `json:"best_us,omitempty"`
	Speedup    float64 `json:"speedup,omitempty"`
	HeadroomUs float64 `json:"headroom_us,omitempty"`
}

// FailedDirection is a family that earlier measurements speak against.
type FailedDirection struct {
	Family    string   `json:"family"`
	Status    string   `json:"status"` // CLOSED_REFUTED | RE_OPENABLE | REFUTED_ON_OTHER_PARENT
	Cases     []string `json:"cases"`
	ScopeNote string   `json:"scope_note,omitempty"`
}

// SubmissionView is a submission as the agent sees it.
type SubmissionView struct {
	ID                string          `json:"id"`
	Purpose           string          `json:"purpose"`
	State             string          `json:"state"`
	Phase             string          `json:"phase,omitempty"`
	ElapsedSec        float64         `json:"elapsed_sec,omitempty"`
	ParentID          string          `json:"parent_id,omitempty"`
	SourceSHA256      string          `json:"source_sha256"`
	Family            string          `json:"family,omitempty"`
	Hypothesis        string          `json:"hypothesis,omitempty"`
	Cases             json.RawMessage `json:"cases,omitempty"`
	Result            json.RawMessage `json:"result,omitempty"`
	Reason            string          `json:"reason,omitempty"`
	GPUMillis         int64           `json:"gpu_ms"`
	GPULockWaitMillis int64           `json:"gpu_lock_wait_ms,omitempty"`
}

func submissionElapsedSec(s store.Submission, now time.Time) float64 {
	startRaw := s.StartedAt
	if startRaw == "" {
		startRaw = s.CreatedAt
	}
	t0, err := time.Parse(time.RFC3339Nano, startRaw)
	if err != nil {
		return 0
	}
	end := now
	if s.FinishedAt != "" {
		if t1, ferr := time.Parse(time.RFC3339Nano, s.FinishedAt); ferr == nil {
			end = t1
		}
	}
	if end.Before(t0) {
		return 0
	}
	return math.Round(end.Sub(t0).Seconds()*10) / 10
}

func newSubmissionView(s store.Submission) SubmissionView {
	return SubmissionView{ID: s.ID, Purpose: s.Purpose, State: s.State,
		ElapsedSec: submissionElapsedSec(s, time.Now()), ParentID: s.ParentID, SourceSHA256: s.SourceSHA256,
		Family: s.Family, Hypothesis: s.Hypothesis, Reason: s.Reason, GPUMillis: s.GPUMillis, GPULockWaitMillis: s.GPULockWaitMillis}
}

// RegressedCase highlights a shape where the current best candidate is >=2% slower than an earlier verified ledger node.
type RegressedCase struct {
	Case               int     `json:"case"`
	CurrentUs          float64 `json:"current_us"`
	ArchiveBestUs      float64 `json:"archive_best_us"`
	FasterCandidateID  string  `json:"faster_candidate_id"`
	RatioToArchiveBest float64 `json:"ratio_to_archive_best"`
}

// CampaignNextView is the reply of Start and Next.
type CampaignNextView struct {
	Campaign           string                    `json:"campaign"`
	State              string                    `json:"state"`
	Arch               string                    `json:"arch,omitempty"`
	ObjectiveMode      string                    `json:"objective_mode,omitempty"`
	HardwareFacts      []string                  `json:"hardware_facts,omitempty"`
	T0Redlines         []string                  `json:"t0_redlines,omitempty"`
	RecommendedKBCards []string                  `json:"recommended_kb_cards,omitempty"`
	SameTaskKBCards    []string                  `json:"same_task_kb_cards,omitempty"` // cards about this very operator
	MemoryRoutes       []string                  `json:"memory_routes,omitempty"`      // compact L0 memory routes scoped to arch & holdout
	AnchorCases        []int                     `json:"anchor_cases,omitempty"`
	Parent             CampaignParent            `json:"parent"`
	Direction          CampaignDirection         `json:"direction"`
	Champion           *RetestedCandidate        `json:"best_so_far,omitempty"`
	Cases              []CampaignCase            `json:"cases"`
	LaggingCases       []CampaignCase            `json:"lagging_cases,omitempty"`
	RegressedCases     []RegressedCase           `json:"regressed_cases,omitempty"`
	Workloads          []string                  `json:"workloads"`
	WorkloadsPath      string                    `json:"workloads_path,omitempty"`
	BaselineProfile    string                    `json:"baseline_profile,omitempty"`
	BestProfile        string                    `json:"best_profile,omitempty"` // only when best_so_far is not the parent
	PriorExperience    string                    `json:"prior_experience,omitempty"`
	Headroom           []string                  `json:"headroom,omitempty"`
	FailedDirections   []FailedDirection         `json:"failed_directions,omitempty"`
	BehavioralRubrics  []rsi.BehavioralRubric    `json:"behavioral_rubrics,omitempty"`
	ArchivePivot       *ArchivePivotSuggestion   `json:"archive_pivot,omitempty"`
	ResidualDiagnosis  *datarsi.TeacherDiagnosis `json:"residual_diagnosis,omitempty"`
	GroundedSpans      []codeslice.GroundedSpan  `json:"grounded_spans,omitempty"`
	Recent             []SubmissionView          `json:"recent,omitempty"`
	Pending            []string                  `json:"pending,omitempty"`
	Budget             CampaignBudget            `json:"budget"`
	UnsealedFiles      []string                  `json:"unsealed_judge_files,omitempty"` // a change to them goes unnoticed
	NextStep           string                    `json:"next_step"`
	hints              []string
}

// ToolHints implements tools.HintCarrier so MCP hosts receive throttled guidance in a separate <hint> block.
func (v CampaignNextView) ToolHints() []string { return v.hints }

// WarmBaselineProfile eagerly captures baseline-profile.txt on the root kernel when no baseline profile
// exists yet, so Turn 1 of an external agent session starts directly from profiler-verified hotspots.
func (s *CampaignService) WarmBaselineProfile(ctx context.Context, campaignID string) {
	if s == nil {
		return
	}
	o, closeDB, err := s.open(ctx, campaignID)
	if err != nil {
		return
	}
	defer closeDB()
	if _, serr := os.Stat(filepath.Join(o.Dir, "eval", "baseline-profile.txt")); serr == nil {
		return
	}
	r, closeAll, err := s.run(ctx, o)
	if err != nil {
		return
	}
	defer closeAll()
	if !r.canProfile() {
		return
	}
	r.loadBaselineProfile(ctx, true)
}

const recentSubmissions = 5

// Next suggests a parent and a direction from the current ledger. It changes nothing.
func (s *CampaignService) Next(ctx context.Context, a tools.CampaignNextArgs) (any, error) {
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
	budget, err := o.budget(ctx)
	if err != nil {
		return nil, err
	}
	r, closeAll, err := s.run(ctx, o)
	if err != nil {
		return nil, err
	}
	defer closeAll()

	r.mu.Lock()
	snap := r.buildSnapshotLocked(r.bandit.Steps)
	r.mu.Unlock()
	out := CampaignNextView{
		Campaign:        o.ID,
		State:           c.State,
		Arch:            campaignArchName(r.cfg),
		ObjectiveMode:   objectiveName(r.cfg.ObjectiveMode),
		Budget:          budget,
		Direction:       CampaignDirection{Family: snap.rec.Family, TargetCases: snap.rec.TargetCases, Why: snap.rec.Rationale},
		BaselineProfile: clipMiddle(r.cfg.ProfileSummary, 1500),
		Headroom:        r.headroomLines,
		UnsealedFiles:   o.spec.Unsealed,
	}
	if out.Arch == "" {
		out.Arch = campaignArchName(o.spec.Optimize)
	}
	archSpec := r.cfg.ArchSpec
	if archSpec == nil {
		archSpec = o.spec.Optimize.ArchSpec
	}
	out.HardwareFacts = buildHardwareFacts(archSpec)
	parent := r.arch.byID[snap.parentID]
	out.Parent = CampaignParent{ID: parent.ID, SourcePath: parent.SourcePath, GainPct: round3(parent.SpeedupPct)}
	if best := r.arch.Best(); best != nil && best.ID != "root" {
		out.Champion = &RetestedCandidate{ID: best.ID, GainPct: round3(best.SpeedupPct), Confirmed: best.Confirmed != nil && *best.Confirmed}
	}
	pol := s.activeHintPolicy()
	out.Cases = r.caseProgress()
	out.LaggingCases = laggingCampaignCases(out.Cases, out.Champion != nil)
	out.RegressedCases = r.regressedCasesWithThreshold(pol.SynthHeadroomPct)
	out.AnchorCases = selectAnchorCasesWithSmoke(r.cfg.Cases, out.LaggingCases, o.Dir)
	out.FailedDirections = r.failedDirections(hashContent(snap.parentSource), snap.parentSource)
	if r.lh != nil {
		out.PriorExperience = clipMiddle(strings.TrimSpace(r.lh.ActiveHint()), activeHintMaxBytes)
		s.recordSessionRefs(ctx, o.Dir, filterVisibleExperienceRefs(out.PriorExperience, recalledSessionRefs(r.lh))...)
	}
	out.Workloads, out.WorkloadsPath = o.workloads()

	subs, err := o.DB.ListSubmissions(ctx, o.ID, "")
	if err != nil {
		return nil, err
	}
	for _, sub := range subs {
		switch {
		case !sub.Terminal():
			out.Pending = append(out.Pending, sub.ID)
		default:
			out.Recent = append(out.Recent, summarizeSubmission(sub))
			switch {
			case sub.ID == nonEmpty(prunedFrom(out.Parent.ID), out.Parent.ID):
				out.Parent.Profile = submissionProfileWithDir(o.Dir, sub)
			case out.Champion != nil && sub.ID == nonEmpty(prunedFrom(out.Champion.ID), out.Champion.ID):
				out.BestProfile = submissionProfileWithDir(o.Dir, sub)
			}
		}
	}
	if len(out.Recent) == 0 && len(out.Pending) == 0 {
		out.T0Redlines = buildT0Redlines(o.spec.Optimize)
		out.RecommendedKBCards = firstScreenKBIndex(r.cfg.KBStore, out.Arch, o.spec.Optimize.ControlPath, snap.parentSource, store.RSIDir(s.Root), o.spec.Optimize.KBHoldoutSameTask)
		if !o.spec.Optimize.KBHoldoutSameTask {
			out.SameTaskKBCards = r.cfg.KBStore.SameTaskCards(kb.TaskName(o.spec.Optimize.ControlPath))
		}
		var firstRefs []string
		for _, line := range out.RecommendedKBCards {
			if lb := strings.IndexByte(line, '['); lb >= 0 {
				if rb := strings.IndexByte(line[lb:], ']'); rb > 1 {
					firstRefs = append(firstRefs, "kb_idx:"+line[lb+1:lb+rb])
				}
			}
		}
		if len(firstRefs) > 0 {
			s.recordSessionRefs(ctx, o.Dir, firstRefs...)
		}
		if r.cfg.MemoryStore != nil {
			evicted, _ := kb.LoadRatchetFilter(store.RSIDir(s.Root))
			routes, auditRefs, merr := r.cfg.MemoryStore.RoutesForScope(memory.RecallOptions{
				Arch:        out.Arch,
				HoldoutTask: holdoutTask(o.spec.Optimize),
				ExcludedIDs: evicted,
			}, 900)
			if merr != nil {
				recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:memory_routes_failed", merr)
			} else if len(routes) > 0 {
				out.MemoryRoutes = routes
				if len(auditRefs) > 0 {
					s.recordSessionRefs(ctx, o.Dir, auditRefs...)
				}
			}
		}
		if len(snap.parentSource) > 0 && len(snap.parentSource) <= 6144 {
			out.Parent.Source = snap.parentSource
		}
	}
	out.BehavioralRubrics = rsi.DiagnoseCampaignSubmissionsWithPolicy(
		subs,
		adapter.LoadWorkloadTags(filepath.Join(o.Dir, "workloads.json")),
		pol.MaxFailedRepairs,
	)
	trailingBarren := computeTrailingBarren(subs)
	out.ArchivePivot = selectHeterogeneousArchivePivot(r.arch, r.cfg.Cases, trailingBarren, pol.StagnationPivotTurns)
	out.ResidualDiagnosis = buildOnlineResidualDiagnosis(subs, out.Champion != nil, trailingBarren, pol.StagnationPivotTurns)
	if out.Parent.SourcePath != "" {
		activeProf := out.BestProfile
		if strings.TrimSpace(activeProf) == "" {
			activeProf = out.Parent.Profile
		}
		if strings.TrimSpace(activeProf) == "" {
			activeProf = out.BaselineProfile
		}
		if spans, gerr := codeslice.GroundHotspots(out.Parent.SourcePath, out.Direction.Family+" "+out.Direction.Why, activeProf, 3); gerr == nil && len(spans) > 0 {
			out.GroundedSpans = spans
		}
	}
	out.Recent = out.Recent[max(0, len(out.Recent)-recentSubmissions):]
	switch {
	case c.State != "active":
		out.NextStep = "This campaign is closed. campaign_finish returns its report."
		if o.launcherFinishes {
			out.NextStep = "This campaign is closed. End your session."
		}
	case budget.Exhausted:
		out.NextStep = o.budgetSpentStep()
	case budget.TooLateToScore:
		out.NextStep = "Too little time is left for another score. " + o.finishStep()
	case len(rsi.TrailingSlowerStreak(subs)) >= 3:
		slower := rsi.TrailingSlowerStreak(subs)
		out.NextStep = fmt.Sprintf(
			"STALL (%d consecutive slower submissions: %s). Stop retuning BLOCK/warps/knobs on this layout: call campaign_restore_parent(path=<file>, parent=%q) and switch parallelization axis, loop reduction structure, or kernel split/fusion decomposition.",
			len(slower), strings.Join(slower, ", "), parent.ID,
		)
	case out.ArchivePivot != nil:
		msg := fmt.Sprintf("Stagnation detected (%d barren turns). Pivot to older archive parent=%s (%s)", trailingBarren, out.ArchivePivot.ParentID, out.ArchivePivot.Why)
		if len(out.ArchivePivot.WinCases) > 0 {
			msg += " or run campaign_sweep to synthesize specialists."
		} else {
			msg += "."
		}
		if verify.InferBackendFromArch(out.Arch) == "maca" && strings.EqualFold(filepath.Ext(o.spec.Optimize.ControlPath), ".py") {
			msg += " For C600 DSL compiler ceilings, inspect kb_get(id=\"karsi::maca.c600.tilelang-and-cpp-lowering\") for mxcc --dlink-asm and native MACA C++ lowering."
		}
		out.NextStep = msg
	default:
		out.NextStep = "Copy parent.source_path to your workspace and edit the copy, then call campaign_submit with parent=" + parent.ID + "."
	}
	if c.State == "active" {
		out.hints = throttleNextHints(o.Dir, out)
	}
	return out, nil
}

func submissionProfile(s store.Submission) string {
	var res struct {
		Profile string `json:"profile"`
	}
	_ = json.Unmarshal([]byte(s.ResultJSON), &res)
	return clipMiddle(res.Profile, 1500)
}

func cachedProfilePath(campaignDir, sha string) string {
	if strings.TrimSpace(campaignDir) == "" || strings.TrimSpace(sha) == "" {
		return ""
	}
	return filepath.Join(campaignDir, "profiles", sha+".txt")
}

func readCachedSourceProfile(campaignDir, sha string) string {
	p := cachedProfilePath(campaignDir, sha)
	if p == "" {
		return ""
	}
	b, err := os.ReadFile(p)
	if err != nil {
		return ""
	}
	return clipMiddle(strings.TrimSpace(string(b)), 1500)
}

func writeCachedSourceProfile(campaignDir, sha, text string) {
	p := cachedProfilePath(campaignDir, sha)
	if p == "" || strings.TrimSpace(text) == "" {
		return
	}
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err == nil {
		_ = os.WriteFile(p, []byte(text), 0o644)
	}
}

func submissionProfileWithDir(campaignDir string, s store.Submission) string {
	if p := submissionProfile(s); p != "" && !strings.HasPrefix(p, "not available:") {
		return p
	}
	if cached := readCachedSourceProfile(campaignDir, s.SourceSHA256); cached != "" {
		return cached
	}
	return submissionProfile(s)
}

func (r *optimizeRun) caseProgress() []CampaignCase {
	root := r.arch.byID["root"]
	best := r.arch.Best()
	out := make([]CampaignCase, 0, len(r.cfg.Cases))
	for _, cid := range r.cfg.Cases {
		cc := CampaignCase{Case: cid, HeadroomUs: round3(r.headroomUs[cid])}
		if root != nil {
			cc.BaselineUs = round3(root.CaseLatenciesUs[cid])
		}
		if best != nil {
			cc.BestUs = round3(best.CaseLatenciesUs[cid])
		}
		if cc.BaselineUs > 0 && cc.BestUs > 0 {
			cc.Speedup = round3(cc.BaselineUs / cc.BestUs)
		}
		out = append(out, cc)
	}
	return out
}

// laggingCampaignCases spotlights up to 5 lowest-speedup shapes once a non-root champion exists,
// so multi-shape geomean campaigns immediately surface tail shapes dragging down the geomean.
func laggingCampaignCases(cases []CampaignCase, hasNonRootBest bool) []CampaignCase {
	if !hasNonRootBest || len(cases) <= 1 {
		return nil
	}
	scored := make([]CampaignCase, 0, len(cases))
	for _, cc := range cases {
		if cc.Speedup > 0 {
			scored = append(scored, cc)
		}
	}
	if len(scored) <= 1 {
		return nil
	}
	slices.SortFunc(scored, func(a, b CampaignCase) int {
		if a.Speedup < b.Speedup {
			return -1
		}
		if a.Speedup > b.Speedup {
			return 1
		}
		return a.Case - b.Case
	})
	limit := min(len(scored), 5)
	return scored[:limit]
}

func buildHardwareFacts(arch *verify.ArchSpec) []string {
	if arch == nil || strings.TrimSpace(arch.Name) == "" {
		return nil
	}
	var parts []string
	parts = append(parts, fmt.Sprintf("arch=%s", arch.Name))
	if arch.NumCUs != nil && *arch.NumCUs > 0 {
		parts = append(parts, fmt.Sprintf("CUs/SMs=%d", *arch.NumCUs))
	}
	if arch.WarpSize != nil && *arch.WarpSize > 0 {
		parts = append(parts, fmt.Sprintf("warp/wave=%d", *arch.WarpSize))
	}
	smemKiB := 0.0
	if arch.MaxSharedMemPerWorkgroupBytes != nil && *arch.MaxSharedMemPerWorkgroupBytes > 0 {
		smemKiB = float64(*arch.MaxSharedMemPerWorkgroupBytes) / 1024.0
		parts = append(parts, fmt.Sprintf("max_smem/CTA=%.0f KiB", smemKiB))
	} else if arch.MaxSharedMemPerCUBytes != nil && *arch.MaxSharedMemPerCUBytes > 0 {
		smemKiB = float64(*arch.MaxSharedMemPerCUBytes) / 1024.0
		parts = append(parts, fmt.Sprintf("max_smem/CU=%.0f KiB", smemKiB))
	}
	l2MiB := 0.0
	if arch.L2CacheBytes != nil && *arch.L2CacheBytes > 0 {
		l2MiB = float64(*arch.L2CacheBytes) / (1024.0 * 1024.0)
		parts = append(parts, fmt.Sprintf("on_chip_cache=%.1f MiB", l2MiB))
	}
	if arch.CopyBandwidthGBPS != nil && *arch.CopyBandwidthGBPS > 0 {
		parts = append(parts, fmt.Sprintf("dram_bw=%.0f GB/s", *arch.CopyBandwidthGBPS))
	}
	if arch.PeakGFLOPS != nil && *arch.PeakGFLOPS > 0 {
		parts = append(parts, fmt.Sprintf("peak=%.1f TFLOPS", *arch.PeakGFLOPS/1000.0))
	}
	facts := []string{strings.Join(parts, ", ")}
	if l2MiB > 0 {
		cus := uint64(0)
		if arch.NumCUs != nil {
			cus = *arch.NumCUs
		}
		if cus > 0 {
			facts = append(facts, fmt.Sprintf("Cache & grid rule: working sets < %.0f MiB fit on-chip cache (do NOT force evict_first below %.0f MiB); prefer loop-free 1D/2D aligned static grids (num_warps=4..8) for elementwise/activation ops, and reserve persistent CU-multiple grids (%d CUs, >= 4 warps/CU) for heavy reductions or multi-pass state reuse.", l2MiB*0.85, l2MiB*0.85, cus))
		} else {
			facts = append(facts, fmt.Sprintf("Cache rule: working sets < %.0f MiB fit on-chip cache (do NOT force evict_first below %.0f MiB).", l2MiB*0.85, l2MiB*0.85))
		}
	}
	if smemKiB > 0 && smemKiB <= 64.0 {
		facts = append(facts, fmt.Sprintf("Shared/LDS hard ceiling: %.0f KiB per CTA — for wide tiles (e.g. D=512 tl.dot), keep BLOCK_N <= 32 with num_stages=1 (or chunk D in 128/256 slices) so operand staging never exceeds %.0f KiB OutOfResources.", smemKiB, smemKiB))
	}
	return facts
}

func selectAnchorCasesWithSmoke(cases []int, lagging []CampaignCase, campaignDir string) []int {
	if campaignDir != "" {
		if b, err := os.ReadFile(filepath.Join(campaignDir, "workloads.json")); err == nil {
			var rep adapter.WorkloadReport
			if json.Unmarshal(b, &rep) == nil && len(rep.SmokeCases) > 0 {
				caseSet := make(map[int]bool, len(cases))
				for _, c := range cases {
					caseSet[c] = true
				}
				var smoke []int
				seen := make(map[int]bool)
				for _, sc := range rep.SmokeCases {
					if caseSet[sc] && !seen[sc] {
						seen[sc] = true
						smoke = append(smoke, sc)
					}
				}
				if len(smoke) > 0 && len(smoke) < len(cases) {
					slices.Sort(smoke)
					return smoke
				}
			}
		}
	}
	return selectAnchorCases(cases, lagging)
}

func selectAnchorCases(cases []int, lagging []CampaignCase) []int {
	if len(cases) <= 8 {
		return nil
	}
	ordered := slices.Clone(cases)
	slices.Sort(ordered)
	const anchors = 5
	picked := make([]int, 0, anchors+1)
	seen := make(map[int]bool, anchors+1)
	for i := 0; i < anchors; i++ {
		idx := i * (len(ordered) - 1) / (anchors - 1)
		cid := ordered[idx]
		if !seen[cid] {
			seen[cid] = true
			picked = append(picked, cid)
		}
	}
	for _, lc := range lagging {
		if !seen[lc.Case] {
			seen[lc.Case] = true
			picked = append(picked, lc.Case)
			break
		}
	}
	slices.Sort(picked)
	return picked
}

func (r *optimizeRun) regressedCases() []RegressedCase {
	return r.regressedCasesWithThreshold(2.0)
}

func (r *optimizeRun) regressedCasesWithThreshold(minHeadroomPct float64) []RegressedCase {
	if minHeadroomPct <= 0 || minHeadroomPct >= 50 {
		minHeadroomPct = 2.0
	}
	maxRatio := 1.0 - minHeadroomPct/100.0
	best := r.arch.Best()
	if best == nil || best.ID == "root" || len(best.CaseLatenciesUs) == 0 {
		return nil
	}
	var out []RegressedCase
	for _, cid := range r.cfg.Cases {
		curUs := best.CaseLatenciesUs[cid]
		if curUs <= 0 {
			continue
		}
		bestArchUs := curUs
		bestArchID := best.ID
		for _, cand := range r.arch.All {
			if cand == nil || (cand.ID != "root" && (!cand.Valid || cand.StaleSource != "")) {
				continue
			}
			u := cand.CaseLatenciesUs[cid]
			if u > 0 && u < bestArchUs {
				bestArchUs = u
				bestArchID = cand.ID
			}
		}
		ratio := bestArchUs / curUs
		if bestArchID != best.ID && ratio < maxRatio {
			out = append(out, RegressedCase{
				Case:               cid,
				CurrentUs:          round3(curUs),
				ArchiveBestUs:      round3(bestArchUs),
				FasterCandidateID:  bestArchID,
				RatioToArchiveBest: round3(ratio),
			})
		}
	}
	slices.SortFunc(out, func(a, b RegressedCase) int {
		if a.RatioToArchiveBest < b.RatioToArchiveBest {
			return -1
		}
		if a.RatioToArchiveBest > b.RatioToArchiveBest {
			return 1
		}
		return a.Case - b.Case
	})
	if len(out) > 6 {
		out = out[:6]
	}
	return out
}

func (r *optimizeRun) failedDirections(parentSHA, parentSource string) []FailedDirection {
	if r.cfg.MemoryStore == nil {
		return nil
	}
	baselineSHA := ""
	if r.cfg.ControlPath != "" {
		if raw, rerr := os.ReadFile(r.cfg.ControlPath); rerr == nil && len(raw) > 0 {
			baselineSHA = hashContent(string(raw))
		}
	}
	rep, err := r.cfg.MemoryStore.ClosedIndex(memory.ClosedIndexOptions{
		ParentSHA256:   parentSHA,
		CurrentSource:  parentSource,
		Arch:           campaignArchName(r.cfg),
		BaselineSHA256: baselineSHA,
	})
	if err != nil {
		return nil
	}
	want := make(map[string]bool, len(r.cfg.Cases))
	for _, c := range r.cfg.Cases {
		want[fmt.Sprint(c)] = true
	}
	found := make(map[[2]string][]string)
	for fam, row := range rep.Matrix {
		for cid, status := range row {
			if want[cid] && (status == "CLOSED_REFUTED" || status == memory.StatusReopenable || status == memory.StatusRefutedElsewhere) {
				k := [2]string{fam, status}
				found[k] = append(found[k], cid)
			}
		}
	}
	out := make([]FailedDirection, 0, len(found))
	for k, cases := range found {
		slices.Sort(cases)
		out = append(out, FailedDirection{Family: k[0], Status: k[1], Cases: cases, ScopeNote: rep.ScopeNotes[k[0]]})
	}
	slices.SortFunc(out, func(a, b FailedDirection) int { return strings.Compare(a.Status+a.Family, b.Status+b.Family) })
	return out[:min(len(out), 12)]
}

// workloads renders the input statistics taken at the start, one compact line per case (up to 16 cases)
// so standard multi-shape benchmarks never truncate mid-suite or force a 15 KB raw workloads.json read.
func (o *openCampaign) workloads() (lines []string, path string) {
	path = filepath.Join(o.Dir, "workloads.json")
	var rep adapter.WorkloadReport
	b, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return []string{"The GPU was busy at the start. The input statistics come with the first evaluation."}, ""
	}
	if err == nil {
		err = json.Unmarshal(b, &rep)
	}
	if err != nil {
		return []string{adapter.NoWorkloadData + ": " + err.Error()}, ""
	}
	if !rep.Available {
		note := rep.Note
		if note == "" {
			note = adapter.NoWorkloadData
		}
		return []string{note}, ""
	}
	const maxCaseLines = 16
	for _, c := range rep.Cases {
		if len(c.Tensors) == 0 {
			continue
		}
		if len(lines) == maxCaseLines {
			return append(lines, "... the rest is in workloads_path"), path
		}
		parts := make([]string, 0, len(c.Tensors))
		for _, t := range c.Tensors {
			parts = append(parts, describeTensor(t))
		}
		lines = append(lines, fmt.Sprintf("case %d: %s", c.Case, strings.Join(parts, "; ")))
	}
	return lines, path
}

func describeTensor(t adapter.WorkloadTensor) string {
	out := fmt.Sprintf("%s %s%v", t.Name, t.DType, t.Shape)
	if len(t.Stride) > 0 {
		out += fmt.Sprintf(" stride%v", t.Stride)
	}
	if t.ValidFraction != nil {
		out += fmt.Sprintf(" valid=%.1f%%", 100**t.ValidFraction)
	}
	if len(t.RowLength) > 0 {
		b, _ := json.Marshal(t.RowLength)
		out += " row_length=" + string(b)
	}
	if t.ConsecutiveFraction != nil {
		out += fmt.Sprintf(" consecutive=%.1f%%", 100**t.ConsecutiveFraction)
	}
	if t.SyntheticValues {
		out += " (random values)"
	} else {
		var metaParts []string
		if vr := strings.TrimSpace(t.ValidRule); vr != "" {
			metaParts = append(metaParts, vr)
		}
		if t.Min != nil && t.Max != nil {
			isInt := strings.Contains(strings.ToLower(t.DType), "int") ||
				(*t.Min == math.Trunc(*t.Min) && *t.Max == math.Trunc(*t.Max) && math.Abs(*t.Min) < 1e12 && math.Abs(*t.Max) < 1e12)
			if isInt {
				metaParts = append(metaParts, fmt.Sprintf("range=[%.0f..%.0f]", *t.Min, *t.Max))
			} else {
				metaParts = append(metaParts, fmt.Sprintf("range=[%.4g..%.4g]", *t.Min, *t.Max))
			}
		}
		if len(metaParts) > 0 {
			out += " (" + strings.Join(metaParts, ", ") + ")"
		}
	}
	return out
}

const maxRecentFieldRunes = 240

func compactRecentField(s string, maxRunes int, suffix string) string {
	flat := strings.Join(strings.Fields(s), " ")
	runes := []rune(flat)
	if maxRunes <= 0 || len(runes) <= maxRunes {
		return flat
	}
	return strings.TrimSpace(string(runes[:maxRunes])) + suffix
}

// summarizeSubmission keeps the verdict and the numbers of a finished submission.
func summarizeSubmission(s store.Submission) SubmissionView {
	v := newSubmissionView(s)
	v.Hypothesis = compactRecentField(v.Hypothesis, maxRecentFieldRunes, "...")
	v.Reason = compactRecentField(v.Reason, maxRecentFieldRunes, "... (truncated; call campaign_result with submission="+s.ID+" for full reason)")
	var full map[string]any
	if json.Unmarshal([]byte(s.ResultJSON), &full) == nil {
		short := make(map[string]any)
		for _, k := range []string{"verdict", "accepted", "gain_vs_baseline_pct", "gain_vs_parent_pct", "objective_speedup", "parent_speedup", "max_gain_pct", "resolved", "warnings", "error_stage", "occupancy_cliff", "hypothesis_check"} {
			if x, ok := full[k]; ok {
				short[k] = x
			}
		}
		if len(short) > 0 {
			v.Result, _ = json.Marshal(short)
		}
	}
	return v
}

func viewSubmission(s store.Submission) SubmissionView {
	v := newSubmissionView(s)
	if s.CasesJSON != "" && s.CasesJSON != "[]" {
		v.Cases = json.RawMessage(s.CasesJSON)
	}
	if s.ResultJSON != "" && s.ResultJSON != "{}" {
		v.Result = json.RawMessage(s.ResultJSON)
	}
	return v
}

// SubmissionNextState embeds lightweight post-submission ledger state and a hardware-counter-free
// UnifiedBottleneckSignature directly inside SubmissionReply so coding agents can iterate in a single
// tool call per edit without a mandatory campaign_next round-trip.
type SubmissionNextState struct {
	ParentID              string                    `json:"parent_id"`
	ParentPath            string                    `json:"parent_path,omitempty"`
	BestID                string                    `json:"best_id,omitempty"`
	BestGainPct           float64                   `json:"best_gain_vs_baseline_pct,omitempty"`
	DominantBound         string                    `json:"dominant_bound,omitempty"`
	PhysicalRooflinePct   float64                   `json:"physical_roofline_pct,omitempty"`
	SaturatedBuckets      []string                  `json:"saturated_buckets,omitempty"`
	LaggingCases          []int                     `json:"lagging_cases,omitempty"`
	ComplementaryWinCases []int                     `json:"complementary_win_cases,omitempty"`
	SynthesisHeadroomPct  float64                   `json:"synthesis_headroom_pct,omitempty"`
	ArchivePivot          *ArchivePivotSuggestion   `json:"archive_pivot,omitempty"`
	ResidualDiagnosis     *datarsi.TeacherDiagnosis `json:"residual_diagnosis,omitempty"`
	HotspotProfile        string                    `json:"hotspot_profile,omitempty"`
	ProfileTier           string                    `json:"profile_tier,omitempty"`
	TeamDelta             []string                  `json:"team_delta,omitempty"`
	RoutedTier            string                    `json:"routed_tier,omitempty"`
	OwnedBucketCases      []int                     `json:"owned_bucket_cases,omitempty"`
	OwnedBucketLabel      string                    `json:"owned_bucket_label,omitempty"`
	OwnedBucketBestID     string                    `json:"owned_bucket_best_id,omitempty"`
	OwnedBucketGainPct    float64                   `json:"owned_bucket_gain_pct,omitempty"`
	AutoSynthesizedID     string                    `json:"auto_synthesized_id,omitempty"`
}

// SubmissionReply is the reply of Submit and Result.
type SubmissionReply struct {
	SubmissionView
	Created          *bool                `json:"created,omitempty"`            // false: this source was submitted before
	FusedEdits       int                  `json:"fused_edits,omitempty"`        // number of surgical inline edits fused into submit
	FusedAppliedFrom string               `json:"fused_applied_from,omitempty"` // "workspace" or "parent" when inline edits applied
	PatchEconomy     string               `json:"patch_economy,omitempty"`      // compact warning when inline edits echoed excessive unchanged lines
	AutoPromotedFrom string               `json:"auto_promoted_from,omitempty"` // quick submission ID that auto-promoted to free score
	HotspotProfile   string               `json:"hotspot_profile,omitempty"`    // captured profiler hotspot & lowered-IR diagnosis
	StuckBroken      bool                 `json:"stuck_broken,omitempty"`       // true: duplicate/ABAB loop intercepted at zero quota
	EscapeParentID   string               `json:"escape_parent_id,omitempty"`   // recommended parent when StuckBreaker triggers
	NextState        *SubmissionNextState `json:"next_state,omitempty"`
	ParentDelta      string               `json:"parent_delta,omitempty"` // registers, spills and speed next to the parent's
	RelatedEpisodes  []RelatedEpisode     `json:"related_episodes,omitempty"`
	Budget           CampaignBudget       `json:"budget"`
	NextStep         string               `json:"next_step"`
	hints            []string
}

// ToolHints implements tools.HintCarrier so MCP hosts receive Just-in-Time guidance in a separate <hint> block.
func (r SubmissionReply) ToolHints() []string { return r.hints }

func (o *openCampaign) hasAdapterCompileStep() bool {
	if strings.TrimSpace(o.spec.AdapterSpec) == "" {
		return false
	}
	specPath := o.spec.AdapterSpec
	if !filepath.IsAbs(specPath) {
		specPath = filepath.Join(o.Dir, specPath)
	}
	raw, err := os.ReadFile(specPath)
	if err != nil {
		raw, _ = os.ReadFile(o.spec.AdapterSpec)
	}
	if len(raw) == 0 {
		return false
	}
	var spec adapter.CmdAdapterSpec
	if json.Unmarshal(raw, &spec) != nil {
		return false
	}
	return len(spec.CompileCmd) > 0
}

func dirHasSuffix(dir, suffix string) bool {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return false
	}
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), suffix) {
			return true
		}
	}
	return false
}

func (o *openCampaign) liveSubmissionPhase(s store.Submission) string {
	if s.State == store.SubmissionQueued {
		return "queued"
	}
	if s.State != store.SubmissionRunning {
		return ""
	}
	sharedRoot := filepath.Join(o.Dir, "eval", "shared-caches")
	case0 := 0
	if len(o.spec.Optimize.Cases) > 0 {
		case0 = o.spec.Optimize.Cases[0]
	}
	shortSHA := func(sha string) string {
		if len(sha) > 16 {
			return sha[:16]
		}
		return sha
	}
	candLeaf := "cache-" + shortSHA(s.SourceSHA256)
	candDir := filepath.Join(sharedRoot, candLeaf)
	ctrlDir := filepath.Join(sharedRoot, "cache-"+shortSHA(o.contract.BaselineSHA256))
	if dirHasSuffix(candDir, ".lock") || dirHasSuffix(ctrlDir, ".lock") {
		return "compiling"
	}
	if o.hasAdapterCompileStep() {
		if (o.contract.BaselineSHA256 != "" && funnel.FindArtifactInCache(ctrlDir, case0) == "") ||
			(s.SourceSHA256 != "" && funnel.FindArtifactInCache(candDir, case0) == "") {
			return "compiling"
		}
	}
	evalStateDir := filepath.Join(sharedRoot, ".karsi-eval-"+candLeaf)
	if s.Purpose != campaign.PurposeAblate && o.spec.AdapterSpec != "" && !dirHasSuffix(evalStateDir, ".ok") {
		return "checking"
	}
	if s.Purpose == campaign.PurposeScore {
		return "timing_paired"
	}
	return "timing"
}

func (o *openCampaign) reply(ctx context.Context, s store.Submission) (SubmissionReply, error) {
	budget, err := o.budget(ctx)
	out := SubmissionReply{SubmissionView: viewSubmission(s), Budget: budget}
	if !s.Terminal() {
		out.Phase = o.liveSubmissionPhase(s)
	}
	switch {
	case !s.Terminal():
		out.NextStep = fmt.Sprintf("Still %s (phase=%s, elapsed=%.1fs; gpu_ms updates when timing completes). Call campaign_result with submission=%s to wait for the result — no need to inspect OS processes.", s.State, out.Phase, out.ElapsedSec, s.ID)
	case s.State == store.SubmissionInfra:
		out.NextStep = "The environment failed, not your kernel, and the submission was not charged. Read reason, then submit the same file again."
	case s.State == store.SubmissionVoid:
		out.NextStep = "Not judged and not charged; reason says why."
	case budget.Exhausted:
		out.NextStep = o.budgetSpentStep()
	case s.Retryable && s.Purpose == campaign.PurposeScore:
		out.NextStep = "The measurement was not conclusive. You may submit the same file once more, or go on with another change."
	case s.Purpose == campaign.PurposeQuick && resultVerdict(s) == "PASS_FASTER":
		out.NextStep = "Correct and faster, but a quick result does not count. Submit the same file with purpose=score to make it the best candidate."
		if o.archBestIsRoot(ctx) {
			out.NextStep += " (No scored champion yet: promote with purpose=score now or pass auto_promote=true on quick so gains count.)"
		}
	case s.Purpose == campaign.PurposeScore && (resultVerdict(s) == "REGRESSION" || resultVerdict(s) == "REGRESSION_VS_PARENT"):
		if mixedMsg := mixedEffectNextStep(s); mixedMsg != "" {
			out.NextStep = mixedMsg
		} else {
			out.NextStep = "Fix or extend this source and submit again, or call campaign_next for another direction."
		}
	default:
		out.NextStep = "Fix or extend this source and submit again, or call campaign_next for another direction."
	}
	isTritonBase := strings.EqualFold(filepath.Ext(o.baseline), ".py")
	spillLead := func(nSpills int) string {
		stat := "nonzero register spills"
		if nSpills > 0 {
			stat = fmt.Sprintf("n_spills=%d", nSpills)
		}
		if isTritonBase {
			return fmt.Sprintf("[PRIORITY SPILL FIX: %s -> 0 via dynamic K/reduction tiling; NEVER use tl.static_range] ", stat)
		}
		return fmt.Sprintf("[PRIORITY SPILL FIX: %s -> 0 via dynamic reduction tiling; avoid full #pragma unroll] ", stat)
	}
	var doneSpillHint string
	var doneSpillCheck bool
	if s.Terminal() && s.State == store.SubmissionDone {
		var allSubs []store.Submission
		if o.DB != nil {
			allSubs, _ = o.DB.ListSubmissions(ctx, o.ID, "")
		}
		out.NextState = o.computeInlineNextState(ctx, s)
		out.ParentDelta = parentDelta(s, allSubs)
		nSpills, nRegs, hasSpill := extractSubmissionSpillFacts(s)
		doneSpillCheck = hasSpill
		if hasSpill {
			doneSpillHint = formatSpillEliminationHint(s.ID, nSpills, nRegs, isTritonBase, campaignArchName(o.spec.Optimize))
		}
		verdict, _, diag := parseSubmissionDiag(s)
		slowerStreak := rsi.TrailingSlowerStreak(allSubs)
		isSlowerVerdict := verdict == "PASS_SLOWER_THAN_PARENT" || verdict == "PASS_SLOWER" || verdict == "PASS_SLOWER_ON_TAIL" || verdict == "REGRESSION_VS_PARENT" || verdict == "REGRESSION" || verdict == "NO_GAIN"
		if s.Purpose == campaign.PurposeQuick && resultVerdict(s) == "PASS_FASTER" && hasSpill {
			out.NextStep = spillLead(nSpills) + out.NextStep
		}
		if s.Purpose == campaign.PurposeScore && (resultVerdict(s) == "REGRESSION" || resultVerdict(s) == "REGRESSION_VS_PARENT") &&
			out.NextState != nil && len(out.NextState.ComplementaryWinCases) > 0 && out.NextState.SynthesisHeadroomPct >= 1.5 {
			out.NextStep = fmt.Sprintf(
				"Complementary specialist: lost overall geomean to %s, but beat best on case(s) %v (>=5%% faster, ledger synthesis headroom +%.1f%%). Merge the fast branch directly or run campaign_sweep(mode=\"synthesize\", promote=true) to combine specialists.",
				out.NextState.ParentID, out.NextState.ComplementaryWinCases, out.NextState.SynthesisHeadroomPct,
			)
		} else if !budget.Exhausted && len(slowerStreak) >= 3 && isSlowerVerdict {
			parent := s.ParentID
			if out.NextState != nil && out.NextState.ParentID != "" {
				parent = out.NextState.ParentID
			}
			if parent == "" {
				parent = "root"
			}
			out.NextStep = fmt.Sprintf(
				"STALL (%d consecutive slower submissions: %s). Stop retuning BLOCK/warps/knobs on this layout: call campaign_restore_parent(path=<file>, parent=%q) and switch parallelization axis, loop reduction structure, or kernel split/fusion decomposition.",
				len(slowerStreak), strings.Join(slowerStreak, ", "), parent,
			)
		} else if s.Purpose == campaign.PurposeScore && resultVerdict(s) == "GAIN" && !budget.Exhausted && out.NextState != nil {
			out.NextStep = fmt.Sprintf("New best parent=%s (+%.1f%% vs baseline). Edit your workspace copy and call campaign_submit(parent=%q, purpose=\"quick\", auto_promote=true) — no campaign_next call needed.", out.NextState.ParentID, out.NextState.BestGainPct, out.NextState.ParentID)
			if hasSpill {
				out.NextStep = spillLead(nSpills) + out.NextStep
			}
		} else if !budget.Exhausted && out.NextState != nil && out.NextState.ArchivePivot != nil {
			msg := fmt.Sprintf("Stagnation detected (%d barren turns). Pivot to older archive parent=%s (%s)", out.NextState.ArchivePivot.TrailingBarren, out.NextState.ArchivePivot.ParentID, out.NextState.ArchivePivot.Why)
			if len(out.NextState.ArchivePivot.WinCases) > 0 {
				msg += " or run campaign_sweep to synthesize specialists."
			} else {
				msg += "."
			}
			out.NextStep = msg
		}
		if verdict != "" && verdict != "GAIN" && verdict != "PASS_FASTER" && verdict != "ABLATION_TIMED" && verdict != "CONFIRMED" {
			out.RelatedEpisodes = matchRelatedEpisodes(
				o.spec.Optimize.MemoryRoot,
				campaignArchName(o.spec.Optimize),
				s.ID,
				s.Family,
				diag,
				2,
			)
		}
		hasVendorProf := o.hasPassingVendorProfiler(ctx)
		out.hints = buildSubmissionHintsWithContext(o, s, budget, out.RelatedEpisodes, allSubs, hasVendorProf)
		if len(allSubs) > 0 {
			maxRepairs := activeHintPolicyForRoot(filepath.Dir(o.Dir)).MaxFailedRepairs
			if maxRepairs <= 0 {
				maxRepairs = 3
			}
			rubs := rsi.DiagnoseCampaignSubmissionsWithPolicy(
				allSubs,
				adapter.LoadWorkloadTags(filepath.Join(o.Dir, "workloads.json")),
				maxRepairs,
			)
			srcPath := o.SourcePath(s.SourceSHA256, filepath.Ext(o.baseline))
			parent := s.ParentID
			if parent == "" {
				parent = "root"
			}
			if out.NextState != nil && out.NextState.ParentID != "" {
				parent = out.NextState.ParentID
			}
			if rHints := throttleSubmitRubricHints(o.Dir, srcPath, parent, rubs); len(rHints) > 0 {
				out.hints = tools.ClampHints(append(rHints, out.hints...))
			}
		}
		if out.NextState != nil && len(out.NextState.ComplementaryWinCases) > 0 && out.NextState.SynthesisHeadroomPct >= 1.5 {
			synthHint := fmt.Sprintf(
				"Submission %s beat current best on case(s) %v (+%.1f%% zero-remeasurement synthesis headroom across ledger specialists). Harvest complementary gains on demand: campaign_sweep(mode=\"synthesize\", promote=true)",
				s.ID, out.NextState.ComplementaryWinCases, out.NextState.SynthesisHeadroomPct,
			)
			out.hints = tools.ClampHints(append([]string{synthHint}, out.hints...))
		}
		dedupSubmissionWireProfile(&out, false)
	}
	if s.Terminal() {
		verdict := resultVerdict(s)
		if s.State == store.SubmissionInfra || s.State == store.SubmissionVoid || (verdict != "" && verdict != "PASS_FASTER" && verdict != "GAIN") {
			restoreHint := "Draft preserved in place for quick refinement; to pivot directions from a clean parent, call campaign_restore_parent(path=<file>, parent=\"best\")."
			out.hints = tools.ClampHints(append(out.hints, restoreHint))
		}
		if ask := o.observeSubmission(ctx, s); ask != "" {
			out.hints = tools.ClampHints(append([]string{ask}, out.hints...))
		}
		if doneSpillCheck && doneSpillHint != "" {
			// Guarantee spill elimination stays pinned inside the 3-hint cap (behind only quick-promote).
			var pinned, rest []string
			for _, h := range out.hints {
				if h == doneSpillHint {
					continue
				}
				if s.Purpose == campaign.PurposeQuick && resultVerdict(s) == "PASS_FASTER" && strings.Contains(h, `purpose="score"`) {
					pinned = append(pinned, h)
					continue
				}
				rest = append(rest, h)
			}
			pinned = append(pinned, doneSpillHint)
			out.hints = tools.ClampHints(append(pinned, rest...))
		}
		if budget.TooLateToScore && !budget.Exhausted {
			if b, rerr := o.scoreReserve(ctx); rerr == nil {
				o.markTooLate(&out, b)
			}
		}
	}
	return out, err
}

func resultVerdict(s store.Submission) string {
	var res struct {
		Verdict string `json:"verdict"`
	}
	_ = json.Unmarshal([]byte(s.ResultJSON), &res)
	return res.Verdict
}

func inferBackendFilters(arch, controlPath string) (prefer []string, exclude []string) {
	isPy := strings.EqualFold(filepath.Ext(controlPath), ".py")
	if isPy {
		prefer = append(prefer, "triton")
	}
	switch verify.InferBackendFromArch(arch) {
	case "rocm":
		prefer = append(prefer, "rocm", "generic")
		exclude = []string{"maca", "cuda"}
	case "maca":
		prefer = append(prefer, "maca", "generic")
		exclude = []string{"cuda", "rocm", "rdna3"}
	case "cuda":
		prefer = append(prefer, "cuda", "generic")
		exclude = []string{"maca", "rocm", "rdna3"}
	default:
		prefer = append(prefer, "generic")
	}
	return prefer, exclude
}

func classifySubmissionBottleneck(resultJSON string) (bound string, roofPct float64, saturated []string) {
	if strings.TrimSpace(resultJSON) == "" || resultJSON == "{}" {
		return "", 0, nil
	}
	var doc struct {
		NSpills             int     `json:"n_spills"`
		NRegs               int     `json:"n_regs"`
		OccupancyCliff      string  `json:"occupancy_cliff"`
		Profile             string  `json:"profile"`
		GPUEventUs          float64 `json:"gpu_event_us"`
		PhysicalRooflinePct float64 `json:"physical_roofline_pct"`
		LaunchBound         bool    `json:"launch_bound"`
		Buckets             []struct {
			Bucket              string  `json:"bucket"`
			SpeedupVsRoot       float64 `json:"speedup_vs_root"`
			PhysicalRooflinePct float64 `json:"physical_roofline_pct"`
		} `json:"buckets"`
	}
	if json.Unmarshal([]byte(resultJSON), &doc) != nil {
		return "", 0, nil
	}
	roofPct = round3(doc.PhysicalRooflinePct)
	minSpd, maxSpd := math.MaxFloat64, 0.0
	var bucketPhysSum float64
	var bucketPhysCnt int
	for _, b := range doc.Buckets {
		if b.PhysicalRooflinePct > 0 {
			bucketPhysSum += b.PhysicalRooflinePct
			bucketPhysCnt++
		}
		if b.PhysicalRooflinePct >= 75.0 && b.Bucket != "" {
			saturated = append(saturated, fmt.Sprintf("%s(%.0f%%)", b.Bucket, b.PhysicalRooflinePct))
		}
		if b.SpeedupVsRoot > 0 {
			if b.SpeedupVsRoot < minSpd {
				minSpd = b.SpeedupVsRoot
			}
			if b.SpeedupVsRoot > maxSpd {
				maxSpd = b.SpeedupVsRoot
			}
		}
	}
	if roofPct <= 0 && bucketPhysCnt > 0 {
		roofPct = round3(bucketPhysSum / float64(bucketPhysCnt))
	}
	cliffLow := strings.ToLower(doc.OccupancyCliff)
	lowOccCliff := doc.NRegs >= 168 || strings.Contains(cliffLow, "low occupancy cliff") || strings.Contains(cliffLow, "1 cta/cu")
	switch {
	case doc.NSpills > 0 || strings.Contains(doc.Profile, "bound=REGISTER_OR_SRAM_SPILL"):
		bound = "REGISTER_OR_SRAM_SPILL"
	case doc.LaunchBound || (doc.GPUEventUs > 0 && doc.GPUEventUs < 15.0):
		bound = "LAUNCH_OVERHEAD_BOUND"
	case roofPct >= 75.0:
		bound = "ROOFLINE_SATURATED"
	case roofPct < 55.0 && lowOccCliff:
		bound = "LOW_OCCUPANCY_UNDERUTILIZED"
	case len(doc.Buckets) >= 2 && minSpd > 0 && maxSpd/minSpd >= 2.2 && roofPct >= 20.0:
		bound = "VARLEN_TAIL_IMBALANCE"
	case roofPct >= 45.0:
		bound = "MEM_BANDWIDTH_BOUND"
	case doc.GPUEventUs > 0 && roofPct > 0 && roofPct < 20.0:
		bound = "LOW_OCCUPANCY_UNDERUTILIZED"
	}
	return bound, roofPct, saturated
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
	return tools.CampaignScope{
		ArchSpec:          cfg.ArchSpec,
		LintPolicy:        cfg.LintPolicy,
		EvolvedRules:      rules,
		ProtectedPatterns: cfg.ProtectedPatterns,
		MemoryRoot:        cfg.MemoryRoot,
		KBDir:             o.spec.KBDir,
		HardwareDir:       cfg.HardwareDir,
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

func (o *openCampaign) computeInlineNextState(ctx context.Context, current store.Submission) *SubmissionNextState {
	var allSubs []store.Submission
	if subs, serr := o.DB.ListSubmissions(ctx, o.ID, ""); serr == nil {
		allSubs = subs
	}
	trailingBarren := computeTrailingBarren(allSubs)
	minPivotTurns := 2
	if pol := activeHintPolicyForRoot(filepath.Dir(o.Dir)); pol.StagnationPivotTurns > 0 {
		minPivotTurns = pol.StagnationPivotTurns
	}

	arch, err := loadLedgerSanitizedArchive(ctx, o)
	if err != nil || arch == nil {
		return &SubmissionNextState{
			ParentID:          "root",
			ParentPath:        o.baseline,
			ResidualDiagnosis: buildOnlineResidualDiagnosis(allSubs, false, trailingBarren, minPivotTurns),
		}
	}
	ns := &SubmissionNextState{
		ParentID:   "root",
		ParentPath: o.baseline,
	}
	ns.DominantBound, ns.PhysicalRooflinePct, ns.SaturatedBuckets = classifySubmissionBottleneck(current.ResultJSON)
	root := arch.byID["root"]
	best := arch.Best()
	if best != nil && best.ID != "" && best.ID != "root" {
		ns.ParentID = best.ID
		if best.SourcePath != "" {
			ns.ParentPath = best.SourcePath
		}
		ns.BestID = best.ID
		ns.BestGainPct = round3(best.SpeedupPct)
	}
	cases := o.spec.Optimize.Cases
	if len(cases) > 1 && root != nil && best != nil && best.ID != "root" && len(best.CaseLatenciesUs) > 0 {
		type cSpd struct {
			cid int
			spd float64
		}
		var spds []cSpd
		for _, cid := range cases {
			bu, cu := root.CaseLatenciesUs[cid], best.CaseLatenciesUs[cid]
			if bu > 0 && cu > 0 {
				spds = append(spds, cSpd{cid: cid, spd: bu / cu})
			}
		}
		slices.SortFunc(spds, func(a, b cSpd) int {
			if a.spd < b.spd {
				return -1
			}
			if a.spd > b.spd {
				return 1
			}
			return a.cid - b.cid
		})
		for i := 0; i < min(4, len(spds)); i++ {
			ns.LaggingCases = append(ns.LaggingCases, spds[i].cid)
		}
	}

	// Check complementary per-shape wins and zero-remeasurement ledger synthesis headroom across valid scored nodes.
	if len(cases) >= 2 && root != nil && best != nil && len(best.CaseLatenciesUs) > 0 {
		curLats := extractSubmissionCaseLatencies(current.ResultJSON, cases)
		if current.Purpose == campaign.PurposeScore && len(curLats) == len(cases) &&
			(resultVerdict(current) == "REGRESSION" || resultVerdict(current) == "REGRESSION_VS_PARENT") &&
			isCorrectMixedScoreResult(current.ResultJSON, len(cases)) {
			for _, cid := range cases {
				bu := best.CaseLatenciesUs[cid]
				if bu > 0 && curLats[cid] > 0 && curLats[cid] <= bu*0.95 {
					ns.ComplementaryWinCases = append(ns.ComplementaryWinCases, cid)
				}
			}
		}
		oracleBest := make(map[int]float64, len(cases))
		for _, cid := range cases {
			if u := best.CaseLatenciesUs[cid]; u > 0 {
				oracleBest[cid] = u
			}
		}
		if subs, serr := o.DB.ListSubmissions(ctx, o.ID, store.SubmissionDone); serr == nil {
			for _, sub := range subs {
				if sub.Purpose != campaign.PurposeScore || sub.ZeroGPUT0 {
					continue
				}
				v := resultVerdict(sub)
				if v != "GAIN" && v != "REGRESSION_VS_PARENT" && !(v == "REGRESSION" && isCorrectMixedScoreResult(sub.ResultJSON, len(cases))) {
					continue
				}
				cl := extractSubmissionCaseLatencies(sub.ResultJSON, cases)
				if len(cl) != len(cases) {
					continue
				}
				for _, cid := range cases {
					if u := cl[cid]; u > 0 && (oracleBest[cid] <= 0 || u < oracleBest[cid]) {
						oracleBest[cid] = u
					}
				}
			}
		}
		var champLog, oracleLog float64
		complete := true
		for _, cid := range cases {
			ru := root.CaseLatenciesUs[cid]
			cu := best.CaseLatenciesUs[cid]
			ou := oracleBest[cid]
			if ru <= 0 || cu <= 0 || ou <= 0 {
				complete = false
				break
			}
			champLog += math.Log(ru / cu)
			oracleLog += math.Log(ru / ou)
		}
		if complete {
			champGeo := math.Exp(champLog / float64(len(cases)))
			oracleGeo := math.Exp(oracleLog / float64(len(cases)))
			if champGeo > 0 && oracleGeo > champGeo*1.005 {
				ns.SynthesisHeadroomPct = round3(100.0 * (oracleGeo/champGeo - 1.0))
			}
		}
	}
	ns.ArchivePivot = selectHeterogeneousArchivePivot(arch, cases, trailingBarren, minPivotTurns)
	ns.ResidualDiagnosis = buildOnlineResidualDiagnosis(allSubs, best != nil && best.ID != "root", trailingBarren, minPivotTurns)
	ns.HotspotProfile, ns.ProfileTier = o.resolveActiveHotspotProfile(allSubs, current, best)

	return ns
}

func extractProfileTierBadge(prof string) string {
	if idx := strings.Index(prof, "tier="); idx >= 0 {
		rest := prof[idx+len("tier="):]
		for i, r := range rest {
			if r == ' ' || r == ']' || r == '\n' || r == ';' {
				return rest[:i]
			}
		}
		return rest
	}
	firstLine := prof
	if nl := strings.IndexByte(prof, '\n'); nl >= 0 {
		firstLine = prof[:nl]
	}
	if lb := strings.IndexByte(firstLine, '['); lb >= 0 {
		if rb := strings.IndexByte(firstLine[lb:], ']'); rb > 1 {
			b := strings.ToLower(firstLine[lb+1 : lb+rb])
			switch {
			case strings.Contains(b, "ncu") || strings.Contains(b, "mcprofiler"):
				return "hardware_pmu"
			case strings.Contains(b, "nsys") || strings.Contains(b, "mctracer") || strings.Contains(b, "rocprofv3"):
				if strings.Contains(b, "+") {
					return "timeline_tracer+compiler_static"
				}
				return "timeline_tracer"
			default:
				return "compiler_static"
			}
		}
	}
	return ""
}

func (o *openCampaign) resolveActiveHotspotProfile(allSubs []store.Submission, current store.Submission, best *Candidate) (string, string) {
	if p := submissionProfileWithDir(o.Dir, current); p != "" && !strings.HasPrefix(p, "not available:") {
		return clipMiddle(p, 1200), extractProfileTierBadge(p)
	}
	if best != nil && best.ID != "" && best.ID != "root" {
		targetID := nonEmpty(prunedFrom(best.ID), best.ID)
		for i := len(allSubs) - 1; i >= 0; i-- {
			if allSubs[i].ID == targetID {
				if p := submissionProfileWithDir(o.Dir, allSubs[i]); p != "" && !strings.HasPrefix(p, "not available:") {
					return clipMiddle(p, 1200), extractProfileTierBadge(p)
				}
				break
			}
		}
	}
	if b, err := os.ReadFile(filepath.Join(o.Dir, "eval", "baseline-profile.txt")); err == nil {
		p := strings.TrimSpace(string(b))
		if p != "" {
			return clipMiddle(p, 1200), extractProfileTierBadge(p)
		}
	}
	return "", ""
}

func mixedEffectNextStep(s store.Submission) string {
	var doc struct {
		GainPct float64 `json:"gain_vs_baseline_pct"`
		Cases   []struct {
			Case    int    `json:"case"`
			Verdict string `json:"verdict"`
		} `json:"cases"`
	}
	if json.Unmarshal([]byte(s.ResultJSON), &doc) != nil || doc.GainPct <= 1.0 || len(doc.Cases) < 2 {
		return ""
	}
	var wins, regs []int
	for _, c := range doc.Cases {
		switch strings.ToUpper(strings.TrimSpace(c.Verdict)) {
		case "GAIN":
			wins = append(wins, c.Case)
		case "REGRESSION", "NOISY":
			regs = append(regs, c.Case)
		case "INCORRECT", "CHECK_MEASUREMENT":
			return ""
		}
	}
	if len(wins) == 0 || len(regs) == 0 {
		return ""
	}
	return fmt.Sprintf("Mixed-effect specialist (+%.1f%% overall geomean, %d/%d shapes GAIN) blocked ONLY by case(s) %v: keep the fast kernel intact for winning shapes and dispatch a shape-specialized tile/kernel branch specifically for case(s) %v (or run campaign_sweep mode=synthesize once another specialist covers %v).",
		doc.GainPct, len(wins), len(doc.Cases), regs, regs, regs)
}

type submitInternalOpts struct {
	quotaExempt        bool
	exemptReason       string
	constituentParents []store.ConstituentParent
}

// Submit queues one source file from an external caller (never quota-exempt).
func (s *CampaignService) Submit(ctx context.Context, a tools.CampaignSubmitArgs) (any, error) {
	return s.submitWithOpts(ctx, a, submitInternalOpts{})
}

func (s *CampaignService) submitWithOpts(ctx context.Context, a tools.CampaignSubmitArgs, iopts submitInternalOpts) (any, error) {
	internalQuotaExempt := iopts.quotaExempt
	o, closeDB, err := s.open(ctx, a.Campaign)
	if err != nil {
		return nil, err
	}
	defer closeDB()
	if err := o.Pump(ctx); err != nil {
		return nil, err
	}
	if a.Purpose == "" {
		a.Purpose = campaign.PurposeScore
	}
	switch a.Purpose {
	case campaign.PurposeScore:
		if len(a.Cases) > 0 {
			return nil, errors.New("score always runs every case; use purpose quick for a subset")
		}
	case campaign.PurposeQuick, campaign.PurposeAblate:
		for _, c := range a.Cases {
			if !slices.Contains(o.spec.Optimize.Cases, c) {
				return nil, fmt.Errorf("case %d is not part of this campaign; its cases are %v", c, o.spec.Optimize.Cases)
			}
		}
		if a.Purpose == campaign.PurposeQuick && s.WorkerID != "" && !internalQuotaExempt {
			if sh, m, ok := ShardForWorker(o.Dir, s.WorkerID); ok {
				scoped, serr := ScopeShardedQuickCases(sh, m, a.Purpose, a.Cases)
				if serr != nil {
					return nil, serr
				}
				a.Cases = scoped
			}
		}
	default:
		return nil, fmt.Errorf("purpose %q must be quick, score or ablate", a.Purpose)
	}
	if b := strings.ToLower(strings.TrimSpace(a.ProfilerBackend)); b != "" && !slices.Contains(tools.ProfilerBackends, b) {
		return nil, fmt.Errorf("profiler_backend %q must be one of %v", a.ProfilerBackend, tools.ProfilerBackends)
	}
	if a.Path == "" || a.Parent == "" {
		return nil, errors.New("path and parent are required; parent is a candidate ID, or \"root\" for the baseline")
	}
	if got, want := filepath.Ext(a.Path), filepath.Ext(o.baseline); got != want {
		return nil, fmt.Errorf("the source must be a %q file like the baseline, not %q", want, got)
	}
	arch, err := loadLedgerSanitizedArchive(ctx, o)
	if err != nil {
		return nil, fmt.Errorf("campaign state is unreadable: %w", err)
	}
	parentID, parentPath, err := findParent(arch, o.baseline, a.Parent)
	if err != nil && a.Purpose == campaign.PurposeQuick && len(a.Edits) == 0 && strings.TrimSpace(a.Patch) == "" {
		// When screening a standalone workspace file in quick mode, if the agent cited an unscored quick
		// submission ID (e.g. s0001) instead of its scored parent, walk back to that quick submission's scored parent.
		if sub, serr := o.DB.GetSubmission(ctx, strings.TrimSpace(a.Parent)); serr == nil && sub.CampaignID == o.ID && sub.Purpose == campaign.PurposeQuick && sub.ParentID != "" {
			if pid, ppath, perr := findParent(arch, o.baseline, sub.ParentID); perr == nil {
				parentID, parentPath, err = pid, ppath, nil
			}
		}
	}
	if err != nil {
		return nil, err
	}
	parentSrc, err := os.ReadFile(parentPath)
	if err != nil {
		return nil, err
	}
	submitPath := a.Path
	if a.Purpose == campaign.PurposeAblate && (len(a.Edits) > 0 || strings.TrimSpace(a.Patch) != "") {
		// Apply inline ablation edits to a scratch draft so workspace kernel.py stays clean for later sweeps/submits.
		draftDir := filepath.Join(o.Dir, "eval", "tool-drafts")
		if mkErr := os.MkdirAll(draftDir, 0o755); mkErr != nil {
			return nil, mkErr
		}
		ext := filepath.Ext(a.Path)
		if ext == "" {
			ext = filepath.Ext(parentPath)
		}
		submitPath = filepath.Join(draftDir, fmt.Sprintf("ablate-%d%s", time.Now().UTC().UnixNano(), ext))
	}
	fusedCount, fusedFrom, parsedMethod, parsedHyp, economyHint, fuseErr := applyFusedSubmitEdits(submitPath, parentID, parentPath, string(parentSrc), a.Edits, a.Patch, o.baseline, o.spec.Optimize.ControlPath)
	if fuseErr != nil {
		return nil, fuseErr
	}
	if a.Family == "" && parsedMethod != "" {
		a.Family = parsedMethod
	}
	if a.Hypothesis == "" && parsedHyp != "" {
		a.Hypothesis = parsedHyp
	}
	parentSHA := hashContent(string(parentSrc))
	if a.Purpose != campaign.PurposeAblate && fusedFrom != "parent" {
		if wsEvents, werr := o.DB.ListWorkspaceEvents(ctx, o.ID); werr == nil && len(wsEvents) > 0 {
			absTarget, _ := filepath.Abs(submitPath)
			for idx := len(wsEvents) - 1; idx >= 0; idx-- {
				ev := wsEvents[idx]
				if ev.TargetPath == absTarget || ev.TargetPath == submitPath {
					if ev.RestoredParentID != "" && ev.RestoredParentID != parentID && !isAncestorInArchive(arch, ev.RestoredParentID, parentID) {
						_, _, _ = o.DB.RecordFriction(ctx, store.Friction{
							CampaignID: o.ID,
							Source:     store.FrictionEngine,
							Kind:       "ambiguous-instruction",
							Signature:  "lineage:parent_mismatch_after_restore",
							Tool:       "campaign_submit",
							Text:       fmt.Sprintf("workspace %s was last restored to %s, but submission declared parent=%s", filepath.Base(submitPath), ev.RestoredParentID, parentID),
							Evidence:   fmt.Sprintf("restored=%s(%s) declared=%s(%s)", ev.RestoredParentID, ev.RestoredSHA256[:min(8, len(ev.RestoredSHA256))], parentID, parentSHA[:min(8, len(parentSHA))]),
						})
					}
					break
				}
			}
		}
	}
	hasUserFriction := strings.TrimSpace(a.Friction) != ""
	wantsProfile := a.Profile || len(a.ProfileCases) > 0 || strings.TrimSpace(a.ProfilerBackend) != ""
	if wantsProfile && !a.AutoPromote && !internalQuotaExempt {
		if candBytes, rerr := os.ReadFile(a.Path); rerr == nil && len(candBytes) > 0 {
			candSHA := hashContent(string(candBytes))
			if subs, serr := o.DB.ListSubmissions(ctx, o.ID, store.SubmissionDone); serr == nil {
				for idx := len(subs) - 1; idx >= 0; idx-- {
					prev := subs[idx]
					if prev.SourceSHA256 != candSHA || prev.Purpose != a.Purpose || prev.ParentID != parentID ||
						!sameRequestedCases(prev.CasesJSON, a.Cases) || !submissionPassedCorrectness(prev) {
						continue
					}
					alreadyProfiled := submissionProfileWithDir(o.Dir, prev) != "" &&
						!strings.HasPrefix(submissionProfileWithDir(o.Dir, prev), "not available:")
					if !alreadyProfiled || len(a.ProfileCases) > 0 || strings.TrimSpace(a.ProfilerBackend) != "" {
						created := false
						out, err := o.reply(ctx, prev)
						out.Created = &created
						out.FusedEdits = fusedCount
						s.captureHotspotIfNeeded(ctx, o, prev, true, a.ProfileCases, a.ProfilerBackend, &out)
						s.finalizeSubmissionReply(ctx, o, prev, a.Path, &out)
						return out, err
					}
					break
				}
			}
		}
	}
	if stuckRep, blocked := s.checkStuckBreaker(ctx, o, a.Purpose, submitPath, parentID, parentSHA, string(parentSrc), a.Family, a.Cases, hasUserFriction, internalQuotaExempt); blocked {
		if strings.TrimSpace(a.Friction) != "" {
			_, _, _ = o.DB.RecordFriction(ctx, agentFriction(o.ID, tools.CampaignFrictionArgs{
				Kind: "other", Text: a.Friction, Submission: stuckRep.ID, Evidence: "reported with campaign_submit of " + filepath.Base(submitPath),
			}))
		}
		recordAndCollectTeamDelta(o.Dir, s.WorkerID, submitPath, store.Submission{}, s.activeHintPolicy(), stuckRep)
		return *stuckRep, nil
	}
	var candSHA string
	if candBytes, rerr := os.ReadFile(submitPath); rerr == nil {
		candSHA = hashContent(string(candBytes))
	}
	contextRefs, cerr := contextRefsForSubmission(ctx, o.Dir, s.WorkerID, candSHA, a.EvidenceRefs)
	if cerr != nil {
		recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:session_attribution_failed", cerr)
	}
	gateSig := activeGateSignature(o)
	if !strings.Contains(gateSig, ":guardrail:") {
		subs, serr := o.DB.ListSubmissions(ctx, o.ID, "")
		if serr == nil && candSHA != "" {
			curFloor := activeFloorPct(o)
			needsWake := false
			for _, prev := range subs {
				if prev.SourceSHA256 == candSHA && prev.Purpose == a.Purpose && eligibleForGateRetest(prev, gateSig, curFloor) {
					needsWake = true
					break
				}
			}
			if !needsWake {
				gateSig = ""
			}
		}
	}
	if a.Purpose == campaign.PurposeScore {
		reserve, err := o.scoreReserve(ctx)
		if err != nil {
			return nil, err
		}
		if reserve.tooLate() && !o.hasScoreFor(ctx, candSHA) {
			return nil, fmt.Errorf("%w: %s", store.ErrBudgetExhausted, o.tooLateStep(reserve))
		}
	}
	sub, created, err := o.Submit(ctx, campaign.SubmitRequest{
		Path: submitPath, Purpose: a.Purpose, ParentID: parentID, ParentSHA: parentSHA,
		Family: a.Family, Hypothesis: a.Hypothesis, EvidenceRefs: appendRefs(nil, a.EvidenceRefs...),
		ConstituentParents: iopts.constituentParents, InjectedContext: contextRefs,
		Cases: a.Cases, QuotaExempt: internalQuotaExempt, ExemptReason: iopts.exemptReason, GateSignature: gateSig,
	})
	if strings.TrimSpace(a.Friction) != "" {
		// A refused submission has no ID, but its report still counts.
		if _, _, ferr := o.DB.RecordFriction(ctx, agentFriction(o.ID, tools.CampaignFrictionArgs{
			Kind: "other", Text: a.Friction, Submission: sub.ID, Evidence: "reported with campaign_submit of " + filepath.Base(submitPath),
		})); ferr != nil {
			fmt.Fprintf(os.Stderr, "campaign %s: the friction report was not kept: %v\n", o.ID, ferr)
		}
	}
	if err != nil {
		return nil, err
	}
	if a.Purpose != campaign.PurposeAblate {
		registerSubmissionWorkspace(o.Dir, sub.ID, a.Path)
	}
	if !sub.Terminal() {
		var waitDur time.Duration
		switch {
		case a.WaitSeconds != nil:
			waitDur = s.wait(a.WaitSeconds)
		case a.Purpose == campaign.PurposeQuick || a.Purpose == campaign.PurposeAblate:
			if a.AutoPromote || wantsProfile {
				waitDur = s.wait(nil)
			} else {
				waitDur = min(s.fastWait(), s.wait(nil))
			}
		}
		if waitDur > 0 {
			if waited, werr := o.Wait(ctx, sub.ID, waitDur); werr == nil {
				sub = waited
			}
		}
	}
	if a.AutoPromote && a.Purpose == campaign.PurposeQuick && sub.State == store.SubmissionDone && quickEligibleForAutoPromote(sub) {
		// Persist tentative quick attribution BEFORE promoting so asynchronous/timed-out score runs never drop it.
		s.settleSubmissionAttribution(ctx, o, sub)
		scoreArgs := a
		scoreArgs.Purpose = campaign.PurposeScore
		scoreArgs.Cases = nil
		scoreArgs.AutoPromote = false
		scoreArgs.Edits = nil
		scoreArgs.Patch = ""
		if scoreArgs.WaitSeconds == nil {
			maxSec := int(s.wait(nil) / time.Second)
			scoreArgs.WaitSeconds = &maxSec
		}
		if promoted, perr := s.submitWithOpts(ctx, scoreArgs, submitInternalOpts{}); perr == nil {
			if prep, ok := promoted.(SubmissionReply); ok {
				prep.AutoPromotedFrom = sub.ID
				prep.FusedEdits = fusedCount
				prep.FusedAppliedFrom = fusedFrom
				if economyHint != "" {
					prep.PatchEconomy = economyHint
					prep.hints = tools.ClampHints(append([]string{economyHint}, prep.hints...))
				}
				return prep, nil
			}
		}
	}
	out, err := o.reply(ctx, sub)
	out.Created = &created
	out.FusedEdits = fusedCount
	out.FusedAppliedFrom = fusedFrom
	if economyHint != "" {
		out.PatchEconomy = economyHint
		out.hints = tools.ClampHints(append([]string{economyHint}, out.hints...))
	}
	if wantsProfile {
		if sub.Terminal() {
			s.captureHotspotIfNeeded(ctx, o, sub, true, a.ProfileCases, a.ProfilerBackend, &out)
		} else {
			writePendingProfileRequest(o.Dir, sub.ID, a.ProfileCases, a.ProfilerBackend)
		}
	}
	s.finalizeSubmissionReply(ctx, o, sub, a.Path, &out)
	return out, err
}

func sameRequestedCases(prevCasesJSON string, reqCases []int) bool {
	var prev []int
	_ = json.Unmarshal([]byte(prevCasesJSON), &prev)
	norm := func(in []int) []int {
		if len(in) == 0 {
			return nil
		}
		cp := append([]int(nil), in...)
		slices.Sort(cp)
		return slices.Compact(cp)
	}
	return slices.Equal(norm(prev), norm(reqCases))
}

func pendingProfileRequestPath(campaignDir, subID string) string {
	if strings.TrimSpace(campaignDir) == "" || strings.TrimSpace(subID) == "" {
		return ""
	}
	return filepath.Join(campaignDir, "profiles", "pending-"+subID+".txt")
}

func writePendingProfileRequest(campaignDir, subID string, cases []int, backend string) {
	p := pendingProfileRequestPath(campaignDir, subID)
	if p == "" {
		return
	}
	var cs []string
	for _, c := range cases {
		cs = append(cs, strconv.Itoa(c))
	}
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err == nil {
		_ = os.WriteFile(p, []byte(strings.TrimSpace(backend)+"\n"+strings.Join(cs, ",")+"\n"), 0o644)
	}
}

func consumePendingProfileRequest(campaignDir, subID string) (ok bool, cases []int, backend string) {
	p := pendingProfileRequestPath(campaignDir, subID)
	if p == "" {
		return false, nil, ""
	}
	b, err := os.ReadFile(p)
	if err != nil {
		return false, nil, ""
	}
	_ = os.Remove(p)
	lines := strings.Split(string(b), "\n")
	if len(lines) > 0 {
		backend = strings.TrimSpace(lines[0])
	}
	if len(lines) > 1 {
		for _, tok := range strings.Split(strings.TrimSpace(lines[1]), ",") {
			if cid, perr := strconv.Atoi(strings.TrimSpace(tok)); perr == nil {
				cases = append(cases, cid)
			}
		}
	}
	return true, cases, backend
}

func submissionPassedCorrectness(s store.Submission) bool {
	if s.ZeroGPUT0 || s.State != store.SubmissionDone {
		return false
	}
	verdict, stage, _ := parseSubmissionDiag(s)
	switch stage {
	case "T0", "lint", "lock", "compile", "check", "T1", "oracle", "post_bench_replay", "sanitizer", "stateful_integrity":
		return false
	}
	switch verdict {
	case "REJECTED_T0", "REJECTED_BY_EDIT_RULES", "COMPILE_ERROR", "INCORRECT", "FAIL_LINT", "FAIL_COMPILE", "FAIL_CHECK", "EVALUATION_ERROR":
		return false
	}
	var qdoc struct {
		Passed *bool `json:"passed"`
	}
	if json.Unmarshal([]byte(s.ResultJSON), &qdoc) == nil && qdoc.Passed != nil && !*qdoc.Passed {
		return false
	}
	return true
}

// captureHotspotIfNeeded executes Point-3 profiling (explicit on-demand profile=true or automatic
// stagnation window hotspot capture) on the slowest/requested cases when no profile is stored yet.
func (s *CampaignService) captureHotspotIfNeeded(ctx context.Context, o *openCampaign, sub store.Submission, explicit bool, reqCases []int, backendOverride string, out *SubmissionReply) {
	if out == nil || !sub.Terminal() || !submissionPassedCorrectness(sub) {
		return
	}
	forceRefresh := explicit && (len(reqCases) > 0 || strings.TrimSpace(backendOverride) != "")
	if !forceRefresh {
		if existing := submissionProfileWithDir(o.Dir, sub); existing != "" && !strings.HasPrefix(existing, "not available:") {
			if out.NextState != nil {
				out.NextState.HotspotProfile = clipMiddle(existing, 1200)
				out.NextState.ProfileTier = extractProfileTierBadge(existing)
			}
			if explicit || out.NextState == nil {
				out.HotspotProfile = existing
			}
			return
		}
	}
	shouldCapture := explicit
	isStagnationPivot := false
	if o.DB != nil {
		if allSubs, err := o.DB.ListSubmissions(ctx, o.ID, ""); err == nil {
			tb := computeTrailingBarren(allSubs)
			pivot := max(2, s.activeHintPolicy().StagnationPivotTurns)
			if tb >= pivot && tb%pivot == 0 {
				isStagnationPivot = true
				if !shouldCapture {
					shouldCapture = true
				}
			}
		}
	}
	if !shouldCapture {
		return
	}
	r, closeAll, err := s.run(ctx, o)
	if err != nil {
		return
	}
	defer closeAll()
	if !r.canProfile() && strings.TrimSpace(backendOverride) == "" {
		return
	}
	srcPath := o.SourcePath(sub.SourceSHA256, nonEmpty(sub.SourceExt, filepath.Ext(o.baseline)))
	if _, serr := os.Stat(srcPath); serr != nil {
		return
	}
	cases := reqCases
	if len(cases) == 0 {
		candLats := extractSubmissionCaseLatencies(sub.ResultJSON, r.cfg.Cases)
		if out.NextState != nil && len(out.NextState.LaggingCases) > 0 && len(candLats) == 0 {
			cases = out.NextState.LaggingCases[:min(2, len(out.NextState.LaggingCases))]
		} else {
			cases = r.selectHotspotCases(candLats)
		}
	}
	r.activeSubID = sub.ID
	reqBackend := strings.TrimSpace(backendOverride)
	if reqBackend == "" {
		reqBackend = strings.TrimSpace(r.cfg.ProfilerBackend)
	}
	platformHint := strings.TrimSpace(campaignArchName(r.cfg) + " " + r.cfg.Monitor)
	effBackend, gateNote := gateAutoProfilerBackend(reqBackend, platformHint, sub, countPriorVendorProfiles(o.Dir), isStagnationPivot)
	usedBackend, prof, _ := r.runProfile(ctx, srcPath, cases, effBackend)
	if strings.TrimSpace(prof) == "" {
		return
	}
	if gateNote != "" {
		prof += "\n" + gateNote
	}
	formatted := prof
	if usedBackend != "" && usedBackend != "none" {
		formatted = "[" + usedBackend + "] " + prof
	}
	writeCachedSourceProfile(o.Dir, sub.SourceSHA256, formatted)
	out.HotspotProfile = clipMiddle(formatted, 1500)
	if out.NextState != nil && (explicit || out.HotspotProfile == "") {
		out.NextState.HotspotProfile = clipMiddle(formatted, 1200)
		out.NextState.ProfileTier = extractProfileTierBadge(formatted)
	} else if out.NextState != nil && out.NextState.ProfileTier == "" {
		out.NextState.ProfileTier = extractProfileTierBadge(formatted)
	}
}

func (o *openCampaign) hasPassingVendorProfiler(ctx context.Context) bool {
	if o == nil || o.DB == nil {
		return false
	}
	evs, err := o.DB.ListProbeEvents(ctx, "", 64)
	if err != nil {
		return false
	}
	for _, ev := range evs {
		if ev.CampaignID != "" && ev.CampaignID != o.ID {
			continue
		}
		if strings.HasPrefix(ev.ProbeID, "prof-") && strings.EqualFold(ev.Status, "pass") {
			return true
		}
	}
	return false
}

// dedupSubmissionWireProfile removes duplicate HotspotProfile copies from wire-only SubmissionReply
// when SubmissionView.Result already carries the canonical "profile" field (preserving the
// ScoreOutcome.Profile contract while eliminating 2x-3x redundant bytes). Explicit profile=true
// and stagnation captures still keep their top-level HotspotProfile field.
func dedupSubmissionWireProfile(out *SubmissionReply, keepExplicitHotspot bool) {
	if out == nil || len(out.Result) == 0 {
		return
	}
	var doc struct {
		Profile string `json:"profile"`
	}
	if json.Unmarshal(out.Result, &doc) != nil || strings.TrimSpace(doc.Profile) == "" || strings.HasPrefix(doc.Profile, "not available:") {
		return
	}
	if !keepExplicitHotspot {
		out.HotspotProfile = ""
		if out.NextState != nil && out.NextState.HotspotProfile != "" {
			if out.NextState.ProfileTier == "" {
				out.NextState.ProfileTier = extractProfileTierBadge(out.NextState.HotspotProfile)
			}
			// Only drop NextState.HotspotProfile when it mirrors the same submission's result.profile.
			resClip := clipMiddle(doc.Profile, 1200)
			if out.NextState.HotspotProfile == resClip || strings.HasPrefix(doc.Profile, out.NextState.HotspotProfile) || strings.HasPrefix(out.NextState.HotspotProfile, resClip[:min(len(resClip), 120)]) {
				out.NextState.HotspotProfile = ""
			}
		}
	}
}

func (s *CampaignService) finalizeSubmissionReply(ctx context.Context, o *openCampaign, sub store.Submission, candPath string, out *SubmissionReply) {
	if out == nil || !sub.Terminal() || sub.State != store.SubmissionDone {
		return
	}
	pendOK, pendCases, pendBackend := consumePendingProfileRequest(o.Dir, sub.ID)
	s.captureHotspotIfNeeded(ctx, o, sub, pendOK, pendCases, pendBackend, out)
	dedupSubmissionWireProfile(out, pendOK || out.HotspotProfile != "")
	if !submissionPassedCorrectness(sub) && !pendOK && out.NextState != nil {
		if out.NextState.ProfileTier == "" && out.NextState.HotspotProfile != "" {
			out.NextState.ProfileTier = extractProfileTierBadge(out.NextState.HotspotProfile)
		}
		out.NextState.HotspotProfile = ""
	}
	s.settleSubmissionAttribution(ctx, o, sub)
	s.injectBottleneckMicroCard(ctx, o, sub, out)
	pol := s.activeHintPolicy()
	if sub.ExemptReason != "auto_bucket_synth" {
		s.tryAutoSynthesizeShardedTeam(ctx, o, sub, out)
	}
	recordAndCollectTeamDelta(o.Dir, s.WorkerID, candPath, sub, pol, out)
	if o.DB != nil {
		if allSubs, err := o.DB.ListSubmissions(ctx, o.ID, ""); err == nil {
			rs := computeCampaignRouteState(o.ID, allSubs, sub, pol)
			if s.WorkerID != "" {
				if werr := gateway.WriteRouteStateFile(WorkerRouteStatePath(o.Dir, s.WorkerID), rs); werr != nil {
					recordEngineRSIFailure(ctx, o.DB, o.ID, "gateway:write_worker_route_state_failed", werr)
				}
			}
			if werr := gateway.WriteRouteState(o.Dir, rs); werr != nil {
				recordEngineRSIFailure(ctx, o.DB, o.ID, "gateway:write_route_state_failed", werr)
			}
			if out.NextState != nil {
				out.NextState.RoutedTier = rs.RecommendedTier
			}
		}
	}
}

func quickEligibleForAutoPromote(s store.Submission) bool {
	var res struct {
		Verdict        string  `json:"verdict"`
		AllCases       bool    `json:"all_cases"`
		ParentSpeedup  float64 `json:"parent_speedup"`
		GeomeanSpeedup float64 `json:"geomean_speedup"`
	}
	if json.Unmarshal([]byte(s.ResultJSON), &res) != nil {
		return false
	}
	if res.Verdict == "PASS_FASTER" {
		return true
	}
	// On full-shape 1-shot quick, single micro-shape timing jitter can report PASS_SLOWER_ON_TAIL
	// even when geomean against parent is +2%+ faster; let free multi-pair T2 score decide cleanly.
	if res.Verdict == "PASS_SLOWER_ON_TAIL" && res.AllCases && (res.ParentSpeedup >= 1.02 || (res.ParentSpeedup == 0 && res.GeomeanSpeedup >= 1.05)) {
		return true
	}
	return false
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
type CampaignReport struct {
	Campaign    string              `json:"campaign"`
	State       string              `json:"state"` // active until the re-test is done, then closed
	Conclusion  string              `json:"conclusion"`
	Champion    *ConfirmOutcome     `json:"champion,omitempty"`
	LastConfirm *ConfirmOutcome     `json:"last_confirm,omitempty"`
	Pending     []string            `json:"pending,omitempty"`
	Counts      map[string]int      `json:"submissions_by_purpose_and_verdict,omitempty"`
	Efficiency  *CampaignEfficiency `json:"efficiency,omitempty"`
	Budget      CampaignBudget      `json:"budget"`
	NextStep    string              `json:"next_step,omitempty"`
	// SameTaskKBCards are knowledge cards about this very operator that the agent could read.
	SameTaskKBCards   []string `json:"same_task_kb_cards,omitempty"`
	KBHoldoutSameTask bool     `json:"kb_holdout_same_task,omitempty"`
}

// Finish re-tests the best candidate and closes the campaign. It is safe to call it any number of times.
func (s *CampaignService) Finish(ctx context.Context, a tools.CampaignFinishArgs) (any, error) {
	o, closeDB, err := s.open(ctx, a.Campaign)
	if err != nil {
		return nil, err
	}
	defer closeDB()
	c, err := o.DB.GetCampaign(ctx, o.ID)
	if err != nil {
		return nil, err
	}
	if c.State != "active" {
		if err := s.resumeLearning(ctx, o); err != nil {
			return nil, err
		}
		return o.report(ctx, c)
	}
	if a.Stop || a.Abandon {
		if err := o.Stop(ctx, "stopped by campaign_finish"); err != nil {
			return nil, err
		}
	}
	if a.Abandon {
		abandonReason := "abandoned without a re-test"
		if serr := o.VerifySealed(ctx); serr != nil {
			abandonReason = "abandoned without a re-test (seal_tampered)"
			recordEngineRSIFailure(ctx, o.DB, o.ID, "seal:tampered_on_abandon", serr)
		}
		return s.close(ctx, o, abandonReason)
	}
	if err := o.VerifySealed(ctx); err != nil {
		return nil, fmt.Errorf("the campaign cannot be confirmed, because its judge changed: %w; restore the files, or pass abandon=true", err)
	}
	deadline := time.Now().Add(s.wait(a.WaitSeconds))
	autoPromoteTried := false
	autoSynthTried := false
	for tried := ""; ; {
		confirm, waiting, err := o.awaitConfirm(ctx, time.Until(deadline))
		if err != nil {
			return nil, err
		}
		if len(waiting) > 0 {
			out, err := o.report(ctx, c)
			out.Pending = waiting
			if confirm {
				out.NextStep = "The re-test is running. Call campaign_finish again."
			} else {
				out.NextStep = "Submissions are still being evaluated. Call campaign_finish again, or pass stop=true to cancel them."
			}
			return out, err
		}
		if !autoPromoteTried {
			autoPromoteTried = true
			if s.tryPreFinishBestQuickPromote(ctx, o, a.WaitSeconds != nil, time.Until(deadline)) {
				continue
			}
		}
		if !autoSynthTried {
			autoSynthTried = true
			if s.tryPreFinishAutoSynthesize(ctx, o, a.WaitSeconds != nil, time.Until(deadline)) {
				continue
			}
		}
		target, err := s.confirmTarget(ctx, o)
		if err != nil {
			return nil, err
		}
		if target == nil || target.Confirmed != nil {
			closeReason := "finished"
			if subs, lerr := o.DB.ListSubmissions(ctx, o.ID, ""); lerr == nil && len(subs) == 0 {
				closeReason = "empty_no_submissions"
				_, _, _ = o.DB.RecordFriction(ctx, store.Friction{
					CampaignID: o.ID,
					Source:     store.FrictionEngine,
					Kind:       "wasted-effort",
					Signature:  "campaign:empty_no_submissions",
					Tool:       "campaign_finish",
					Text:       "Campaign closed with zero candidate submissions.",
				})
			}
			return s.close(ctx, o, closeReason)
		}
		if target.ID == tried {
			return nil, fmt.Errorf("the re-test of %s ended without a verdict%s; call campaign_finish again to repeat it", tried, o.lastConfirmReason(ctx))
		}
		tried = target.ID
		parentSHA := target.SourceHash
		if parentSHA == "" && target.SourcePath != "" {
			if tb, rerr := os.ReadFile(target.SourcePath); rerr == nil {
				parentSHA = hashContent(string(tb))
			}
		}
		sub, _, err := o.Submit(ctx, campaign.SubmitRequest{
			Path: target.SourcePath, Purpose: store.PurposeConfirm,
			ParentID: target.ID, ParentSHA: parentSHA,
			Family: target.Family, ExemptReason: "confirm_retest",
		})
		if err != nil {
			return nil, err
		}
		if sub, err = o.Wait(ctx, sub.ID, time.Until(deadline)); err != nil {
			return nil, err
		}
		if sub.State == store.SubmissionInfra || sub.State == store.SubmissionVoid {
			out, err := o.report(ctx, c)
			out.Conclusion = "The re-test could not run: " + sub.Reason
			out.NextStep = "Fix the environment and call campaign_finish again."
			return out, err
		}
	}
}

// awaitConfirm waits for open submissions. confirm says that the re-test is among them.
func (o *openCampaign) awaitConfirm(ctx context.Context, wait time.Duration) (confirm bool, waiting []string, err error) {
	if err := o.Pump(ctx); err != nil {
		return false, nil, err
	}
	subs, err := o.DB.ListSubmissions(ctx, o.ID, "")
	if err != nil {
		return false, nil, err
	}
	deadline := time.Now().Add(wait)
	for _, sub := range subs {
		if sub.Terminal() {
			continue
		}
		if sub, err = o.Wait(ctx, sub.ID, time.Until(deadline)); err != nil {
			return false, nil, err
		}
		if !sub.Terminal() {
			waiting = append(waiting, sub.ID)
			confirm = confirm || sub.Purpose == store.PurposeConfirm
		}
	}
	return confirm, waiting, nil
}

// lastConfirmReason tells why the newest re-test gave no verdict.
func (o *openCampaign) lastConfirmReason(ctx context.Context) string {
	subs, err := o.DB.ListSubmissions(ctx, o.ID, "")
	if err != nil {
		return ""
	}
	for _, sub := range slices.Backward(subs) {
		if sub.Purpose == store.PurposeConfirm {
			return fmt.Sprintf(" (%s %s: %s)", sub.ID, sub.State, clipMiddle(nonEmpty(sub.Reason, sub.ResultJSON), 600))
		}
	}
	return ""
}

func (s *CampaignService) confirmTarget(ctx context.Context, o *openCampaign) (*Candidate, error) {
	r, closeAll, err := s.run(ctx, o)
	if err != nil {
		return nil, err
	}
	defer closeAll()
	target, _ := r.arch.confirmTarget()
	return target, nil
}

func (s *CampaignService) close(ctx context.Context, o *openCampaign, reason string) (any, error) {
	settleCtx := context.WithoutCancel(ctx)
	o.observeAll(settleCtx) // an agent may never have read some results
	if subs, lerr := o.DB.ListSubmissions(settleCtx, o.ID, store.SubmissionDone); lerr == nil {
		for _, sub := range subs {
			s.settleSubmissionAttribution(settleCtx, o, sub)
		}
	}
	_, _ = o.DB.CloseStaleSchedulerJobs(settleCtx, o.ID, "campaign closed: "+reason)
	rep, err := o.rawReport(settleCtx, store.Campaign{State: "closed", CloseReason: &reason})
	if err != nil {
		return nil, err
	}
	claimGateOK, claimExtras, err := s.recordCloseReviews(settleCtx, o, rep, reason)
	if err != nil {
		return nil, err
	}
	if err := o.applyClaimReview(settleCtx, &rep, true); err != nil {
		return nil, err
	}
	if rep.Champion != nil && rep.Champion.Verdict == "CONFIRMED" && !claimGateOK {
		rep.Champion.Verdict = "NOT_SUPPORTED"
		rep.Conclusion = fmt.Sprintf("%s passed its re-test, but the closing review did not confirm the claim.", rep.Champion.Champion)
	}
	var champion *string
	if rep.Champion != nil && rep.Champion.Verdict == "CONFIRMED" {
		champion = &rep.Champion.Champion
	}
	// Freeze closing wall time before writing report.json so the sealed report matches
	// the persisted closed_at timestamp and every subsequent Finish()/report() read.
	closedAt := time.Now().UTC().Format(time.RFC3339Nano)
	if startTime, perr := time.Parse(time.RFC3339Nano, o.contract.StartedAt); perr == nil {
		if endTime, eerr := time.Parse(time.RFC3339Nano, closedAt); eerr == nil {
			rep.Budget.WallSecondsUsed = max(int64(0), endTime.Sub(startTime).Milliseconds()/1000)
			if rep.Budget.MaxWallSeconds != nil && rep.Budget.WallSecondsUsed >= *rep.Budget.MaxWallSeconds {
				rep.Budget.Exhausted = true
			}
		}
	}
	b, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		return nil, err
	}
	repPath := filepath.Join(o.Dir, "report.json")
	if err := os.WriteFile(repPath, append(b, '\n'), 0o644); err != nil {
		return nil, err
	}
	sealExtras := []string{repPath}
	if _, serr := os.Stat(filepath.Join(o.Dir, "workloads.json")); serr == nil {
		sealExtras = append(sealExtras, filepath.Join(o.Dir, "workloads.json"))
	}
	sealExtras = append(sealExtras, claimExtras...)
	if matches, _ := filepath.Glob(filepath.Join(o.Dir, "eval", "*", "paired.json")); len(matches) > 0 {
		sealExtras = append(sealExtras, matches...)
	}
	// Seal closing report and evidence BEFORE marking campaign closed or staging Dream,
	// so any seal error leaves campaigns.state='active' and champion_node_id=NULL.
	if err := o.SealFiles(settleCtx, sealExtras...); err != nil {
		return nil, fmt.Errorf("seal closing report: %w", err)
	}
	if err := o.DB.UpdateCampaignProgress(settleCtx, o.ID, champion, 0, "closed", &reason, closedAt); err != nil {
		return nil, err
	}
	if frozenBudget, berr := o.budget(settleCtx); berr != nil {
		return nil, berr
	} else {
		rep.Budget = frozenBudget
	}
	s.learnFromClosed(settleCtx, o, champion != nil)
	_ = os.RemoveAll(filepath.Join(o.Dir, "eval", "shared-caches"))
	return rep, nil
}

func filterVisibleExperienceRefs(rendered string, refs []string) []string {
	if len(refs) == 0 {
		return nil
	}
	out := make([]string, 0, len(refs))
	for _, ref := range refs {
		if strings.HasPrefix(ref, "exp:") {
			id := strings.TrimPrefix(ref, "exp:")
			if id == "" || !strings.Contains(rendered, "[EXPERIENCE "+id+"]") {
				continue
			}
			idx := strings.Index(rendered, "[EXPERIENCE "+id+"]")
			rest := rendered[idx:]
			if strings.Contains(rest, "...[") {
				nl := strings.IndexByte(rest, '\n')
				clip := strings.Index(rest, "...[")
				if nl < 0 || clip < nl {
					continue
				}
			}
		}
		out = append(out, ref)
	}
	return out
}

func frozenConfirmExpectations(o *openCampaign) (expectedCases []int, weights map[int]float64, plannedPairs int) {
	var spec CampaignSpec
	if o != nil && strings.TrimSpace(o.contract.ConfigJSON) != "" {
		_ = json.Unmarshal([]byte(o.contract.ConfigJSON), &spec)
	}
	opt := spec.Optimize
	if o != nil {
		if len(opt.Cases) == 0 {
			opt.Cases = o.spec.Optimize.Cases
		}
		if len(opt.CaseWeights) == 0 {
			opt.CaseWeights = o.spec.Optimize.CaseWeights
		}
		if opt.PairedProcs <= 0 {
			opt.PairedProcs = o.spec.Optimize.PairedProcs
		}
	}
	seen := make(map[int]bool, len(opt.Cases))
	for _, cid := range opt.Cases {
		if !seen[cid] {
			seen[cid] = true
			expectedCases = append(expectedCases, cid)
		}
	}
	if len(expectedCases) == 0 && o != nil && o.Dir != "" {
		if wb, err := os.ReadFile(filepath.Join(o.Dir, "workloads.json")); err == nil {
			var wl adapter.WorkloadReport
			if json.Unmarshal(wb, &wl) == nil {
				for _, wc := range wl.Cases {
					if !seen[wc.Case] {
						seen[wc.Case] = true
						expectedCases = append(expectedCases, wc.Case)
					}
				}
			}
		}
	}
	slices.Sort(expectedCases)
	weights = opt.CaseWeights
	return expectedCases, weights, confirmPairs(opt.PairedProcs)
}

// checkConfirmEvidence compares the raw samples of a champion with what its re-test was decided on, and judges
// them again. It returns the pairs per case. A *funnel.RetestMismatch refutes the claim.
func checkConfirmEvidence(champ *ConfirmOutcome, baselineSHA, pairedPath string, plannedPairs int) (int, error) {
	ev := champ.Evidence
	if ev == nil {
		return 0, &funnel.RetestMismatch{Reason: "the re-test recorded no evidence digest"}
	}
	raw, err := os.ReadFile(pairedPath)
	if err != nil {
		return 0, &funnel.RetestMismatch{Reason: err.Error()}
	}
	switch {
	case ev.ControlSHA256 != baselineSHA:
		return 0, &funnel.RetestMismatch{Reason: fmt.Sprintf("the re-test measured baseline %.12s, not %.12s", ev.ControlSHA256, baselineSHA)}
	case ev.CandidateSHA256 != champ.SourceSHA:
		return 0, &funnel.RetestMismatch{Reason: fmt.Sprintf("the re-test measured source %.12s, not the champion's %.12s", ev.CandidateSHA256, champ.SourceSHA)}
	case ev.PlannedPairs < plannedPairs:
		return 0, &funnel.RetestMismatch{Reason: fmt.Sprintf("the re-test planned %d pairs, the campaign requires %d", ev.PlannedPairs, plannedPairs)}
	}
	vc, err := verify.NewClient("")
	if err != nil {
		return 0, err
	}
	defer vc.Close()
	return ev.Verify(vc, raw)
}

func buildClaimArtifactsWithPlan(pairedPath, outDir string, expectedCases []int, weights map[int]float64, minReplicates int) (refPath, subPath string, proto store.Protocol, cells []store.ProtocolCell, err error) {
	if minReplicates < 3 {
		minReplicates = 3
	}
	raw, err := os.ReadFile(pairedPath)
	if err != nil {
		return "", "", store.Protocol{}, nil, err
	}
	var doc struct {
		Rows []struct {
			Case    int         `json:"case"`
			PairsUs [][]float64 `json:"pairs_us"`
		} `json:"rows"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		return "", "", store.Protocol{}, nil, err
	}
	if len(doc.Rows) == 0 {
		return "", "", store.Protocol{}, nil, errors.New("paired.json has no rows")
	}
	expectedSet := make(map[int]bool, len(expectedCases))
	for _, cid := range expectedCases {
		expectedSet[cid] = true
	}
	refArt := campaign.ArtifactMeasurement{Cells: map[string][]float64{}}
	subArt := campaign.ArtifactMeasurement{Cells: map[string][]float64{}}
	seenCases := make(map[int]bool, len(doc.Rows))
	caseOrder := make([]int, 0, len(doc.Rows))
	for _, row := range doc.Rows {
		if seenCases[row.Case] {
			return "", "", store.Protocol{}, nil, fmt.Errorf("paired.json contains duplicate case %d", row.Case)
		}
		seenCases[row.Case] = true
		if len(expectedSet) > 0 && !expectedSet[row.Case] {
			return "", "", store.Protocol{}, nil, fmt.Errorf("paired.json contains unexpected case %d", row.Case)
		}
		if len(row.PairsUs) == 0 {
			return "", "", store.Protocol{}, nil, fmt.Errorf("paired.json case %d has no pairs_us samples", row.Case)
		}
		refs := make([]float64, 0, len(row.PairsUs))
		subs := make([]float64, 0, len(row.PairsUs))
		for i, pair := range row.PairsUs {
			if len(pair) != 2 {
				return "", "", store.Protocol{}, nil, fmt.Errorf("paired.json case %d pair %d must have exactly 2 values", row.Case, i)
			}
			if math.IsNaN(pair[0]) || math.IsInf(pair[0], 0) || pair[0] <= 0 ||
				math.IsNaN(pair[1]) || math.IsInf(pair[1], 0) || pair[1] <= 0 {
				return "", "", store.Protocol{}, nil, fmt.Errorf("paired.json case %d pair %d contains invalid latency %v", row.Case, i, pair)
			}
			refs = append(refs, pair[0])
			subs = append(subs, pair[1])
		}
		if len(refs) < minReplicates {
			return "", "", store.Protocol{}, nil, fmt.Errorf("paired.json case %d has %d replicates (< required %d)", row.Case, len(refs), minReplicates)
		}
		key := strconv.Itoa(row.Case)
		refArt.Cells[key] = refs
		subArt.Cells[key] = subs
		caseOrder = append(caseOrder, row.Case)
	}
	if len(expectedCases) > 0 {
		for _, cid := range expectedCases {
			if !seenCases[cid] {
				return "", "", store.Protocol{}, nil, fmt.Errorf("paired.json missing required case %d", cid)
			}
		}
		caseOrder = expectedCases
	} else {
		slices.Sort(caseOrder)
	}
	for _, cid := range caseOrder {
		w := funnel.CaseWeight(weights, cid)
		cells = append(cells, store.ProtocolCell{CellIndex: cid, Label: fmt.Sprintf("case-%d", cid), Weight: w})
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return "", "", store.Protocol{}, nil, err
	}
	refPath = filepath.Join(outDir, "claim_reference.json")
	subPath = filepath.Join(outDir, "claim_subject.json")
	rb, err := json.MarshalIndent(refArt, "", "  ")
	if err != nil {
		return "", "", store.Protocol{}, nil, err
	}
	sb, err := json.MarshalIndent(subArt, "", "  ")
	if err != nil {
		return "", "", store.Protocol{}, nil, err
	}
	if err := proc.WriteFileAtomic(refPath, append(rb, '\n'), 0o644); err != nil {
		return "", "", store.Protocol{}, nil, err
	}
	if err := proc.WriteFileAtomic(subPath, append(sb, '\n'), 0o644); err != nil {
		return "", "", store.Protocol{}, nil, err
	}
	proto = store.Protocol{
		Direction:     "minimize",
		MinReplicates: minReplicates,
		MinWinPct:     0.01,
		NoiseFloorPct: 0.0,
	}
	return refPath, subPath, proto, cells, nil
}

func (s *CampaignService) recordCloseReviews(ctx context.Context, o *openCampaign, rep CampaignReport, closeReason string) (bool, []string, error) {
	if o == nil || o.DB == nil {
		return false, nil, errors.New("cannot record close reviews: ledger database is nil")
	}
	remBudget := 0
	if rep.Budget.MaxSubmissions != nil {
		remBudget = int(max(0, *rep.Budget.MaxSubmissions-rep.Budget.SubmissionsUsed))
	}
	termClass := "Plateau"
	switch {
	case strings.HasPrefix(closeReason, "abandoned") || closeReason == "empty_no_submissions":
		termClass = string(campaign.CloseMaxRounds)
	case rep.Champion != nil && rep.Champion.Verdict == "CONFIRMED":
		termClass = string(campaign.CloseTargetMet)
	case rep.Budget.Exhausted || (rep.Budget.MaxSubmissions != nil && remBudget == 0):
		termClass = "BudgetExhausted"
	}
	if _, err := campaign.ReviewStop(ctx, o.DB, campaign.StopReviewRequest{
		CampaignID:       o.ID,
		TargetID:         o.ID,
		TerminationClass: termClass,
		BudgetRemaining:  remBudget,
	}); err != nil {
		recordEngineRSIFailure(ctx, o.DB, o.ID, "review:stop_failed", err)
		return false, nil, fmt.Errorf("record stop review: %w", err)
	}
	if rep.Champion == nil || rep.Champion.Verdict != "CONFIRMED" {
		return true, nil, nil
	}
	insertReject := func(finding, tracedTo string) error {
		fb, _ := json.Marshal([]campaign.Finding{{Severity: "CRITICAL", Finding: finding, TracedTo: tracedTo}})
		if _, err := o.DB.InsertReview(ctx, store.Review{
			CampaignID:   o.ID,
			Kind:         "claim",
			Reviewer:     store.ReviewerCloseGate,
			TargetID:     rep.Champion.Champion,
			Verdict:      "NOT_SUPPORTED",
			Passed:       false,
			FindingsJSON: string(fb),
		}); err != nil {
			recordEngineRSIFailure(ctx, o.DB, o.ID, "review:claim_insert_failed", err)
			return fmt.Errorf("persist close-gate rejection: %w", err)
		}
		return nil
	}
	if sealErr := o.VerifySealed(ctx); sealErr != nil {
		if err := insertReject("seal check failed: "+sealErr.Error(), "close_claim_gate"); err != nil {
			return false, nil, err
		}
		return false, nil, nil
	}
	confirmDir := filepath.Join(o.Dir, "eval", "confirm-"+rep.Champion.Champion)
	pairedPath := filepath.Join(confirmDir, "paired.json")
	expectedCases, weights, plannedPairs := frozenConfirmExpectations(o)
	minReplicates, everr := checkConfirmEvidence(rep.Champion, o.contract.BaselineSHA256, pairedPath, plannedPairs)
	if bad := (*funnel.RetestMismatch)(nil); errors.As(everr, &bad) {
		return false, nil, insertReject("the raw samples do not support the re-test: "+bad.Reason, pairedPath)
	} else if everr != nil {
		return false, nil, fmt.Errorf("check the re-test evidence: %w", everr)
	}
	refArtPath, subArtPath, proto, cells, berr := buildClaimArtifactsWithPlan(pairedPath, confirmDir, expectedCases, weights, minReplicates)
	if berr != nil {
		if err := insertReject("confirm raw artifact missing or invalid: "+berr.Error(), pairedPath); err != nil {
			return false, nil, err
		}
		return false, nil, nil
	}
	extraFiles := []string{refArtPath, subArtPath}
	if err := o.SealFiles(ctx, append([]string{pairedPath}, extraFiles...)...); err != nil {
		if ierr := insertReject("seal claim artifacts failed: "+err.Error(), "close_claim_gate"); ierr != nil {
			return false, nil, ierr
		}
		return false, nil, nil
	}
	res, err := campaign.ReviewClaim(ctx, o.DB, campaign.ClaimReviewRequest{
		CampaignID:        o.ID,
		Reviewer:          store.ReviewerCloseGate,
		TargetID:          rep.Champion.Champion,
		Claim:             rep.Conclusion,
		ClaimedDeltaPct:   rep.Champion.GainPct,
		ClaimTolerancePct: 0.5,
		SubjectArtifact:   subArtPath,
		ReferenceArtifact: refArtPath,
		SealRoot:          "/",
		Protocol:          proto,
		Cells:             cells,
		UseMedian:         true,
		ObjectiveMode:     objectiveName(cmp.Or(strings.TrimSpace(o.spec.Optimize.ObjectiveMode), "geomean")), // as in campaignRunConfig
	})
	if err != nil {
		recordEngineRSIFailure(ctx, o.DB, o.ID, "review:claim_failed", err)
		return false, extraFiles, fmt.Errorf("record claim review: %w", err)
	}
	if res.ReviewID <= 0 || !res.Passed || res.Verdict != "CONFIRMED" {
		return false, extraFiles, nil
	}
	return true, extraFiles, nil
}

// rawReport builds the campaign result from the ledger without applying close-gate claim withdrawal.
func (o *openCampaign) rawReport(ctx context.Context, c store.Campaign) (CampaignReport, error) {
	out := CampaignReport{Campaign: o.ID, State: c.State, Counts: make(map[string]int), Conclusion: "No verified improvement over the baseline."}
	var err error
	if out.Budget, err = o.budget(ctx); err != nil {
		return out, err
	}
	subs, err := o.DB.ListSubmissions(ctx, o.ID, "")
	if err != nil {
		return out, err
	}
	out.Efficiency = ComputeCampaignEfficiency(o.Dir, subs)
	if out.KBHoldoutSameTask = o.spec.Optimize.KBHoldoutSameTask; !out.KBHoldoutSameTask {
		if kbs, kerr := kb.Load(kb.DiscoverDir(o.spec.KBDir)); kerr == nil {
			out.SameTaskKBCards = kbs.SameTaskCards(kb.TaskName(o.spec.Optimize.ControlPath))
		}
	}
	for _, sub := range subs {
		verdict := resultVerdict(sub)
		if sub.State != store.SubmissionDone || verdict == "" {
			verdict = sub.State
		}
		out.Counts[sub.Purpose+" "+verdict]++
	}
	out.LastConfirm, err = latestCompletedConfirm(subs)
	if err != nil {
		return out, err
	}
	if conf := out.LastConfirm; conf != nil && conf.Champion != "" && conf.Verdict == "CONFIRMED" {
		champion := *conf
		out.Champion = &champion
	}
	switch {
	case out.Champion != nil:
		ratio, ok := memory.SpeedupFromReductionPct(out.Champion.GainPct)
		if ok {
			out.Conclusion = fmt.Sprintf("%s takes %.2f%% less time than the baseline (%.2fx) in a fresh re-test; the search measured %.2f%%.",
				out.Champion.Champion, out.Champion.GainPct, ratio, out.Champion.InLoopPct)
		} else {
			out.Conclusion = fmt.Sprintf("%s takes %.2f%% less time than the baseline in a fresh re-test; the search measured %.2f%%.",
				out.Champion.Champion, out.Champion.GainPct, out.Champion.InLoopPct)
		}
		if drift := datarsi.SpeedupOverstatementPct(out.Champion.InLoopPct, out.Champion.GainPct); drift >= 10 {
			out.Conclusion += fmt.Sprintf(" The search overstated the speedup by %.0f%%; quote the re-test.", drift)
		}
	case c.State == "active":
		out.Conclusion = "Not re-tested yet."
	case c.CloseReason != nil && strings.HasPrefix(*c.CloseReason, "abandoned"):
		out.Conclusion = "Abandoned: no candidate was re-tested."
	}
	return out, nil
}

// report builds the result of the campaign from the ledger alone.
func (o *openCampaign) report(ctx context.Context, c store.Campaign) (CampaignReport, error) {
	out, err := o.rawReport(ctx, c)
	if err != nil {
		return out, err
	}
	if err := o.applyClaimReview(ctx, &out, c.State == "closed"); err != nil {
		return out, err
	}
	if c.State == "closed" && out.Champion != nil && out.Champion.Verdict == "CONFIRMED" && (c.ChampionNodeID == nil || *c.ChampionNodeID != out.Champion.Champion) {
		out.Champion.Verdict = "NOT_SUPPORTED"
		out.Conclusion = "The stored champion does not match the reviewed re-test."
	}
	return out, nil
}

// applyClaimReview withdraws a confirmed champion whose claim the close gate did not positively
// confirm (when requirePositive is true) or explicitly rejected from the raw samples.
// LastConfirm keeps the original outcome of the re-test.
func (o *openCampaign) applyClaimReview(ctx context.Context, rep *CampaignReport, requirePositive bool) error {
	if rep.Champion == nil || rep.Champion.Verdict != "CONFIRMED" {
		return nil
	}
	latest, err := o.DB.LatestCloseGateClaim(ctx, o.ID, "")
	if err != nil {
		return err
	}
	if latest == nil || latest.TargetID != rep.Champion.Champion {
		if requirePositive {
			rep.Champion.Verdict = "NOT_SUPPORTED"
			rep.Conclusion = fmt.Sprintf("%s passed its re-test, but no matching closing review record was persisted.", rep.Champion.Champion)
		}
		return nil
	}
	if latest.Confirms(rep.Champion.Champion) {
		return nil
	}
	var findings []campaign.Finding
	_ = json.Unmarshal([]byte(latest.FindingsJSON), &findings)
	why := "see review list"
	if len(findings) > 0 {
		why = findings[0].Finding
	}
	if latest.Verdict != "" && latest.Verdict != "CONFIRMED" {
		rep.Champion.Verdict = latest.Verdict
	} else {
		rep.Champion.Verdict = "NOT_SUPPORTED"
	}
	rep.Conclusion = fmt.Sprintf("%s passed its re-test, but the closing review does not support the claim: %s", rep.Champion.Champion, why)
	return nil
}
