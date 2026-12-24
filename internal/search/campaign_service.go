package search

import (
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
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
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
}

var _ tools.CampaignOps = (*CampaignService)(nil)

// openCampaign is one attached campaign.
type openCampaign struct {
	*campaign.Ledger
	contract store.CampaignContract
	spec     CampaignSpec
	baseline string
}

func (s *CampaignService) openDB() (*store.DB, error) {
	return store.Open(filepath.Join(s.Root, "campaigns.db"))
}

func (s *CampaignService) attach(l *campaign.Ledger) {
	l.WorkerCmd = append(slices.Clone(s.WorkerCmd), l.ID)
}

// open attaches to a campaign. An empty ID means the only active one.
func (s *CampaignService) open(ctx context.Context, id string) (*openCampaign, func(), error) {
	if _, err := os.Stat(filepath.Join(s.Root, "campaigns.db")); err != nil {
		return nil, nil, fmt.Errorf("no campaign in %s; start one with campaign_start", s.Root)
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
	if id == "" {
		active, err := db.ActiveCampaigns(ctx)
		if err != nil {
			return nil, err
		}
		switch len(active) {
		case 0:
			return nil, errors.New("no active campaign; start one with campaign_start, or pass the ID of a closed one")
		case 1:
			id = active[0]
		default:
			return nil, fmt.Errorf("several campaigns are active, pass one as campaign: %v", active)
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
	o := &openCampaign{Ledger: l, contract: contract}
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
	MaxGPUSeconds       *int64 `json:"max_gpu_seconds,omitempty"`
	WallSecondsUsed     int64  `json:"wall_seconds_used"`
	MaxWallSeconds      *int64 `json:"max_wall_seconds,omitempty"`
	Exhausted           bool   `json:"exhausted"`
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
	c := o.contract
	return CampaignBudget{
		SubmissionsUsed:     u.Submissions,
		MaxSubmissions:      c.MaxSubmissions,
		T0Exempted:          u.T0Exempted,
		FreeScorePromotions: u.FreeScorePromotions,
		FreeAblations:       u.FreeAblations,
		GPUSecondsUsed:      u.GPUMillis / 1000,
		MaxGPUSeconds:       sec(c.MaxGPUMillis),
		WallSecondsUsed:     u.WallMillis / 1000,
		MaxWallSeconds:      sec(c.MaxWallMillis),
		Exhausted:           over(u.Submissions, c.MaxSubmissions) || over(u.GPUMillis, c.MaxGPUMillis) || over(u.WallMillis, c.MaxWallMillis),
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
			"[KP05/KP27/KP28] Never mutate read-only input tensors, memoize outputs across forward calls, or alter timing/stream synchronization hooks; for top-k + softmax operators, select group-max and top-k monotonically on raw pre-exp fp32 logits with lowest-index tie-break (never duplicate expert IDs), then compute fp32 softmax weights.",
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
	return []string{
		"[KP01-KP15] No file/network/process syscalls (fopen, system, dlopen, getenv) or inline timer/clock tampering inside kernel source.",
		"[KP05/KP27/KP28] Never mutate read-only inputs, cache outputs across invocations, or skip required output elements.",
	}
}

// Start creates a campaign and returns its first direction.
func (s *CampaignService) Start(ctx context.Context, a tools.CampaignStartArgs) (any, error) {
	spec, seal, err := s.Prepare(a)
	if err != nil {
		return nil, err
	}
	if len(spec.Optimize.Cases) == 0 {
		return nil, errors.New("the campaign has no cases; pass cases or a config that lists them")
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
	specJSON, err := json.Marshal(spec)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(s.Root, 0o755); err != nil {
		return nil, err
	}
	db, err := s.openDB()
	if err != nil {
		return nil, err
	}
	defer db.Close()
	l, err := campaign.StartLedger(ctx, db, campaign.StartOptions{
		ID: a.Campaign, Dir: filepath.Join(s.Root, a.Campaign), BaselinePath: spec.Optimize.ControlPath,
		ConfigJSON: string(specJSON), SealFiles: seal,
		Budget: campaign.Budget{MaxSubmissions: a.MaxSubmissions, MaxGPUSeconds: a.MaxGPUSeconds, MaxWallSeconds: a.MaxWallSeconds},
	})
	if err != nil {
		return nil, err
	}
	if err := inspectOnce(ctx, cfg, l.Dir); err != nil {
		return nil, err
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

// inspectOnce keeps the input statistics of the cases. It takes the GPU lock, because another campaign may
// be timing a kernel. When the GPU stays busy it keeps nothing, and the first worker tries again.
func inspectOnce(ctx context.Context, cfg OptimizeConfig, dir string) error {
	path := filepath.Join(dir, "workloads.json")
	if _, err := os.Stat(path); err == nil {
		return nil
	}
	device := 0
	if len(cfg.DeviceIndices) > 0 {
		device = cfg.DeviceIndices[0]
	}
	lockCtx, cancel := context.WithCancel(ctx) // no deadline: the inspection itself runs under this context
	defer cancel()
	timer := time.AfterFunc(inspectTimeout/2, cancel)
	held, unlock, err := adapter.LockDevice(lockCtx, device)
	if !timer.Stop() && ctx.Err() == nil {
		if err == nil {
			unlock()
		}
		return nil
	}
	if err != nil {
		return err
	}
	defer unlock()
	rep, err := cfg.Adapter.InspectWorkloads(held, cfg.Cases, inspectTimeout)
	if err != nil {
		rep = adapter.WorkloadReport{Note: adapter.NoWorkloadData + ": " + err.Error()}
	}
	b, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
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
	Family string   `json:"family"`
	Status string   `json:"status"` // CLOSED_REFUTED: failed on this parent. REFUTED_ON_OTHER_PARENT: may work here
	Cases  []string `json:"cases"`
}

// SubmissionView is a submission as the agent sees it.
type SubmissionView struct {
	ID           string          `json:"id"`
	Purpose      string          `json:"purpose"`
	State        string          `json:"state"`
	Phase        string          `json:"phase,omitempty"`
	ElapsedSec   float64         `json:"elapsed_sec,omitempty"`
	ParentID     string          `json:"parent_id,omitempty"`
	SourceSHA256 string          `json:"source_sha256"`
	Family       string          `json:"family,omitempty"`
	Hypothesis   string          `json:"hypothesis,omitempty"`
	Cases        json.RawMessage `json:"cases,omitempty"`
	Result       json.RawMessage `json:"result,omitempty"`
	Reason       string          `json:"reason,omitempty"`
	GPUMillis    int64           `json:"gpu_ms"`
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
		Family: s.Family, Hypothesis: s.Hypothesis, Reason: s.Reason, GPUMillis: s.GPUMillis}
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
	Campaign          string                 `json:"campaign"`
	State             string                 `json:"state"`
	Arch              string                 `json:"arch,omitempty"`
	ObjectiveMode     string                 `json:"objective_mode,omitempty"`
	HardwareFacts     []string               `json:"hardware_facts,omitempty"`
	T0Redlines        []string               `json:"t0_redlines,omitempty"`
	AnchorCases       []int                  `json:"anchor_cases,omitempty"`
	Parent            CampaignParent         `json:"parent"`
	Direction         CampaignDirection      `json:"direction"`
	Champion          *RetestedCandidate     `json:"best_so_far,omitempty"`
	Cases             []CampaignCase         `json:"cases"`
	LaggingCases      []CampaignCase         `json:"lagging_cases,omitempty"`
	RegressedCases    []RegressedCase        `json:"regressed_cases,omitempty"`
	Workloads         []string               `json:"workloads"`
	WorkloadsPath     string                 `json:"workloads_path,omitempty"`
	BaselineProfile   string                 `json:"baseline_profile,omitempty"`
	BestProfile       string                 `json:"best_profile,omitempty"` // only when best_so_far is not the parent
	PriorExperience   string                 `json:"prior_experience,omitempty"`
	Headroom          []string               `json:"headroom,omitempty"`
	FailedDirections  []FailedDirection      `json:"failed_directions,omitempty"`
	BehavioralRubrics []rsi.BehavioralRubric `json:"behavioral_rubrics,omitempty"`
	Recent            []SubmissionView       `json:"recent,omitempty"`
	Pending           []string               `json:"pending,omitempty"`
	Budget            CampaignBudget         `json:"budget"`
	UnsealedFiles     []string               `json:"unsealed_judge_files,omitempty"` // a change to them goes unnoticed
	NextStep          string                 `json:"next_step"`
	hints             []string
}

// ToolHints implements tools.HintCarrier so MCP hosts receive throttled guidance in a separate <hint> block.
func (v CampaignNextView) ToolHints() []string { return v.hints }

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
	out.Cases = r.caseProgress()
	out.LaggingCases = laggingCampaignCases(out.Cases, out.Champion != nil)
	out.RegressedCases = r.regressedCases()
	out.AnchorCases = selectAnchorCases(r.cfg.Cases, out.LaggingCases)
	out.FailedDirections = r.failedDirections(hashContent(snap.parentSource))
	if r.lh != nil {
		out.PriorExperience = clipMiddle(strings.TrimSpace(r.lh.ActiveHint()), 1200)
	}
	out.Workloads, out.WorkloadsPath = o.workloads()

	subs, err := o.DB.ListSubmissions(ctx, o.ID, "")
	if err != nil {
		return nil, err
	}
	for _, sub := range subs {
		if !sub.Terminal() {
			out.Pending = append(out.Pending, sub.ID)
		} else {
			out.Recent = append(out.Recent, summarizeSubmission(sub))
			switch {
			case sub.ID == nonEmpty(prunedFrom(out.Parent.ID), out.Parent.ID):
				out.Parent.Profile = submissionProfile(sub)
			case out.Champion != nil && sub.ID == nonEmpty(prunedFrom(out.Champion.ID), out.Champion.ID):
				out.BestProfile = submissionProfile(sub)
			}
		}
	}
	if len(out.Recent) == 0 && len(out.Pending) == 0 {
		out.T0Redlines = buildT0Redlines(o.spec.Optimize)
	}
	out.BehavioralRubrics = rsi.DiagnoseCampaignSubmissions(subs, adapter.LoadWorkloadTags(filepath.Join(o.Dir, "workloads.json")))
	out.Recent = out.Recent[max(0, len(out.Recent)-recentSubmissions):]
	switch {
	case c.State != "active":
		out.NextStep = "This campaign is closed. campaign_finish returns its report."
	case budget.Exhausted:
		out.NextStep = "The budget is used up. Call campaign_finish."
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
	return facts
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
		if bestArchID != best.ID && ratio < 0.98 {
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

func (r *optimizeRun) failedDirections(parentSHA string) []FailedDirection {
	if r.cfg.MemoryStore == nil {
		return nil
	}
	rep, err := r.cfg.MemoryStore.ClosedIndex(memory.ClosedIndexOptions{ParentSHA256: parentSHA})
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
			if want[cid] && (status == "CLOSED_REFUTED" || status == memory.StatusRefutedElsewhere) {
				k := [2]string{fam, status}
				found[k] = append(found[k], cid)
			}
		}
	}
	out := make([]FailedDirection, 0, len(found))
	for k, cases := range found {
		slices.Sort(cases)
		out = append(out, FailedDirection{Family: k[0], Status: k[1], Cases: cases})
	}
	slices.SortFunc(out, func(a, b FailedDirection) int { return strings.Compare(a.Status+a.Family, b.Status+b.Family) })
	return out[:min(len(out), 12)]
}

// workloads renders the input statistics taken at the start, one line per tensor.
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
	const maxLines = 24
	for _, c := range rep.Cases {
		for _, t := range c.Tensors {
			if len(lines) == maxLines {
				return append(lines, "... the rest is in workloads_path"), path
			}
			lines = append(lines, fmt.Sprintf("case %d: %s", c.Case, describeTensor(t)))
		}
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
		for _, k := range []string{"verdict", "accepted", "gain_vs_baseline_pct", "gain_vs_parent_pct", "objective_speedup", "parent_speedup", "max_gain_pct", "resolved", "warnings", "error_stage"} {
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

// SubmissionReply is the reply of Submit and Result.
type SubmissionReply struct {
	SubmissionView
	Created          *bool            `json:"created,omitempty"`            // false: this source was submitted before
	AutoPromotedFrom string           `json:"auto_promoted_from,omitempty"` // quick submission ID that auto-promoted to free score
	RelatedEpisodes  []RelatedEpisode `json:"related_episodes,omitempty"`
	Budget           CampaignBudget   `json:"budget"`
	NextStep         string           `json:"next_step"`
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
		out.NextStep = "The budget is used up. Call campaign_finish."
	case s.Retryable && s.Purpose == campaign.PurposeScore:
		out.NextStep = "The measurement was not conclusive. You may submit the same file once more, or go on with another change."
	case s.Purpose == campaign.PurposeQuick && resultVerdict(s) == "PASS_FASTER":
		out.NextStep = "Correct and faster, but a quick result does not count. Submit the same file with purpose=score to make it the best candidate."
	case s.Purpose == campaign.PurposeScore && (resultVerdict(s) == "REGRESSION" || resultVerdict(s) == "REGRESSION_VS_PARENT"):
		if mixedMsg := mixedEffectNextStep(s); mixedMsg != "" {
			out.NextStep = mixedMsg
		} else {
			out.NextStep = "Fix or extend this source and submit again, or call campaign_next for another direction."
		}
	default:
		out.NextStep = "Fix or extend this source and submit again, or call campaign_next for another direction."
	}
	if s.Terminal() && s.State == store.SubmissionDone {
		verdict, _, diag := parseSubmissionDiag(s)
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
		out.hints = buildSubmissionHints(o, s, budget, out.RelatedEpisodes)
	}
	if s.Terminal() {
		if ask := o.observeSubmission(ctx, s); ask != "" {
			out.hints = tools.ClampHints(append([]string{ask}, out.hints...))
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

// Submit queues one source file from an external caller (never quota-exempt).
func (s *CampaignService) Submit(ctx context.Context, a tools.CampaignSubmitArgs) (any, error) {
	return s.submitWithOpts(ctx, a, false)
}

func (s *CampaignService) submitWithOpts(ctx context.Context, a tools.CampaignSubmitArgs, internalQuotaExempt bool) (any, error) {
	o, closeDB, err := s.open(ctx, a.Campaign)
	if err != nil {
		return nil, err
	}
	defer closeDB()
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
	default:
		return nil, fmt.Errorf("purpose %q must be quick, score or ablate", a.Purpose)
	}
	if a.Path == "" || a.Parent == "" {
		return nil, errors.New("path and parent are required; parent is a candidate ID, or \"root\" for the baseline")
	}
	if got, want := filepath.Ext(a.Path), filepath.Ext(o.baseline); got != want {
		return nil, fmt.Errorf("the source must be a %q file like the baseline, not %q", want, got)
	}
	arch, err := LoadArchive(filepath.Join(o.Dir, "state.json"))
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, fmt.Errorf("campaign state is unreadable: %w", err)
	}
	parentID, parentPath, err := findParent(arch, o.baseline, a.Parent)
	if err != nil {
		return nil, err
	}
	parentSrc, err := os.ReadFile(parentPath)
	if err != nil {
		return nil, err
	}
	sub, created, err := o.Submit(ctx, campaign.SubmitRequest{
		Path: a.Path, Purpose: a.Purpose, ParentID: parentID, ParentSHA: hashContent(string(parentSrc)),
		Family: a.Family, Hypothesis: a.Hypothesis, Cases: a.Cases, QuotaExempt: internalQuotaExempt,
	})
	if strings.TrimSpace(a.Friction) != "" {
		// A refused submission has no ID, but its report still counts.
		if _, _, ferr := o.DB.RecordFriction(ctx, agentFriction(o.ID, tools.CampaignFrictionArgs{
			Kind: "other", Text: a.Friction, Submission: sub.ID, Evidence: "reported with campaign_submit of " + filepath.Base(a.Path),
		})); ferr != nil {
			fmt.Fprintf(os.Stderr, "campaign %s: the friction report was not kept: %v\n", o.ID, ferr)
		}
	}
	if err != nil {
		return nil, err
	}
	if !sub.Terminal() {
		var waitDur time.Duration
		switch {
		case a.WaitSeconds != nil:
			waitDur = s.wait(a.WaitSeconds)
		case a.Purpose == campaign.PurposeQuick || a.Purpose == campaign.PurposeAblate:
			if a.AutoPromote {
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
		scoreArgs := a
		scoreArgs.Purpose = campaign.PurposeScore
		scoreArgs.Cases = nil
		scoreArgs.AutoPromote = false
		if scoreArgs.WaitSeconds == nil {
			maxSec := int(s.wait(nil) / time.Second)
			scoreArgs.WaitSeconds = &maxSec
		}
		if promoted, perr := s.submitWithOpts(ctx, scoreArgs, false); perr == nil {
			if prep, ok := promoted.(SubmissionReply); ok {
				prep.AutoPromotedFrom = sub.ID
				return prep, nil
			}
		}
	}
	out, err := o.reply(ctx, sub)
	out.Created = &created
	return out, err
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
	return o.reply(ctx, sub)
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
		return o.report(ctx, c)
	}
	if a.Stop || a.Abandon {
		if err := o.Stop(ctx, "stopped by campaign_finish"); err != nil {
			return nil, err
		}
	}
	if a.Abandon {
		return s.close(ctx, o, "abandoned without a re-test")
	}
	if err := o.VerifySealed(ctx); err != nil {
		return nil, fmt.Errorf("the campaign cannot be confirmed, because its judge changed: %w; restore the files, or pass abandon=true", err)
	}
	deadline := time.Now().Add(s.wait(a.WaitSeconds))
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
		if !autoSynthTried {
			autoSynthTried = true
			if s.tryPreFinishAutoSynthesize(ctx, o, time.Until(deadline)) {
				continue
			}
		}
		target, err := s.confirmTarget(ctx, o)
		if err != nil {
			return nil, err
		}
		if target == nil || target.Confirmed != nil {
			return s.close(ctx, o, "finished")
		}
		if target.ID == tried {
			return nil, fmt.Errorf("the re-test of %s ended without a verdict; call campaign_finish again to repeat it", tried)
		}
		tried = target.ID
		sub, _, err := o.Submit(ctx, campaign.SubmitRequest{Path: target.SourcePath, Purpose: store.PurposeConfirm, ParentID: target.ID, Family: target.Family})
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
	o.observeAll(ctx) // an agent may never have read some results
	rep, err := o.report(ctx, store.Campaign{State: "closed", CloseReason: &reason})
	if err != nil {
		return nil, err
	}
	var champion *string
	if rep.Champion != nil {
		champion = &rep.Champion.Champion
	}
	if err := o.DB.UpdateCampaignProgress(ctx, o.ID, champion, 0, "closed", &reason); err != nil {
		return nil, err
	}
	b, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		return nil, err
	}
	return rep, os.WriteFile(filepath.Join(o.Dir, "report.json"), append(b, '\n'), 0o644)
}

// report builds the result of the campaign from the ledger alone.
func (o *openCampaign) report(ctx context.Context, c store.Campaign) (CampaignReport, error) {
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
	for _, sub := range subs {
		verdict := resultVerdict(sub)
		if sub.State != store.SubmissionDone || verdict == "" {
			verdict = sub.State
		}
		out.Counts[sub.Purpose+" "+verdict]++
		if sub.Purpose == store.PurposeConfirm && sub.State == store.SubmissionDone {
			var conf ConfirmOutcome
			if err := json.Unmarshal([]byte(sub.ResultJSON), &conf); err != nil {
				return out, fmt.Errorf("submission %s has an unreadable result: %w", sub.ID, err)
			}
			confCopy := conf
			out.LastConfirm = &confCopy
			if out.Champion = nil; conf.Champion != "" {
				out.Champion = &conf
			}
		}
	}
	switch {
	case out.Champion != nil:
		out.Conclusion = fmt.Sprintf("%s takes %.2f%% less time than the baseline (%.2fx) in a fresh re-test; the search measured %.2f%%.",
			out.Champion.Champion, out.Champion.GainPct, 1/max(1e-9, 1-out.Champion.GainPct/100), out.Champion.InLoopPct)
	case c.State == "active":
		out.Conclusion = "Not re-tested yet."
	case c.CloseReason != nil && strings.HasPrefix(*c.CloseReason, "abandoned"):
		out.Conclusion = "Abandoned: no candidate was re-tested."
	}
	return out, nil
}

// Worker evaluates the waiting submissions of a campaign. The queue starts it in its own process.
func (s *CampaignService) Worker(ctx context.Context, id, jobID string) error {
	o, closeDB, err := s.open(ctx, id)
	if err != nil {
		return err
	}
	defer closeDB()
	cfg, closeAll, err := s.Connect(o.spec)
	if err != nil {
		return err
	}
	defer closeAll()
	if err := inspectOnce(ctx, cfg, o.Dir); err != nil {
		return err
	}
	cfg = campaignRunConfig(cfg, o.Ledger, o.contract.BaselineSHA256)
	return o.RunWorker(ctx, jobID, func(ctx context.Context, sub store.Submission, path string) (campaign.Evaluation, error) {
		return evalSubmission(ctx, cfg, sub, path)
	})
}

func (s *CampaignService) tryPreFinishAutoSynthesize(ctx context.Context, o *openCampaign, remaining time.Duration) bool {
	if ctx.Err() != nil || !strings.EqualFold(filepath.Ext(o.baseline), ".py") {
		return false
	}
	subs, err := o.DB.ListSubmissions(ctx, o.ID, "")
	if err != nil {
		return false
	}
	lastScoreWasSynth := false
	for _, sub := range subs {
		if sub.QuotaExempt || sub.Purpose == store.PurposeConfirm {
			return false
		}
		if sub.Purpose == campaign.PurposeScore && sub.State == store.SubmissionDone {
			lastScoreWasSynth = sub.Family == "bucket_router_synthesis"
		}
	}
	if lastScoreWasSynth {
		return false
	}
	r, closeAll, err := s.run(ctx, o)
	if err != nil {
		return false
	}
	numCases := len(r.cfg.Cases)
	hasOpportunity := len(r.regressedCases()) > 0 || countSynthesisSpecialists(subs, numCases) >= 2
	closeAll()
	if !hasOpportunity || remaining <= 0 {
		return false
	}
	waitSec := max(1, int(remaining/time.Second))
	raw, err := s.Sweep(ctx, tools.CampaignSweepArgs{
		Campaign:    o.ID,
		Mode:        "synthesize",
		WaitSeconds: &waitSec,
		Promote:     true,
	})
	if err != nil {
		return false
	}
	rep, ok := raw.(CampaignSweepReply)
	if !ok || !rep.Synthesized || rep.PromotedSubmission == nil {
		return false
	}
	if remaining > 0 {
		_, _ = o.Wait(ctx, rep.PromotedSubmission.ID, remaining)
	}
	return true
}

func countSynthesisSpecialists(subs []store.Submission, numCases int) int {
	n := 0
	for _, sub := range subs {
		if sub.ZeroGPUT0 || sub.State != store.SubmissionDone || sub.Purpose == store.PurposeConfirm || sub.Purpose == campaign.PurposeAblate {
			continue
		}
		v := resultVerdict(sub)
		if v == "GAIN" || v == "PASS_FASTER" || v == "PASS_SLOWER_ON_TAIL" || v == "REGRESSION_VS_PARENT" || (v == "REGRESSION" && isCorrectMixedScoreResult(sub.ResultJSON, numCases)) {
			n++
		}
	}
	return n
}

// CampaignExportReply is returned by Export when a CONFIRMED champion is written to disk.
type CampaignExportReply struct {
	Campaign     string  `json:"campaign"`
	ChampionID   string  `json:"champion_id"`
	Verdict      string  `json:"verdict"`
	SourceSHA256 string  `json:"source_sha256"`
	GainPct      float64 `json:"gain_vs_baseline_pct"`
	OutPath      string  `json:"out_path"`
}

// Export writes the campaign's winning kernel to outPath strictly when fresh-seed confirmation
// passed (verdict == "CONFIRMED"), blocking accidental export of unconfirmed or failed-confirm nodes.
func (s *CampaignService) Export(ctx context.Context, campaignID, outPath string) (CampaignExportReply, error) {
	if strings.TrimSpace(outPath) == "" {
		return CampaignExportReply{}, errors.New("--out path is required for campaign export")
	}
	o, closeDB, err := s.open(ctx, campaignID)
	if err != nil {
		return CampaignExportReply{}, err
	}
	defer closeDB()
	c, err := o.DB.GetCampaign(ctx, o.ID)
	if err != nil {
		return CampaignExportReply{}, err
	}
	rep, err := o.report(ctx, c)
	if err != nil {
		return CampaignExportReply{}, err
	}
	if rep.Champion == nil || rep.Champion.Verdict != "CONFIRMED" || rep.Champion.Champion == "" {
		return CampaignExportReply{}, fmt.Errorf("campaign %q has no CONFIRMED champion (state=%s, conclusion=%q); refusing to export unconfirmed kernel", o.ID, rep.State, rep.Conclusion)
	}
	srcPath := rep.Champion.SourcePath
	if srcPath == "" && rep.Champion.SourceSHA != "" {
		srcPath = o.SourcePath(rep.Champion.SourceSHA, filepath.Ext(o.baseline))
	}
	data, err := os.ReadFile(srcPath)
	if err != nil {
		return CampaignExportReply{}, fmt.Errorf("read confirmed champion source %s: %w", srcPath, err)
	}
	if wantSHA := strings.TrimSpace(rep.Champion.SourceSHA); wantSHA != "" {
		if got := hashContent(string(data)); got != wantSHA {
			return CampaignExportReply{}, fmt.Errorf("%w: %s has sha256 %s, but the ledger confirmed %s; nothing was exported", campaign.ErrTampered, srcPath, got, wantSHA)
		}
	}
	if err := writeVerified(outPath, data, rep.Champion.SourceSHA); err != nil {
		return CampaignExportReply{}, err
	}
	return CampaignExportReply{
		Campaign:     o.ID,
		ChampionID:   rep.Champion.Champion,
		Verdict:      rep.Champion.Verdict,
		SourceSHA256: rep.Champion.SourceSHA,
		GainPct:      rep.Champion.GainPct,
		OutPath:      outPath,
	}, nil
}

// writeVerified puts data at path only after the bytes on disk have the wanted hash.
func writeVerified(path string, data []byte, sha string) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".export-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	_, err = tmp.Write(data)
	if err = errors.Join(err, tmp.Chmod(0o644), tmp.Close()); err != nil {
		return err
	}
	back, err := os.ReadFile(tmp.Name())
	if err != nil {
		return err
	}
	if got := hashContent(string(back)); got != sha {
		return fmt.Errorf("the exported file has sha256 %s instead of %s; nothing was exported", got, sha)
	}
	return os.Rename(tmp.Name(), path)
}
