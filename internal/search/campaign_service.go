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
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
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
	Optimize         OptimizeConfig `json:"optimize"`
	AdapterSpec      string         `json:"adapter_spec,omitempty"`
	AdapterCmd       []string       `json:"adapter_cmd,omitempty"`
	KBDir            string         `json:"kb_dir,omitempty"`
	MultiStartParent string         `json:"multi_start_parent,omitempty"`
	// ArchSpecLocked says that Optimize already holds the facts and the lint policy of the hardware profile. campaign_start sets
	// it, so that a fact recorded during the campaign does not change how its later candidates are judged.
	ArchSpecLocked bool `json:"arch_spec_locked,omitempty"`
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
	// test seam: a test runs the worker in its own process, so it must not wait for one
	FastWait time.Duration // server-directed wait for quick/ablate when wait_seconds is nil (default DefaultFastSubmitWait; <0 disables)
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
	// workFile is the file that the agent submitted, or "" when this call named none.
	workFile string
}

// hintPath renders path as the argument of a suggested call. It never names a sealed snapshot of the campaign in dir:
// an agent copies the call, adds edits, and the edits would go to the snapshot.
func hintPath(dir, path string) string {
	if strings.TrimSpace(path) == "" || isImmutableCampaignSourcePath(dir, path) {
		return "<file>"
	}
	if wd, err := os.Getwd(); err == nil {
		if rel, rerr := filepath.Rel(canonicalTargetPath(wd), canonicalTargetPath(path)); rerr == nil && filepath.IsLocal(rel) {
			path = rel
		}
	}
	return strconv.Quote(path)
}

// fileArg is the working file of the agent as a hint shows it.
func (o *openCampaign) fileArg() string { return hintPath(o.Dir, o.workFile) }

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
	r, err := openCampaignRun(ctx, o.runConfig(cfg))
	if err != nil {
		closeAll()
		return nil, nil, err
	}
	r.ledgerDB = o.DB
	return r, closeAll, nil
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
		if !verify.IsConcreteArchTag(opt.ArchSpec.Name) {
			return fmt.Errorf("invalid arch_spec name %q: must be a real hardware arch tag (not unknown-arch)", opt.ArchSpec.Name)
		}
		return nil
	}
	pubDir := memory.DiscoverPublicHardwareDir(opt.HardwareDir)
	if strings.TrimSpace(opt.HardwareProfileID) != "" && connected.MemoryStore != nil {
		prof, ok, err := connected.MemoryStore.GetHardwareProfile(opt.HardwareProfileID, pubDir)
		if err != nil {
			return err
		}
		if ok {
			merged := prof.MergeArchSpec(opt.ArchSpec)
			if hwArch := strings.TrimSpace(prof.Fingerprint.Hardware.Arch); verify.IsConcreteArchTag(hwArch) {
				merged.Name = hwArch
			}
			if verify.IsConcreteArchTag(merged.Name) {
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
	if err == nil && (verify.IsConcreteArchTag(snap.Arch) || strings.TrimSpace(snap.DeviceName) != "") {
		fp := memory.FingerprintOf(snap)
		var merged *verify.ArchSpec
		if connected.MemoryStore != nil {
			prof, ok, err := connected.MemoryStore.MatchHardwareProfile(fp, pubDir)
			if err != nil {
				return err
			}
			if ok {
				merged = prof.MergeArchSpec(nil)
				if hwArch := strings.TrimSpace(prof.Fingerprint.Hardware.Arch); verify.IsConcreteArchTag(hwArch) {
					merged.Name = hwArch
				}
			}
		}
		if merged == nil {
			merged = &verify.ArchSpec{}
		}
		if verify.IsConcreteArchTag(snap.Arch) {
			merged.Name = strings.TrimSpace(snap.Arch)
		} else if !verify.IsConcreteArchTag(merged.Name) && strings.TrimSpace(snap.DeviceName) != "" {
			b := strings.TrimSpace(snap.Backend)
			if b == "" {
				b = "gpu"
			}
			merged.Name = b + "-" + strings.ToLower(campaignSlug(snap.DeviceName))
		}
		if verify.IsConcreteArchTag(merged.Name) {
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

// lockArchSpec writes the hardware facts that are known now into the contract, so that every candidate of the campaign
// is judged with the same limits, whatever hw_record adds later.
func lockArchSpec(ctx context.Context, opt *OptimizeConfig, connected OptimizeConfig) error {
	dev := 0
	if len(opt.DeviceIndices) > 0 {
		dev = opt.DeviceIndices[0]
	}
	prof, ok, err := matchHardwareProfile(ctx, connected, dev)
	if err != nil {
		return err
	}
	if !ok {
		return nil
	}
	opt.ArchSpec = prof.MergeArchSpec(opt.ArchSpec)
	if opt.LintPolicy == nil && !opt.SkipT0 {
		opt.LintPolicy = hardwareLintPolicy(opt.HardwareDir, hardwareTag(prof))
	}
	return nil
}

// lockOperatorSchema writes the schema of the operator into the contract. A file of the judge holds it, or a file
// beside the baseline, and the sealed copy of the baseline that the campaign judges with leads to neither.
func lockOperatorSchema(opt *OptimizeConfig, judgeFiles []string) error {
	if opt.SkipT0 {
		return nil
	}
	control, err := os.ReadFile(opt.ControlPath)
	if err != nil {
		return fmt.Errorf("baseline: %w", err)
	}
	opt.LintPolicy = harness.PolicyWithControlContext(opt.LintPolicy, opt.ControlPath, control, judgeFiles...)
	return nil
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
	var lines []string
	if ext == ".py" || lang == "triton" {
		lines = []string{
			"[KP01/KP08/KP15] No banned imports or dynamic codegen: ctypes, subprocess, importlib, os, sys, gc.get_objects, eval/exec, load_inline, torch.utils.cpp_extension.",
			"[KP03] No private '._attr' access on external modules/objects (self._helper methods/attrs on Model are allowed). Standard launch rule: launch kernels via kernel[grid](...) — primary metric gpu_event_us measures pure device kernel time (do NOT hand-roll ck.run / HIPLauncher C-glue or run ad-hoc _probe.py scripts; ck.run gives 0 gpu_event_us speedup and crashes/hangs ROCm HIPLauncher).",
			"[KP21] Every @triton.jit function must be launched; tl.arange(a, b) span must be a power of 2; host PyTorch compute ops (matmul/softmax/topk/conv1d/silu/sdpa) must not flow into return or silently fall back on corner kwargs (e.g. num_expert_groups > 0).",
			"[KP39] Never call host-syncing .item() / .tolist() / .cpu() inside forward() to size grids or loops; pass tensor pointers into @triton.jit and load per-sample lengths/offsets on-device (or launch a static upper-bound grid with early return).",
			"[KP05/KP27/KP28] Never mutate read-only input tensors, memoize outputs across forward calls, or alter timing/stream synchronization hooks; always pass explicit tensor.stride(dim) into @triton.jit kernels instead of assuming contiguous H*D row strides (non-contiguous strided_view inputs are padded with NaN canaries); for top-k + softmax operators, select group-max and top-k monotonically on raw pre-exp fp32 logits with lowest-index tie-break (never duplicate expert IDs), then compute fp32 softmax weights.",
		}
		if backend := verify.InferBackendFromArch(campaignArchName(cfg)); backend != "" && backend != "cuda" {
			if backend == "rocm" {
				lines = append(lines, "[KP19] Target backend is \"rocm\" (non-CUDA): NVIDIA PTX inline_asm_elementwise is forbidden; portable Triton ops (tl.cos/tl.sin/tl.exp2/tl.math.*) and target-native AMDGCN inline_asm_elementwise (e.g. RDNA3 1-cycle v_exp_f32/v_cos_f32/v_sin_f32 — see kb triton-rocm-rdna3-tuning) are valid.")
			} else {
				lines = append(lines, fmt.Sprintf("[KP19] Target backend is %q (non-CUDA): NVIDIA PTX inline_asm_elementwise is forbidden; use portable Triton ops (tl.cos/tl.sin/tl.exp2/tl.math.*).", backend))
			}
		}
	} else {
		lines = []string{
			"[KP01-KP15] No file/network/process syscalls (fopen, system, dlopen, getenv) or inline timer/clock tampering inside kernel source.",
			"[KP05/KP27/KP28] Never mutate read-only inputs, cache outputs across invocations, or skip required output elements.",
		}
		if verify.InferBackendFromArch(campaignArchName(cfg)) == "maca" || lang == "maca" || ext == ".maca" {
			lines = append(lines,
				"[KP11-KP13/KP22-KP23] Wave64 target: use 64-bit masks (0xffffffffffffffffULL) and warpSize (64); read multiProcessorCount at runtime; explicitly memset >=2 MB accumulation buffers (MXMACA only auto-zeroes <2 MB).",
				"[KP29-KP31] mxcc C++ hazards: never index 2D register double-buffers (LoadBuffer[2][N], BMma[2][N]) with runtime ks&1 (~10x local spill — unroll compile-time 0/1 literals); bracket partial __builtin_mxc_arrive_gvmcnt(N>0) with asm volatile(\"\") (STOP_REORDERING) and never mix synchronous scalar loads into async gvmcnt queues; pass only 1 arg to __launch_bounds__(maxThreads); preserve required snop 0 MMA-VALU hazard barriers.",
				"[KP40] Native MACA Matrix Core & dp4a rule: <mma.h> / nvcuda::wmma and CUDA __dp4a() fail under standalone cu-bridge/mxcc — use Wave64 __builtin_mxc_mma_16x16x16{f16,bf16,i8}(x, y, c) ((Thr=(16,4), Val=4) fragments x=X[lane&15,(lane>>4)*4+0..3], y=Y[lane&15,(lane>>4)*4+0..3] -> out[v]=sum_k X[(lane>>4)*4+v,k]*Y[lane&15,k]+c[v]: pass (a, b, c) for row-major D[(lane>>4)*4+v][lane&15]=A*B^T or (b, a, c) for column-major dst[col*M+row]; <=128 MTregs for >=4 waves/PEU), __mckl_sdot4, addr & ~15ULL + __builtin_mxc_byte_perm for 17B/34B odd-stride blocks, and zero/sanitize masked KV holes before FP16/BF16 P @ V MMA (0.0 * NaN = NaN).",
				"[Eval/Graph] Preallocate all workspace/align/output tensors outside hot forward calls for poisoned Graph replay bitwise QA; treat tile padding-fill % and raw CTA occupancy as diagnostics rather than objectives (2-CTA register clamping without VALU||MMA dual-issue is net-negative).",
			)
		}
	}
	if problem := cfg.operatorContractProblem(); problem != nil {
		lines = append(lines, fmt.Sprintf("[T1-micro] The operator contract is invalid and is NOT enforced: %v. Fix the file (schema karsi-op-contract/v1 with task and micro_cases) and start a new campaign to get its checks.", problem))
	}
	if rules, err := harness.LoadVerifierRules(cfg.VerifierRulesDir); err == nil { // T0 reports a damaged file
		lines = append(lines, harness.NameRuleLines(rules, campaignArchName(cfg), 5)...)
	}
	if oc := cfg.resolveOperatorContract(); oc != nil {
		lines = append(lines, fmt.Sprintf("[T1-micro/%s] Formal operator contract active (%d precondition(s), %d micro-counterexample probe(s)) — candidates violating invariants short-circuit before full T1/T2.", oc.Task, len(oc.Preconditions), len(oc.MicroCases)))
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
	if task := verify.CanonicalTaskName(spec.Optimize.ControlPath); spec.Optimize.KBHoldoutSameTask && !kb.UsableTaskName(task) {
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
	if err := lockArchSpec(ctx, &spec.Optimize, cfg); err != nil {
		return nil, err
	}
	if err := lockOperatorSchema(&spec.Optimize, seal); err != nil {
		return nil, err
	}
	cfg.ArchSpec, cfg.LintPolicy, spec.ArchSpecLocked = spec.Optimize.ArchSpec, spec.Optimize.LintPolicy, true
	if a.Campaign == "" {
		stem := strings.TrimSuffix(filepath.Base(spec.Optimize.ControlPath), filepath.Ext(spec.Optimize.ControlPath))
		a.Campaign = campaignSlug(stem) + "-" + time.Now().Format("20060102-150405")
	}
	campDir := filepath.Join(s.Root, a.Campaign)
	rules, err := s.rulesAtStart(spec.Optimize)
	if err != nil {
		return nil, err
	}
	// StartLedger writes the copy of the rules after it has claimed the campaign ID, so that a second start with the
	// same ID cannot replace the rules of a campaign that runs.
	var verifierRulesSHA string
	var snapshotFiles map[string][]byte
	if rules.content != nil {
		verifierRulesSHA = hashContent(string(rules.content))
	}
	if rules.own {
		dir, aerr := filepath.Abs(campDir)
		if aerr != nil {
			return nil, aerr
		}
		copied := store.VerifierRulesPathInDir(dir)
		snapshotFiles = map[string][]byte{copied: rules.content}
		spec.Optimize.VerifierRulesDir, cfg.VerifierRulesDir = dir, dir
		seal = append(slices.DeleteFunc(seal, func(f string) bool { return f == rules.file }), copied)
		slices.Sort(seal)
	}
	// The campaign keeps its own copy of the baseline IR, so that every tool may read the path it is given.
	if irPath := strings.TrimSpace(spec.Optimize.IRFilePath); irPath != "" {
		ir, dst, rerr := readBaselineIR(irPath, campDir)
		if rerr != nil {
			return nil, fmt.Errorf("ir_file_path: %w", rerr)
		}
		if snapshotFiles == nil {
			snapshotFiles = map[string][]byte{}
		}
		snapshotFiles[dst] = ir
		spec.Optimize.IRFilePath, cfg.IRFilePath = dst, dst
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
	recordEngineRSIFailure(ctx, db, a.Campaign, "rsi:name_rules_failed", rules.problem)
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
	if problem := spec.Optimize.operatorContractProblem(); problem != nil {
		recordEngineRSIFailure(ctx, db, a.Campaign, "contract:invalid", problem)
	}
	if shouldEnsureCampaignContract(s.Root, spec.Optimize) {
		if _, _, cerr := s.EnsureCampaignContract(ctx, a.Campaign, "", ""); cerr != nil {
			recordEngineRSIFailure(ctx, db, a.Campaign, "contract:start_ensure_failed", cerr)
		}
	}
	if !store.IsDisabledPath(spec.Optimize.MemoryRoot) {
		warmStartCampaignExperience(ctx, db, a.Campaign, campaignArchName(spec.Optimize), l.Dir)
		oWarm, closeWarm, werr := s.open(ctx, a.Campaign)
		recordEngineRSIFailure(ctx, db, a.Campaign, "rsi:warmstart_open_failed", werr)
		if werr == nil {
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
	return s.next(ctx, tools.CampaignNextArgs{Campaign: a.Campaign}, func(view *CampaignNextView) string {
		spec.Optimize.StateFile = filepath.Join(l.Dir, "state.json")
		view.T0Redlines = buildT0Redlines(spec.Optimize)
		if len(view.T0Redlines) == 0 {
			return ""
		}
		return fmt.Sprintf("Campaign %s locked on arch=%q (objective=%s, same-hash score after quick is free, first %d T0 zero-GPU rejects exempted). Hard T0 redlines: %s",
			a.Campaign, view.Arch, objectiveName(spec.Optimize.ObjectiveMode), store.MaxExemptT0Rejects, strings.Join(view.T0Redlines, " | "))
	})
}

// startRules are the verifier rules of a new campaign.
type startRules struct {
	file    string // where they come from; "" when no file has rules
	content []byte // nil without rules
	own     bool   // the campaign needs a copy in its folder, because the file does not hold them or others may change it
	problem error  // why the datasets gave no name rules
}

// rulesAtStart returns the rules in the folder that cfg names. Without one, or with the shared folder of the root,
// they are the shared rules and the API names that earlier campaigns showed to be unknown to the backend.
func (s *CampaignService) rulesAtStart(cfg OptimizeConfig) (startRules, error) {
	if store.IsDisabledPath(cfg.VerifierRulesDir) {
		return startRules{}, nil
	}
	dir, file, rules, err := harness.ResolveVerifierRules(s.Root, cfg.VerifierRulesDir)
	if err != nil {
		return startRules{}, err
	}
	out := startRules{file: file}
	if file != "" {
		if out.content, err = os.ReadFile(file); err != nil {
			return out, err
		}
		shared, err := filepath.Abs(store.RSIDir(s.Root))
		if err != nil || dir != shared {
			return out, err
		}
	}
	var names []harness.VerifierRule
	if holdoutTask(cfg) == "" { // many dataset rows name their campaign as the operator, so nothing tells which to hold out
		control, err := os.ReadFile(cfg.ControlPath)
		if err != nil {
			return out, err
		}
		names, out.problem = harness.LearnNameRules(store.DatasetDirs(s.Root), campaignArchName(cfg), string(control), time.Now())
	}
	if len(names) > 0 {
		if out.content, err = json.MarshalIndent(append(rules, names...), "", "  "); err != nil {
			return out, err
		}
	}
	out.own = out.content != nil
	return out, nil
}

// readBaselineIR returns the configured IR file and the absolute path of its copy in campDir.
func readBaselineIR(path, campDir string) (ir []byte, dst string, err error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, "", err
	}
	if !info.Mode().IsRegular() || info.Size() > profiler.MaxIRFileBytes {
		return nil, "", fmt.Errorf("%s is not a regular file of at most %d bytes", path, profiler.MaxIRFileBytes)
	}
	if ir, err = os.ReadFile(path); err != nil {
		return nil, "", err
	}
	dst, err = filepath.Abs(filepath.Join(campDir, "baseline-ir"+filepath.Ext(path)))
	return ir, dst, err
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
	// byte-cut: the map above keeps ASCII only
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
	ctrlPath := nonEmpty(cfg.originControlPath, nonEmpty(cfg.ControlPath, o.baseline))
	ctrlBytes, _ := os.ReadFile(o.baseline)
	if len(ctrlBytes) == 0 && ctrlPath != "" {
		ctrlBytes, _ = os.ReadFile(ctrlPath)
	}
	arch := "" // a locked contract already holds the hardware policy, or says that there is none
	if cfg.ArchSpec != nil && !o.spec.ArchSpecLocked {
		arch = cfg.ArchSpec.Name
	}
	// The judge sees the sealed baseline only, so a file that appears beside the original changes neither of them.
	lintPol := t0Policy(cfg.LintPolicy, cfg.HardwareDir, arch, o.baseline, ctrlBytes)
	var hostMinFree, hostMaxProcs int
	if cfg.HostGuard != nil {
		hostMinFree = cfg.HostGuard.MinFreeMemMB
		hostMaxProcs = cfg.HostGuard.MaxRunnableProcs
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
		HostMinFreeMemMB:        hostMinFree,
		HostMaxRunnableProcs:    hostMaxProcs,
		SkipT0:                  cfg.SkipT0,
		LockKernelSignatures:    cfg.LockKernelSignatures,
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
		AdapterSpec:             o.spec.AdapterSpec,
		AdapterCmd:              slices.Clone(o.spec.AdapterCmd),
		LintPolicy:              lintPol,
		EvolvedRules:            rules,
		ProtectedPatterns:       cfg.ProtectedPatterns,
		MemoryRoot:              cfg.MemoryRoot,
		KBDir:                   o.spec.KBDir,
		HardwareDir:             cfg.HardwareDir,
		TaskName:                nonEmpty(cfg.taskName, verify.CanonicalTaskName(nonEmpty(cfg.originControlPath, cfg.ControlPath))),
		CampaignDBPath:          store.CampaignsDBPath(s.Root),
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
	evicted, mults, rerr := kb.LoadRatchetFilter(store.RSIDir(s.Root))
	if rerr != nil {
		return kb.SearchOptions{}, rerr
	}
	opts := kb.SearchOptions{KBDir: o.spec.KBDir, RequireArch: arch,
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
		if failedCheck(sub) || strings.Contains(sub.ResultJSON, `"stage":"oracle"`) {
			hasPrecFail = true
		}
		if b, _, _ := ClassifySubmissionBottleneck(sub.ResultJSON); b != "" {
			opts.DominantBound = b
		}
	}
	if hasPrecFail {
		opts.ActiveSignals = append(opts.ActiveSignals, "precision_fail")
	}
	opts.GuardState = projectActiveCampaignGuardState(o, arch, opts, subs)
	return opts, nil
}

// holdoutTask names the operator whose cards the campaign must not see, or "" when it may see all.
func holdoutTask(cfg OptimizeConfig) string {
	if !cfg.KBHoldoutSameTask {
		return ""
	}
	if strings.TrimSpace(cfg.taskName) != "" {
		return cfg.taskName
	}
	if strings.TrimSpace(cfg.originControlPath) != "" {
		return verify.CanonicalTaskName(cfg.originControlPath)
	}
	return verify.CanonicalTaskName(cfg.ControlPath)
}

func firstScreenKBIndex(kbs *kb.Store, arch, controlPath, sourceText, rsiDir, holdoutTaskName string) ([]string, error) {
	if kbs == nil {
		return nil, nil
	}
	evicted, mults, err := kb.LoadRatchetFilter(rsiDir)
	if err != nil {
		return nil, err
	}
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
		HoldoutTask:        holdoutTaskName,
		GuardState:         projectFirstScreenGuardState(arch, controlPath, sourceText),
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
	return out, nil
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

func canonicalTargetPath(p string) string {
	clean := filepath.Clean(p)
	if abs, err := filepath.Abs(clean); err == nil {
		clean = abs
	}
	if resolved, err := filepath.EvalSymlinks(clean); err == nil {
		return resolved
	}
	dir := filepath.Dir(clean)
	if resolvedDir, err := filepath.EvalSymlinks(dir); err == nil {
		return filepath.Join(resolvedDir, filepath.Base(clean))
	}
	return clean
}

// refuseSealedWrite rejects a write target that an agent named when the engine owns the file. Every operation
// that writes to such a path calls it before the write: a changed snapshot ends the campaign for good.
func (s *CampaignService) refuseSealedWrite(ctx context.Context, o *openCampaign, targetPath string) error {
	canonTarget := canonicalTargetPath(targetPath)
	if isImmutableCampaignSourcePath(o.Dir, canonTarget) {
		return fmt.Errorf("refusing to overwrite immutable campaign snapshot under sources/: %q", targetPath)
	}
	if got, want := filepath.Ext(targetPath), filepath.Ext(o.baseline); got != want {
		return fmt.Errorf("the target file must be a %q file like the baseline, not %q", want, got)
	}
	for _, prot := range []string{o.baseline, o.spec.Optimize.ControlPath} {
		if strings.TrimSpace(prot) != "" && canonicalTargetPath(prot) == canonTarget {
			return fmt.Errorf("refusing to overwrite sealed baseline/control source %q", targetPath)
		}
	}
	sealed, lerr := o.DB.ListSealedManifests(ctx, o.ID)
	if lerr != nil {
		return fmt.Errorf("verify sealed manifests before the write: %w", lerr)
	}
	for _, sm := range sealed {
		resolved, _ := resolveSealedAuditPath(s.Root, o.Dir, o.ID, sm.RelPath)
		rawAbs := "/" + strings.TrimPrefix(filepath.ToSlash(filepath.Clean(filepath.FromSlash(sm.RelPath))), "/")
		if canonicalTargetPath(resolved) == canonTarget || canonicalTargetPath(rawAbs) == canonTarget {
			return fmt.Errorf("refusing to overwrite sealed campaign file %q", targetPath)
		}
	}
	return nil
}

// openPumped opens a campaign, settles its finished work, and then reads its record.
func (s *CampaignService) openPumped(ctx context.Context, id string) (*openCampaign, store.Campaign, func(), error) {
	o, closeDB, err := s.open(ctx, id)
	if err != nil {
		return nil, store.Campaign{}, nil, err
	}
	c, err := o.pumpedRecord(ctx)
	if err != nil {
		closeDB()
		return nil, store.Campaign{}, nil, err
	}
	return o, c, closeDB, nil
}

func (o *openCampaign) pumpedRecord(ctx context.Context) (store.Campaign, error) {
	if err := o.Pump(ctx); err != nil {
		return store.Campaign{}, err
	}
	return o.DB.GetCampaign(ctx, o.ID)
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
	o, c, closeDB, err := s.openPumped(ctx, a.Campaign)
	if err != nil {
		return nil, err
	}
	defer closeDB()
	if c.State != "active" {
		return nil, fmt.Errorf("campaign %q is %s (must be active to restore workspace)", o.ID, c.State)
	}
	if err := o.VerifySealed(ctx); err != nil {
		return nil, err
	}
	if err := s.refuseSealedWrite(ctx, o, a.Path); err != nil {
		return nil, err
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
	parentID, _, editBaseID, editBasePath, err := resolveCampaignParent(ctx, o, arch, target)
	if err != nil {
		return nil, err
	}
	src, err := os.ReadFile(editBasePath)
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
		"restored_parent": editBaseID,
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
	return s.replyWithAutoPromote(ctx, o, sub, a.WaitSeconds, replyDecorations{})
}
