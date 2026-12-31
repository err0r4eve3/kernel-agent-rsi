package harness

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const (
	maxCEGISAutoCases    = 12
	cegisShrinkTimeoutMs = 8000
)

// CEGISPromoteOptions configures deterministic delta-debugging (ddmin) counterexample shrinking
// and zero-FP promotion into an operator's runtime contract (<root>/contracts/<task>.json).
type CEGISPromoteOptions struct {
	ContractPath         string            `json:"contract_path"`
	Task                 string            `json:"task"`
	ControlPath          string            `json:"control_path"`
	EscapedCandidatePath string            `json:"escaped_candidate_path"`
	ChampionPaths        []string          `json:"champion_paths,omitempty"`
	ExistingContract     *OperatorContract `json:"existing_contract,omitempty"`
	Python               string            `json:"python,omitempty"`
	WorkDir              string            `json:"work_dir,omitempty"`
}

// CEGISPromoteReport captures the outcome of one deterministic CEGIS counterexample promotion attempt.
type CEGISPromoteReport struct {
	Promoted        bool   `json:"promoted"`
	AlreadyCaught   bool   `json:"already_caught,omitempty"`
	AddedCaseName   string `json:"added_case_name,omitempty"`
	PreconditionID  string `json:"precondition_id,omitempty"`
	ShrunkDimension string `json:"shrunk_dimension,omitempty"`
	SkipReason      string `json:"skip_reason,omitempty"`
	// ReplacedCaseName is the generated probe that lost its slot to the new one, which refutes more kernels on its own.
	ReplacedCaseName string `json:"replaced_case_name,omitempty"`
	// HostWitnesses are the shapes that enter branches of the escaped kernel which the small built-in probes miss.
	HostWitnesses []HostBranchWitness `json:"host_witnesses,omitempty"`
	Contract      OperatorContract    `json:"contract"`
}

type cegisShrinkPayload struct {
	Found                 bool   `json:"found"`
	SkipReason            string `json:"skip_reason"`
	CaseName              string `json:"case_name"`
	PreconditionID        string `json:"precondition_id"`
	PreconditionCategory  string `json:"precondition_category"`
	PreconditionStatement string `json:"precondition_statement"`
	Summary               string `json:"summary"`
	ShrunkDimension       string `json:"shrunk_dimension"`
	ScriptBody            string `json:"script_body"`
}

// SynthesizeAndPromoteCEGIS deterministically discovers and binary-shrinks a minimal counterexample
// separating ControlPath from EscapedCandidatePath, verifies 100% separation on the escaped kernel
// plus 0 false positives across ControlPath and ChampionPaths, and atomically updates ContractPath.
func SynthesizeAndPromoteCEGIS(ctx context.Context, opts CEGISPromoteOptions) (CEGISPromoteReport, error) {
	var rep CEGISPromoteReport
	if strings.TrimSpace(opts.ControlPath) == "" || strings.TrimSpace(opts.EscapedCandidatePath) == "" {
		return rep, errors.New("control_path and escaped_candidate_path are required for CEGIS promotion")
	}
	task := verify.CanonicalTaskName(opts.Task)
	if task == "" {
		task = verify.CanonicalTaskName(opts.ControlPath)
	}
	if task == "" {
		return rep, errors.New("cannot derive canonical task name for CEGIS promotion")
	}

	workDir := strings.TrimSpace(opts.WorkDir)
	if workDir == "" {
		tmp, err := os.MkdirTemp("", "karsi-cegis-*")
		if err != nil {
			return rep, err
		}
		defer os.RemoveAll(tmp)
		workDir = tmp
	} else if err := os.MkdirAll(workDir, 0o755); err != nil {
		return rep, err
	}

	// 1. Idempotence check: if existing contract already refutes the escaped candidate, do not add redundant probes.
	if opts.ExistingContract != nil {
		existing := opts.ExistingContract.WithInterpreter(opts.Python)
		mrep, err := RunMicroCounterexamples(ctx, existing, opts.ControlPath, opts.EscapedCandidatePath, workDir)
		if err == nil && !mrep.Passed {
			rep.AlreadyCaught = true
			rep.Contract = *opts.ExistingContract
			return rep, nil
		}
	}

	if !strings.EqualFold(filepath.Ext(opts.ControlPath), ".py") || !strings.EqualFold(filepath.Ext(opts.EscapedCandidatePath), ".py") {
		rep.SkipReason = "non-python kernel requires adapter harness"
		return rep, nil
	}

	// 2. Find the large-shape host branches, then run the isolated deterministic shrinker. A kernel that the
	// analysis cannot parse still gets the built-in probes.
	hostPaths, hostErr := HostBranchWitnesses(ctx, opts.Python, opts.EscapedCandidatePath, workDir)
	rep.HostWitnesses = beyondProbeWitnesses(hostPaths)
	shrunk, skipped, err := runIsolatedPythonCEGISShrinker(ctx, opts, rep.HostWitnesses, workDir)
	if err != nil {
		return rep, err
	}
	if skipped != "" || !shrunk.Found {
		rep.SkipReason = skipped
		if rep.SkipReason == "" {
			rep.SkipReason = shrunk.SkipReason
		}
		if rep.SkipReason == "" {
			rep.SkipReason = "no separating micro-counterexample found within budget"
		}
		if hostErr != nil {
			rep.SkipReason += "; " + hostErr.Error()
		}
		return rep, nil
	}

	// 3. Assemble candidate contract and verify both Must-Kill separation and Zero-FP soundness.
	candBytes, err := os.ReadFile(opts.EscapedCandidatePath)
	if err != nil {
		return rep, err
	}
	candSum := sha256.Sum256(candBytes)
	candSHA := hex.EncodeToString(candSum[:])
	caseName := strings.TrimSpace(shrunk.CaseName)
	if caseName == "" {
		caseName = "cegis_" + candSHA[:8]
	}

	var next OperatorContract
	if opts.ExistingContract != nil {
		next = *opts.ExistingContract
		next.Preconditions = append([]PreconditionSpec(nil), opts.ExistingContract.Preconditions...)
		next.MicroCases = append([]MicroCounterexampleSpec(nil), opts.ExistingContract.MicroCases...)
		next.VerifiedChampionSHAs = append([]string(nil), opts.ExistingContract.VerifiedChampionSHAs...)
	} else {
		next = OperatorContract{
			Schema:       OperatorContractSchemaV1,
			Task:         task,
			SourceOrigin: "cegis_s1",
		}
	}
	next.Task = task
	if next.SourceOrigin == "" {
		next.SourceOrigin = "cegis_s1"
	}

	preID := strings.TrimSpace(shrunk.PreconditionID)
	if preID == "" {
		preID = "P5"
	}
	hasPre := false
	for _, p := range next.Preconditions {
		if p.ID == preID {
			hasPre = true
			break
		}
	}
	if !hasPre {
		stmt := strings.TrimSpace(shrunk.PreconditionStatement)
		if stmt == "" {
			stmt = "Candidate must match reference numerical, stride-layout, boundary, and input-immutability semantics."
		}
		next.Preconditions = append(next.Preconditions, PreconditionSpec{
			ID:        preID,
			Category:  strings.TrimSpace(shrunk.PreconditionCategory),
			Statement: stmt,
		})
	}
	hasP6 := false
	for _, p := range next.Preconditions {
		if p.ID == "P6" {
			hasP6 = true
			break
		}
	}
	if !hasP6 {
		next.Preconditions = append(next.Preconditions, PreconditionSpec{
			ID:        "P6",
			Category:  "immutability_and_determinism",
			Statement: "Candidate must not mutate input tensors in place.",
		})
	}
	for _, mc := range next.MicroCases {
		if mc.Name == caseName {
			rep.AlreadyCaught = true
			rep.Contract = next
			return rep, nil
		}
	}

	newMC := MicroCounterexampleSpec{
		Name:           caseName,
		PreconditionID: preID,
		Summary:        strings.TrimSpace(shrunk.Summary),
		ScriptBody:     shrunk.ScriptBody,
		TimeoutMillis:  defaultMicroTimeoutMs,
		SubCases: []MicroSubCase{
			{Name: caseName, PreconditionID: preID},
		},
	}

	// Gate A (Separation): standalone probe must deterministically kill EscapedCandidatePath.
	singleProbe := OperatorContract{
		Schema:        OperatorContractSchemaV1,
		Task:          task,
		RunnerCmd:     next.RunnerCmd,
		Preconditions: next.Preconditions,
		MicroCases:    []MicroCounterexampleSpec{newMC},
	}
	singleEval := singleProbe.WithInterpreter(opts.Python)
	killRep, kerr := RunMicroCounterexamples(ctx, singleEval, opts.ControlPath, opts.EscapedCandidatePath, workDir)
	if kerr != nil {
		return rep, fmt.Errorf("verify CEGIS separation on escaped candidate: %w", kerr)
	}
	if killRep.Passed || killRep.Stage == "skipped_incompatible_control" {
		rep.SkipReason = "synthesized probe did not kill escaped candidate on standalone replay"
		if killRep.Unverified != "" {
			rep.SkipReason += " (" + killRep.Unverified + ")"
		}
		return rep, nil
	}

	// Every probe in the contract passed this kernel, so only the new probe needs runs to extend the kill sets.
	killCache := ""
	if strings.TrimSpace(opts.ContractPath) != "" {
		killCache = store.ContractKillCacheDir(opts.ContractPath)
		if err := proc.WriteFileAtomic(filepath.Join(killCache, candSHA+".py"), candBytes, 0o644); err != nil {
			return rep, err
		}
	}
	newMC.KilledSHAs = append([]string{candSHA}, measureKills(ctx, singleEval, opts.ControlPath, killCache, knownKills(next.MicroCases), workDir)...)
	replaced := ""
	if drop, full := cegisSlotToFree(next.MicroCases, newMC, maxCEGISAutoCases); full {
		if drop < 0 {
			rep.SkipReason = "cegis slots are full and every kept probe refutes at least as many kernels that no other probe refutes"
			return rep, nil
		}
		replaced = next.MicroCases[drop].Name
		next.MicroCases = slices.Delete(next.MicroCases, drop, drop+1)
	}

	// Gate B (Zero-FP Soundness): merged contract must pass 100% (Verified, zero skip) on ControlPath and all CONFIRMED champions.
	next.MicroCases = append(next.MicroCases, newMC)
	nextEval := next.WithInterpreter(opts.Python)
	if err := VerifyContractZeroFP(ctx, nextEval, opts.ControlPath, opts.ChampionPaths, workDir); err != nil {
		rep.SkipReason = "zero-FP gate rejected synthesized probe: " + verify.ClipHead(err.Error(), 200)
		return rep, nil
	}

	// Gate C (Atomic Persistence).
	if strings.TrimSpace(opts.ContractPath) != "" {
		saved, serr := SaveOperatorContract(opts.ContractPath, *nextEval)
		if serr != nil {
			return rep, serr
		}
		rep.Contract = saved
	} else {
		rep.Contract = *nextEval
	}
	rep.Promoted = true
	rep.AddedCaseName = caseName
	rep.ReplacedCaseName = replaced
	rep.PreconditionID = preID
	rep.ShrunkDimension = shrunk.ShrunkDimension
	return rep, nil
}

func runIsolatedPythonCEGISShrinker(ctx context.Context, opts CEGISPromoteOptions, hostWitnesses []HostBranchWitness, workDir string) (cegisShrinkPayload, string, error) {
	var out cegisShrinkPayload
	driverPath := filepath.Join(workDir, "cegis_shrink_driver.py")
	if err := proc.WriteFileAtomic(driverPath, []byte(cegisPythonShrinkDriver), 0o755); err != nil {
		return out, "", err
	}
	absCtrl, err := filepath.Abs(opts.ControlPath)
	if err != nil {
		absCtrl = opts.ControlPath
	}
	absCand, err := filepath.Abs(opts.EscapedCandidatePath)
	if err != nil {
		absCand = opts.EscapedCandidatePath
	}
	py := strings.TrimSpace(opts.Python)
	if py == "" {
		py = "python3"
	}
	argv := []string{py, driverPath, "--control", absCtrl, "--candidate", absCand}
	if len(hostWitnesses) > 0 {
		b, err := json.Marshal(hostWitnesses)
		if err != nil {
			return out, "", err
		}
		// Workers of one campaign share workDir, so the name follows the content.
		sum := sha256.Sum256(b)
		path := filepath.Join(workDir, "cegis_host_witnesses_"+hex.EncodeToString(sum[:8])+".json")
		if err := proc.WriteFileAtomic(path, b, 0o644); err != nil {
			return out, "", err
		}
		argv = append(argv, "--host-witnesses", path)
	}
	res, rerr := proc.RunIsolated(ctx, proc.RunOptions{
		Command: argv,
		Dir:     workDir,
		Env:     []string{"KARSI_MICRO_PROBE=1"},
		Timeout: time.Duration(cegisShrinkTimeoutMs) * time.Millisecond,
	})
	if res.ExitCode == microSkipExitCode && !errors.Is(rerr, context.DeadlineExceeded) {
		return out, "interpreter skipped (missing torch/GPU runtime required by control)", nil
	}
	if rerr != nil || res.ExitCode != 0 {
		msg := strings.TrimSpace(string(res.Stderr))
		if msg == "" && rerr != nil {
			msg = rerr.Error()
		}
		return out, "shrinker subprocess exited without witness: " + verify.ClipHead(msg, 180), nil
	}
	if err := json.Unmarshal(res.Stdout, &out); err != nil {
		return out, "", fmt.Errorf("decode CEGIS shrinker JSON: %w", err)
	}
	return out, "", nil
}

// maxKillSetTime bounds the replay of known escaped kernels. A kernel without a result counts as not refuted, which
// favours the probes that are already in the contract.
const maxKillSetTime = 30 * time.Second

// knownKills returns the escaped kernels that the generated probes refute, in a stable order.
func knownKills(cases []MicroCounterexampleSpec) []string {
	var out []string
	for _, mc := range cases {
		for _, sha := range mc.KilledSHAs {
			if !slices.Contains(out, sha) {
				out = append(out, sha)
			}
		}
	}
	return out
}

// measureKills replays probe on the cached sources of known escaped kernels and returns those that it refutes.
func measureKills(ctx context.Context, probe *OperatorContract, controlPath, cacheDir string, known []string, workDir string) []string {
	if cacheDir == "" {
		return nil
	}
	ctx, cancel := context.WithTimeout(ctx, maxKillSetTime)
	defer cancel()
	var out []string
	for _, sha := range known {
		path := filepath.Join(cacheDir, sha+".py")
		if _, err := os.Stat(path); err != nil {
			continue
		}
		// best-effort: a replay that fails counts as not refuted, which keeps the probes already in the contract.
		rep, err := RunMicroCounterexamples(ctx, probe, controlPath, path, workDir)
		if ctx.Err() != nil {
			break
		}
		if err == nil && !rep.Passed {
			out = append(out, sha)
		}
	}
	return out
}

// cegisSlotToFree reports whether the generated probes fill all slots and, if so, which one to replace with fresh.
// Exactly one probe has to go, so comparing every single removal finds the largest coverage. It returns -1 when no
// removal loses fewer kernels than leaving fresh out. A probe without recorded kills has an unknown value and stays.
func cegisSlotToFree(cases []MicroCounterexampleSpec, fresh MicroCounterexampleSpec, slots int) (int, bool) {
	var auto []int
	holders := make(map[string]int)
	for i, mc := range cases {
		if strings.HasPrefix(mc.Name, "cegis_") {
			auto = append(auto, i)
			for _, sha := range mc.KilledSHAs {
				holders[sha]++
			}
		}
	}
	if len(auto) < slots {
		return -1, false
	}
	leastLoss := 0
	for _, sha := range fresh.KilledSHAs {
		if holders[sha] == 0 {
			leastLoss++
		}
		holders[sha]++
	}
	drop := -1
	for _, i := range auto {
		if len(cases[i].KilledSHAs) == 0 {
			continue
		}
		loss := 0
		for _, sha := range cases[i].KilledSHAs {
			if holders[sha] == 1 {
				loss++
			}
		}
		if loss < leastLoss {
			drop, leastLoss = i, loss
		}
	}
	return drop, true
}
