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
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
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
	Promoted        bool             `json:"promoted"`
	AlreadyCaught   bool             `json:"already_caught,omitempty"`
	AddedCaseName   string           `json:"added_case_name,omitempty"`
	PreconditionID  string           `json:"precondition_id,omitempty"`
	ShrunkDimension string           `json:"shrunk_dimension,omitempty"`
	SkipReason      string           `json:"skip_reason,omitempty"`
	Contract        OperatorContract `json:"contract"`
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
	task := memory.CanonicalTaskName(opts.Task)
	if task == "" {
		task = memory.CanonicalTaskName(opts.ControlPath)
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
		cegisCount := 0
		for _, mc := range opts.ExistingContract.MicroCases {
			if strings.HasPrefix(mc.Name, "cegis_") {
				cegisCount++
			}
		}
		if cegisCount >= maxCEGISAutoCases {
			rep.SkipReason = "cegis micro_case cap reached"
			rep.Contract = *opts.ExistingContract
			return rep, nil
		}
	}

	if !strings.EqualFold(filepath.Ext(opts.ControlPath), ".py") || !strings.EqualFold(filepath.Ext(opts.EscapedCandidatePath), ".py") {
		rep.SkipReason = "non-python kernel requires adapter harness"
		return rep, nil
	}

	// 2. Run isolated deterministic binary delta-shrinker subprocess.
	shrunk, skipped, err := runIsolatedPythonCEGISShrinker(ctx, opts, workDir)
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
		return rep, nil
	}

	// 3. Assemble candidate contract and verify both Must-Kill separation and Zero-FP soundness.
	caseName := strings.TrimSpace(shrunk.CaseName)
	if caseName == "" {
		candBytes, rerr := os.ReadFile(opts.EscapedCandidatePath)
		if rerr != nil {
			return rep, rerr
		}
		candSum := sha256.Sum256(candBytes)
		caseName = "cegis_" + hex.EncodeToString(candSum[:4])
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
	rep.PreconditionID = preID
	rep.ShrunkDimension = shrunk.ShrunkDimension
	return rep, nil
}

func runIsolatedPythonCEGISShrinker(ctx context.Context, opts CEGISPromoteOptions, workDir string) (cegisShrinkPayload, string, error) {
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
	if opts.ExistingContract != nil {
		for i, mc := range opts.ExistingContract.MicroCases {
			if strings.Contains(mc.ScriptBody, "make_micro_counterexamples") {
				existingScript := filepath.Join(workDir, fmt.Sprintf("existing_mc_%d.py", i))
				if werr := proc.WriteFileAtomic(existingScript, []byte(mc.ScriptBody), 0o644); werr == nil {
					argv = append(argv, "--existing-script", existingScript)
					break
				}
			}
		}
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
