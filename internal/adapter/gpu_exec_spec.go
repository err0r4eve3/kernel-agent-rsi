package adapter

import (
	"runtime"
	"strings"
)

// CmdAdapterSpec configures a pure-Go, process-isolated external GPU adapter
// (e.g. nvcc/CUDA, ROCm/HIP, Triton CLI) where compile, reference generation,
// correctness checking, and timing each run in separate OS process groups.
type CmdAdapterSpec struct {
	CompileCmd         []string `json:"compile_cmd,omitempty"`
	ReferenceCmd       []string `json:"reference_cmd,omitempty"`
	ReferenceMultiCmd  []string `json:"reference_multi_cmd,omitempty"`
	CheckCmd           []string `json:"check_cmd,omitempty"`
	CheckMultiCmd      []string `json:"check_multi_cmd,omitempty"`
	SanitizerCmd       []string `json:"sanitizer_cmd,omitempty"`
	BenchCmd           []string `json:"bench_cmd"`
	BenchMultiCmd      []string `json:"bench_multi_cmd,omitempty"`
	BenchGraphCmd      []string `json:"bench_graph_cmd,omitempty"`
	BenchGraphMultiCmd []string `json:"bench_graph_multi_cmd,omitempty"`
	GraphReplayReps    int      `json:"graph_replay_reps,omitempty"`
	GraphReplayCases   []int    `json:"graph_replay_cases,omitempty"`
	FlushCmd           []string `json:"flush_cmd,omitempty"`
	SandboxWrapper     []string `json:"sandbox_wrapper,omitempty"`
	RefCacheDir        string   `json:"ref_cache_dir,omitempty"`
	StructuredErrors   bool     `json:"structured_errors,omitempty"`
	TimeoutSec         int      `json:"timeout_sec,omitempty"`
	// CompileTimeoutSec optionally bounds compile_cmd below timeout_sec: the compiler runs while the GPU lock is
	// held, so a source that compiles for minutes blocks every other evaluation.
	CompileTimeoutSec int      `json:"compile_timeout_sec,omitempty"`
	IsolateEnv        []string `json:"isolate_env,omitempty"`
	MinFreeMemMB      int      `json:"min_free_mem_mb,omitempty"`
	MaxRunnableProcs  int      `json:"max_runnable_procs,omitempty"`
	// HarnessFiles lists framework-owned files (check/bench drivers, tolerances, reference
	// data generators). Their combined SHA-256 is part of every check cache key and is
	// reported as harness_sha256, so the candidate cannot silently ship its own judge.
	HarnessFiles []string `json:"harness_files,omitempty"`
	// RecheckEveryMeasure restores the pre-v0.10 behaviour of re-running check_cmd and
	// sanitizer_cmd inside every timing process. Off by default: a passing check is cached
	// per (native binary, case, mode, seed, harness) and reused by later measure calls.
	RecheckEveryMeasure bool `json:"recheck_every_measure,omitempty"`
	// CandidateBeforeRef runs CandidatePreflightCmd (when set) before ReferenceCmd on ref cache miss,
	// preventing candidate code from reading residual reference outputs left in device memory.
	CandidateBeforeRef    bool     `json:"candidate_before_ref,omitempty"`
	CandidatePreflightCmd []string `json:"candidate_preflight_cmd,omitempty"`
	// InspectCmd is optional. It prints a WorkloadReport as JSON for the comma-separated {cases}: the shape,
	// stride, valid share and value range of the real inputs, which the agent cannot see otherwise.
	InspectCmd []string `json:"inspect_workloads_cmd,omitempty"`
	// ProfileCmd is optional. It executes a single {source} on {case} (optionally writing lowered IR
	// into {cache_dir}) and prints a hotspot/bandwidth/resource summary; vendor profilers wrap this command.
	ProfileCmd []string `json:"profile_cmd,omitempty"`
	// ShiftingAllocSeed > 0 injects a deterministic 256B-aligned KARSI_ALLOC_OFFSET_BYTES per run
	// to defeat data_ptr() address-keyed memoization caches.
	ShiftingAllocSeed int `json:"shifting_alloc_seed,omitempty"`
	// ArtifactExt overrides the filename extension appended to cached compiled artifacts
	// (e.g. ".so"). When empty, Python harness bridges that pass {artifact} as an argument
	// rather than executing it as argv[0] automatically receive ".so" (".pyd" on Windows)
	// so stdlib importlib.util.spec_from_file_location discovers the C/CUDA/MACA extension.
	ArtifactExt string `json:"artifact_ext,omitempty"`
	// EnforceThreadGuard snapshots process threads before/after candidate execution via internal/probe.
	EnforceThreadGuard bool `json:"enforce_thread_guard,omitempty"`
}

func resolvedArtifactExt(spec CmdAdapterSpec) string {
	if ext := strings.TrimSpace(spec.ArtifactExt); ext != "" {
		if !strings.HasPrefix(ext, ".") {
			return "." + ext
		}
		return ext
	}
	if len(spec.CompileCmd) == 0 {
		return ""
	}
	cmds := [][]string{
		spec.CheckCmd,
		spec.CheckMultiCmd,
		spec.BenchCmd,
		spec.BenchMultiCmd,
		spec.BenchGraphCmd,
		spec.BenchGraphMultiCmd,
		spec.SanitizerCmd,
	}
	for _, cmd := range cmds {
		if len(cmd) > 0 && strings.TrimSpace(cmd[0]) == "{artifact}" {
			return ""
		}
	}
	usesPython := false
	passesArtifactArg := false
	for _, cmd := range cmds {
		for i, tok := range cmd {
			low := strings.ToLower(strings.TrimSpace(tok))
			if strings.Contains(low, "python") || strings.HasSuffix(low, ".py") {
				usesPython = true
			}
			if i > 0 && strings.Contains(tok, "{artifact}") {
				passesArtifactArg = true
			}
		}
	}
	if usesPython && passesArtifactArg {
		if runtime.GOOS == "windows" {
			return ".pyd"
		}
		return ".so"
	}
	return ""
}

func graphReplayReps(spec CmdAdapterSpec) int {
	if spec.GraphReplayReps > 0 {
		return spec.GraphReplayReps
	}
	return 20
}

func caseAllowedForGraphReplay(spec CmdAdapterSpec, caseID int) bool {
	if len(spec.GraphReplayCases) == 0 {
		return true
	}
	for _, id := range spec.GraphReplayCases {
		if id == caseID {
			return true
		}
	}
	return false
}

// ShouldUseGraphReplay returns true ONLY in warm timing mode when a graph replay command
// is configured and the case is eligible. Cold timing strictly forbids graph replay.
func ShouldUseGraphReplay(spec CmdAdapterSpec, timingMode string, caseID int) bool {
	if strings.ToLower(strings.TrimSpace(timingMode)) != "warm" {
		return false
	}
	if len(spec.BenchGraphCmd) == 0 {
		return false
	}
	return caseAllowedForGraphReplay(spec, caseID)
}

// ShouldUseGraphReplayMulti returns true ONLY in warm timing mode when a multi-case graph
// replay command is configured and every case in the batch is eligible.
func ShouldUseGraphReplayMulti(spec CmdAdapterSpec, timingMode string, cases []int) bool {
	if strings.ToLower(strings.TrimSpace(timingMode)) != "warm" {
		return false
	}
	if len(spec.BenchGraphMultiCmd) == 0 || len(cases) == 0 {
		return false
	}
	for _, cid := range cases {
		if !caseAllowedForGraphReplay(spec, cid) {
			return false
		}
	}
	return true
}

// compilePerCase reports whether the compile command specializes on the case ID.
func compilePerCase(compileCmd []string) bool {
	for _, a := range compileCmd {
		if strings.Contains(a, "{case}") {
			return true
		}
	}
	return false
}
