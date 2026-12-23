package main

import (
	"flag"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/brief"
)

// optimizeOptions holds the parsed `optimize` flag values.
type optimizeOptions struct {
	// cfgKeys holds the lower-cased top-level keys that --config sets to a non-null value.
	cfgKeys                 map[string]bool
	ctrl                    string
	casesStr                string
	strategy                string
	budget                  int
	wallBudgetSec           int
	maxRepairs              int
	proposerKind            string
	proposerCmdJSON         string
	baseURL                 string
	model                   string
	kbDir                   string
	memRoot                 string
	hardwareDir             string
	hardwareProfile         string
	adapterSpec             string
	adapterCmdJSON          string
	outDir                  string
	skipT0                  bool
	timingMode              string
	flushBytes              int64
	cfgFile                 string
	stream                  bool
	chunkTimeout            time.Duration
	apiKeyEnv               string
	allowNoKey              bool
	prefetch                int
	batchSize               int
	maxBriefBytes           int
	archSpecPath            string
	enableRouter            bool
	rsiInterval             int
	stateFile               string
	disableThinking         bool
	plannerDisableThinking  bool
	disableThinkingOnRepair bool
	responseFormatJSON      bool
	thinkingBudget          int
	repairThinkingBudget    int
	enableCrossover         bool
	disableEarlyStop        bool
	devicesStr              string
	lintPolicyPath          string
	llmHeaders              headerFlags
	llmMaxTokens            int
	llmTemp                 float64
	llmExtraJSON            string
	reasoningEffort         string
	plannerModel            string
	plannerBaseURL          string
	plannerAPIKeyEnv        string
	plannerEffort           string
	plannerThinkingBudget   int
	planHorizon             int
	orchestratorMode        string
	prefixSession           bool
	thinkingDialect         string
	plannerThinkingDialect  string
	maxReasoningChars       int
	optResidentCmdJSON      string
	optDBPath               string
	optCampaignID           string
	optSealRoot             string
	rsiStateDir             string
	optUseToolLoop          bool
	maxToolTurns            int
	profilerBackend         string
	searchResidentT2        bool
	objectiveMode           string
	enableDropout           bool
	autoDay0Tune            bool
	day0MaxTrials           int
	t1PrunePct              float64
	t1AuditRate             float64
	adaptiveT2              bool
	hashlineEdits           bool
	guidedJSON              bool
	longHorizon             bool
	shortBudget             bool
	promotionRule           string
	guardrailPct            float64
	guardrailMaxPairs       int
	reuseResults            bool
	parallelCompile         bool
	ddminMaxTests           int
}

func defineOptimizeFlags(fs *flag.FlagSet, o *optimizeOptions) {
	fs.StringVar(&o.ctrl, "control", "", "control source file")
	fs.StringVar(&o.casesStr, "cases", "1", "comma-separated case IDs")
	fs.StringVar(&o.strategy, "strategy", "map-elites", "hillclimb|beam|mcts|map-elites|single-tree")
	fs.IntVar(&o.budget, "budget", 4, "outer search iterations")
	fs.IntVar(&o.wallBudgetSec, "wall-budget-sec", 0, "soft wall-clock budget in seconds; stops new iterations early so confirmChampion finishes (0 disables)")
	fs.IntVar(&o.maxRepairs, "max-repairs", 3, "bounded reflector max repair retries")
	fs.StringVar(&o.proposerKind, "proposer", "cmd", "cmd|openai|mock")
	fs.StringVar(&o.proposerCmdJSON, "proposer-cmd", "", "JSON array command for --proposer cmd")
	fs.StringVar(&o.baseURL, "llm-base-url", "", "OpenAI-compatible base URL")
	fs.StringVar(&o.model, "llm-model", "", "LLM model name")
	fs.StringVar(&o.kbDir, "kb-dir", "", "read-only knowledge base directory (auto-discovers KARSI_KB_DIR, ./kb, or bundle kb/)")
	fs.StringVar(&o.memRoot, "memory-root", "", "optional memory store root (defaults to <rsi-state-dir>/memory; 'none' disables)")
	fs.StringVar(&o.hardwareDir, "hardware-dir", "", "optional public hardware/profiles directory")
	fs.StringVar(&o.hardwareProfile, "hardware-profile", "", "optional hardware profile ID to merge into ArchSpec and ImmutablePrefix")
	fs.StringVar(&o.adapterSpec, "adapter-spec", "", "JSON spec path for adapter-cmd")
	fs.StringVar(&o.adapterCmdJSON, "adapter-cmd", "", "optional JSON array custom adapter")
	fs.StringVar(&o.outDir, "output-dir", "", "output directory")
	fs.BoolVar(&o.skipT0, "skip-t0", false, "skip T0 lint")
	fs.StringVar(&o.timingMode, "timing-mode", "cold", "cold|warm")
	fs.Int64Var(&o.flushBytes, "flush-bytes", 256<<20, "cold flush bytes")
	fs.StringVar(&o.cfgFile, "config", "", "optional JSON file with OptimizeConfig fields")
	fs.BoolVar(&o.stream, "stream", true, "enable SSE streaming with sliding chunk timeout for slow self-hosted LLMs")
	fs.DurationVar(&o.chunkTimeout, "chunk-timeout", 120*time.Second, "per-chunk SSE idle deadline")
	fs.StringVar(&o.apiKeyEnv, "api-key-env", "KARSI_LLM_API_KEY", "env var holding LLM API key")
	fs.BoolVar(&o.allowNoKey, "allow-no-api-key", false, "allow key-free self-hosted endpoints")
	fs.IntVar(&o.prefetch, "prefetch", 0, "async LLM prefetch depth (1 overlaps slow LLM generation N+1 with GPU eval N)")
	fs.IntVar(&o.batchSize, "batch-size", 2, "max proposals requested per LLM turn")
	fs.IntVar(&o.maxBriefBytes, "max-brief-bytes", brief.DefaultMaxBytes, "strict byte cap for single-turn brief")
	fs.StringVar(&o.archSpecPath, "arch-spec", "", "optional external hardware ArchSpec JSON")
	fs.BoolVar(&o.enableRouter, "enable-auto-router", false, "synthesize dispatch_router.json and dispatch_router.h")
	fs.IntVar(&o.rsiInterval, "rsi-dream-interval", 0, "run RSI dream->gate->apply every N episodes (0 disables)")
	fs.StringVar(&o.stateFile, "state-file", "", "optional checkpoint path for resume")
	fs.BoolVar(&o.disableThinking, "disable-thinking", false, "disable reasoning tokens on all Executor turns (preserves KV cache across turns)")
	fs.BoolVar(&o.plannerDisableThinking, "planner-disable-thinking", false, "disable reasoning tokens on all Planner turns")
	fs.BoolVar(&o.disableThinkingOnRepair, "disable-thinking-on-repair", true, "disable reasoning tokens on repair turns")
	fs.BoolVar(&o.responseFormatJSON, "response-format-json", false, "request JSON-object response format from OpenAI-compatible endpoints")
	fs.IntVar(&o.thinkingBudget, "thinking-budget", 0, "optional max_tokens cap for proposal turns")
	fs.IntVar(&o.repairThinkingBudget, "repair-thinking-budget", 0, "optional max_tokens cap for repair turns")
	fs.BoolVar(&o.enableCrossover, "enable-crossover", true, "attempt zero-LLM-turn orthogonal diff crossover on winners")
	fs.BoolVar(&o.disableEarlyStop, "disable-early-stop", false, "disable T1 shape early stopping")
	fs.StringVar(&o.devicesStr, "devices", "", "comma-separated GPU device indices (e.g. 0,1,2)")
	fs.StringVar(&o.lintPolicyPath, "lint-policy", "", "optional JSON PreflightPolicy for T0 lint")
	fs.Var(&o.llmHeaders, "llm-header", "extra HTTP header 'Name: value' for --proposer openai (repeatable)")
	fs.IntVar(&o.llmMaxTokens, "llm-max-tokens", 0, "optional max_tokens for every LLM call")
	fs.Float64Var(&o.llmTemp, "llm-temperature", -1, "optional sampling temperature (default: proposer default)")
	fs.StringVar(&o.llmExtraJSON, "llm-extra-body", "", "optional JSON object merged into the chat/completions body")
	fs.StringVar(&o.reasoningEffort, "reasoning-effort", "", "optional reasoning_effort (low|medium|high) for Executor")
	fs.StringVar(&o.plannerModel, "planner-model", "", "optional Planner model name enabling Plan-Execute orchestration")
	fs.StringVar(&o.plannerBaseURL, "planner-base-url", "", "optional Planner OpenAI-compatible base URL (defaults to --llm-base-url)")
	fs.StringVar(&o.plannerAPIKeyEnv, "planner-api-key-env", "", "optional Planner API key env var (defaults to --api-key-env)")
	fs.StringVar(&o.plannerEffort, "planner-reasoning-effort", "", "optional Planner reasoning_effort (low|medium|high)")
	fs.IntVar(&o.plannerThinkingBudget, "planner-thinking-budget", 0, "optional Planner max_tokens cap")
	fs.IntVar(&o.planHorizon, "plan-horizon", 0, "steps per plan in Plan-Execute mode (default 3)")
	fs.StringVar(&o.orchestratorMode, "orchestrator-mode", "auto", "auto|agent|plan-execute|pipelined|sequential")
	fs.BoolVar(&o.prefixSession, "prefix-session", true, "enable append-only PrefixSession for >=97% warm KV cache hit")
	fs.StringVar(&o.thinkingDialect, "thinking-dialect", "auto", "auto|thinking_obj|vllm_kwargs|reasoning_effort|none")
	fs.StringVar(&o.plannerThinkingDialect, "planner-thinking-dialect", "auto", "auto|thinking_obj|vllm_kwargs|reasoning_effort|none")
	fs.IntVar(&o.maxReasoningChars, "max-reasoning-chars", 0, "abort runaway reasoning streams after N chars with no content (0 disables)")
	fs.StringVar(&o.optResidentCmdJSON, "resident-cmd", "", "optional JSON array persistent T1 worker (T2 stays isolated)")
	fs.StringVar(&o.optDBPath, "db", "", "optional SQLite store DB path (defaults to <rsi-state-dir>/karsi.db; 'none' disables)")
	fs.StringVar(&o.optCampaignID, "campaign-id", "default", "campaign ID used when --db is set")
	fs.StringVar(&o.optSealRoot, "seal-root", "", "optional root dir to verify sealed campaign manifest before running")
	fs.StringVar(&o.rsiStateDir, "rsi-state-dir", "", "state directory for evolved verifier_rules.json and default learning stores (default .karsi-rsi-state; 'none' disables)")
	fs.BoolVar(&o.optUseToolLoop, "use-tool-loop", false, "enable unified L3 tool micro-loop orchestrator with quick_eval/profile_kernel tools")
	fs.IntVar(&o.maxToolTurns, "max-tool-turns", 8, "max tool micro-loop turns per iteration (1..16)")
	fs.StringVar(&o.profilerBackend, "profiler-backend", "", "optional profiler backend for profile_kernel tool (rocprofv3|ncu|nsys|mcprofiler|resident)")
	fs.BoolVar(&o.searchResidentT2, "resident-t2", false, "use persistent resident worker for in-loop T2 timing; needs --monitor noop, other monitors keep fresh processes (confirmChampion stays fresh-process isolated)")
	fs.StringVar(&o.objectiveMode, "objective-mode", "total_time", "selection objective mode: total_time|geomean")
	fs.BoolVar(&o.enableDropout, "enable-dropout", false, "run Optimization Dropout pass to prune zero-gain hunks before confirmChampion")
	fs.BoolVar(&o.autoDay0Tune, "auto-day0-tune", true, "run Day-0 zero-LLM knob discovery sweep before LLM Turn 0")
	fs.IntVar(&o.day0MaxTrials, "day0-max-trials", 12, "max trials for Day-0 zero-LLM knob sweep")
	fs.Float64Var(&o.t1PrunePct, "t1-prune-pct", -2.0, "T1 regression pruning threshold % (0 disables)")
	fs.Float64Var(&o.t1AuditRate, "t1-audit-rate", 0.10, "deterministic fraction of T1-pruned candidates audited at T2")
	fs.BoolVar(&o.adaptiveT2, "adaptive-t2", true, "auto-escalate <2% gains to >=8 pairs and fast-path >=20% gains")
	fs.BoolVar(&o.hashlineEdits, "hashline-edits", true, "enable LINE#HASH anchors in PrefixSession for compact edits")
	fs.BoolVar(&o.guidedJSON, "guided-json", false, "constrain replies with json_schema/guided_json; off by default because some backends corrupt keys under a schema")
	fs.BoolVar(&o.longHorizon, "long-horizon", true, "enable evo Population/BehaviorGrid/PUCT & Bandit warm-start")
	fs.BoolVar(&o.shortBudget, "short-budget", false, "short-budget (8-15 steps) search preset: single-tree lineage, no 6-arm cold-start sweep, K=2 stagnation prune, crossover off by default")
	fs.StringVar(&o.promotionRule, "promotion-rule", "strict", "T2 acceptance rule: strict (one NOISY case rejects) or guardrail (significant total gain, no case slower than --guardrail-pct)")
	fs.Float64Var(&o.guardrailPct, "guardrail-pct", 3.0, "guardrail rule: largest slowdown % that every case must exclude")
	fs.IntVar(&o.guardrailMaxPairs, "guardrail-max-pairs", 16, "guardrail rule: max pairs per case after top-ups")
	fs.BoolVar(&o.reuseResults, "reuse-results", false, "reuse the T2 result of an earlier candidate with the same native binary (never for the champion re-test)")
	fs.BoolVar(&o.parallelCompile, "parallel-compile", false, "compile sweep trials in parallel before the first one is timed")
	fs.IntVar(&o.ddminMaxTests, "ddmin-max-tests", 0, "max correctness checks to isolate the faulty part of a wrong edit (0 disables; 8 is a good start)")
}
