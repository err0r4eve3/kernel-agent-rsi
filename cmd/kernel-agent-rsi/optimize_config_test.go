package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
)

func TestEnableToolMicroLoopStickySession(t *testing.T) {
	ocfg := &search.OptimizeConfig{ControlPath: "/tmp/op/mla_decode.py"}
	prop := &search.OpenAICompatProposer{BaseURL: "http://127.0.0.1:8000/v1", Model: "glm-5.3"}
	enableToolMicroLoop(ocfg, prop)
	if ocfg.OrchestrateClient == nil {
		t.Fatal("expected OrchestrateClient to be initialized")
	}
	sp := ocfg.OrchestrateClient.Roles["strong_proposer"]
	fw := ocfg.OrchestrateClient.Roles["fast_worker"]
	if sp.SessionHeader != "x-opencode-session" || !strings.HasPrefix(sp.StickySessionID, "karsi-tl-") {
		t.Fatalf("expected auto sticky session, got header=%q id=%q", sp.SessionHeader, sp.StickySessionID)
	}
	if sp.StickySessionID != fw.StickySessionID {
		t.Fatalf("expected all tool-loop roles to share sticky session ID: %q vs %q", sp.StickySessionID, fw.StickySessionID)
	}

	// Explicit session header must not be overwritten.
	ocfg2 := &search.OptimizeConfig{ControlPath: "/tmp/op/mla_decode.py"}
	prop2 := &search.OpenAICompatProposer{
		BaseURL:      "http://127.0.0.1:8000/v1",
		Model:        "glm-5.3",
		ExtraHeaders: map[string]string{"X-OpenCode-Session": "custom-sess-123"},
	}
	enableToolMicroLoop(ocfg2, prop2)
	sp2 := ocfg2.OrchestrateClient.Roles["strong_proposer"]
	if sp2.StickySessionID != "" || sp2.ExtraHeaders["X-OpenCode-Session"] != "custom-sess-123" {
		t.Fatalf("expected explicit session header to be preserved, got sticky=%q headers=%v", sp2.StickySessionID, sp2.ExtraHeaders)
	}
}

func mergedOptimizeConfig(t *testing.T, cfgJSON string, args ...string) search.OptimizeConfig {
	t.Helper()
	path := filepath.Join(t.TempDir(), "optimize.json")
	if err := os.WriteFile(path, []byte(cfgJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	o, setFlags := parseOptimizeFlags(append([]string{"--config", path}, args...))
	ocfg, err := loadOptimizeConfig(o, setFlags)
	if err != nil {
		t.Fatal(err)
	}
	if err := mergeSearchFlags(&ocfg, o, setFlags); err != nil {
		t.Fatal(err)
	}
	if err := mergeRuntimeFlags(&ocfg, o, setFlags); err != nil {
		t.Fatal(err)
	}
	mergeAgentFlags(&ocfg, o, setFlags)
	if setFlags["use-tool-loop"] {
		ocfg.UseToolMicroLoop = o.optUseToolLoop
	}
	return ocfg
}

type optimizeGates struct {
	Crossover, AdaptiveT2, Hashline, GuidedJSON, LongHorizon bool
	PrunePct, AuditRate                                      float64
}

func gatesOf(c search.OptimizeConfig) optimizeGates {
	return optimizeGates{
		c.EnableCrossover, c.AdaptiveT2, c.EnableHashlineEdits, c.EnableGuidedJSON, c.EnableLongHorizon,
		c.T1PruneMaxRegressionPct, c.T1PruneAuditRate,
	}
}

func TestOptimizeShortBudgetPreset(t *testing.T) {
	// Default without --short-budget stays unchanged.
	defCfg := mergedOptimizeConfig(t, `{}`)
	if defCfg.ShortBudget {
		t.Fatalf("expected ShortBudget=false by default")
	}
	if defCfg.Strategy != search.StrategyMAPElites {
		t.Fatalf("expected default strategy map-elites, got %q", defCfg.Strategy)
	}
	if !defCfg.EnableCrossover {
		t.Fatalf("expected default EnableCrossover=true")
	}
	if defCfg.MaxRepairAttempts != 3 {
		t.Fatalf("expected default MaxRepairAttempts=3, got %d", defCfg.MaxRepairAttempts)
	}

	// CLI --short-budget applies preset defaults when config is silent.
	sbCfg := mergedOptimizeConfig(t, `{}`, "--short-budget")
	if !sbCfg.ShortBudget || sbCfg.Strategy != search.StrategySingleTree || sbCfg.EnableCrossover || sbCfg.MaxRepairAttempts != 1 {
		t.Fatalf("unexpected short-budget preset: ShortBudget=%v Strategy=%q Crossover=%v MaxRepairs=%d",
			sbCfg.ShortBudget, sbCfg.Strategy, sbCfg.EnableCrossover, sbCfg.MaxRepairAttempts)
	}

	// Explicit CLI overrides win over the preset.
	ovCfg := mergedOptimizeConfig(t, `{}`, "--short-budget", "--strategy", "mcts", "--enable-crossover", "--max-repairs", "2")
	if !ovCfg.ShortBudget || ovCfg.Strategy != search.StrategyMCTS || !ovCfg.EnableCrossover || ovCfg.MaxRepairAttempts != 2 {
		t.Fatalf("explicit flags should override short-budget preset: ShortBudget=%v Strategy=%q Crossover=%v MaxRepairs=%d",
			ovCfg.ShortBudget, ovCfg.Strategy, ovCfg.EnableCrossover, ovCfg.MaxRepairAttempts)
	}

	// JSON short_budget=true preserves explicit JSON enable_crossover=true; short_budget=false changes nothing.
	jsonOn := mergedOptimizeConfig(t, `{"short_budget":true,"enable_crossover":true}`)
	if !jsonOn.ShortBudget || jsonOn.Strategy != search.StrategySingleTree || !jsonOn.EnableCrossover || jsonOn.MaxRepairAttempts != 1 {
		t.Fatalf("unexpected JSON short_budget=true merge: ShortBudget=%v Strategy=%q Crossover=%v MaxRepairs=%d",
			jsonOn.ShortBudget, jsonOn.Strategy, jsonOn.EnableCrossover, jsonOn.MaxRepairAttempts)
	}
	jsonOff := mergedOptimizeConfig(t, `{"short_budget":false}`)
	if jsonOff.ShortBudget || jsonOff.Strategy != search.StrategyMAPElites || !jsonOff.EnableCrossover || jsonOff.MaxRepairAttempts != 3 {
		t.Fatalf("JSON short_budget=false should keep standard defaults: %+v", jsonOff)
	}
}

func TestOptimizeConfigFalseAndZeroOverrideFlagDefaults(t *testing.T) {
	const off = `{"enable_crossover":false,"adaptive_t2":false,"enable_hashline_edits":false,
		"enable_guided_json":false,"enable_long_horizon":false,
		"t1_prune_max_regression_pct":0,"t1_prune_audit_rate":0}`
	const null = `{"enable_crossover":null,"adaptive_t2":null,"enable_hashline_edits":null,
		"enable_guided_json":null,"enable_long_horizon":null,
		"t1_prune_max_regression_pct":null,"t1_prune_audit_rate":null}`
	defaults := optimizeGates{true, true, true, false, true, -2.0, 0.10}
	for _, tc := range []struct {
		name, cfg string
		args      []string
		want      optimizeGates
	}{
		{"config off", off, nil, optimizeGates{}},
		{"config silent", `{}`, nil, defaults},
		{"config null", null, nil, defaults},
		{"config key in other case", `{"Adaptive_T2":false}`, nil,
			optimizeGates{true, false, true, false, true, -2.0, 0.10}},
		{"flags beat config", off, []string{"--enable-crossover", "--adaptive-t2", "--hashline-edits",
			"--guided-json", "--long-horizon", "--t1-prune-pct=-5", "--t1-audit-rate=0.5"},
			optimizeGates{true, true, true, true, true, -5, 0.5}},
		{"flag off beats config on", `{"adaptive_t2":true}`, []string{"--adaptive-t2=false"},
			optimizeGates{true, false, true, false, true, -2.0, 0.10}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := gatesOf(mergedOptimizeConfig(t, tc.cfg, tc.args...)); got != tc.want {
				t.Errorf("got %+v, want %+v", got, tc.want)
			}
		})
	}
}

// flagToConfigField maps every optimize CLI flag backed by search.OptimizeConfig to its struct field name.
var flagToConfigField = map[string]string{
	"control":             "ControlPath",
	"cases":               "Cases",
	"strategy":            "Strategy",
	"budget":              "Budget",
	"wall-budget-sec":     "WallBudgetSec",
	"max-repairs":         "MaxRepairAttempts",
	"prefetch":            "PrefetchDepth",
	"batch-size":          "BatchSize",
	"max-brief-bytes":     "MaxBriefBytes",
	"output-dir":          "OutputDir",
	"state-file":          "StateFile",
	"rsi-dream-interval":  "RSIDreamInterval",
	"enable-auto-router":  "EnableAutoRouter",
	"enable-crossover":    "EnableCrossover",
	"disable-early-stop":  "DisableEarlyStop",
	"devices":             "DeviceIndices",
	"skip-t0":             "SkipT0",
	"timing-mode":         "TimingMode",
	"flush-bytes":         "FlushBytes",
	"orchestrator-mode":   "OrchestratorMode",
	"prefix-session":      "EnablePrefixSession",
	"plan-horizon":        "PlanHorizon",
	"auto-day0-tune":      "AutoDay0Tune",
	"day0-max-trials":     "Day0MaxTrials",
	"t1-prune-pct":        "T1PruneMaxRegressionPct",
	"t1-audit-rate":       "T1PruneAuditRate",
	"adaptive-t2":         "AdaptiveT2",
	"hashline-edits":      "EnableHashlineEdits",
	"guided-json":         "EnableGuidedJSON",
	"long-horizon":        "EnableLongHorizon",
	"use-tool-loop":       "UseToolMicroLoop",
	"max-tool-turns":      "MaxToolTurns",
	"profiler-backend":    "ProfilerBackend",
	"resident-t2":         "SearchResidentT2",
	"objective-mode":      "ObjectiveMode",
	"enable-dropout":      "EnableDropout",
	"campaign-id":         "CampaignID",
	"seal-root":           "SealRoot",
	"rsi-state-dir":       "VerifierRulesDir",
	"memory-root":         "MemoryRoot",
	"arch-spec":           "ArchSpec",
	"hardware-dir":        "HardwareDir",
	"hardware-profile":    "HardwareProfileID",
	"lint-policy":         "LintPolicy",
	"resident-cmd":        "ResidentCmd",
	"short-budget":        "ShortBudget",
	"promotion-rule":      "PromotionRule",
	"guardrail-pct":       "GuardrailPct",
	"guardrail-max-pairs": "GuardrailMaxPairs",
	"reuse-results":       "ReuseResults",
	"parallel-compile":    "ParallelCompile",
	"ddmin-max-tests":     "DdminMaxTests",
}

// nonConfigFlags lists optimize CLI flags that are consumed by CLI wiring rather than stored directly in OptimizeConfig JSON.
var nonConfigFlags = map[string]bool{
	"config":                     true,
	"proposer":                   true,
	"proposer-cmd":               true,
	"llm-base-url":               true,
	"llm-model":                  true,
	"llm-header":                 true,
	"llm-max-tokens":             true,
	"llm-temperature":            true,
	"llm-extra-body":             true,
	"kb-dir":                     true,
	"adapter-spec":               true,
	"adapter-cmd":                true,
	"stream":                     true,
	"chunk-timeout":              true,
	"api-key-env":                true,
	"allow-no-api-key":           true,
	"disable-thinking":           true,
	"planner-disable-thinking":   true,
	"disable-thinking-on-repair": true,
	"response-format-json":       true,
	"thinking-budget":            true,
	"repair-thinking-budget":     true,
	"reasoning-effort":           true,
	"planner-model":              true,
	"planner-base-url":           true,
	"planner-api-key-env":        true,
	"planner-reasoning-effort":   true,
	"planner-thinking-budget":    true,
	"thinking-dialect":           true,
	"planner-thinking-dialect":   true,
	"max-reasoning-chars":        true,
	"db":                         true,
}

func jsonTagName(f reflect.StructField) string {
	tag := f.Tag.Get("json")
	if tag == "" || tag == "-" {
		return ""
	}
	name, _, _ := strings.Cut(tag, ",")
	return name
}

func TestEveryOptimizeConfigFlagHonorsZeroAndOverride(t *testing.T) {
	fs := flag.NewFlagSet("optimize-contract", flag.ContinueOnError)
	opts := &optimizeOptions{}
	defineOptimizeFlags(fs, opts)

	cfgType := reflect.TypeOf(search.OptimizeConfig{})
	byJSON := map[string]string{}
	for i := 0; i < cfgType.NumField(); i++ {
		f := cfgType.Field(i)
		if name := jsonTagName(f); name != "" {
			byJSON[name] = f.Name
		}
	}

	// 1. Completeness: every registered flag must be classified, and no JSON-matching flag may be misclassified.
	flags := map[string]*flag.Flag{}
	fs.VisitAll(func(f *flag.Flag) {
		flags[f.Name] = f
		_, mapped := flagToConfigField[f.Name]
		nonCfg := nonConfigFlags[f.Name]
		if !mapped && !nonCfg {
			t.Fatalf("optimize flag %q is neither in flagToConfigField nor nonConfigFlags; classify it so zero/override checks stay complete", f.Name)
		}
		if mapped && nonCfg {
			t.Fatalf("optimize flag %q appears in both flagToConfigField and nonConfigFlags", f.Name)
		}
		norm := strings.ReplaceAll(f.Name, "-", "_")
		if field, ok := byJSON[norm]; ok && !mapped {
			t.Fatalf("optimize flag %q matches OptimizeConfig JSON field %q (%s) but is missing from flagToConfigField", f.Name, norm, field)
		}
	})

	// 2. Zero preservation, explicit false override, and explicit CLI override for every mapped flag.
	for flagName, fieldName := range flagToConfigField {
		f, ok := flags[flagName]
		if !ok {
			t.Fatalf("flagToConfigField references unknown flag %q", flagName)
		}
		sf, ok := cfgType.FieldByName(fieldName)
		if !ok {
			t.Fatalf("flagToConfigField[%q] references unknown OptimizeConfig field %q", flagName, fieldName)
		}
		jsonKey := jsonTagName(sf)
		if jsonKey == "" {
			// CLI-only fields wired separately (e.g. use-tool-loop? No, all mapped fields have json tags except if omitted).
			continue
		}
		if flagName == "campaign-id" || flagName == "seal-root" || flagName == "rsi-state-dir" || flagName == "memory-root" {
			// Wired in attachOptimizeStore / resolvePersistentLearningPaths.
			continue
		}

		// Zero / false preservation when --config explicitly sets zero and CLI omits the flag.
		switch sf.Type.Kind() {
		case reflect.Bool:
			cfgTrue, _ := json.Marshal(map[string]any{jsonKey: true})
			cfgFalse, _ := json.Marshal(map[string]any{jsonKey: false})
			gotFalse := reflect.ValueOf(mergedOptimizeConfig(t, string(cfgFalse))).FieldByName(fieldName).Bool()
			if gotFalse {
				t.Errorf("flag %q: --config {%q:false} was overwritten to true", flagName, jsonKey)
			}
			gotOff := reflect.ValueOf(mergedOptimizeConfig(t, string(cfgTrue), fmt.Sprintf("--%s=false", flagName))).FieldByName(fieldName).Bool()
			if gotOff {
				t.Errorf("flag %q: CLI --%s=false failed to override --config {%q:true}", flagName, flagName, jsonKey)
			}
			gotOn := reflect.ValueOf(mergedOptimizeConfig(t, string(cfgFalse), fmt.Sprintf("--%s=true", flagName))).FieldByName(fieldName).Bool()
			if !gotOn {
				t.Errorf("flag %q: CLI --%s=true failed to override --config {%q:false}", flagName, flagName, jsonKey)
			}
		case reflect.Ptr:
			if sf.Type.Elem().Kind() == reflect.Bool {
				cfgTrue, _ := json.Marshal(map[string]any{jsonKey: true})
				cfgFalse, _ := json.Marshal(map[string]any{jsonKey: false})
				gotFalse := reflect.ValueOf(mergedOptimizeConfig(t, string(cfgFalse))).FieldByName(fieldName)
				if gotFalse.IsNil() || gotFalse.Elem().Bool() {
					t.Errorf("flag %q: --config {%q:false} was not preserved", flagName, jsonKey)
				}
				gotOff := reflect.ValueOf(mergedOptimizeConfig(t, string(cfgTrue), fmt.Sprintf("--%s=false", flagName))).FieldByName(fieldName)
				if gotOff.IsNil() || gotOff.Elem().Bool() {
					t.Errorf("flag %q: CLI --%s=false failed to override --config {%q:true}", flagName, flagName, jsonKey)
				}
				gotOn := reflect.ValueOf(mergedOptimizeConfig(t, string(cfgFalse), fmt.Sprintf("--%s=true", flagName))).FieldByName(fieldName)
				if gotOn.IsNil() || !gotOn.Elem().Bool() {
					t.Errorf("flag %q: CLI --%s=true failed to override --config {%q:false}", flagName, flagName, jsonKey)
				}
			}
		case reflect.Int, reflect.Int64:
			if f.DefValue != "0" && f.DefValue != "" {
				cfgZero, _ := json.Marshal(map[string]any{jsonKey: 0})
				gotZero := reflect.ValueOf(mergedOptimizeConfig(t, string(cfgZero))).FieldByName(fieldName).Int()
				if gotZero != 0 {
					t.Errorf("flag %q (default %s): --config {%q:0} was overwritten to %d", flagName, f.DefValue, jsonKey, gotZero)
				}
			}
			cfgBase, _ := json.Marshal(map[string]any{jsonKey: 7})
			gotCLI := reflect.ValueOf(mergedOptimizeConfig(t, string(cfgBase), fmt.Sprintf("--%s=13", flagName))).FieldByName(fieldName).Int()
			if gotCLI != 13 {
				t.Errorf("flag %q: CLI --%s=13 got %d, want 13", flagName, flagName, gotCLI)
			}
		case reflect.Float64:
			if dv, err := strconv.ParseFloat(f.DefValue, 64); err == nil && dv != 0 {
				cfgZero, _ := json.Marshal(map[string]any{jsonKey: 0})
				gotZero := reflect.ValueOf(mergedOptimizeConfig(t, string(cfgZero))).FieldByName(fieldName).Float()
				if gotZero != 0 {
					t.Errorf("flag %q (default %s): --config {%q:0} was overwritten to %v", flagName, f.DefValue, jsonKey, gotZero)
				}
			}
			cfgBase, _ := json.Marshal(map[string]any{jsonKey: -1.5})
			gotCLI := reflect.ValueOf(mergedOptimizeConfig(t, string(cfgBase), fmt.Sprintf("--%s=0.25", flagName))).FieldByName(fieldName).Float()
			if gotCLI != 0.25 {
				t.Errorf("flag %q: CLI --%s=0.25 got %v, want 0.25", flagName, flagName, gotCLI)
			}
		case reflect.String:
			cfgBase, _ := json.Marshal(map[string]any{jsonKey: "from-cfg"})
			gotCLI := reflect.ValueOf(mergedOptimizeConfig(t, string(cfgBase), fmt.Sprintf("--%s=from-cli", flagName))).FieldByName(fieldName).String()
			if gotCLI != "from-cli" {
				t.Errorf("flag %q: CLI --%s=from-cli got %q, want from-cli", flagName, flagName, gotCLI)
			}
		case reflect.Slice:
			if sf.Type.Elem().Kind() == reflect.Int {
				cfgBase, _ := json.Marshal(map[string]any{jsonKey: []int{1, 2}})
				got := mergedOptimizeConfig(t, string(cfgBase), fmt.Sprintf("--%s=3,4", flagName))
				sl := reflect.ValueOf(got).FieldByName(fieldName).Interface().([]int)
				if len(sl) != 2 || sl[0] != 3 || sl[1] != 4 {
					t.Errorf("flag %q: CLI --%s=3,4 got %v, want [3 4]", flagName, flagName, sl)
				}
			}
		}
	}
}

func TestOptimizeDefaultCrossRunLearningPaths(t *testing.T) {
	tmp := t.TempDir()
	var ocfg search.OptimizeConfig
	ocfg.OutputDir = tmp
	o := &optimizeOptions{}
	mem, db, rules := resolvePersistentLearningPaths(&ocfg, o, map[string]bool{})
	if !strings.HasPrefix(mem, tmp) || !strings.HasPrefix(db, tmp) || rules != ".karsi-rsi-state" {
		t.Fatalf("expected temp-isolated default stores and .karsi-rsi-state rules, got mem=%q db=%q rules=%q", mem, db, rules)
	}
	oOff := &optimizeOptions{memRoot: "none", optDBPath: "none", rsiStateDir: "none"}
	mem2, db2, rules2 := resolvePersistentLearningPaths(&ocfg, oOff, map[string]bool{"memory-root": true, "db": true, "rsi-state-dir": true})
	if mem2 != "" || db2 != "" || rules2 != "" {
		t.Fatalf("expected explicit 'none' to disable stores, got mem=%q db=%q rules=%q", mem2, db2, rules2)
	}
}

func TestSystemsMethodsAreOffByDefault(t *testing.T) {
	c := mergedOptimizeConfig(t, `{}`)
	if c.PromotionRule != "strict" || c.ReuseResults || c.ParallelCompile || c.DdminMaxTests != 0 || c.PrefetchDepth != 0 {
		t.Errorf("defaults changed: rule=%q reuse=%t parallel=%t ddmin=%d prefetch=%d", c.PromotionRule, c.ReuseResults, c.ParallelCompile, c.DdminMaxTests, c.PrefetchDepth)
	}
}
