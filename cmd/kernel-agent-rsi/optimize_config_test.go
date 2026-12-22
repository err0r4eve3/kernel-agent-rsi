package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
)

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
	mergeAgentFlags(&ocfg, o, setFlags)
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

func TestOptimizeConfigFalseAndZeroOverrideFlagDefaults(t *testing.T) {
	const off = `{"enable_crossover":false,"adaptive_t2":false,"enable_hashline_edits":false,
		"enable_guided_json":false,"enable_long_horizon":false,
		"t1_prune_max_regression_pct":0,"t1_prune_audit_rate":0}`
	const null = `{"enable_crossover":null,"adaptive_t2":null,"enable_hashline_edits":null,
		"enable_guided_json":null,"enable_long_horizon":null,
		"t1_prune_max_regression_pct":null,"t1_prune_audit_rate":null}`
	defaults := optimizeGates{true, true, true, true, true, -2.0, 0.10}
	for _, tc := range []struct {
		name, cfg string
		args      []string
		want      optimizeGates
	}{
		{"config off", off, nil, optimizeGates{}},
		{"config silent", `{}`, nil, defaults},
		{"config null", null, nil, defaults},
		{"config key in other case", `{"Adaptive_T2":false}`, nil,
			optimizeGates{true, false, true, true, true, -2.0, 0.10}},
		{"flags beat config", off, []string{"--enable-crossover", "--adaptive-t2", "--hashline-edits",
			"--guided-json", "--long-horizon", "--t1-prune-pct=-5", "--t1-audit-rate=0.5"},
			optimizeGates{true, true, true, true, true, -5, 0.5}},
		{"flag off beats config on", `{"adaptive_t2":true}`, []string{"--adaptive-t2=false"},
			optimizeGates{true, false, true, true, true, -2.0, 0.10}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := gatesOf(mergedOptimizeConfig(t, tc.cfg, tc.args...)); got != tc.want {
				t.Errorf("got %+v, want %+v", got, tc.want)
			}
		})
	}
}
