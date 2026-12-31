package search

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
)

func TestLoadOptimizeConfigFileParsesAndPropagatesCaseSpecs(t *testing.T) {
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "optimize-config.json")
	raw := `{
  "_arm_policy": {"allow_ablate": false, "allow_synthesize": false},
  "cases": [1, 2],
  "timing_mode": "cold",
  "flush_bytes": 33554432,
  "case_specs": {
    "1": {
      "read_bytes": 4096,
      "write_bytes": 1024,
      "bytes": 5120,
      "flops": 8192,
      "read_bandwidth_gbps": 1320.0,
      "write_bandwidth_gbps": 1320.0,
      "launch_us": 5.5
    },
    "2": {
      "bytes": 1048576,
      "bandwidth_gbps": 1255.5
    }
  }
}`
	if err := os.WriteFile(cfgPath, []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, keys, err := LoadOptimizeConfigFile(cfgPath)
	if err != nil {
		t.Fatalf("LoadOptimizeConfigFile failed: %v", err)
	}
	if !keys["case_specs"] {
		t.Fatalf("expected case_specs in loaded keys: %v", keys)
	}
	if len(cfg.CaseSpecs) != 2 {
		t.Fatalf("expected 2 CaseSpecs, got %d: %+v", len(cfg.CaseSpecs), cfg.CaseSpecs)
	}
	c1 := cfg.CaseSpecs[1]
	if c1.ReadBytes != 4096 || c1.WriteBytes != 1024 || c1.Bytes != 5120 || c1.Flops != 8192 || c1.ReadBandwidthGbps != 1320.0 || c1.LaunchUs != 5.5 {
		t.Fatalf("unexpected case 1 spec: %+v", c1)
	}
	c2 := cfg.CaseSpecs[2]
	if c2 != (funnel.CasePhysicsSpec{Bytes: 1048576, BandwidthGbps: 1255.5}) {
		t.Fatalf("unexpected case 2 spec: %+v", c2)
	}

	r := &optimizeRun{cfg: cfg, outDir: dir, cacheFile: filepath.Join(dir, "cache.json")}
	sc := r.screenConfig(t.Context(), "s0001", filepath.Join(dir, "cand.cu"), "test")
	if len(sc.CaseSpecs) != 2 || sc.CaseSpecs[1].ReadBytes != 4096 || sc.CaseSpecs[2].BandwidthGbps != 1255.5 {
		t.Fatalf("screenConfig did not propagate CaseSpecs: %+v", sc.CaseSpecs)
	}

	tunerCfg := &tuner{cfg: TuneConfig{CaseSpecs: cfg.CaseSpecs, CaseWeights: cfg.CaseWeights}, outDir: dir, cacheFile: filepath.Join(dir, "cache.json")}
	tsc := tunerCfg.screenConfig(0, filepath.Join(dir, "cand.cu"), false, 0)
	if len(tsc.CaseSpecs) != 2 || tsc.CaseSpecs[1].WriteBytes != 1024 {
		t.Fatalf("tuner.screenConfig did not propagate CaseSpecs: %+v", tsc.CaseSpecs)
	}
}
