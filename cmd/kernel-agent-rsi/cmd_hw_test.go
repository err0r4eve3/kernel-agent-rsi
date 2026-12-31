package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCmdHWProbeImportShowExportList(t *testing.T) {
	tmp := t.TempDir()
	memRoot := filepath.Join(tmp, ".karsi-memory")
	pubDir := filepath.Join(tmp, "public-hw")
	if err := os.MkdirAll(pubDir, 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("KARSI_MOCK_ENV_FINGERPRINT_JSON", `{
		"backend": "rocm",
		"vendor": "AMD",
		"device_name": "RX 7900 XTX",
		"arch": "gfx1100",
		"device_count": 1,
		"vram_bytes": 25769803776,
		"driver_version": "6.7.0",
		"compiler": "hipcc",
		"compiler_version": "6.2.0",
		"offload_arch": "gfx1100"
	}`)

	if err := cmdHW([]string{"probe", "--gpu", "mock", "--id", "rx-local", "--memory-root", memRoot, "--public-dir", pubDir}); err != nil {
		t.Fatalf("hw probe: %v", err)
	}

	probeFile := filepath.Join(tmp, "probe_1a.out")
	if err := os.WriteFile(probeFile, []byte("num_cus=96 warp_size=32\ncopy_bandwidth_gbps=855.2 GB/s\nfinding: LDS > 32KiB drops to 1 CTA\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := cmdHW([]string{"import", "--id", "rx-local", "--file", probeFile, "--memory-root", memRoot, "--public-dir", pubDir}); err != nil {
		t.Fatalf("hw import: %v", err)
	}
	if err := cmdHW([]string{"show", "--id", "rx-local", "--format", "arch-spec", "--memory-root", memRoot, "--public-dir", pubDir}); err != nil {
		t.Fatalf("hw show arch-spec: %v", err)
	}
	if err := cmdHW([]string{"list", "--memory-root", memRoot, "--public-dir", pubDir}); err != nil {
		t.Fatalf("hw list: %v", err)
	}

	// A damaged profile holds metrics that a repair can bring back, so no command may replace or hide it.
	profiles, err := filepath.Glob(filepath.Join(tmp, "*", "rx-local.json"))
	if err != nil || len(profiles) != 1 {
		if profiles, err = filepath.Glob(filepath.Join(tmp, "*", "*", "rx-local.json")); err != nil || len(profiles) != 1 {
			t.Fatalf("find the saved profile: %v %v", profiles, err)
		}
	}
	good, err := os.ReadFile(profiles[0])
	if err != nil {
		t.Fatal(err)
	}
	damaged := good[:len(good)-3]
	if err := os.WriteFile(profiles[0], damaged, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := cmdHW([]string{"probe", "--gpu", "mock", "--id", "rx-local", "--memory-root", memRoot, "--public-dir", pubDir}); err == nil {
		t.Error("hw probe passed with a damaged profile")
	}
	if now, err := os.ReadFile(profiles[0]); err != nil || string(now) != string(damaged) {
		t.Errorf("hw probe replaced the damaged profile (%v)", err)
	}
	if err := cmdHW([]string{"list", "--memory-root", memRoot, "--public-dir", pubDir}); err == nil {
		t.Error("hw list left out the damaged profile without an error")
	}
	if err := os.WriteFile(profiles[0], good, 0o644); err != nil {
		t.Fatal(err)
	}

	exportPath := filepath.Join(pubDir, "rx-local.json")
	if err := cmdHW([]string{"export", "--id", "rx-local", "--out", exportPath, "--memory-root", memRoot, "--public-dir", pubDir}); err != nil {
		t.Fatalf("hw export: %v", err)
	}
	data, err := os.ReadFile(exportPath)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), "855.2") || !strings.Contains(string(data), `"public": true`) {
		t.Fatalf("unexpected exported profile: %s", string(data))
	}
}

// The public entries of a profile were measured elsewhere, so a probe of this machine must not save them as its own.
func TestHWProbeSavesNoPublicEntries(t *testing.T) {
	tmp := t.TempDir()
	t.Setenv("KARSI_MOCK_ENV_FINGERPRINT_JSON", `{"backend":"rocm","vendor":"AMD","device_name":"RX 7900 XTX","arch":"gfx1100","device_count":1}`)
	pub := filepath.Join("..", "..", "hardware", "profiles")
	if err := cmdHW([]string{"probe", "--gpu", "mock", "--id", "rx7900xtx-gfx1100", "--memory-root", filepath.Join(tmp, "memory"), "--public-dir", pub}); err != nil {
		t.Fatal(err)
	}
	var saved []byte
	err := filepath.WalkDir(tmp, func(path string, _ os.DirEntry, err error) error {
		if err == nil && filepath.Base(path) == "rx7900xtx-gfx1100.json" {
			saved, err = os.ReadFile(path)
		}
		return err
	})
	if err != nil || len(saved) == 0 {
		t.Fatalf("no saved profile: %v", err)
	}
	if strings.Contains(string(saved), "launch_floor_us") {
		t.Errorf("the probe saved public entries:\n%s", saved)
	}
}
