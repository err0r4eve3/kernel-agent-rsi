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
