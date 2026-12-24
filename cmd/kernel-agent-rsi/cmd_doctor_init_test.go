package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestDoctorInitAndExperienceBundleCLI(t *testing.T) {
	tmp := t.TempDir()

	// 1. Scaffold all 4 backends via `init` and verify T0 + sealed adapter checks via `doctor`.
	for _, backend := range []string{"triton", "cuda", "maca", "c"} {
		bDir := filepath.Join(tmp, "init-"+backend)
		if err := cmdInit([]string{"--dir", bDir, "--backend", backend}); err != nil {
			t.Fatalf("cmdInit(%s): %v", backend, err)
		}
		specPath := filepath.Join(bDir, "adapter-spec.json")
		if _, err := os.Stat(specPath); err != nil {
			t.Fatalf("missing adapter-spec.json for %s: %v", backend, err)
		}
		if err := cmdDoctor([]string{"--gpu", "noop", "--adapter-spec", specPath}); err != nil {
			t.Fatalf("cmdDoctor with %s scaffold failed: %v", backend, err)
		}
	}

	// 2. Verify `memory export-bundle` and `memory import-bundle` CLI round-trip.
	memSrc := filepath.Join(tmp, "mem-src")
	memDst := filepath.Join(tmp, "mem-dst")
	dbSrc := filepath.Join(tmp, "src.db")
	dbDst := filepath.Join(tmp, "dst.db")
	bundleFile := filepath.Join(tmp, "bundle.json")

	if err := cmdMemory([]string{
		"append", "--root", memSrc, "--id", "ep-cli-1",
		"--family", "vec4_load", "--verdict", "GAIN",
		"--summary", "Coalesced 128-bit load gain",
	}); err != nil {
		t.Fatalf("cmdMemory append: %v", err)
	}
	if err := cmdMemory([]string{
		"export-bundle", "--root", memSrc, "--db", dbSrc, "--file", bundleFile,
	}); err != nil {
		t.Fatalf("cmdMemory export-bundle: %v", err)
	}
	if st, err := os.Stat(bundleFile); err != nil || st.Size() == 0 {
		t.Fatalf("expected non-empty bundle file, err=%v", err)
	}
	if err := cmdMemory([]string{
		"import-bundle", "--root", memDst, "--db", dbDst, "--file", bundleFile,
	}); err != nil {
		t.Fatalf("cmdMemory import-bundle: %v", err)
	}
}
