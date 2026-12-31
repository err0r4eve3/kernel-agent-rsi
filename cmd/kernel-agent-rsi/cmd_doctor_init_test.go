package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/session"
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
		"bundle", "--root", memSrc, "--db", dbSrc, "--file", bundleFile,
	}); err != nil {
		t.Fatalf("cmdMemory bundle export: %v", err)
	}
	if st, err := os.Stat(bundleFile); err != nil || st.Size() == 0 {
		t.Fatalf("expected non-empty bundle file, err=%v", err)
	}
	if err := cmdMemory([]string{
		"bundle", "--import", "--root", memDst, "--db", dbDst, "--file", bundleFile,
	}); err != nil {
		t.Fatalf("cmdMemory bundle --import: %v", err)
	}
	dstStore, err := memory.Open(memDst, nil)
	if err != nil {
		t.Fatalf("open memDst: %v", err)
	}
	defer dstStore.Close()
	ep, ok, err := dstStore.GetEpisode("ep-cli-1")
	if err != nil {
		t.Fatalf("memDst.GetEpisode(ep-cli-1): %v", err)
	}
	if !ok {
		t.Fatalf("expected ep-cli-1 imported into memDst, not found")
	}
	if ep.Family != "vec4_load" || ep.Verdict != "GAIN" || ep.Summary != "Coalesced 128-bit load gain" {
		t.Fatalf("imported episode mismatch: got %+v", ep)
	}

	// 3. Verify `doctor --require-profiler` fails closed when PATH has no hardware PMU profiler,
	// and passes when a hardware PMU profiler binary is available on PATH.
	t.Run("doctor_require_profiler", func(t *testing.T) {
		emptyBin := filepath.Join(tmp, "empty-bin")
		if err := os.MkdirAll(emptyBin, 0o755); err != nil {
			t.Fatal(err)
		}
		t.Setenv("PATH", emptyBin)
		t.Setenv("CUDA_HOME", filepath.Join(tmp, "no-cuda"))
		t.Setenv("MACA_PATH", filepath.Join(tmp, "no-maca"))
		t.Setenv("ROCM_PATH", filepath.Join(tmp, "no-rocm"))
		if _, err := os.Stat("/usr/local/cuda/bin/ncu"); os.IsNotExist(err) {
			if _, err2 := os.Stat("/opt/maca/tools/mcProfiler/mcProfiler"); os.IsNotExist(err2) {
				if _, err3 := os.Stat("/opt/rocm/bin/rocprofv3"); os.IsNotExist(err3) {
					if err := cmdDoctor([]string{"--gpu", "noop", "--require-profiler"}); err == nil {
						t.Fatalf("expected cmdDoctor --require-profiler to fail when no PMU profiler exists")
					}
				}
			}
		}
		fakeNCU := filepath.Join(emptyBin, "ncu")
		if err := os.WriteFile(fakeNCU, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		// Restore sh on PATH for pgid_process_isolation check while keeping fakeNCU first.
		t.Setenv("PATH", emptyBin+string(os.PathListSeparator)+"/bin:/usr/bin")
		if err := cmdDoctor([]string{"--gpu", "noop", "--require-profiler"}); err != nil {
			t.Fatalf("expected cmdDoctor --require-profiler to pass with ncu on PATH, got %v", err)
		}
	})

	// 4. Verify session.PrestageWorkspaceBaseline copies parent source to workspace/kernel.<ext> without overwriting edits.
	srcBase := filepath.Join(tmp, "baseline_op.cu")
	if err := os.WriteFile(srcBase, []byte("__global__ void k() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	ws := filepath.Join(tmp, "agent-ws")
	staged := session.PrestageWorkspaceBaseline(ws, srcBase)
	if filepath.Base(staged) != "kernel.cu" {
		t.Fatalf("expected kernel.cu staged path, got %s", staged)
	}
	gotBytes, err := os.ReadFile(staged)
	if err != nil || string(gotBytes) != "__global__ void k() {}\n" {
		t.Fatalf("unexpected staged contents: %q err=%v", gotBytes, err)
	}
	if err := os.WriteFile(staged, []byte("// agent edited\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	session.PrestageWorkspaceBaseline(ws, srcBase)
	if afterBytes, _ := os.ReadFile(staged); string(afterBytes) != "// agent edited\n" {
		t.Fatalf("session.PrestageWorkspaceBaseline overwrote existing agent edit: %q", afterBytes)
	}

	// 5. Verify install_codex_bundle.sh --require-profiler fails when no PMU profiler exists
	// and succeeds + symlinks off-PATH vendor mcProfiler into --bin-dir when MACA_PATH has it.
	repoRoot, err := filepath.Abs("../..")
	if err != nil {
		t.Fatal(err)
	}
	verifyBin, err := filepath.Abs("../../target/release/karsi-verify")
	if err == nil {
		if _, serr := os.Stat(verifyBin); serr == nil {
			repoGoBin := filepath.Join(repoRoot, "bin", "kernel-agent-rsi")
			if _, gerr := os.Stat(repoGoBin); os.IsNotExist(gerr) {
				if err := os.MkdirAll(filepath.Dir(repoGoBin), 0o755); err != nil {
					t.Fatal(err)
				}
				srcBin := testCLIBin(t)
				data, rerr := os.ReadFile(srcBin)
				if rerr != nil {
					t.Fatalf("read shared CLI for installer test failed: %v", rerr)
				}
				if werr := os.WriteFile(repoGoBin, data, 0o755); werr != nil {
					t.Fatalf("copy CLI for installer test failed: %v", werr)
				}
				t.Cleanup(func() { _ = os.Remove(repoGoBin) })
			}
			if _, err := os.Stat("/usr/local/cuda/bin/ncu"); os.IsNotExist(err) {
				if _, err2 := os.Stat("/opt/maca/tools/mcProfiler/mcProfiler"); os.IsNotExist(err2) {
					if _, err3 := os.Stat("/opt/rocm/bin/rocprofv3"); os.IsNotExist(err3) {
						failCmd := exec.Command("/bin/sh", filepath.Join(repoRoot, "scripts/install_codex_bundle.sh"),
							"--prefix", filepath.Join(tmp, "inst-fail"),
							"--bin-dir", filepath.Join(tmp, "bin-fail"),
							"--codex-home", filepath.Join(tmp, "codex-fail"),
							"--skills-dir", filepath.Join(tmp, "skills-fail"),
							"--client", "codex",
							"--adapter-later",
							"--require-profiler",
						)
						failCmd.Env = []string{
							"HOME=" + filepath.Join(tmp, "home-fail"),
							"PATH=/bin:/usr/bin",
							"CUDA_HOME=" + filepath.Join(tmp, "no-cuda"),
							"MACA_PATH=" + filepath.Join(tmp, "no-maca"),
							"ROCM_PATH=" + filepath.Join(tmp, "no-rocm"),
						}
						if err := failCmd.Run(); err == nil {
							t.Fatalf("expected install_codex_bundle.sh --require-profiler to fail without PMU profiler")
						}
					}
				}
			}

			fakeMaca := filepath.Join(tmp, "fake-maca")
			mcProfDir := filepath.Join(fakeMaca, "tools", "mcProfiler")
			if err := os.MkdirAll(mcProfDir, 0o755); err != nil {
				t.Fatal(err)
			}
			mcProfBin := filepath.Join(mcProfDir, "mcProfiler")
			if err := os.WriteFile(mcProfBin, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
				t.Fatal(err)
			}
			instBin := filepath.Join(tmp, "bin-ok")
			okCmd := exec.Command("/bin/sh", filepath.Join(repoRoot, "scripts/install_codex_bundle.sh"),
				"--prefix", filepath.Join(tmp, "inst-ok"),
				"--bin-dir", instBin,
				"--codex-home", filepath.Join(tmp, "codex-ok"),
				"--skills-dir", filepath.Join(tmp, "skills-ok"),
				"--client", "codex",
				"--adapter-later",
				"--require-profiler",
			)
			okCmd.Env = []string{
				"HOME=" + filepath.Join(tmp, "home-ok"),
				"PATH=/bin:/usr/bin",
				"MACA_PATH=" + fakeMaca,
				"CUDA_HOME=" + filepath.Join(tmp, "no-cuda"),
				"ROCM_PATH=" + filepath.Join(tmp, "no-rocm"),
			}
			if out, err := okCmd.CombinedOutput(); err != nil {
				t.Fatalf("expected install_codex_bundle.sh --require-profiler with MACA_PATH mcProfiler to succeed: %v\n%s", err, out)
			}
			if linkTarget, err := os.Readlink(filepath.Join(instBin, "mcProfiler")); err != nil || linkTarget != mcProfBin {
				t.Fatalf("expected mcProfiler symlink -> %s, got %q err=%v", mcProfBin, linkTarget, err)
			}
		}
	}
}
