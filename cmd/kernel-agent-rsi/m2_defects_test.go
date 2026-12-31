package main

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/session"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestM2CampaignRunRejectsNegativeMaxSessionsAndZeroIdle(t *testing.T) {
	err := cmdCampaignRun([]string{"--max-sessions", "-1"})
	if err == nil || !strings.Contains(err.Error(), "--max-sessions must be >= 0") {
		t.Fatalf("DA38: expected negative --max-sessions error, got %v", err)
	}
	err = cmdCampaignRun([]string{"--max-idle-sessions", "0"})
	if err == nil || !strings.Contains(err.Error(), "--max-idle-sessions must be > 0") {
		t.Fatalf("DA38: expected non-positive --max-idle-sessions error, got %v", err)
	}
}

func TestM2SyncWorkspaceParentFailsClosedOnBackupOrWriteError(t *testing.T) {
	t.Parallel()
	ws := t.TempDir()
	staged := filepath.Join(ws, "kernel.py")
	parent := filepath.Join(ws, "parent.py")
	orig := "def old(): pass\n"
	next := "def new(): pass\n"
	if err := os.WriteFile(staged, []byte(orig), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(parent, []byte(next), 0o644); err != nil {
		t.Fatal(err)
	}

	// Make backup target a non-empty directory so backing up staged must fail and NOT overwrite staged.
	bakDir := filepath.Join(ws, "kernel.prev_session.py")
	if err := os.MkdirAll(bakDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(bakDir, "keep"), []byte("1"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := session.SyncWorkspaceParent(ws, staged, parent); err == nil {
		t.Fatalf("DA40: expected session.SyncWorkspaceParent to fail when backup write fails")
	}
	got, _ := os.ReadFile(staged)
	if string(got) != orig {
		t.Fatalf("DA40: staged was overwritten despite backup failure: %q", got)
	}
	_ = os.RemoveAll(bakDir)

	// Missing parent must return error rather than silently returning staged.
	if _, err := session.SyncWorkspaceParent(ws, staged, filepath.Join(ws, "missing.py")); err == nil {
		t.Fatalf("DA40: expected error when parent source cannot be read")
	}

	// Initial session.PrestageWorkspaceBaseline must keep an existing workspace file intact (resume case).
	if err := os.WriteFile(staged, []byte("# resume edit\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	session.PrestageWorkspaceBaseline(ws, parent)
	afterPrestage, _ := os.ReadFile(staged)
	if string(afterPrestage) != "# resume edit\n" {
		t.Fatalf("DA40: session.PrestageWorkspaceBaseline overwrote existing file: %q", afterPrestage)
	}
}

func TestM2GCAbortsWhenSealedManifestsQueryFails(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	dbPath := filepath.Join(root, "campaigns.db")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	cid := "camp-corrupt-manifests"
	if err := db.EnsureCampaign(ctx, cid, cid); err != nil {
		t.Fatal(err)
	}
	reason := "finished"
	if err := db.UpdateCampaignProgress(ctx, cid, nil, 0, "closed", &reason); err != nil {
		t.Fatal(err)
	}
	evalDir := filepath.Join(root, cid, "eval", "confirm-s1")
	if err := os.MkdirAll(evalDir, 0o755); err != nil {
		t.Fatal(err)
	}
	sealedFile := filepath.Join(evalDir, "paired.json")
	if err := os.WriteFile(sealedFile, []byte(`{"ok":true}`), 0o644); err != nil {
		t.Fatal(err)
	}
	// Replace sealed_manifests with an incompatible schema so openStoreDB succeeds yet ListSealedManifests fails.
	if _, err := db.Raw().Exec(`DROP TABLE sealed_manifests; CREATE TABLE sealed_manifests (bad INT)`); err != nil {
		t.Fatal(err)
	}
	_ = db.Close()

	err = cmdGC([]string{"--root", root, "--retention-days", "0"})
	if err == nil || !strings.Contains(err.Error(), "list sealed manifests") {
		t.Fatalf("DA44: expected cmdGC to abort when ListSealedManifests fails, got %v", err)
	}
	if _, serr := os.Stat(sealedFile); serr != nil {
		t.Fatalf("DA44: sealed file was deleted despite ListSealedManifests failure: %v", serr)
	}
}

func TestM2TritonScaffoldPassesGeneratorToRandn(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	if err := cmdInit([]string{"--dir", dir, "--backend", "triton"}); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(filepath.Join(dir, "eval_harness.py"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(b), "torch.randn(shape, generator=g, device=device, dtype=torch.float16)") {
		t.Fatalf("DA49: Triton scaffold eval_harness.py must pass generator=g to torch.randn:\n%s", string(b))
	}
}

func TestM2InstallCodexBundleSelfContainedAndSafePrefix(t *testing.T) {
	t.Parallel()
	scriptPath, err := filepath.Abs(filepath.Join("..", "..", "scripts", "install_codex_bundle.sh"))
	if err != nil {
		t.Fatal(err)
	}
	tmp := t.TempDir()
	bundle := filepath.Join(tmp, "bundle")
	for _, d := range []string{"bin", "kb", "hardware/profiles", "docs", "templates", "examples/c_cpu_adapter", "skills/kernel-agent-rsi"} {
		if err := os.MkdirAll(filepath.Join(bundle, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	stubCLI := "#!/bin/sh\nif [ \"$1\" = selftest ]; then exit 0; fi\nif [ \"$1\" = kb ] && [ \"$2\" = list ]; then printf '{\"id\":\"maca-toolchain-and-arch-tuning\"}\\n{\"id\":\"flash-mla-split-kv-lse\"}\\n'; exit 0; fi\nif [ \"$1\" = hw ] && [ \"$2\" = list ]; then printf '{\"id\":\"gfx1100\"}\\n'; exit 0; fi\nexit 0\n"
	for _, bin := range []string{"kernel-agent-rsi", "karsi-verify"} {
		if err := os.WriteFile(filepath.Join(bundle, "bin", bin), []byte(stubCLI), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	_ = os.WriteFile(filepath.Join(bundle, "examples/c_cpu_adapter/adapter-spec.json"), []byte(`{}`), 0o644)
	_ = os.WriteFile(filepath.Join(bundle, "skills/kernel-agent-rsi/SKILL.md"), []byte("# skill\n"), 0o644)
	_ = os.WriteFile(filepath.Join(bundle, "hardware/profiles/p.json"), []byte(`{}`), 0o644)
	_ = os.WriteFile(filepath.Join(bundle, "docs/codex-bundle.md"), []byte("# start\n"), 0o644)
	steps := filepath.Join(bundle, ".karsi/dataset/public/steps.jsonl")
	if err := os.MkdirAll(filepath.Dir(steps), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(steps, []byte("{}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(bundle, "install.sh"), func() []byte {
		b, rerr := os.ReadFile(scriptPath)
		if rerr != nil {
			t.Fatal(rerr)
		}
		return b
	}(), 0o755)

	fakeHome := filepath.Join(tmp, "home")
	codexHome := filepath.Join(tmp, "codex")
	binDir := filepath.Join(tmp, "bin")

	// bash reads the script. Running the new file itself can fail with "text file busy" on Linux: a parallel test
	// that forks during the write above holds the file open for writing.

	// N141a: passing --prefix == bundle (without --in-place) must fail and NOT delete bundle/bin!
	cmdSame := exec.Command("bash", filepath.Join(bundle, "install.sh"),
		"--prefix", bundle, "--bin-dir", binDir, "--codex-home", codexHome,
		"--adapter-later", "--no-skill", "--skip-verify")
	cmdSame.Env = append(os.Environ(), "HOME="+fakeHome)
	if out, err := cmdSame.CombinedOutput(); err == nil {
		t.Fatalf("N141: expected --prefix==bundle to fail without --in-place, output:\n%s", out)
	}
	if _, err := os.Stat(filepath.Join(bundle, "bin", "kernel-agent-rsi")); err != nil {
		t.Fatalf("N141: bundle/bin/kernel-agent-rsi was deleted on --prefix==bundle: %v", err)
	}

	// N141b: passing --prefix to an existing unrelated directory with docs/ must fail without deleting docs/user.txt!
	foreign := filepath.Join(tmp, "foreign-prefix")
	if err := os.MkdirAll(filepath.Join(foreign, "docs"), 0o755); err != nil {
		t.Fatal(err)
	}
	userDoc := filepath.Join(foreign, "docs", "user.txt")
	if err := os.WriteFile(userDoc, []byte("precious"), 0o644); err != nil {
		t.Fatal(err)
	}
	cmdForeign := exec.Command("bash", filepath.Join(bundle, "install.sh"),
		"--prefix", foreign, "--bin-dir", binDir, "--codex-home", codexHome,
		"--adapter-later", "--no-skill", "--skip-verify")
	cmdForeign.Env = append(os.Environ(), "HOME="+fakeHome)
	if out, err := cmdForeign.CombinedOutput(); err == nil {
		t.Fatalf("N141: expected foreign populated --prefix to fail, output:\n%s", out)
	}
	gotUser, err := os.ReadFile(userDoc)
	if err != nil || string(gotUser) != "precious" {
		t.Fatalf("N141: foreign prefix user file was damaged: got=%q err=%v", gotUser, err)
	}

	// N142: installing into dedicated prefix must rewrite bundle-internal adapter-spec to $prefix/examples/...
	prefix := filepath.Join(tmp, "installed-prefix")
	cmdOK := exec.Command("bash", filepath.Join(bundle, "install.sh"),
		"--prefix", prefix, "--bin-dir", binDir, "--codex-home", codexHome,
		"--client", "codex", "--adapter-spec", "examples/c_cpu_adapter/adapter-spec.json", "--skip-verify")
	cmdOK.Dir = bundle
	cmdOK.Env = append(os.Environ(), "HOME="+fakeHome)
	if out, err := cmdOK.CombinedOutput(); err != nil {
		t.Fatalf("N142: install.sh failed: %v\n%s", err, out)
	}
	cfgBytes, err := os.ReadFile(filepath.Join(codexHome, "config.toml"))
	if err != nil {
		t.Fatal(err)
	}
	mcpBytes, err := os.ReadFile(filepath.Join(prefix, "mcp.json"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(prefix, ".karsi", "dataset", "public", "steps.jsonl")); err != nil {
		t.Fatalf("recall of the installed server cannot reach the dataset of the source: %v", err)
	}
	wantSpec := filepath.Join(prefix, "examples", "c_cpu_adapter", "adapter-spec.json")
	if !strings.Contains(string(cfgBytes), wantSpec) || strings.Contains(string(cfgBytes), bundle) {
		t.Fatalf("N142: config.toml still references bundle or misses installed adapter-spec (%s):\n%s", wantSpec, cfgBytes)
	}
	if !strings.Contains(string(mcpBytes), wantSpec) || strings.Contains(string(mcpBytes), bundle) {
		t.Fatalf("N142: mcp.json still references bundle or misses installed adapter-spec (%s):\n%s", wantSpec, mcpBytes)
	}
}
