package adapter

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestN156_ExecutionFingerprintTracksStandaloneScriptsWhileFingerprintPreservesLegacy(t *testing.T) {
	t.Parallel()
	root := writeTree(t, map[string]string{
		"spec.json": `{"bench_cmd":["python3","{spec_dir}/run.py"]}`,
		"run.py":    "import os\nprint(1)\n",
	})
	r := &Runner{BridgeCmd: []string{"x", "adapter-cmd", "--spec", filepath.Join(root, "spec.json")}}
	legacy1, err := r.Fingerprint()
	if err != nil {
		t.Fatal(err)
	}
	exec1, err := r.ExecutionFingerprint()
	if err != nil {
		t.Fatal(err)
	}

	if err := os.WriteFile(filepath.Join(root, "run.py"), []byte("import os\nprint(2)\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	legacy2, err := r.Fingerprint()
	if err != nil {
		t.Fatal(err)
	}
	exec2, err := r.ExecutionFingerprint()
	if err != nil {
		t.Fatal(err)
	}

	if legacy1 != legacy2 {
		t.Fatalf("legacy Fingerprint must stay stable for standalone script without local imports (%s vs %s)", legacy1, legacy2)
	}
	if exec1 == exec2 {
		t.Fatalf("ExecutionFingerprint must change when standalone bench script changes (%s == %s)", exec1, exec2)
	}
}

func TestN157_BuildFingerprintTracksCompileAndWrapperScripts(t *testing.T) {
	t.Parallel()
	root := writeTree(t, map[string]string{
		"spec.json": `{
			"sandbox_wrapper": ["{spec_dir}/wrap.sh"],
			"compile_cmd": ["/bin/sh", "{spec_dir}/compile.sh", "{source}", "{artifact}"],
			"bench_cmd": ["/bin/sh", "-c", "echo '[1.0]'"]
		}`,
		"wrap.sh":    "#!/bin/sh\nexec \"$@\"\n",
		"compile.sh": "#!/bin/sh\ncp \"$1\" \"$2\"\n",
		"cand.c":     "int k(void) { return 1; }\n",
	})
	specPath := filepath.Join(root, "spec.json")
	srcPath := filepath.Join(root, "cand.c")

	loadKey := func() (string, string) {
		e := &cmdExec{specPath: specPath, absSource: srcPath}
		if err := e.loadSpec(); err != nil {
			t.Fatal(err)
		}
		if err := e.loadHarnessAndTimeout(); err != nil {
			t.Fatal(err)
		}
		return e.buildFP, compileCacheKey("srcsha", 1, e.spec.CompileCmd, e.buildFP)
	}

	bfp1, ckey1 := loadKey()
	if err := os.WriteFile(filepath.Join(root, "compile.sh"), []byte("#!/bin/sh\n# v2\ncp \"$1\" \"$2\"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	bfp2, ckey2 := loadKey()
	if bfp1 == bfp2 || ckey1 == ckey2 {
		t.Fatalf("editing compile script must change buildFP and compileCacheKey")
	}

	if err := os.WriteFile(filepath.Join(root, "wrap.sh"), []byte("#!/bin/sh\n# v2\nexec \"$@\"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	bfp3, ckey3 := loadKey()
	if bfp2 == bfp3 || ckey2 == ckey3 {
		t.Fatalf("editing wrapper script must change buildFP and compileCacheKey")
	}
}

func TestN159_GenerateReferenceRejectsEmptyCachedAndMissingOutput(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	refOut := filepath.Join(dir, "ref.bin")

	// Empty pre-existing ref file must NOT be treated as a cache hit when {ref_out} is used.
	if err := os.WriteFile(refOut, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	e := &cmdExec{
		ctx:     context.Background(),
		timeout: DefaultAdapterTimeout,
		spec: CmdAdapterSpec{
			ReferenceCmd: []string{"/bin/sh", "-c", `printf "fresh" > "$1"`, "sh", "{ref_out}"},
		},
	}
	if err := e.generateReference(refOut, map[string]string{}); err != nil {
		t.Fatalf("generateReference failed: %v", err)
	}
	b, err := os.ReadFile(refOut)
	if err != nil || string(b) != "fresh" {
		t.Fatalf("expected empty cached ref regenerated to 'fresh', got %q (%v)", string(b), err)
	}

	// Exiting 0 without writing {ref_out} must fail.
	refMissing := filepath.Join(dir, "missing_ref.bin")
	eNoop := &cmdExec{
		ctx:     context.Background(),
		timeout: DefaultAdapterTimeout,
		spec: CmdAdapterSpec{
			ReferenceCmd: []string{"/bin/sh", "-c", "true {ref_out}"},
		},
	}
	if err := eNoop.generateReference(refMissing, map[string]string{}); err == nil {
		t.Fatalf("expected error when reference_cmd exits 0 without writing {ref_out}")
	}
}

func TestN160_MultiRunRejectsPerCaseCompileCmd(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	src := filepath.Join(dir, "cand.c")
	_ = os.WriteFile(src, []byte("int k(void) { return 0; }\n"), 0o644)
	spec := CmdAdapterSpec{
		CompileCmd: []string{"/bin/sh", "-c", `cp "$1" "$2"`, "sh", "{source}", "{artifact}", "{case}"},
		BenchCmd:   []string{"/bin/sh", "-c", "echo '[1.0]'"},
	}
	raw, _ := json.Marshal(spec)
	specPath := filepath.Join(dir, "spec.json")
	_ = os.WriteFile(specPath, raw, 0o644)

	var out bytes.Buffer
	err := runCmdAdapterMulti(context.Background(), specPath, "preflight-multi", []string{
		"--source", src,
		"--cases", "1,2",
		"--cache-dir", filepath.Join(dir, "cache"),
	}, &out)
	if err == nil || !strings.Contains(err.Error(), "{case}") {
		t.Fatalf("expected multi-case rejection for compile_cmd with {case}, got err=%v", err)
	}
}

func TestN161_RecompileClearsStaleArtifactAndDiag(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	src := filepath.Join(dir, "cand.c")
	_ = os.WriteFile(src, []byte("int k(void) { return 1; }\n"), 0o644)
	cacheDir := filepath.Join(dir, "cache")
	compileScript := filepath.Join(dir, "compile.sh")
	_ = os.WriteFile(compileScript, []byte(`#!/bin/sh
echo "ptxas info : Used 32 registers" >&2
cp "$1" "$2"
`), 0o755)

	spec := CmdAdapterSpec{
		CompileCmd:       []string{"/bin/sh", compileScript, "{source}", "{artifact}"},
		BenchCmd:         []string{"/bin/sh", "-c", "echo '[1.0]'"},
		StructuredErrors: true,
	}
	raw, _ := json.Marshal(spec)
	specPath := filepath.Join(dir, "spec.json")
	_ = os.WriteFile(specPath, raw, 0o644)

	var out1 bytes.Buffer
	if err := runCmdAdapterSingle(context.Background(), specPath, "compile", []string{"--source", src, "--case", "1", "--cache-dir", cacheDir}, &out1); err != nil {
		t.Fatal(err)
	}
	var res1 MeasureResult
	if err := json.Unmarshal(out1.Bytes(), &res1); err != nil || res1.CompileOK == nil || !*res1.CompileOK {
		t.Fatalf("compile 1 failed: %+v (%v)", res1, err)
	}

	// Second compile succeeds with EMPTY stderr; cache hit on third run must not serve stale diag.
	_ = os.WriteFile(compileScript, []byte("#!/bin/sh\ncp \"$1\" \"$2\"\n"), 0o755)
	var out2, out3 bytes.Buffer
	if err := runCmdAdapterSingle(context.Background(), specPath, "compile", []string{"--source", src, "--case", "1", "--cache-dir", cacheDir}, &out2); err != nil {
		t.Fatal(err)
	}
	if err := runCmdAdapterSingle(context.Background(), specPath, "compile", []string{"--source", src, "--case", "1", "--cache-dir", cacheDir}, &out3); err != nil {
		t.Fatal(err)
	}
	var res3 MeasureResult
	if err := json.Unmarshal(out3.Bytes(), &res3); err != nil || !res3.ArtifactReused {
		t.Fatalf("compile 3 expected ArtifactReused=true, got %+v (%v)", res3, err)
	}
	if res3.CompileStderr != "" || res3.PtxasRaw != "" {
		t.Fatalf("expected stale compile diag cleared on recompile, got CompileStderr=%q PtxasRaw=%q", res3.CompileStderr, res3.PtxasRaw)
	}

	// Third script edit: exits 0 without producing artifact; must NOT re-stamp the old artifact.
	_ = os.WriteFile(compileScript, []byte("#!/bin/sh\nexit 0\n"), 0o755)
	var out4 bytes.Buffer
	if err := runCmdAdapterSingle(context.Background(), specPath, "compile", []string{"--source", src, "--case", "1", "--cache-dir", cacheDir}, &out4); err == nil {
		t.Fatalf("expected error when recompile exits 0 without writing artifact, got %s", out4.String())
	}
}

func TestN162_BatchOracleDirIsolatedAcrossModes(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	src := filepath.Join(dir, "cand.c")
	_ = os.WriteFile(src, []byte("int k(void) { return 0; }\n"), 0o644)
	checker := filepath.Join(dir, "chk.sh")
	_ = os.WriteFile(checker, []byte(`#!/bin/sh
set -eu
mode="$1"
cases="$2"
seed="$3"
odir="$4"
for c in $(echo "$cases" | tr , ' '); do
  echo "{\"mode\":\"$mode\"}" > "$odir/case_${c}_seed_$((seed + c)).oracle.json"
done
`), 0o755)

	spec := CmdAdapterSpec{
		CheckMultiCmd:    []string{"/bin/sh", checker, "{mode}", "{cases}", "{seed}", "{oracle_dir}"},
		BenchCmd:         []string{"/bin/sh", "-c", "echo '[1.0]'"},
		StructuredErrors: true,
	}
	raw, _ := json.Marshal(spec)
	specPath := filepath.Join(dir, "spec.json")
	_ = os.WriteFile(specPath, raw, 0o644)
	cacheDir := filepath.Join(dir, "cache")

	runMode := func(mode string) MeasureResult {
		var out bytes.Buffer
		if err := runCmdAdapterMulti(context.Background(), specPath, "preflight-multi", []string{
			"--source", src, "--cases", "1", "--mode", mode, "--seed", "100", "--cache-dir", cacheDir,
		}, &out); err != nil {
			t.Fatal(err)
		}
		var env struct {
			Results map[string]MeasureResult `json:"results"`
		}
		if err := json.Unmarshal(out.Bytes(), &env); err != nil {
			t.Fatal(err)
		}
		return env.Results["1"]
	}

	pub := runMode("public")
	priv := runMode("private")
	if pub.OracleOutPath == priv.OracleOutPath {
		t.Fatalf("public and private modes must not share oracle path: %s", pub.OracleOutPath)
	}
	pubBody, _ := os.ReadFile(pub.OracleOutPath)
	if !strings.Contains(string(pubBody), `"public"`) {
		t.Fatalf("private run overwrote public oracle sample: %q", string(pubBody))
	}
}

func TestN163_BatchCheckEarlyExitRejectsUncachedCasesAndSkipsMeasure(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	src := filepath.Join(dir, "cand.c")
	_ = os.WriteFile(src, []byte("int k(void) { return 0; }\n"), 0o644)
	benchRan := filepath.Join(dir, "bench.ran")
	spec := CmdAdapterSpec{
		CheckMultiCmd:    []string{"/bin/sh", "-c", `echo "case2.out0: mismatch" >&2; exit 1`},
		BenchCmd:         []string{"/bin/sh", "-c", "touch " + benchRan + "; echo '[1.0]'"},
		StructuredErrors: true,
	}
	raw, _ := json.Marshal(spec)
	specPath := filepath.Join(dir, "spec.json")
	_ = os.WriteFile(specPath, raw, 0o644)

	var out bytes.Buffer
	err := runCmdAdapterMulti(context.Background(), specPath, "measure-multi", []string{
		"--source", src, "--cases", "1,2,3", "--cache-dir", filepath.Join(dir, "cache"),
	}, &out)
	if err != nil {
		t.Fatalf("measure-multi failed: %v", err)
	}
	if _, serr := os.Stat(benchRan); serr == nil {
		t.Fatalf("bench_cmd must not execute when check_multi_cmd failed")
	}
	var env struct {
		Results map[string]MeasureResult `json:"results"`
	}
	if err := json.Unmarshal(out.Bytes(), &env); err != nil {
		t.Fatal(err)
	}
	for _, cid := range []string{"1", "2", "3"} {
		if env.Results[cid].Correct {
			t.Fatalf("uncached case %s must not be marked Correct=true when check_multi_cmd failed: %+v", cid, env.Results[cid])
		}
	}
}

func TestN165_CheckAndReferenceStampsSeparateSingleAndMultiCommands(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	src := filepath.Join(dir, "cand.c")
	_ = os.WriteFile(src, []byte("int k(void) { return 0; }\n"), 0o644)
	multiCheckLog := filepath.Join(dir, "multi_check.log")
	multiRefLog := filepath.Join(dir, "multi_ref.log")

	spec := CmdAdapterSpec{
		ReferenceCmd:      []string{"/bin/sh", "-c", `echo single > "$1"`, "sh", "{ref_out}"},
		ReferenceMultiCmd: []string{"/bin/sh", "-c", `echo multi >> "` + multiRefLog + `"; echo multi > "$1/ref_case_1_public_seed_101.bin"`, "sh", "{ref_dir}"},
		CheckCmd:          []string{"/bin/sh", "-c", "exit 0"},
		CheckMultiCmd:     []string{"/bin/sh", "-c", `echo ran >> "` + multiCheckLog + `"; echo bad >&2; exit 1`},
		BenchCmd:          []string{"/bin/sh", "-c", "echo '[1.0]'"},
		StructuredErrors:  true,
	}
	raw, _ := json.Marshal(spec)
	specPath := filepath.Join(dir, "spec.json")
	_ = os.WriteFile(specPath, raw, 0o644)
	cacheDir := filepath.Join(dir, "cache")

	// Single preflight passes using CheckCmd + ReferenceCmd.
	var outSingle bytes.Buffer
	if err := runCmdAdapterSingle(context.Background(), specPath, "preflight", []string{
		"--source", src, "--case", "1", "--seed", "101", "--cache-dir", cacheDir,
	}, &outSingle); err != nil {
		t.Fatal(err)
	}
	var sRes MeasureResult
	if err := json.Unmarshal(outSingle.Bytes(), &sRes); err != nil || !sRes.Correct {
		t.Fatalf("single preflight expected Correct=true, got %+v (%v)", sRes, err)
	}

	// Multi preflight must NOT reuse single's CheckCmd stamp or ReferenceCmd output.
	var outMulti bytes.Buffer
	if err := runCmdAdapterMulti(context.Background(), specPath, "preflight-multi", []string{
		"--source", src, "--cases", "1", "--seed", "100", "--cache-dir", cacheDir,
	}, &outMulti); err != nil {
		t.Fatal(err)
	}
	var mEnv struct {
		Results map[string]MeasureResult `json:"results"`
	}
	if err := json.Unmarshal(outMulti.Bytes(), &mEnv); err != nil {
		t.Fatal(err)
	}
	if mEnv.Results["1"].Correct || mEnv.Results["1"].CheckCached {
		t.Fatalf("multi preflight reused single check stamp instead of running check_multi_cmd: %+v", mEnv.Results["1"])
	}
	if _, err := os.Stat(multiCheckLog); err != nil {
		t.Fatalf("expected check_multi_cmd to run: %v", err)
	}
	if _, err := os.Stat(multiRefLog); err != nil {
		t.Fatalf("expected reference_multi_cmd to run independently of reference_cmd: %v", err)
	}
}
