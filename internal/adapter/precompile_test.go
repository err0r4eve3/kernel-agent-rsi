package adapter

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"testing"
)

var precompileCLI = sync.OnceValues(func() (string, error) {
	if envBin := os.Getenv("KARSI_TEST_CLI_BIN"); envBin != "" {
		if info, err := os.Stat(envBin); err == nil && !info.IsDir() {
			return envBin, nil
		}
	}
	cli := filepath.Join(os.Getenv("KARSI_GPU_LOCK_DIR"), "karsi") // TestMain deletes this directory
	cmd := exec.Command("go", "build", "-o", cli, "../../cmd/kernel-agent-rsi")
	cmd.Env = append(os.Environ(), "CGO_ENABLED=0")
	if out, err := cmd.CombinedOutput(); err != nil {
		return "", fmt.Errorf("build: %w\n%s", err, out)
	}
	return cli, nil
})

func TestPrecompileFillsTheCacheOfLaterRuns(t *testing.T) {
	t.Parallel()
	cli, err := precompileCLI()
	if err != nil {
		t.Fatal(err)
	}
	if (&Runner{BridgeCmd: []string{cli, "adapter-synthetic"}}).CanPrecompile() || (*Runner)(nil).CanPrecompile() {
		t.Fatal("an adapter without a compile step claims to have one")
	}
	for _, tc := range []struct {
		name           string
		multi, perCase bool
		compiles       int
	}{{"single shared", false, false, 1}, {"single per case", false, true, 2}, {"multi", true, false, 1}} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			src, log := filepath.Join(dir, "k.c"), filepath.Join(dir, "compiles")
			_ = os.WriteFile(src, []byte("int k;\n"), 0o644)
			script := fmt.Sprintf(`grep -q broken "$1" && exit 1; grep -q huge "$1" && echo candidate_oom: 99 GB >&2 && exit 1; echo x >> %q; cp "$1" "$2"`, log)
			spec := CmdAdapterSpec{
				StructuredErrors: true,
				CompileCmd:       []string{"/bin/sh", "-c", script, "sh", "{source}", "{artifact}"},
				BenchCmd:         []string{"/bin/sh", "-c", `printf '{"samples_us":[10,10],"pre_call_flushes":2}\n'`},
				CheckCmd:         []string{"/bin/sh", "-c", "echo c >> " + log + ".check"},
			}
			if tc.perCase {
				spec.CompileCmd = append(spec.CompileCmd, "{case}")
			}
			raw, _ := json.Marshal(spec)
			specPath := filepath.Join(dir, "spec.json")
			_ = os.WriteFile(specPath, raw, 0o644)
			r := &Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", specPath}, SupportsMultiCase: tc.multi}
			if !r.CanPrecompile() {
				t.Fatal("compile step not found")
			}
			req := MultiMeasureRequest{SourcePath: src, Cases: []int{1, 2}, Mode: "public", Seed: 1, CacheRoot: filepath.Join(dir, "cache")}
			if err := r.Precompile(req); err != nil {
				t.Fatal(err)
			}
			if n := countLines(t, log); n != tc.compiles {
				t.Fatalf("precompile ran the compiler %d times, want %d", n, tc.compiles)
			}
			if _, err := os.Stat(log + ".check"); err == nil {
				t.Fatal("precompile ran the check")
			}
			if tc.multi {
				res, err := r.PreflightMulti(req)
				if err != nil || !res[1].Correct || !res[2].ArtifactReused {
					t.Fatalf("err=%v res=%+v", err, res)
				}
			} else {
				for _, id := range req.Cases {
					res, err := r.Preflight(MeasureRequest{SourcePath: src, Case: id, Mode: "public", Seed: 1 + id, CacheRoot: req.CacheRoot})
					if err != nil || !res.Correct || !res.ArtifactReused {
						t.Fatalf("err=%v res=%+v", err, res)
					}
				}
			}
			if n := countLines(t, log); n != tc.compiles {
				t.Errorf("later runs compiled again: %d", n)
			}
			for _, source := range []string{"broken", "huge"} { // the second compiler ran out of memory and left no binary
				_ = os.WriteFile(src, []byte(source+"\n"), 0o644)
				if err := r.Precompile(req); err == nil {
					t.Errorf("the compile failure of a %s source is not reported", source)
				}
			}
		})
	}
}
