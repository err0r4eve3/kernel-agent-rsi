package adapter

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

// identityFixture is one spec directory with a candidate source and a shared reference cache.
type identityFixture struct {
	t                 *testing.T
	dir, src, refs    string
	checkLog, refLog  string
	refMulti, checker string
}

func newIdentityFixture(t *testing.T) *identityFixture {
	t.Helper()
	dir := t.TempDir()
	f := &identityFixture{
		t: t, dir: dir,
		src: filepath.Join(dir, "cand.c"), refs: filepath.Join(dir, "refs"),
		checkLog: filepath.Join(dir, "check.log"), refLog: filepath.Join(dir, "ref.log"),
		refMulti: filepath.Join(dir, "ref_multi.sh"), checker: filepath.Join(dir, "check_multi.sh"),
	}
	f.write(f.src, "int k(void) { return 0; }\n")
	// args: version cases mode seed ref_dir. Like real harnesses it derives seed+case per case.
	f.write(f.refMulti, `echo "$2" >> "`+f.refLog+`"
for c in $(echo "$2" | tr , ' '); do echo "$1" > "$5/ref_case_${c}_$3_seed_$(($4 + c)).bin"; done
`)
	// args: verdict cases seed ref_dir oracle_dir
	f.write(f.checker, `for c in $(echo "$2" | tr , ' '); do
  cat "$4/ref_case_${c}_public_seed_$(($3 + c)).bin" >> "`+f.checkLog+`" || exit 3
  if [ "$1" != nooracle ]; then echo '{}' > "$5/case_${c}_seed_$(($3 + c)).oracle.json"; fi
done
if [ "$1" = fail ]; then echo "batch check mismatch" >&2; exit 1; fi
`)
	return f
}

func (f *identityFixture) write(path, body string) {
	f.t.Helper()
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		f.t.Fatal(err)
	}
}

func (f *identityFixture) spec(version, verdict string) CmdAdapterSpec {
	return CmdAdapterSpec{
		ReferenceMultiCmd: []string{"/bin/sh", f.refMulti, version, "{cases}", "{mode}", "{seed}", "{ref_dir}"},
		CheckMultiCmd:     []string{"/bin/sh", f.checker, verdict, "{cases}", "{seed}", "{ref_dir}", "{oracle_dir}"},
		BenchCmd:          []string{"/bin/sh", "-c", "echo '[10.0]'"},
		RefCacheDir:       f.refs,
		StructuredErrors:  true,
	}
}

func (f *identityFixture) run(spec CmdAdapterSpec, args ...string) (string, error) {
	f.t.Helper()
	raw, err := json.Marshal(spec)
	if err != nil {
		f.t.Fatal(err)
	}
	specPath := filepath.Join(f.dir, "spec.json")
	f.write(specPath, string(raw))
	var out bytes.Buffer
	args = append(args, "--spec", specPath, "--source", f.src, "--cache-dir", filepath.Join(f.dir, "cache"), "--samples", "1")
	err = dispatchCmdAdapter(context.Background(), args, &out)
	return out.String(), err
}

// single runs a one-case action; like the funnel it passes seed = base + case.
func (f *identityFixture) single(spec CmdAdapterSpec, action string) (MeasureResult, error) {
	f.t.Helper()
	out, err := f.run(spec, action, "--case", "3", "--seed", "103")
	var res MeasureResult
	if err == nil {
		if jerr := json.Unmarshal([]byte(out), &res); jerr != nil {
			f.t.Fatalf("bad output %q: %v", out, jerr)
		}
	}
	return res, err
}

func (f *identityFixture) lines(path string) []string {
	b, _ := os.ReadFile(path)
	return strings.Fields(string(b))
}

func TestSingleCaseRunsBatchCheck(t *testing.T) {
	t.Parallel()
	for _, action := range []string{"preflight", "measure"} {
		t.Run(action+"/failing", func(t *testing.T) {
			t.Parallel()
			f := newIdentityFixture(t)
			for range 2 { // a failed check must not leave a pass stamp
				res, err := f.single(f.spec("v1", "fail"), action)
				if err != nil {
					t.Fatal(err)
				}
				if res.Correct || res.CheckCached || res.ErrorStage == "" || !strings.Contains(res.CheckStderr, "batch check mismatch") {
					t.Fatalf("failing batch check reported %+v", res)
				}
			}
		})
		t.Run(action+"/passing", func(t *testing.T) {
			t.Parallel()
			f := newIdentityFixture(t)
			for i := range 2 {
				res, err := f.single(f.spec("v1", "pass"), action)
				if err != nil {
					t.Fatal(err)
				}
				if !res.Correct || res.CheckCached != (i == 1) || filepath.Base(res.OracleOutPath) != "case_3_seed_103.oracle.json" {
					t.Fatalf("run %d: %+v", i, res)
				}
			}
			if got := f.lines(f.checkLog); len(got) != 1 {
				t.Fatalf("check must run once and then be cached, ran %d times", len(got))
			}
		})
		t.Run(action+"/no oracle sample", func(t *testing.T) {
			t.Parallel()
			f := newIdentityFixture(t)
			if _, err := f.single(f.spec("v1", "nooracle"), action); err == nil || !strings.Contains(err.Error(), "no oracle samples") {
				t.Fatalf("want missing-oracle error, got %v", err)
			}
		})
		t.Run(action+"/oracle_out rejected", func(t *testing.T) {
			t.Parallel()
			f := newIdentityFixture(t)
			spec := f.spec("v1", "pass")
			spec.CheckMultiCmd = append(spec.CheckMultiCmd, "{oracle_out}")
			if _, err := f.single(spec, action); err == nil || !strings.Contains(err.Error(), "{oracle_out}") {
				t.Fatalf("want setup error, got %v", err)
			}
		})
	}
}

func TestSingleCaseGeneratesBatchReference(t *testing.T) {
	t.Parallel()
	for _, action := range []string{"preflight", "measure"} {
		t.Run(action, func(t *testing.T) {
			t.Parallel()
			f := newIdentityFixture(t)
			spec := f.spec("v1", "pass")
			spec.CheckMultiCmd = nil
			spec.CheckCmd = []string{"/bin/sh", "-c", `test -s "$1"`, "sh", "{ref_out}"}
			res, err := f.single(spec, action)
			if err != nil {
				t.Fatal(err)
			}
			if !res.Correct || len(f.lines(f.refLog)) != 1 {
				t.Fatalf("reference_multi_cmd was skipped: %+v", res)
			}
		})
	}
}

func TestReferenceCommandChangeRegeneratesAndRechecks(t *testing.T) {
	t.Parallel()
	multi := func(t *testing.T, f *identityFixture, spec CmdAdapterSpec) {
		if _, err := f.run(spec, "preflight-multi", "--cases", "3", "--seed", "100"); err != nil {
			t.Fatal(err)
		}
	}
	single := func(t *testing.T, f *identityFixture, spec CmdAdapterSpec) {
		if _, err := f.single(spec, "preflight"); err != nil {
			t.Fatal(err)
		}
	}
	for name, run := range map[string]func(*testing.T, *identityFixture, CmdAdapterSpec){"multi": multi, "single": single} {
		t.Run(name+"/reference_multi_cmd", func(t *testing.T) {
			t.Parallel()
			f := newIdentityFixture(t)
			run(t, f, f.spec("v1", "pass"))
			run(t, f, f.spec("v2", "pass"))
			if got := strings.Join(f.lines(f.checkLog), ","); got != "v1,v2" {
				t.Fatalf("checked references %q, want v1,v2", got)
			}
		})
		t.Run(name+"/harness file", func(t *testing.T) {
			t.Parallel()
			f := newIdentityFixture(t)
			version := filepath.Join(f.dir, "version")
			spec := f.spec("unused", "pass")
			spec.ReferenceMultiCmd = []string{"/bin/sh", "-c", `exec /bin/sh "$0" "$(cat "` + version + `")" "$@"`, f.refMulti, "{cases}", "{mode}", "{seed}", "{ref_dir}"}
			spec.HarnessFiles = []string{"version"}
			f.write(version, "v1")
			run(t, f, spec)
			f.write(version, "v2")
			run(t, f, spec)
			if got := strings.Join(f.lines(f.checkLog), ","); got != "v1,v2" {
				t.Fatalf("checked references %q, want v1,v2", got)
			}
		})
	}
}

func TestConcurrentBatchReferenceGeneratesOnce(t *testing.T) {
	t.Parallel()
	f := newIdentityFixture(t)
	f.write(f.refMulti, `echo "$2" >> "`+f.refLog+`"
sleep 0.08
for c in $(echo "$2" | tr , ' '); do echo "$1" > "$5/ref_case_${c}_$3_seed_$(($4 + c)).bin"; done
`)
	spec := f.spec("v1", "pass")
	spec.CheckMultiCmd = nil
	raw, err := json.Marshal(spec)
	if err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(f.dir, "spec.json")
	f.write(specPath, string(raw))
	var wg sync.WaitGroup
	for _, cache := range []string{"a", "b"} {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var out bytes.Buffer
			if err := dispatchCmdAdapter(context.Background(), []string{"preflight-multi", "--spec", specPath, "--source", f.src,
				"--cache-dir", filepath.Join(f.dir, cache), "--cases", "1,2", "--seed", "100"}, &out); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	if got := f.lines(f.refLog); len(got) != 1 {
		t.Fatalf("batch reference ran %d times, want 1", len(got))
	}
}

// scriptSpec names its reference and check scripts in argv and no harness_files.
func (f *identityFixture) scriptSpec() CmdAdapterSpec {
	f.write(filepath.Join(f.dir, "gen.sh"), `echo v1 > "$1"
`)
	f.write(filepath.Join(f.dir, "verify.sh"), `cat "$1" >> "`+f.checkLog+`"
`)
	return CmdAdapterSpec{
		ReferenceCmd:     []string{"/bin/sh", "{spec_dir}/gen.sh", "{ref_out}", "{source}"},
		CheckCmd:         []string{"/bin/sh", "{spec_dir}/verify.sh", "{ref_out}", "{source}"},
		BenchCmd:         []string{"/bin/sh", "-c", "echo '[10.0]'"},
		RefCacheDir:      f.refs,
		StructuredErrors: true,
	}
}

func TestScriptNamedInArgvIsPartOfIdentity(t *testing.T) {
	t.Parallel()
	for _, action := range []string{"preflight", "preflight-multi"} {
		run := func(f *identityFixture, spec CmdAdapterSpec) {
			args := []string{action, "--case", "3", "--seed", "103"}
			if action == "preflight-multi" {
				args = []string{action, "--cases", "3", "--seed", "100"}
			}
			if _, err := f.run(spec, args...); err != nil {
				f.t.Fatal(err)
			}
		}
		t.Run(action+"/reference script", func(t *testing.T) {
			t.Parallel()
			f := newIdentityFixture(t)
			spec := f.scriptSpec()
			run(f, spec)
			f.write(filepath.Join(f.dir, "gen.sh"), `echo v2 > "$1"
`)
			run(f, spec)
			if got := strings.Join(f.lines(f.checkLog), ","); got != "v1,v2" {
				t.Fatalf("checked references %q, want v1,v2", got)
			}
		})
		t.Run(action+"/check script", func(t *testing.T) {
			t.Parallel()
			f := newIdentityFixture(t)
			spec := f.scriptSpec()
			run(f, spec)
			f.write(filepath.Join(f.dir, "verify.sh"), `echo again >> "`+f.checkLog+`"
`)
			run(f, spec)
			if got := strings.Join(f.lines(f.checkLog), ","); got != "v1,again" {
				t.Fatalf("check log %q, want v1,again", got)
			}
		})
	}
}

func TestCandidateSourceIsNotPartOfReferenceIdentity(t *testing.T) {
	t.Parallel()
	f := newIdentityFixture(t)
	spec := f.scriptSpec()
	spec.ReferenceCmd = []string{"/bin/sh", "-c", `echo ran >> "` + f.refLog + `"; echo v1 > "$1"`, "sh", "{ref_out}", f.src}
	for _, body := range []string{"int a;\n", "int b;\n"} {
		f.write(f.src, body)
		if _, err := f.single(spec, "preflight"); err != nil {
			t.Fatal(err)
		}
	}
	if got := f.lines(f.refLog); len(got) != 1 {
		t.Fatalf("reference regenerated for a candidate edit: ran %d times", len(got))
	}
}

func TestFailedReferenceRunLeavesNothingToReuse(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name, action string
		batch        bool
	}{
		{"single/reference_cmd", "preflight", false},
		{"single/reference_multi_cmd", "preflight", true},
		{"multi/reference_multi_cmd", "preflight-multi", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			f := newIdentityFixture(t)
			broken := filepath.Join(f.dir, "broken") // not in argv, so the cache key stays the same
			f.write(broken, "")
			body := `echo partial > "$out"
if [ -e "` + broken + `" ]; then exit 1; fi
echo full > "$out"
`
			spec := f.scriptSpec()
			spec.CheckCmd = []string{"/bin/sh", "-c", `cat "$1" >> "` + f.checkLog + `"`, "sh", "{ref_out}"}
			args := []string{tc.action, "--case", "3", "--seed", "103"}
			if tc.action == "preflight-multi" {
				args = []string{tc.action, "--cases", "3", "--seed", "100"}
			}
			if tc.batch {
				spec.ReferenceCmd = nil
				spec.ReferenceMultiCmd = []string{"/bin/sh", "-c", `out="$1/ref_case_3_public_seed_103.bin"` + "\n" + body, "sh", "{ref_dir}"}
			} else {
				spec.ReferenceCmd = []string{"/bin/sh", "-c", `out="$1"` + "\n" + body, "sh", "{ref_out}"}
			}
			if _, err := f.run(spec, args...); err == nil {
				t.Fatal("failed reference run reported success")
			}
			if err := os.Remove(broken); err != nil {
				t.Fatal(err)
			}
			if _, err := f.run(spec, args...); err != nil {
				t.Fatal(err)
			}
			if got := strings.Join(f.lines(f.checkLog), ","); got != "full" {
				t.Fatalf("checked references %q, want full", got)
			}
		})
	}
}

func TestMultiCaseEvidenceStaysOutOfCandidateCache(t *testing.T) {
	t.Parallel()
	f := newIdentityFixture(t)
	spec := f.spec("v1", "pass")
	var out string
	for range 2 {
		var err error
		if out, err = f.run(spec, "preflight-multi", "--cases", "3", "--seed", "100"); err != nil {
			t.Fatal(err)
		}
	}
	var env struct {
		Results map[string]MeasureResult `json:"results"`
	}
	if err := json.Unmarshal([]byte(out), &env); err != nil {
		t.Fatal(err)
	}
	res := env.Results["3"]
	cache := filepath.Join(f.dir, "cache") + string(filepath.Separator)
	if !res.CheckCached || res.OracleOutPath == "" || strings.HasPrefix(res.OracleOutPath, cache) {
		t.Fatalf("oracle sample must be evaluator-owned and cached: %+v", res)
	}
	var owned []string
	_ = filepath.WalkDir(cache, func(p string, d os.DirEntry, err error) error {
		if strings.HasSuffix(p, ".ok") || strings.HasSuffix(p, ".oracle.json") {
			owned = append(owned, p)
		}
		return nil
	})
	if len(owned) > 0 {
		t.Fatalf("evaluator evidence in the candidate cache: %v", owned)
	}
}

func TestEmptyTimingModeMeansColdEverywhere(t *testing.T) {
	t.Parallel()
	for _, action := range []string{"measure", "measure-multi"} {
		t.Run(action, func(t *testing.T) {
			t.Parallel()
			f := newIdentityFixture(t)
			spec := f.spec("v1", "pass")
			seen := filepath.Join(f.dir, "mode.log")
			spec.BenchCmd = []string{"/bin/sh", "-c", `echo "mode=$2" > "$1"; echo '[10.0]'`, "sh", seen, "{timing_mode}"}
			args := []string{action, "--case", "3", "--seed", "103", "--timing-mode", ""}
			if action == "measure-multi" {
				args = []string{action, "--cases", "3", "--seed", "100", "--timing-mode", ""}
			}
			out, err := f.run(spec, args...)
			if err != nil {
				t.Fatal(err)
			}
			if got := strings.Join(f.lines(seen), ","); got != "mode=cold" || !strings.Contains(out, ColdSchema) {
				t.Fatalf("bench got %q, receipt: %s", got, out)
			}
		})
	}
}

func TestHeaderAndShebangInputsArePartOfIdentity(t *testing.T) {
	t.Parallel()
	for _, name := range []string{"tol.h", "tol.txt", "gen"} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			f := newIdentityFixture(t)
			spec := f.scriptSpec()
			path := filepath.Join(f.dir, name)
			spec.ReferenceCmd = []string{"/bin/sh", "-c", `sed -n '$p' "$2" > "$1"`, "sh", "{ref_out}", "{spec_dir}/" + name}
			for _, v := range []string{"v1", "v2"} {
				f.write(path, "#!/bin/sh\n"+v+"\n")
				if _, err := f.single(spec, "preflight"); err != nil {
					t.Fatal(err)
				}
			}
			if got := strings.Join(f.lines(f.checkLog), ","); got != "v1,v2" {
				t.Fatalf("checked references %q, want v1,v2", got)
			}
		})
	}
}
