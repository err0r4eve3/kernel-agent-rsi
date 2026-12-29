package adapter

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// writeTree writes files relative to a fresh directory and returns it with symlinks resolved.
func writeTree(t *testing.T, files map[string]string) string {
	t.Helper()
	root := t.TempDir()
	for name, body := range files {
		p := filepath.Join(root, name)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return root
}

func TestSealedFilesFollowLocalPythonImports(t *testing.T) {
	t.Parallel()
	root := writeTree(t, map[string]string{
		"my_adapter/spec.json": `{"bench_cmd":["python3","{spec_dir}/run.py","--source","{source}"]}`,
		"my_adapter/run.py": "import os, rules as r\nfrom judge import (  # noqa\n    check,\n)\n" +
			"def f():\n    from pkg import (  # both\n        sub,\n    )\n# import unused\n",
		"my_adapter/rules.py": "import run\nimport os; import semi\ntry: import tried\nexcept ImportError: pass\n" +
			"from cont \\\n    import x\nm = importlib.import_module('dyn')\n", // "import run" is a cycle and must end
		"my_adapter/semi.py": "", "my_adapter/tried.py": "", "my_adapter/cont.py": "", "my_adapter/dyn.py": "",
		"my_adapter/unused.py":       "",
		"my_adapter/pkg/__init__.py": "",
		"my_adapter/pkg/sub.py":      "from . import peer\n",
		"my_adapter/pkg/peer.py":     "from ..up import z\n",
		"my_adapter/up.py":           "",
		"_shared/judge.py":           "from deep import x\n",
		"_shared/deep.py":            "",
	})
	files, _, err := SealedFiles(filepath.Join(root, "my_adapter/spec.json"))
	if err != nil {
		t.Fatal(err)
	}
	var want []string
	for _, name := range []string{"_shared/deep.py", "_shared/judge.py", "my_adapter/cont.py", "my_adapter/dyn.py", "my_adapter/pkg/__init__.py", "my_adapter/pkg/peer.py",
		"my_adapter/pkg/sub.py", "my_adapter/rules.py", "my_adapter/run.py", "my_adapter/semi.py", "my_adapter/spec.json", "my_adapter/tried.py", "my_adapter/up.py"} {
		want = append(want, filepath.Join(root, name))
	}
	if !slices.Equal(files, want) {
		t.Errorf("sealed = %v\nwant %v", files, want)
	}
}

func TestSharedJudgeEditChangesEveryIdentity(t *testing.T) {
	t.Parallel()
	for name, spec := range map[string]string{
		"named by a command": `{"check_cmd":["python3","{spec_dir}/run.py"],"bench_cmd":["python3","{spec_dir}/run.py"]}`,
		"harness file":       `{"check_cmd":["judge-tool"],"bench_cmd":["judge-tool"],"harness_files":["run.py"]}`,
	} {
		t.Run(name, func(t *testing.T) {
			root := writeTree(t, map[string]string{
				"my_adapter/spec.json": spec, "my_adapter/run.py": "import judge\n", "_shared/judge.py": "ATOL = 1\n",
			})
			specPath := filepath.Join(root, "my_adapter/spec.json")
			identity := func() (string, string) {
				t.Helper()
				fp, err := (&Runner{BridgeCmd: []string{"x", "adapter-cmd", "--spec", specPath}}).Fingerprint()
				if err != nil {
					t.Fatal(err)
				}
				source := filepath.Join(root, "cand.py")
				e := &cmdExec{specPath: specPath, absSource: source}
				if err := e.loadSpec(); err != nil {
					t.Fatal(err)
				}
				if err := e.loadHarnessAndTimeout(); err != nil {
					t.Fatal(err)
				}
				return fp, e.checkFP
			}
			fp1, check1 := identity()
			if err := os.WriteFile(filepath.Join(root, "_shared/judge.py"), []byte("ATOL = 9\n"), 0o644); err != nil {
				t.Fatal(err)
			}
			fp2, check2 := identity()
			if fp1 == fp2 {
				t.Error("the recording fingerprint ignored the shared judge")
			}
			if check1 == check2 {
				t.Error("the check cache key ignored the shared judge")
			}
		})
	}
}

func TestFingerprintIgnoresAScriptWithoutLocalImports(t *testing.T) {
	t.Parallel()
	root := writeTree(t, map[string]string{"spec.json": `{"bench_cmd":["python3","{spec_dir}/run.py"]}`, "run.py": "import os\n"})
	r := &Runner{BridgeCmd: []string{"x", "adapter-cmd", "--spec", filepath.Join(root, "spec.json")}}
	raw, err := os.ReadFile(filepath.Join(root, "spec.json"))
	if err != nil {
		t.Fatal(err)
	}
	got, err := r.Fingerprint()
	if want := fingerprint(r.BridgeCmd, raw, ""); err != nil || got != want {
		t.Errorf("fingerprint = %s, %v; recordings made before import tracking need %s", got, err, want)
	}
}

func TestSymlinkedScriptSealsItsRealSiblings(t *testing.T) {
	t.Parallel()
	root := writeTree(t, map[string]string{"real/run.py": "import judge\n", "real/judge.py": "", "link/x": ""})
	if err := os.Symlink(filepath.Join(root, "real/run.py"), filepath.Join(root, "link/run.py")); err != nil {
		t.Fatal(err)
	}
	judge, err := filepath.EvalSymlinks(filepath.Join(root, "real/judge.py"))
	if err != nil {
		t.Fatal(err)
	}
	if files, _ := CommandFiles(filepath.Join(root, "link"), []string{"python3", "run.py"}); !slices.Contains(files, judge) {
		t.Errorf("files = %v", files)
	}
}

func TestShippedPythonAdaptersSealTheSharedLibrary(t *testing.T) {
	t.Parallel()
	root, err := filepath.Abs("../../examples")
	if err != nil {
		t.Fatal(err)
	}
	for spec, want := range map[string][]string{
		"flashinfer_trace_adapter/adapter-spec.mla-decode.wsl.json": {"_shared/karsi_py_eval.py", "flashinfer_trace_adapter/eval_rules.py"},
		"maca_adapter/adapter-spec.c600-prefill-dense.json":         {"_shared/karsi_native_cpp.py", "maca_adapter/c600_host.py"},
		"maca_adapter/adapter-spec.c600-prefill-moe.json":           {"_shared/karsi_py_eval.py", "maca_adapter/c600_host.py"},
		"maca_adapter/adapter-spec.c600-polymorphic.json":           {"_shared/karsi_py_eval.py", "_shared/karsi_native_cpp.py"},
	} {
		var cmds CmdAdapterSpec
		e := &cmdExec{specPath: filepath.Join(root, spec)}
		if err := e.loadSpec(); err != nil {
			t.Fatal(err)
		}
		cmds = e.spec
		files, _ := CommandFiles(filepath.Join(root, filepath.Dir(spec)), cmds.CheckCmd, cmds.BenchCmd)
		for _, name := range want {
			if !slices.Contains(files, filepath.Join(root, name)) {
				t.Errorf("%s does not seal %s: %v", spec, name, files)
			}
		}
	}
}
