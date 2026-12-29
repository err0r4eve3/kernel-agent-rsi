package bench

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// The exported bench commands run on a stand-in torch: no GPU, only the cache flushes count.
func TestExportedSKBBenchFlushesOnlyWhenCold(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not available")
	}
	root := t.TempDir()
	entry := filepath.Join(root, "entry")
	write := func(path, body string) {
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	kernel := "def run(**kwargs):\n    return []\n"
	write(filepath.Join(entry, "source.py"), kernel)
	write(filepath.Join(entry, "target.py"), kernel)
	write(filepath.Join(entry, "infra.py"), "FULL_WORKLOADS = [1, 2]\ndef generate_inputs(wl, device):\n    return {}\n")
	task := SWEKernelTask{EntryID: "t", EntryDir: entry, NumWorkloads: 2}
	if err := exportSKBTaskBundle(&task, filepath.Join(root, "out"), python); err != nil {
		t.Fatal(err)
	}
	adapterPy := filepath.Join(root, "out", "skb_karsi_adapter.py")
	write(adapterPy, skbAdapterPyTemplate)
	driver := filepath.Join(root, "driver.py")
	write(driver, `import sys, runpy
from unittest import mock
torch = mock.MagicMock()
torch.cuda.Event.return_value.elapsed_time.return_value = 0.001
sys.modules["torch"] = torch
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
assert torch.empty.return_value.fill_.call_count == 0, "dirty empty().fill_ L2 flush prohibited"
assert torch.ones.return_value.fill_.call_count == 0, "dirty ones().fill_ L2 flush prohibited"
sys.stderr.write("flushes=%d\n" % torch.sum.call_count)
`)
	raw, err := os.ReadFile(task.AdapterSpec)
	if err != nil {
		t.Fatal(err)
	}
	var spec map[string]any
	if err := json.Unmarshal(raw, &spec); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		key, mode, flushes string
	}{
		{"bench_cmd", "warm", "flushes=0"}, {"bench_cmd", "cold", "flushes=6"},
		{"bench_multi_cmd", "warm", "flushes=0"}, {"bench_multi_cmd", "cold", "flushes=12"},
	} {
		r := strings.NewReplacer("{spec_dir}", task.ExportedDir, "{source}", filepath.Join(entry, "source.py"), "{case}", "1", "{cases}", "1,2",
			"{seed}", "7", "{cache_dir}", "", "{samples}", "3", "{flush_bytes}", "4096", "{timing_mode}", tc.mode)
		args := []string{driver}
		for _, a := range spec[tc.key].([]any)[1:] {
			args = append(args, r.Replace(a.(string)))
		}
		out, err := exec.Command(python, args...).CombinedOutput()
		if err != nil {
			t.Fatalf("%s %s: %v\n%s", tc.key, tc.mode, err, out)
		}
		if !strings.Contains(string(out), tc.flushes+"\n") {
			t.Errorf("%s %s: want %s, got\n%s", tc.key, tc.mode, tc.flushes, out)
		}
		flushed := `"pre_call_flushes": 3`
		if tc.mode == "warm" {
			flushed = `"pre_call_flushes": 0`
		}
		if !strings.Contains(string(out), flushed) {
			t.Errorf("%s %s: receipt lacks %s\n%s", tc.key, tc.mode, flushed, out)
		}
	}
}
