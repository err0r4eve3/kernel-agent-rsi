package bench

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestImportSWEKernelBenchFiltersAndExportsBundle(t *testing.T) {
	root := t.TempDir()
	entriesDir := filepath.Join(root, "src", "swe_kernel_bench", "entries")

	// Entry 1: non-Hopper sm70+ pytorch->triton DeepSeek-V4 hash_topk with output_layouts.
	e1Dir := filepath.Join(entriesDir, "sgl-project_sglang", "24728", "e0")
	if err := os.MkdirAll(e1Dir, 0o755); err != nil {
		t.Fatal(err)
	}
	meta1 := `pr_url: https://github.com/sgl-project/sglang/pull/24728
repo: sgl-project/sglang
pr_title: amd/deepseek_v4 integration 15/N fuse hash topk 0508
description: 'Triton kernel that fuses hash topk computation
  and appends fused shared experts'
source_type: pytorch
target_type: triton
variant_key: hash_topk_triton
output_layouts:
  - output_index: 0
    layout: contiguous
  - output_index: 1
    layout: contiguous
architecture: sm70+
`
	infra1 := `FULL_WORKLOADS = [
    _wl("decode_bs1", 1),
    _wl("decode_bs32", 32),
    _wl("prefill_t8192", 8192),
]
def generate_inputs(workload, device="cuda"):
    return {}
`
	_ = os.WriteFile(filepath.Join(e1Dir, "metadata.yaml"), []byte(meta1), 0o644)
	_ = os.WriteFile(filepath.Join(e1Dir, "infra.py"), []byte(infra1), 0o644)
	_ = os.WriteFile(filepath.Join(e1Dir, "source.py"), []byte("def source_impl(**kw):\n    return None\n"), 0o644)
	_ = os.WriteFile(filepath.Join(e1Dir, "target.py"), []byte("def optimized_impl(**kw):\n    return None\n"), 0o644)

	// Entry 2: Hopper-only sm90+ cuda->cuda task (must be filtered out on gfx1100 / sm89).
	e2Dir := filepath.Join(entriesDir, "flashinfer-ai_flashinfer", "804", "e0")
	if err := os.MkdirAll(e2Dir, 0o755); err != nil {
		t.Fatal(err)
	}
	meta2 := `repo: flashinfer-ai/flashinfer
pr_title: 'perf: memory efficient deepseek mla fused page-attention kernel'
source_type: cuda
target_type: cuda
architecture: sm90+
`
	_ = os.WriteFile(filepath.Join(e2Dir, "metadata.yaml"), []byte(meta2), 0o644)
	_ = os.WriteFile(filepath.Join(e2Dir, "infra.py"), []byte("FULL_WORKLOADS = [Workload(\"w1\")]\n"), 0o644)
	_ = os.WriteFile(filepath.Join(e2Dir, "source.py"), []byte("def source_impl(**kw): pass\n"), 0o644)
	_ = os.WriteFile(filepath.Join(e2Dir, "target.py"), []byte("def optimized_impl(**kw): pass\n"), 0o644)

	manifest := `{"manifest_format":1,"version":"v1","entries":[{"entry_id":"sgl-project_sglang/24728/e0"},{"entry_id":"flashinfer-ai_flashinfer/804/e0"}]}`
	_ = os.WriteFile(filepath.Join(entriesDir, "manifest.json"), []byte(manifest), 0o644)

	outDir := filepath.Join(t.TempDir(), "exported")
	sum, err := ImportSWEKernelBench(SWEKernelImportConfig{
		EntriesPath: root,
		OutDir:      outDir,
		TargetArch:  "gfx1100",
		Query:       "deepseek",
		PythonBin:   "/root/uq-venv/bin/python",
	})
	if err != nil {
		t.Fatalf("ImportSWEKernelBench: %v", err)
	}
	if sum.TotalScanned != 2 || sum.MatchedCount != 1 || sum.ExportedCount != 1 {
		t.Fatalf("expected scanned=2 matched=1 exported=1, got %+v", sum)
	}
	tk := sum.Tasks[0]
	if tk.EntryID != "sgl-project_sglang/24728/e0" || tk.NumWorkloads != 3 || len(tk.OutputLayouts) != 2 {
		t.Fatalf("unexpected parsed task: %+v", tk)
	}
	for _, f := range []string{
		sum.SharedAdapter,
		filepath.Join(tk.ExportedDir, "source.py"),
		filepath.Join(tk.ExportedDir, "gold.py"),
		filepath.Join(tk.ExportedDir, "infra.py"),
		filepath.Join(tk.ExportedDir, "task_meta.json"),
		tk.AdapterSpec,
		tk.OptimizeConfig,
	} {
		if _, serr := os.Stat(f); serr != nil {
			t.Fatalf("missing exported file %s: %v", f, serr)
		}
	}
	rawOpt, err := os.ReadFile(tk.OptimizeConfig)
	if err != nil {
		t.Fatal(err)
	}
	var optDoc struct {
		Cases []int `json:"cases"`
	}
	if err := json.Unmarshal(rawOpt, &optDoc); err != nil || len(optDoc.Cases) != 3 {
		t.Fatalf("expected cases=[1,2,3] in optimize-config.json, got %+v err=%v", optDoc, err)
	}
}
