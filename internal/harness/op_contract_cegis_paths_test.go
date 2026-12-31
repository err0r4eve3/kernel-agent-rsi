package harness

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
)

// The host functions of two kernels that passed every small probe and failed the full correctness check. The first is
// kbab3-r6 mla_paged_decode s0001, the second is mla_paged_decode-wave1a s0001. Kernel launches are left out.
const mlaHostHead = `import torch

@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    len_indptr = kv_indptr.shape[0]
    num_kv_indices = kv_indices.shape[0]
    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 1
    assert len_indptr == batch_size + 1
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=q_nope.device)
`

func TestHostWitnessesReachTheFailingBranchOfTwoEscapedKernels(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct{ name, host, want string }{
		{"split from the work per block", `    BLOCK_N = 32
    target_ctas = 128
    work_cap = max(1, num_kv_indices // (batch_size * BLOCK_N))
    want = (target_ctas + batch_size - 1) // batch_size
    num_splits = max(1, min(want, work_cap, 32))
    if num_splits == 1:
        direct(q_nope)
    else:
        split_then_combine(q_nope)
    return lse
`, "(num_splits == 1) is false at num_kv_indices=64, batch_size=1"},
		{"split assigned under a threshold", `    if batch_size == 0:
        return lse
    if num_kv_indices <= 128 or batch_size >= 32:
        split = 1
    else:
        split = (128 + batch_size - 1) // batch_size
        split = min(max(split, 2), 32)
    if split == 1:
        direct(q_nope)
    else:
        split_then_combine(q_nope)
    return lse
`, "(split == 1) is false at num_kv_indices=129, batch_size=1"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			dir := t.TempDir()
			all, err := HostBranchWitnesses(t.Context(), "", writeFile(t, filepath.Join(dir, "k.py"), mlaHostHead+tc.host), dir)
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, w := range beyondProbeWitnesses(all) {
				got = append(got, w.String())
			}
			if joined := strings.Join(got, "\n"); !strings.Contains(joined, tc.want) || strings.Contains(joined, "is true") {
				t.Errorf("got:\n%s\nwant %q and no witness for the side that small shapes reach", joined, tc.want)
			}
		})
	}
}

const rowScaleControl = `def run(x, weight, scale):
    rows, cols = x.shape
    out = x.clone_preserve_strides() if hasattr(x, "clone_preserve_strides") else x.clone()
    for i in range(rows):
        for j in range(cols):
            out[i, j] = x[i, j] * weight[j] * scale
    return out
`

// rowScaleKernel takes a separate path from 100 rows on, which scales by factor.
func rowScaleKernel(factor string) string {
	return fmt.Sprintf(`def run(x, weight, scale):
    rows, cols = x.shape
    chunks = max(1, rows // 50)
    if chunks > 1:
        scale = scale * %s
    out = x.clone_preserve_strides() if hasattr(x, "clone_preserve_strides") else x.clone()
    for i in range(rows):
        for j in range(cols):
            out[i, j] = x[i, j] * weight[j] * scale
    return out
`, factor)
}

func TestCEGISProbesTheLargeShapeBranch(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	opts := CEGISPromoteOptions{
		ContractPath:         filepath.Join(dir, "contracts", "row_scale.json"),
		Task:                 "row_scale",
		ControlPath:          writeFile(t, filepath.Join(dir, "ref.py"), rowScaleControl),
		EscapedCandidatePath: writeFile(t, filepath.Join(dir, "bad.py"), rowScaleKernel("1.5")),
		ChampionPaths:        []string{writeFile(t, filepath.Join(dir, "champ.py"), rowScaleKernel("1.0"))},
		WorkDir:              filepath.Join(dir, "work"),
	}
	rep, err := SynthesizeAndPromoteCEGIS(t.Context(), opts)
	if err != nil || !rep.Promoted || !strings.Contains(rep.ShrunkDimension, "->[[100, 1], [1]]") {
		t.Fatalf("report %+v err=%v, want a probe of 100 rows by 1 column", rep, err)
	}
	// A probe that also refutes a confirmed champion is a false alarm. It must leave no contract behind.
	flagged := opts
	flagged.ContractPath = filepath.Join(dir, "flagged", "row_scale.json")
	flagged.ChampionPaths = append(slices.Clone(opts.ChampionPaths), writeFile(t, filepath.Join(dir, "champ2.py"), rowScaleKernel("2.0")))
	rep, err = SynthesizeAndPromoteCEGIS(t.Context(), flagged)
	if _, serr := os.Stat(flagged.ContractPath); err != nil || rep.Promoted || !strings.Contains(rep.SkipReason, "zero-FP gate") || !os.IsNotExist(serr) {
		t.Errorf("report %+v err=%v stat=%v, want the probe refused", rep, err, serr)
	}
	saved, err := LoadOperatorContract(opts.ContractPath)
	if err != nil {
		t.Fatal(err)
	}
	if kills := saved.MicroCases[0].KilledSHAs; len(kills) != 1 {
		t.Errorf("killed_shas %v, want the escaped kernel", kills)
	}

	// The slots are full. Two of the probes refute the same kernel, so one of them makes room.
	pass := MicroCounterexampleSpec{PreconditionID: "P5", ScriptBody: "pass\n"}
	full := OperatorContract{Schema: OperatorContractSchemaV1, Task: "row_scale",
		Preconditions: []PreconditionSpec{{ID: "P5", Statement: "Outputs match."}}}
	for i := range maxCEGISAutoCases {
		pass.Name, pass.KilledSHAs = fmt.Sprintf("cegis_%02d", i), []string{fmt.Sprintf("sha%02d", i)}
		if i == 7 {
			pass.KilledSHAs = []string{"sha03"}
		}
		full.MicroCases = append(full.MicroCases, pass)
	}
	opts.ExistingContract = &full
	rep, err = SynthesizeAndPromoteCEGIS(t.Context(), opts)
	if err != nil || !rep.Promoted || rep.ReplacedCaseName != "cegis_03" || len(rep.Contract.MicroCases) != maxCEGISAutoCases {
		t.Errorf("replaced %q with %d probes, promoted=%t (%s), err=%v", rep.ReplacedCaseName, len(rep.Contract.MicroCases), rep.Promoted, rep.SkipReason, err)
	}
	// Every probe is now the only one that refutes its kernel, so the kept set stays.
	full.MicroCases[7].KilledSHAs = []string{"sha07"}
	rep, err = SynthesizeAndPromoteCEGIS(t.Context(), opts)
	if err != nil || rep.Promoted || !strings.Contains(rep.SkipReason, "slots are full") {
		t.Errorf("report %+v err=%v, want the full set kept", rep, err)
	}
}

func TestSlotGoesToTheProbeSetThatRefutesTheMostKernels(t *testing.T) {
	t.Parallel()
	probe := func(name string, kills ...string) MicroCounterexampleSpec {
		return MicroCounterexampleSpec{Name: name, KilledSHAs: kills}
	}
	for _, tc := range []struct {
		name  string
		cases []MicroCounterexampleSpec
		fresh MicroCounterexampleSpec
		drop  int
		full  bool
	}{
		{"free slot", []MicroCounterexampleSpec{probe("cegis_a", "1"), probe("manual", "2")}, probe("cegis_n", "3"), -1, false},
		{"new probe covers an old one", []MicroCounterexampleSpec{probe("cegis_a", "1"), probe("cegis_b", "2")}, probe("cegis_n", "2", "3"), 1, true},
		{"tie keeps the contract", []MicroCounterexampleSpec{probe("cegis_a", "1"), probe("cegis_b", "2")}, probe("cegis_n", "3"), -1, true},
		{"smallest loss goes", []MicroCounterexampleSpec{probe("cegis_a", "1", "2"), probe("cegis_b", "3")}, probe("cegis_n", "4", "5", "6"), 1, true},
		{"unknown kills stay", []MicroCounterexampleSpec{probe("cegis_a"), probe("cegis_b", "1", "2")}, probe("cegis_n", "3"), -1, true},
	} {
		if drop, full := cegisSlotToFree(tc.cases, tc.fresh, 2); drop != tc.drop || full != tc.full {
			t.Errorf("%s: drop %d full %t, want %d %t", tc.name, drop, full, tc.drop, tc.full)
		}
	}
}

// Workers of one campaign share the work directory, so two kernels at once must not read each other's shapes.
func TestCEGISSearchesInOneDirectoryKeepTheirOwnShapes(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	ctrl := writeFile(t, filepath.Join(dir, "ref.py"), rowScaleControl)
	reports := make([]CEGISPromoteReport, 6)
	var wg sync.WaitGroup
	for i := range reports {
		rows := 40 + 10*i // the separate path starts at 2*rows
		bad := writeFile(t, filepath.Join(dir, fmt.Sprintf("bad%d.py", i)), strings.Replace(rowScaleKernel("1.5"), "rows // 50", fmt.Sprintf("rows // %d", rows), 1))
		wg.Go(func() {
			var err error
			if reports[i], err = SynthesizeAndPromoteCEGIS(t.Context(), CEGISPromoteOptions{
				Task: "row_scale", ControlPath: ctrl, EscapedCandidatePath: bad, WorkDir: filepath.Join(dir, "work"),
			}); err != nil {
				t.Error(err)
			}
		})
	}
	wg.Wait()
	for i, rep := range reports {
		if want := fmt.Sprintf("->[[%d, 1], [1]]", 80+20*i); !rep.Promoted || !strings.Contains(rep.ShrunkDimension, want) {
			t.Errorf("kernel %d: promoted=%t %q (%s), want %q", i, rep.Promoted, rep.ShrunkDimension, rep.SkipReason, want)
		}
	}
}
