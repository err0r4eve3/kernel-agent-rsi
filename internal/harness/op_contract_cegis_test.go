package harness

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
)

func TestCEGISShrinksStrideMutationAndScaleEscapesWithZeroFPAndSingleVarAblation(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	dir := t.TempDir()

	// Reference operator: weighted row-scale y[i, j] = x[i, j] * weight[j] * scale,
	// respecting arbitrary 2D/1D strides via coordinate indexing (no in-place mutation).
	ctrlSrc := `def run(x, weight, scale):
    rows, cols = x.shape
    out = x.clone_preserve_strides() if hasattr(x, "clone_preserve_strides") else x.clone()
    for i in range(rows):
        for j in range(cols):
            out[i, j] = x[i, j] * weight[j] * scale
    return out
`
	// Valid CONFIRMED champion: computes into fresh contiguous buffer using logical indexing (100% stride-safe).
	champSrc := `def run(x, weight, scale):
    rows, cols = x.shape
    buf = [0.0] * (rows * cols)
    cls = type(x)
    out = cls(buf, 0, (rows, cols), (cols, 1))
    for i in range(rows):
        for j in range(cols):
            out[i, j] = (x[i, j] * scale) * weight[j]
    return out
`
	// Escaped Buggy Kernel 1 (inner/1D weight stride bug): directly indexes raw backing _storage
	// assuming contiguous stride=1! Passes contiguous fixed-seed probes, fails non-contiguous inner/weight stride.
	escapedStrideBug := `def run(x, weight, scale):
    rows, cols = x.shape
    buf = [0.0] * (rows * cols)
    cls = type(x)
    out = cls(buf, 0, (rows, cols), (cols, 1))
    for i in range(rows):
        for j in range(cols):
            val_x = x._storage[x._offset + i * cols + j]
            val_w = weight._storage[weight._offset + j]
            out[i, j] = val_x * val_w * scale
    return out
`
	// Escaped Buggy Kernel 2 (P6 input immutability violation): mutates x in place!
	escapedMutateBug := `def run(x, weight, scale):
    rows, cols = x.shape
    for i in range(rows):
        for j in range(cols):
            x[i, j] = x[i, j] * weight[j] * scale
    return x
`
	// Escaped Buggy Kernel 3 (high-magnitude clamping / overflow bug): stride-safe and non-mutating,
	// so it escapes both fixedContigProbe (x in [1..4]) and reloaded1 (scale=0.5), failing high_mag_scale (P5)!
	escapedScaleBug := `def run(x, weight, scale):
    rows, cols = x.shape
    buf = [0.0] * (rows * cols)
    cls = type(x)
    out = cls(buf, 0, (rows, cols), (cols, 1))
    for i in range(rows):
        for j in range(cols):
            xv = x[i, j]
            if xv > 8.0:
                xv = 8.0
            out[i, j] = xv * weight[j] * scale
    return out
`

	ctrlPath := writeFile(t, filepath.Join(dir, "weighted_scale_ref.py"), ctrlSrc)
	champPath := writeFile(t, filepath.Join(dir, "weighted_scale_champ.py"), champSrc)
	strideBugPath := writeFile(t, filepath.Join(dir, "cand_stride_bug.py"), escapedStrideBug)
	mutateBugPath := writeFile(t, filepath.Join(dir, "cand_mutate_bug.py"), escapedMutateBug)
	scaleBugPath := writeFile(t, filepath.Join(dir, "cand_scale_bug.py"), escapedScaleBug)

	// Simpler alternative (single-variable ablation baseline): fixed-seed contiguous micro-probe without non-contiguous/P6 CEGIS.
	fixedContigProbe := MicroCounterexampleSpec{
		Name:           "fixed_contiguous_seed",
		PreconditionID: "P5",
		Summary:        "Contiguous fixed-seed equivalence check",
		ScriptBody: `import argparse, importlib.util, sys
def _load(tag, p):
    sp = importlib.util.spec_from_file_location(tag, p)
    m = importlib.util.module_from_spec(sp)
    sys.modules[tag] = m
    sp.loader.exec_module(m)
    return m
class Buf:
    def __init__(self, storage, offset, shape, strides):
        self._storage, self._offset, self.shape, self._strides = storage, offset, shape, strides
    def clone_preserve_strides(self):
        return Buf(list(self._storage), self._offset, self.shape, self._strides)
    def __getitem__(self, idx):
        i, j = (idx if isinstance(idx, tuple) else (idx, 0))
        return self._storage[self._offset + i * self._strides[0] + j * self._strides[1]] if len(self.shape) == 2 else self._storage[self._offset + idx * self._strides[0]]
    def __setitem__(self, idx, v):
        i, j = idx
        self._storage[self._offset + i * self._strides[0] + j * self._strides[1]] = float(v)
ap = argparse.ArgumentParser()
ap.add_argument("--control", required=True)
ap.add_argument("--candidate", required=True)
ap.add_argument("--case", default="")
args = ap.parse_args()
ctrl = _load("c0", args.control)
cand = _load("c1", args.candidate)
x1 = Buf([1.0, 2.0, 3.0, 4.0], 0, (2, 2), (2, 1))
w1 = Buf([0.5, 1.5], 0, (2,), (1,))
x2 = Buf([1.0, 2.0, 3.0, 4.0], 0, (2, 2), (2, 1))
w2 = Buf([0.5, 1.5], 0, (2,), (1,))
r = ctrl.run(x1, w1, 0.25)
g = cand.run(x2, w2, 0.25)
for i in range(2):
    for j in range(2):
        if abs(r[i, j] - g[i, j]) > 1e-4:
            sys.exit(1)
`,
	}
	baseContract := OperatorContract{
		Schema:        OperatorContractSchemaV1,
		Task:          "weighted_scale_ref",
		Preconditions: []PreconditionSpec{{ID: "P5", Category: "numerical_equivalence", Statement: "Match reference output"}},
		MicroCases:    []MicroCounterexampleSpec{fixedContigProbe},
	}

	// Ablation baseline verification: both escaped bugs PASS the simpler fixed-seed contiguous probe!
	repBase1, err := RunMicroCounterexamples(ctx, &baseContract, ctrlPath, strideBugPath, dir)
	if err != nil || !repBase1.Passed {
		t.Fatalf("expected stride bug to escape contiguous baseline probe, got %+v err=%v", repBase1, err)
	}
	repBase2, err := RunMicroCounterexamples(ctx, &baseContract, ctrlPath, mutateBugPath, dir)
	if err != nil || !repBase2.Passed {
		t.Fatalf("expected in-place mutation bug to escape simple output-only probe, got %+v err=%v", repBase2, err)
	}

	// Step 1: Run deterministic CEGIS on Escaped Bug 1 (stride bug) -> shrinks [17, 33] down to minimal shape & persists.
	contractPath := filepath.Join(dir, "contracts", "weighted_scale_ref.json")
	cegis1, err := SynthesizeAndPromoteCEGIS(ctx, CEGISPromoteOptions{
		ContractPath:         contractPath,
		Task:                 "weighted_scale_ref",
		ControlPath:          ctrlPath,
		EscapedCandidatePath: strideBugPath,
		ChampionPaths:        []string{champPath},
		ExistingContract:     &baseContract,
		WorkDir:              filepath.Join(dir, "work1"),
	})
	if err != nil {
		t.Fatalf("SynthesizeAndPromoteCEGIS stride bug: %v", err)
	}
	if !cegis1.Promoted || cegis1.PreconditionID != "P3" {
		t.Fatalf("expected promoted P3 stride counterexample, got %+v", cegis1)
	}
	if !strings.Contains(cegis1.ShrunkDimension, "->[[2, 1]") && !strings.Contains(cegis1.ShrunkDimension, "->[[1, 2]") {
		t.Fatalf("expected binary ddmin dimension shrink to 2x1 or 1x2, got %q", cegis1.ShrunkDimension)
	}

	// Reload contract from disk (cross-process read-back closure) and verify:
	// (a) kills strideBugPath in T1-micro with P3 attribution;
	// (b) 0 false positives on ctrlPath and champPath;
	// (c) idempotent re-run reports AlreadyCaught=true without adding duplicate probes.
	reloaded1, err := LoadOperatorContract(contractPath)
	if err != nil {
		t.Fatalf("LoadOperatorContract after CEGIS 1: %v", err)
	}
	kill1, err := RunMicroCounterexamples(ctx, reloaded1, ctrlPath, strideBugPath, dir)
	if err != nil || kill1.Passed || kill1.ViolatedPreconditionID != "P3" {
		t.Fatalf("expected reloaded contract to kill stride bug with P3, got %+v err=%v", kill1, err)
	}
	if err := VerifyContractZeroFP(ctx, reloaded1, ctrlPath, []string{champPath}, dir); err != nil {
		t.Fatalf("VerifyContractZeroFP on reloaded1: %v", err)
	}
	idem, err := SynthesizeAndPromoteCEGIS(ctx, CEGISPromoteOptions{
		ContractPath:         contractPath,
		Task:                 "weighted_scale_ref",
		ControlPath:          ctrlPath,
		EscapedCandidatePath: strideBugPath,
		ChampionPaths:        []string{champPath},
		ExistingContract:     reloaded1,
		WorkDir:              filepath.Join(dir, "work1b"),
	})
	if err != nil || !idem.AlreadyCaught || idem.Promoted {
		t.Fatalf("expected idempotent AlreadyCaught=true, got %+v err=%v", idem, err)
	}

	// Step 2a: Because CEGIS standalone probes enforce P6 input immutability automatically,
	// reloaded1 ALREADY kills mutateBugPath with P6 (zero redundant probes added).
	killMut, err := RunMicroCounterexamples(ctx, reloaded1, ctrlPath, mutateBugPath, dir)
	if err != nil || killMut.Passed || killMut.ViolatedPreconditionID != "P6" {
		t.Fatalf("expected reloaded1 to kill in-place mutation bug with P6, got %+v err=%v", killMut, err)
	}

	// Step 2b: Run deterministic CEGIS on Escaped Bug 3 (hardcoded scale) -> shrinks to [[1, 1], [1]] and adds P5 probe!
	cegis2, err := SynthesizeAndPromoteCEGIS(ctx, CEGISPromoteOptions{
		ContractPath:         contractPath,
		Task:                 "weighted_scale_ref",
		ControlPath:          ctrlPath,
		EscapedCandidatePath: scaleBugPath,
		ChampionPaths:        []string{champPath},
		ExistingContract:     reloaded1,
		WorkDir:              filepath.Join(dir, "work2"),
	})
	if err != nil {
		t.Fatalf("SynthesizeAndPromoteCEGIS scale bug: %v", err)
	}
	if !cegis2.Promoted || cegis2.PreconditionID != "P5" || !strings.Contains(cegis2.ShrunkDimension, "->[[1, 1], [1]]") {
		t.Fatalf("expected promoted P5 scale counterexample shrunk to [[1, 1], [1]], got %+v", cegis2)
	}

	reloaded2, err := LoadOperatorContract(contractPath)
	if err != nil {
		t.Fatalf("LoadOperatorContract after CEGIS 2: %v", err)
	}
	kill2, err := RunMicroCounterexamples(ctx, reloaded2, ctrlPath, scaleBugPath, dir)
	if err != nil || kill2.Passed || kill2.ViolatedPreconditionID != "P5" {
		t.Fatalf("expected reloaded contract to kill scale bug with P5, got %+v err=%v", kill2, err)
	}
	if err := VerifyContractZeroFP(ctx, reloaded2, ctrlPath, []string{champPath}, dir); err != nil {
		t.Fatalf("VerifyContractZeroFP on reloaded2: %v", err)
	}
}
