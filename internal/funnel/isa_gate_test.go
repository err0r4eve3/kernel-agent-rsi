package funnel

import (
	"encoding/binary"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestExtractCanonicalISA_PTXAndMIR(t *testing.T) {
	tmp := t.TempDir()
	ptxA := filepath.Join(tmp, "a.ptx")
	ptxB := filepath.Join(tmp, "b.ptx")
	ptxC := filepath.Join(tmp, "c.ptx")

	_ = os.WriteFile(ptxA, []byte(`
// generated header comment
.version 8.0
.target sm_90
.file 1 "/tmp/a.cu"
.visible .entry k(.param .u64 p0) {
    .loc 1 12 4
    ld.param.u64 %rd1, [p0];   // load ptr
    ret;
}
`), 0o644)
	_ = os.WriteFile(ptxB, []byte(`
/* completely different block comment */
.version 8.0
.target sm_90
.file 1 "/other/path/b.cu"
.visible .entry k(.param .u64 p0) {
    .loc 1 99 1
    ld.param.u64   %rd1,   [p0];
    ret;
}
`), 0o644)
	_ = os.WriteFile(ptxC, []byte(`
.version 8.0
.target sm_90
.visible .entry k(.param .u64 p0) {
    ld.param.u64 %rd2, [p0];
    ret;
}
`), 0o644)

	ha, ma, err := ExtractCanonicalISA(ptxA, false)
	if err != nil || ma != "ptx-canonical" {
		t.Fatalf("ptxA: hash=%s method=%s err=%v", ha, ma, err)
	}
	hb, mb, err := ExtractCanonicalISA(ptxB, false)
	if err != nil || mb != "ptx-canonical" || ha != hb {
		t.Fatalf("expected identical canonical PTX hash: a=%s(%s) b=%s(%s) err=%v", ha, ma, hb, mb, err)
	}
	hc, _, err := ExtractCanonicalISA(ptxC, false)
	if err != nil || hc == ha {
		t.Fatalf("expected changed instruction to alter PTX hash: a=%s c=%s err=%v", ha, hc, err)
	}

	llA := filepath.Join(tmp, "a.ll")
	llB := filepath.Join(tmp, "b.ll")
	_ = os.WriteFile(llA, []byte("; ModuleID = 'a.c'\nsource_filename = \"a.c\"\ndefine i32 @f(i32 %x) {\n  ret i32 %x, !dbg !12\n}\n"), 0o644)
	_ = os.WriteFile(llB, []byte("; ModuleID = 'b.c'\nsource_filename = \"b.c\"\ndefine i32 @f(i32 %x) {\n  ret i32 %x, !dbg !99 ; diff\n}\n"), 0o644)
	la, lm, err := ExtractCanonicalISA(llA, false)
	lb, _, err2 := ExtractCanonicalISA(llB, false)
	if err != nil || err2 != nil || lm != "mir-canonical" || la != lb {
		t.Fatalf("expected identical canonical LLVM IR hash: a=%s b=%s method=%s errs=%v/%v", la, lb, lm, err, err2)
	}
}

// buildTestELF64 constructs a minimal 64-bit little-endian ELF with .text, one extra section, and .shstrtab.
func buildTestELF64(elfType uint16, alignShdr bool, textBytes []byte, extraName string, extraFlags uint64, extraBytes []byte) []byte {
	shstr := []byte("\x00.text\x00" + extraName + "\x00.shstrtab\x00")
	textOff := uint64(64)
	extraOff := textOff + uint64(len(textBytes))
	shstrOff := extraOff + uint64(len(extraBytes))
	shOff := shstrOff + uint64(len(shstr))
	if alignShdr {
		shOff = (shOff + 7) &^ 7
	}
	buf := make([]byte, shOff+4*64)

	copy(buf[0:4], []byte{0x7f, 'E', 'L', 'F'})
	buf[4] = 2 // ELFCLASS64
	buf[5] = 1 // ELFDATA2LSB
	buf[6] = 1 // EV_CURRENT
	binary.LittleEndian.PutUint16(buf[16:18], elfType)
	binary.LittleEndian.PutUint16(buf[18:20], 62) // EM_X86_64
	binary.LittleEndian.PutUint32(buf[20:24], 1)  // EV_CURRENT
	binary.LittleEndian.PutUint64(buf[40:48], shOff)
	binary.LittleEndian.PutUint16(buf[52:54], 64) // ehsize
	binary.LittleEndian.PutUint16(buf[58:60], 64) // shentsize
	binary.LittleEndian.PutUint16(buf[60:62], 4)  // shnum
	binary.LittleEndian.PutUint16(buf[62:64], 3)  // shstrndx

	copy(buf[textOff:], textBytes)
	copy(buf[extraOff:], extraBytes)
	copy(buf[shstrOff:], shstr)

	writeShdr := func(idx int, nameOff, typ uint32, flags, off, size uint64) {
		p := int(shOff) + idx*64
		binary.LittleEndian.PutUint32(buf[p:p+4], nameOff)
		binary.LittleEndian.PutUint32(buf[p+4:p+8], typ)
		binary.LittleEndian.PutUint64(buf[p+8:p+16], flags)
		binary.LittleEndian.PutUint64(buf[p+24:p+32], off)
		binary.LittleEndian.PutUint64(buf[p+32:p+40], size)
	}
	writeShdr(1, 1, 1, 0x6, textOff, uint64(len(textBytes)))
	writeShdr(2, 7, 1, extraFlags, extraOff, uint64(len(extraBytes)))
	writeShdr(3, uint32(7+len(extraName)+1), 3, 0, shstrOff, uint64(len(shstr)))
	return buf
}

func buildMinimalELF64(textBytes, commentBytes []byte) []byte {
	return buildTestELF64(1, false, textBytes, ".comment", 0x30, commentBytes)
}

func TestExtractCanonicalISA_ELFIgnoresCommentSection(t *testing.T) {
	tmp := t.TempDir()
	e1 := filepath.Join(tmp, "k1.hsaco")
	e2 := filepath.Join(tmp, "k2.hsaco")
	e3 := filepath.Join(tmp, "k3.hsaco")
	_ = os.WriteFile(e1, buildMinimalELF64([]byte{0x90, 0xc3}, []byte("clang 19.0")), 0o644)
	_ = os.WriteFile(e2, buildMinimalELF64([]byte{0x90, 0xc3}, []byte("clang 20.1")), 0o644)
	_ = os.WriteFile(e3, buildMinimalELF64([]byte{0x48, 0x31, 0xc0, 0xc3}, []byte("clang 20.1")), 0o644)

	h1, m1, err := ExtractCanonicalISA(e1, false)
	h2, m2, err2 := ExtractCanonicalISA(e2, false)
	h3, _, err3 := ExtractCanonicalISA(e3, false)
	if err != nil || err2 != nil || err3 != nil || m1 != "elf-text" || m2 != "elf-text" {
		t.Fatalf("unexpected elf parse results: m1=%s m2=%s errs=%v/%v/%v", m1, m2, err, err2, err3)
	}
	if h1 != h2 {
		t.Fatalf("expected identical .text hash across .comment edits: %s vs %s", h1, h2)
	}
	if h1 == h3 {
		t.Fatalf("expected different .text bytes to yield different hash")
	}
}

func TestEvaluateResourceCliff(t *testing.T) {
	maxSmem := uint64(65536)
	arch := &verify.ArchSpec{MaxSharedMemPerCUBytes: &maxSmem}
	c4, c2, c0 := uint64(4), uint64(2), uint64(0)
	dDrop := -25.0

	// 1. Spill explosion blocks.
	rSpill := EvaluateResourceCliff(&verify.ResourceDiffReport{
		ControlSpillBytes:   0,
		CandidateSpillBytes: 512,
		DeltaSpillBytes:     512,
		RegressedSpill:      true,
	}, arch, ISAGateConfig{})
	if !rSpill.Blocked || rSpill.Action != "block" || len(rSpill.Findings) == 0 || rSpill.Findings[0].Code != "spill_cliff" {
		t.Fatalf("expected spill_cliff block, got %+v", rSpill)
	}

	// 2. Minor spill warns without blocking.
	rSmall := EvaluateResourceCliff(&verify.ResourceDiffReport{
		ControlSpillBytes:   0,
		CandidateSpillBytes: 16,
		DeltaSpillBytes:     16,
		RegressedSpill:      true,
	}, arch, ISAGateConfig{})
	if rSmall.Blocked || rSmall.Action != "warn" || len(rSmall.Warnings) == 0 {
		t.Fatalf("expected mild spill warn, got %+v", rSmall)
	}

	// 3. Shared/LDS exceeding CU limit blocks.
	rSmem := EvaluateResourceCliff(&verify.ResourceDiffReport{
		ControlSmemBytes:   32768,
		CandidateSmemBytes: 70000,
	}, arch, ISAGateConfig{})
	if !rSmem.Blocked || rSmem.Findings[0].Code != "smem_exceeds_cu_limit" {
		t.Fatalf("expected smem_exceeds_cu_limit block, got %+v", rSmem)
	}

	// 4. Shared/LDS residency drop warns by default, blocks when opted in.
	rdRes := &verify.ResourceDiffReport{
		ControlSmemBytes:      16384,
		CandidateSmemBytes:    32768,
		ControlResidentCTAs:   &c4,
		CandidateResidentCTAs: &c2,
		DeltaOccupancyPct:     &dDrop,
		RegressedOccupancy:    true,
	}
	rWarn := EvaluateResourceCliff(rdRes, arch, ISAGateConfig{})
	if rWarn.Blocked || rWarn.Action != "warn" {
		t.Fatalf("expected residency drop warn by default, got %+v", rWarn)
	}
	rBlock := EvaluateResourceCliff(rdRes, arch, ISAGateConfig{BlockOnOccupancyCliff: true})
	if !rBlock.Blocked || rBlock.Action != "block" {
		t.Fatalf("expected residency drop block when BlockOnOccupancyCliff=true, got %+v", rBlock)
	}

	// 5. Zero resident CTAs always blocks.
	rZero := EvaluateResourceCliff(&verify.ResourceDiffReport{
		CandidateResidentCTAs: &c0,
	}, arch, ISAGateConfig{})
	if !rZero.Blocked || rZero.Findings[0].Code != "zero_resident_ctas" {
		t.Fatalf("expected zero_resident_ctas block, got %+v", rZero)
	}
}

func TestISAGateRealCCPUCanonicalNoOpAndDisasmFallback(t *testing.T) {
	t.Parallel()
	if _, err := exec.LookPath("cc"); err != nil {
		t.Skip("host C compiler (cc) not available")
	}
	root := repoRoot(t)
	cliBin := buildCLIBin(t, root)
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	tmp := t.TempDir()
	exDir := filepath.Join(root, "examples", "c_cpu_adapter")
	specPath := filepath.Join(exDir, "adapter-spec.json")
	ar := &adapter.Runner{BridgeCmd: []string{cliBin, "adapter-cmd", "--spec", specPath}}

	ctrlSrc := filepath.Join(exDir, "control.c")
	ctrlBytes, _ := os.ReadFile(ctrlSrc)

	// Add a used non-code global byte array in a separate data section so the whole-binary SHA256
	// definitely changes while the compiled machine instructions (__text / .text) remain identical.
	metaSrc := filepath.Join(tmp, "control_meta_noop.c")
	metaDef := "\n__attribute__((used)) static const unsigned char karsi_unused_meta[64] = \"karsi-dead-metadata-v2\";\n"
	if err := os.WriteFile(metaSrc, append(append([]byte{}, ctrlBytes...), []byte(metaDef)...), 0o644); err != nil {
		t.Fatal(err)
	}

	rep, err := RunScreen(ScreenConfig{
		ControlPath:   ctrlSrc,
		CandidatePath: metaSrc,
		Cases:         []int{1},
		Adapter:       ar,
		Verifier:      c,
		DeviceIndex:   nextFunnelDevice(),
		OutputDir:     filepath.Join(tmp, "out-isa-noop"),
		TimingMode:    "cold",
		FlushBytes:    64 * 1024,
	})
	if err != nil {
		t.Fatalf("RunScreen failed: %v", err)
	}
	if rep.StageReached != "PREFLIGHT" || rep.Passed {
		t.Fatalf("expected PREFLIGHT block, got stage=%s err=%s passed=%v reason=%s", rep.StageReached, rep.ErrorStage, rep.Passed, rep.Reason)
	}
	if rep.ErrorStage != "isa_noop" {
		t.Fatalf("expected isa_noop (whole binary changed, canonical .text identical), got err=%s reason=%s isa=%+v", rep.ErrorStage, rep.Reason, rep.ISAGate)
	}
	if rep.ISAGate == nil || !rep.ISAGate.NoOp || !rep.ISAGate.Blocked {
		t.Fatalf("expected ISAGateReport NoOp+Blocked, got %+v", rep.ISAGate)
	}
	if rep.AdapterCalls != 2 {
		t.Fatalf("expected 0 GPU/timing calls (only 2 preflights), got %d adapter calls", rep.AdapterCalls)
	}

	// Verify objdump fallback also yields matching canonical hash when PreferDisasm is true.
	if _, err := exec.LookPath("objdump"); err == nil && len(rep.ISAGate.Cases) == 1 {
		chk := rep.ISAGate.Cases[0]
		h1, m1, err1 := ExtractCanonicalISA(chk.ControlArtifact, true)
		h2, m2, err2 := ExtractCanonicalISA(chk.CandidateArtifact, true)
		if err1 != nil || err2 != nil || m1 != "objdump-disasm" || m2 != "objdump-disasm" || h1 != h2 {
			t.Fatalf("expected matching objdump-disasm hashes: %s(%s) vs %s(%s) errs=%v/%v", h1, m1, h2, m2, err1, err2)
		}
	}
}

func TestISAGateBlocksResourceCliffBeforeTiming(t *testing.T) {
	t.Parallel()
	dev := nextFunnelDevice()
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	cliBin := buildCLIBin(t, repoRoot(t))
	tmp := t.TempDir()

	ctrl := filepath.Join(tmp, "ctrl.cu")
	cand := filepath.Join(tmp, "cand.cu")
	_ = os.WriteFile(ctrl, []byte("__global__ void k() {}\n"), 0o644)
	_ = os.WriteFile(cand, []byte("__global__ void k() { int x = 1; (void)x; }\n"), 0o644)
	benchMarker := filepath.Join(tmp, "bench.ran")

	// Emit distinct artifact bytes + ptxas spill explosion (0 -> 512B).
	compileScript := `src="$1"; out="$2"; cp "$src" "$out"; if grep -q "int x" "$src"; then echo "ptxas info : Used 128 registers, 512 bytes spill stores, 512 bytes spill loads, 4096 bytes smem" >&2; else echo "ptxas info : Used 32 registers, 0 bytes spill stores, 0 bytes spill loads, 4096 bytes smem" >&2; fi`
	spec := adapter.CmdAdapterSpec{
		CompileCmd: []string{"/bin/sh", "-c", compileScript, "sh", "{source}", "{artifact}"},
		BenchCmd:   []string{"/bin/sh", "-c", "touch \"$1\"; printf '{\"samples_us\":[10.0,10.0,10.0,10.0],\"pre_call_flushes\":4}\\n'", "sh", benchMarker},
	}
	sb, _ := json.Marshal(spec)
	specPath := filepath.Join(tmp, "spec.json")
	_ = os.WriteFile(specPath, sb, 0o644)
	ar := &adapter.Runner{BridgeCmd: []string{cliBin, "adapter-cmd", "--spec", specPath}}

	maxSmem := uint64(65536)
	maxRegs := uint64(65536)
	maxT := uint64(2048)
	warp := uint64(32)
	arch := &verify.ArchSpec{WarpSize: &warp, MaxThreadsPerCU: &maxT, MaxRegsPerCU: &maxRegs, MaxSharedMemPerCUBytes: &maxSmem}

	rep, err := RunScreen(ScreenConfig{
		ControlPath:   ctrl,
		CandidatePath: cand,
		Cases:         []int{1},
		Adapter:       ar,
		Verifier:      c,
		DeviceIndex:   dev,
		ArchSpec:      arch,
		OutputDir:     filepath.Join(tmp, "out-cliff"),
		SkipT0:        true,
		TimingMode:    "warm",
	})
	if err != nil {
		t.Fatalf("RunScreen: %v", err)
	}
	if rep.StageReached != "PREFLIGHT" || rep.ErrorStage != "resource_cliff" || rep.Passed {
		t.Fatalf("expected PREFLIGHT resource_cliff block, got %+v", rep)
	}
	if rep.ISAGate == nil || !rep.ISAGate.Blocked || !strings.Contains(rep.ISAGate.Summary, "spill") {
		t.Fatalf("expected structured spill cliff finding, got %+v", rep.ISAGate)
	}
	if _, serr := os.Stat(benchMarker); serr == nil {
		t.Fatalf("bench must NOT execute when resource_cliff blocks candidate")
	}

	// Second candidate sharing warm CacheFile must still trigger resource_cliff rather than skipping ctrlLog.
	cacheFile := filepath.Join(tmp, "t1-cache.json")
	goodCand := filepath.Join(tmp, "cand_ok.cu")
	_ = os.WriteFile(goodCand, []byte("__global__ void k() { int ok = 2; (void)ok; }\n"), 0o644)
	_, err = RunScreen(ScreenConfig{
		ControlPath:   ctrl,
		CandidatePath: goodCand,
		Cases:         []int{1},
		Adapter:       ar,
		Verifier:      c,
		DeviceIndex:   dev,
		ArchSpec:      arch,
		CacheFile:     cacheFile,
		OutputDir:     filepath.Join(tmp, "out-warm-seed"),
		SkipT0:        true,
		T1Only:        true,
		TimingMode:    "warm",
	})
	if err != nil {
		t.Fatalf("warm cache seed RunScreen: %v", err)
	}
	_ = os.Remove(benchMarker)
	cand2 := filepath.Join(tmp, "cand2.cu")
	_ = os.WriteFile(cand2, []byte("__global__ void k() { int x = 9; (void)x; }\n"), 0o644)
	rep2, err := RunScreen(ScreenConfig{
		ControlPath:   ctrl,
		CandidatePath: cand2,
		Cases:         []int{1},
		Adapter:       ar,
		Verifier:      c,
		DeviceIndex:   dev,
		ArchSpec:      arch,
		CacheFile:     cacheFile,
		OutputDir:     filepath.Join(tmp, "out-cliff-cached"),
		SkipT0:        true,
		TimingMode:    "warm",
	})
	if err != nil {
		t.Fatalf("cached RunScreen: %v", err)
	}
	if rep2.StageReached != "PREFLIGHT" || rep2.ErrorStage != "resource_cliff" || rep2.Passed {
		t.Fatalf("expected second candidate with warm CacheFile to still hit resource_cliff, got %+v", rep2)
	}
}
