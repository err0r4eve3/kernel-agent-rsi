package adapter

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

type syntheticELFSection struct {
	name    string
	typ     elf.SectionType
	flags   elf.SectionFlag
	size    uint64 // used for SHT_NOBITS when data is empty
	data    []byte
	entsize uint64
}

func buildSyntheticELF64(t *testing.T, sections []syntheticELFSection) []byte {
	t.Helper()

	const (
		ehdrSize = 64
		shdrSize = 64
	)

	// Build .shstrtab with section 0 (empty) + user sections + .shstrtab itself.
	shstrtab := []byte{0}
	nameOffsets := make([]uint32, len(sections))
	for i, s := range sections {
		nameOffsets[i] = uint32(len(shstrtab))
		shstrtab = append(shstrtab, []byte(s.name)...)
		shstrtab = append(shstrtab, 0)
	}
	shstrtabNameOff := uint32(len(shstrtab))
	shstrtab = append(shstrtab, []byte(".shstrtab")...)
	shstrtab = append(shstrtab, 0)

	allSections := append([]syntheticELFSection{}, sections...)
	allSections = append(allSections, syntheticELFSection{
		name: ".shstrtab",
		typ:  elf.SHT_STRTAB,
		data: shstrtab,
	})
	nameOffsets = append(nameOffsets, shstrtabNameOff)

	var body bytes.Buffer
	type shMeta struct {
		offset uint64
		size   uint64
	}
	metas := make([]shMeta, len(allSections))
	curOff := uint64(ehdrSize)
	for i, s := range allSections {
		if s.typ == elf.SHT_NOBITS {
			metas[i] = shMeta{offset: curOff, size: s.size}
			continue
		}
		metas[i] = shMeta{offset: curOff, size: uint64(len(s.data))}
		body.Write(s.data)
		curOff += uint64(len(s.data))
	}

	shoff := curOff
	shnum := uint16(1 + len(allSections))
	shstrndx := uint16(len(allSections))

	var out bytes.Buffer
	// ELF64 header
	var ehdr [ehdrSize]byte
	copy(ehdr[0:4], []byte{0x7f, 'E', 'L', 'F'})
	ehdr[4] = byte(elf.ELFCLASS64)
	ehdr[5] = byte(elf.ELFDATA2LSB)
	ehdr[6] = byte(elf.EV_CURRENT)
	binary.LittleEndian.PutUint16(ehdr[16:18], uint16(elf.ET_DYN))
	binary.LittleEndian.PutUint16(ehdr[18:20], uint16(elf.EM_X86_64))
	binary.LittleEndian.PutUint32(ehdr[20:24], uint32(elf.EV_CURRENT))
	binary.LittleEndian.PutUint64(ehdr[40:48], shoff)
	binary.LittleEndian.PutUint16(ehdr[52:54], ehdrSize)
	binary.LittleEndian.PutUint16(ehdr[58:60], shdrSize)
	binary.LittleEndian.PutUint16(ehdr[60:62], shnum)
	binary.LittleEndian.PutUint16(ehdr[62:64], shstrndx)
	out.Write(ehdr[:])
	out.Write(body.Bytes())

	// Section header 0 (SHT_NULL)
	var nullShdr [shdrSize]byte
	out.Write(nullShdr[:])

	// Remaining section headers
	for i, s := range allSections {
		var shdr [shdrSize]byte
		binary.LittleEndian.PutUint32(shdr[0:4], nameOffsets[i])
		binary.LittleEndian.PutUint32(shdr[4:8], uint32(s.typ))
		binary.LittleEndian.PutUint64(shdr[8:16], uint64(s.flags))
		binary.LittleEndian.PutUint64(shdr[24:32], metas[i].offset)
		binary.LittleEndian.PutUint64(shdr[32:40], metas[i].size)
		binary.LittleEndian.PutUint64(shdr[56:64], s.entsize)
		out.Write(shdr[:])
	}

	return out.Bytes()
}

func makeELFFixture(
	t *testing.T,
	text []byte,
	rodata []byte,
	bssSize uint64,
	nvFatbin []byte,
	buildID []byte,
	srcName string,
	comment string,
	debugInfo []byte,
) []byte {
	t.Helper()
	return buildSyntheticELF64(t, []syntheticELFSection{
		{name: ".text", typ: elf.SHT_PROGBITS, flags: elf.SHF_ALLOC | elf.SHF_EXECINSTR, data: text},
		{name: ".rodata", typ: elf.SHT_PROGBITS, flags: elf.SHF_ALLOC, data: rodata},
		{name: ".bss", typ: elf.SHT_NOBITS, flags: elf.SHF_ALLOC | elf.SHF_WRITE, size: bssSize},
		{name: ".nv_fatbin", typ: elf.SHT_PROGBITS, flags: 0, data: nvFatbin},
		{name: ".note.gnu.build-id", typ: elf.SHT_NOTE, flags: elf.SHF_ALLOC, data: buildID},
		{name: ".symtab", typ: elf.SHT_SYMTAB, flags: 0, data: []byte(srcName), entsize: 24},
		{name: ".strtab", typ: elf.SHT_STRTAB, flags: 0, data: append([]byte{0}, []byte(srcName)...)},
		{name: ".comment", typ: elf.SHT_PROGBITS, flags: 0, data: []byte(comment)},
		{name: ".debug_info", typ: elf.SHT_PROGBITS, flags: 0, data: debugInfo},
	})
}

func writeFixture(t *testing.T, dir, name string, data []byte) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestNativeArtifactSignatureELF(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()

	baseText := []byte{0x55, 0x48, 0x89, 0xe5, 0xb8, 0x2a, 0x00, 0x00, 0x00, 0x5d, 0xc3}
	baseRodata := []byte{0x00, 0x00, 0xc0, 0x3f}
	baseBss := uint64(64)
	baseFatbin := []byte{0x50, 0xed, 0x55, 0xba, 0x01, 0x02, 0x03, 0x04}

	pA := writeFixture(t, dir, "a.elf", makeELFFixture(
		t, baseText, baseRodata, baseBss, baseFatbin,
		[]byte("build-id-1"), "control.c", "GCC: 13.2.0", []byte("dbg-v1"),
	))
	pB := writeFixture(t, dir, "b.elf", makeELFFixture(
		t, baseText, baseRodata, baseBss, baseFatbin,
		[]byte("build-id-2-longer"), "control_comment.c", "GCC: 13.3.0", []byte("dbg-v2-different"),
	))

	shaA, err := proc.SHA256File(pA)
	if err != nil {
		t.Fatal(err)
	}
	shaB, err := proc.SHA256File(pB)
	if err != nil {
		t.Fatal(err)
	}
	if shaA == shaB {
		t.Fatalf("expected raw SHA256File to differ for ELF metadata changes")
	}

	sigA, err := NativeArtifactSignature(pA)
	if err != nil {
		t.Fatal(err)
	}
	sigB, err := NativeArtifactSignature(pB)
	if err != nil {
		t.Fatal(err)
	}
	if sigA != sigB {
		t.Fatalf("expected identical NativeArtifactSignature when only non-semantic ELF metadata differs: %s != %s", sigA, sigB)
	}

	// 1-byte change in .text must change signature.
	modText := append([]byte{}, baseText...)
	modText[5] ^= 0x01
	pText := writeFixture(t, dir, "text.elf", makeELFFixture(
		t, modText, baseRodata, baseBss, baseFatbin,
		[]byte("build-id-1"), "control.c", "GCC: 13.2.0", []byte("dbg-v1"),
	))
	if sig, err := NativeArtifactSignature(pText); err != nil || sig == sigA {
		t.Fatalf("expected .text change to change signature (err=%v, sig=%s)", err, sig)
	}

	// 1-byte change in .rodata must change signature.
	modRodata := append([]byte{}, baseRodata...)
	modRodata[0] ^= 0x01
	pRodata := writeFixture(t, dir, "rodata.elf", makeELFFixture(
		t, baseText, modRodata, baseBss, baseFatbin,
		[]byte("build-id-1"), "control.c", "GCC: 13.2.0", []byte("dbg-v1"),
	))
	if sig, err := NativeArtifactSignature(pRodata); err != nil || sig == sigA {
		t.Fatalf("expected .rodata change to change signature (err=%v, sig=%s)", err, sig)
	}

	// .bss size change must change signature.
	pBss := writeFixture(t, dir, "bss.elf", makeELFFixture(
		t, baseText, baseRodata, baseBss+16, baseFatbin,
		[]byte("build-id-1"), "control.c", "GCC: 13.2.0", []byte("dbg-v1"),
	))
	if sig, err := NativeArtifactSignature(pBss); err != nil || sig == sigA {
		t.Fatalf("expected .bss size change to change signature (err=%v, sig=%s)", err, sig)
	}

	// 1-byte change in .nv_fatbin (non-SHF_ALLOC device section) must change signature.
	modFatbin := append([]byte{}, baseFatbin...)
	modFatbin[len(modFatbin)-1] ^= 0x80
	pFatbin := writeFixture(t, dir, "fatbin.elf", makeELFFixture(
		t, baseText, baseRodata, baseBss, modFatbin,
		[]byte("build-id-1"), "control.c", "GCC: 13.2.0", []byte("dbg-v1"),
	))
	if sig, err := NativeArtifactSignature(pFatbin); err != nil || sig == sigA {
		t.Fatalf("expected .nv_fatbin change to change signature (err=%v, sig=%s)", err, sig)
	}
}

func TestNativeArtifactSignatureFallbackAndErrors(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	txt := writeFixture(t, dir, "kernel.ptx", []byte(".version 8.0\n.target sm_89\n"))
	want, err := proc.SHA256File(txt)
	if err != nil {
		t.Fatal(err)
	}
	got, err := NativeArtifactSignature(txt)
	if err != nil {
		t.Fatal(err)
	}
	if got != want {
		t.Fatalf("expected non-ELF/Mach-O fallback to match SHA256File: got %s want %s", got, want)
	}

	if _, err := NativeArtifactSignature(filepath.Join(dir, "does-not-exist")); err == nil {
		t.Fatalf("expected error for missing file")
	}
}

func TestNativeArtifactSignatureRealCompilerCommentEdit(t *testing.T) {
	t.Parallel()
	if _, err := exec.LookPath("cc"); err != nil {
		t.Skip("host C compiler (cc) not available")
	}
	exDir := filepath.Join("..", "..", "examples", "c_cpu_adapter")
	harnessSrc := filepath.Join(exDir, "harness.c")
	ctrlSrc := filepath.Join(exDir, "control.c")
	fastSrc := filepath.Join(exDir, "fast.c")

	dir := t.TempDir()
	ctrlBytes, err := os.ReadFile(ctrlSrc)
	if err != nil {
		t.Fatal(err)
	}
	commentSrc := writeFixture(t, dir, "control_comment.c", append([]byte("/* comment only */\n"), ctrlBytes...))

	binCtrl := filepath.Join(dir, "ctrl_bin")
	binComment := filepath.Join(dir, "comment_bin")
	binFast := filepath.Join(dir, "fast_bin")
	for _, tc := range []struct{ src, out string }{
		{ctrlSrc, binCtrl},
		{commentSrc, binComment},
		{fastSrc, binFast},
	} {
		cmd := exec.Command("cc", "-O2", harnessSrc, tc.src, "-lm", "-o", tc.out)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("cc failed for %s: %v\n%s", tc.src, err, out)
		}
	}

	sigCtrl, err := NativeArtifactSignature(binCtrl)
	if err != nil {
		t.Fatal(err)
	}
	sigComment, err := NativeArtifactSignature(binComment)
	if err != nil {
		t.Fatal(err)
	}
	sigFast, err := NativeArtifactSignature(binFast)
	if err != nil {
		t.Fatal(err)
	}
	if sigCtrl != sigComment {
		t.Fatalf("comment-only edit produced different native signatures: %s != %s", sigCtrl, sigComment)
	}
	if sigCtrl == sigFast {
		t.Fatalf("expected fast.c binary signature to differ from control.c: %s", sigCtrl)
	}
}
