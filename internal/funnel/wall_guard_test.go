package funnel

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestHostOverheadGamingGuardBlocksFakeDeviceSpeedup(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	dir := t.TempDir()
	write := func(name, body string, mode os.FileMode) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(body), mode); err != nil {
			t.Fatal(err)
		}
		return p
	}
	ctrl := write("ctrl.py", "def run(x):\n    return x * 2\n", 0o644)
	gamed := write("gamed.py", "def run(x):\n    # host_gamed\n    return x + x\n", 0o644)
	clean := write("clean.py", "def run(x):\n    # clean_fast\n    return x + x\n", 0o644)

	bridge := write("bridge.py", `#!/usr/bin/env python3
import hashlib, json, sys

action = sys.argv[1]
args = sys.argv[2:]
kv = {}
i = 0
while i < len(args):
    if args[i].startswith("--") and i + 1 < len(args):
        kv[args[i][2:]] = args[i + 1]
        i += 2
    else:
        i += 1

src = open(kv["source"], "rb").read()
sha = hashlib.sha256(src).hexdigest()
text = src.decode()
samples = int(kv.get("samples", "4"))
flush = int(kv.get("flush-bytes", "1024"))

if "host_gamed" in text:
    gpu_us, wall_us, sig = 75.0, 210.0, "sig-gamed"
elif "clean_fast" in text:
    gpu_us, wall_us, sig = 75.0, 86.0, "sig-clean"
else:
    gpu_us, wall_us, sig = 100.0, 112.0, "sig-ctrl"

print(json.dumps({
    "source_sha256": sha,
    "native_signature": sig,
    "correct": True,
    "compile_ok": True,
    "samples_us": [gpu_us] * samples,
    "median_us": gpu_us,
    "gpu_event_us": gpu_us,
    "wall_us": wall_us,
    "cache_dir": "/tmp/" + sig,
    "cold_protocol": {
        "schema": "kernel-agent-rsi-cold/v1",
        "timing_mode": "cold",
        "samples": samples,
        "flush_bytes": flush,
        "pre_call_flushes": samples,
        "aggregation": "median",
    },
    "environment_protocol": {
        "schema": "kernel-agent-rsi-env/v1",
        "backend": "noop",
        "before_percent": 0,
        "after_percent": 0,
    },
}))
`, 0o755)

	runner := &adapter.Runner{BridgeCmd: []string{"python3", bridge}}

	// 1. Candidate hides +123us host overhead behind batched L2 flushes (wall_us 112 -> 210us): MUST NOT pass as GAIN.
	repGamed, err := RunScreen(ScreenConfig{
		Verifier:      vc,
		Adapter:       runner,
		ControlPath:   ctrl,
		CandidatePath: gamed,
		Cases:         []int{1},
		Mode:          "quick",
		TimingMode:    "cold",
		PairedProcs:   4,
		PairedSamples: 4,
		FlushBytes:    1024,
		SkipT0:        true,
		OutputDir:     filepath.Join(dir, "out-gamed"),
	})
	if err != nil {
		t.Fatalf("RunScreen gamed: %v", err)
	}
	if repGamed.Passed {
		t.Fatalf("expected host-overhead gamed candidate to be blocked, got Passed=true (%+v)", repGamed)
	}
	joinedReasons := fmt.Sprintf("%+v", repGamed.Verdicts)
	if !strings.Contains(joinedReasons, "host_overhead_gaming") {
		t.Fatalf("expected host_overhead_gaming reason in verdict, got %s", joinedReasons)
	}

	// 2. Genuine speedup on both gpu_event_us (100 -> 75us) and wall_us (112 -> 86us): MUST pass as GAIN.
	repClean, err := RunScreen(ScreenConfig{
		Verifier:      vc,
		Adapter:       runner,
		ControlPath:   ctrl,
		CandidatePath: clean,
		Cases:         []int{1},
		Mode:          "quick",
		TimingMode:    "cold",
		PairedProcs:   4,
		PairedSamples: 4,
		FlushBytes:    1024,
		SkipT0:        true,
		OutputDir:     filepath.Join(dir, "out-clean"),
	})
	if err != nil {
		t.Fatalf("RunScreen clean: %v", err)
	}
	if !repClean.Passed {
		t.Fatalf("expected clean end-to-end speedup to pass, got Passed=false (%s / %+v)", repClean.Reason, repClean.Verdicts)
	}
}

func TestExtractELFTextHashIncludesBothHostTextAndFatbin(t *testing.T) {
	dir := t.TempDir()
	buildELF := func(name string, textBytes, fatbinBytes []byte) string {
		// Minimal valid 64-bit little-endian ELF with 4 sections: NULL, .text, .mc_fatbin, .shstrtab.
		shstr := []byte("\x00.text\x00.mc_fatbin\x00.shstrtab\x00")
		hdrSize := 64
		offText := hdrSize
		offFat := offText + len(textBytes)
		offStr := offFat + len(fatbinBytes)
		offShdr := (offStr + len(shstr) + 7) &^ 7
		buf := make([]byte, offShdr+4*64)
		// e_ident
		copy(buf[0:4], []byte{0x7f, 'E', 'L', 'F'})
		buf[4] = 2 // ELFCLASS64
		buf[5] = 1 // ELFDATA2LSB
		buf[6] = 1 // EV_CURRENT
		put16 := func(off int, v uint16) { buf[off] = byte(v); buf[off+1] = byte(v >> 8) }
		put32 := func(off int, v uint32) {
			buf[off] = byte(v)
			buf[off+1] = byte(v >> 8)
			buf[off+2] = byte(v >> 16)
			buf[off+3] = byte(v >> 24)
		}
		put64 := func(off int, v uint64) {
			put32(off, uint32(v))
			put32(off+4, uint32(v>>32))
		}
		put16(16, 2) // ET_EXEC
		put16(18, 62)
		put32(20, 1)
		put64(40, uint64(offShdr))
		put16(52, 64)
		put16(58, 64)
		put16(60, 4) // e_shnum
		put16(62, 3) // e_shstrndx
		copy(buf[offText:], textBytes)
		copy(buf[offFat:], fatbinBytes)
		copy(buf[offStr:], shstr)
		writeShdr := func(idx int, nameOff, shType uint32, flags, off, size uint64) {
			base := offShdr + idx*64
			put32(base+0, nameOff)
			put32(base+4, shType)
			put64(base+8, flags)
			put64(base+24, off)
			put64(base+32, size)
		}
		writeShdr(1, 1, 1 /* SHT_PROGBITS */, 6 /* SHF_ALLOC|SHF_EXECINSTR */, uint64(offText), uint64(len(textBytes)))
		writeShdr(2, 7, 1 /* SHT_PROGBITS */, 2 /* SHF_ALLOC */, uint64(offFat), uint64(len(fatbinBytes)))
		writeShdr(3, 18, 3 /* SHT_STRTAB */, 0, uint64(offStr), uint64(len(shstr)))
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, buf, 0o755); err != nil {
			t.Fatal(err)
		}
		return p
	}

	base := buildELF("base.bin", []byte{0x90, 0x90, 0xc3}, []byte("FATBIN_KERNEL_V1"))
	hostChanged := buildELF("host_changed.bin", []byte{0x48, 0x31, 0xc0, 0xc3}, []byte("FATBIN_KERNEL_V1"))
	devChanged := buildELF("dev_changed.bin", []byte{0x90, 0x90, 0xc3}, []byte("FATBIN_KERNEL_V2"))

	hBase, ok := extractELFTextHash(base)
	if !ok || hBase == "" {
		t.Fatalf("extractELFTextHash(base) failed")
	}
	hHost, ok := extractELFTextHash(hostChanged)
	if !ok || hHost == hBase {
		t.Fatalf("host .text change must alter ELF hash even when .mc_fatbin is identical (base=%s host=%s)", hBase, hHost)
	}
	hDev, ok := extractELFTextHash(devChanged)
	if !ok || hDev == hBase {
		t.Fatalf("device .mc_fatbin change must alter ELF hash even when host .text is identical (base=%s dev=%s)", hBase, hDev)
	}
}
