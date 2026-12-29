package probe

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestParseSMIIdentityAndCompilerVersion(t *testing.T) {
	nv, err := ParseNvidiaSMIIdentity("NVIDIA H100 SXM5 80GB, 550.54.15, 81559, 9.0, 8\n")
	if err != nil {
		t.Fatal(err)
	}
	if nv.Backend != "cuda" || nv.Arch != "sm_90" || nv.DeviceCount != 8 || nv.DriverVersion != "550.54.15" {
		t.Fatalf("unexpected nvidia parse: %+v", nv)
	}

	rocm, err := ParseRocmSMIIdentity("GPU[0] : Card Series: AMD Radeon RX 7900 XTX (gfx1100)\nGPU[0] : Driver Version: 6.7.0\nGPU[0] : VRAM Total Memory (B): 25769803776\n")
	if err != nil {
		t.Fatal(err)
	}
	if rocm.Backend != "rocm" || rocm.Arch != "gfx1100" || rocm.VRAMBytes != 25769803776 || rocm.DriverVersion != "6.7.0" {
		t.Fatalf("unexpected rocm parse: %+v", rocm)
	}

	mx, err := ParseMxSMIIdentity("Driver Version: 2.29.0\nProduct Name: MetaX C600\nArch: xcore1500\nMemory: 64 GiB\n")
	if err != nil {
		t.Fatal(err)
	}
	if mx.Backend != "maca" || mx.Arch != "xcore1500" || mx.DriverVersion != "2.29.0" || mx.VRAMBytes != 64*1024*1024*1024 {
		t.Fatalf("unexpected mx parse: %+v", mx)
	}

	if v := ParseCompilerVersion("nvcc", "Cuda compilation tools, release 12.4, V12.4.131\n"); v != "12.4" {
		t.Fatalf("unexpected nvcc version: %q", v)
	}
	if v := ParseCompilerVersion("hipcc", "HIP version: 6.2.41133\n"); v != "6.2.41133" {
		t.Fatalf("unexpected hipcc version: %q", v)
	}
	mxccOut := "mxcc version 1.0.0 (890c70f3aa)\nTarget: x86_64-unknown-linux-gnu\nThread model: posix\nInstalledDir: /opt/maca-3.8.0.23/mxgpu_llvm/bin\n"
	if v := ParseCompilerVersion("mxcc", mxccOut); v != "3.8.0.23" {
		t.Fatalf("expected MACA SDK version 3.8.0.23 from mxcc InstalledDir, got %q", v)
	}

	realMxBox := "mx-smi  version: 2.3.4\n\n=================== MetaX System Management Interface Log ===================\nTimestamp                                         : Thu Dec 24 09:22:08 2026\n\nAttached GPUs                                     : 2\n+---------------------------------------------------------------------------------+\n| MX-SMI 2.3.4                       Kernel Mode Driver Version: 3.9.6            |\n| MACA Version: 3.8.0.23             BIOS Version: 2.3.3.0                        |\n|------------------+-----------------+---------------------+----------------------|\n| Board       Name | GPU   Persist-M | Bus-id              | GPU-Util      sGPU-M |\n| Pwr:Usage/Cap    | Temp       Perf | Memory-Usage        | GPU-State            |\n|==================+=================+=====================+======================|\n| 0   MetaX C600-A | 0           Off | 0000:ab:00.0        | 0%          Disabled |\n| NA / 850W        | 38C          P0 | 178/73728 MiB       | Available            |\n+------------------+-----------------+---------------------+----------------------+\n"
	mxReal, err := ParseMxSMIIdentity(realMxBox)
	if err != nil {
		t.Fatalf("ParseMxSMIIdentity real table: %v", err)
	}
	if mxReal.DeviceName != "MetaX C600-A" {
		t.Fatalf("expected DeviceName 'MetaX C600-A' (not log banner), got %q", mxReal.DeviceName)
	}
	if mxReal.VRAMBytes != 73728*1024*1024 {
		t.Fatalf("expected VRAMBytes 73728 MiB, got %d", mxReal.VRAMBytes)
	}
	if mxReal.Arch != "xcore1500" || mxReal.OffloadArch != "xcore1500" {
		t.Fatalf("expected C600-A arch inferred as xcore1500, got arch=%q offload=%q", mxReal.Arch, mxReal.OffloadArch)
	}
	if mxReal.DriverVersion != "3.9.6" {
		t.Fatalf("expected Kernel Mode Driver Version 3.9.6 (not mx-smi 2.3.4), got %q", mxReal.DriverVersion)
	}
	if mxReal.DeviceCount != 2 {
		t.Fatalf("expected DeviceCount 2 from Attached GPUs, got %d", mxReal.DeviceCount)
	}

	realN260 := "mx-smi  version: 3.100.0\n\n=================== MetaX System Management Interface Log ===================\nAttached GPUs                                     : 1\n+---------------------------------------------------------------------------------+\n| MX-SMI 3.100.0                     Kernel Mode Driver Version: 3.100.0          |\n| MACA Version: 3.10.1.11            BIOS Version: 1.38.4.0                       |\n|==================+=================+=====================+======================|\n| 0     MetaX N260 | 0           Off | 0000:2a:00.0        | 77%         Disabled |\n| 144W / 248W      | 74C          P9 | 61477/65536 MiB     | Available            |\n+------------------+-----------------+---------------------+----------------------+\n"
	mxN260, err := ParseMxSMIIdentity(realN260)
	if err != nil {
		t.Fatalf("ParseMxSMIIdentity real N260 table: %v", err)
	}
	if mxN260.DeviceName != "MetaX N260" || mxN260.Arch != "xcore1020" || mxN260.OffloadArch != "xcore1020" || mxN260.VRAMBytes != 65536*1024*1024 || mxN260.DriverVersion != "3.100.0" || mxN260.DeviceCount != 1 {
		t.Fatalf("unexpected N260 parse: %+v", mxN260)
	}
}

func TestCollectFilteredKeyEnvDropsSecrets(t *testing.T) {
	got := CollectFilteredKeyEnv([]string{
		"MACA_SMALL_PAGESIZE_ENABLE=1",
		"TRITON_ENABLE_MACA_CHAIN_DOT_OPT=1",
		"CUDA_API_KEY=should-drop",
		"ROCM_TOKEN=should-drop",
		"HOME=/Users/secret",
		"HIP_VISIBLE_DEVICES=0",
	})
	if len(got) != 3 {
		t.Fatalf("expected 3 allowed env vars, got %+v", got)
	}
	if _, bad := got["CUDA_API_KEY"]; bad {
		t.Fatalf("secret env var leaked: %+v", got)
	}
}

func TestEnvProbeMockPersistsToSQLite(t *testing.T) {
	t.Setenv(DefaultMockEnvFingerprintKey, `{
		"backend": "rocm",
		"vendor": "AMD",
		"device_name": "RX 7900 XTX",
		"arch": "gfx1100",
		"device_count": 1,
		"vram_bytes": 25769803776,
		"driver_version": "6.7.0",
		"compiler": "hipcc",
		"compiler_version": "6.2.0",
		"offload_arch": "gfx1100"
	}`)

	db, err := store.Open(filepath.Join(t.TempDir(), "store.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	reg := NewRegistry().WithStore(db)
	reg.Register(EnvProbe{Config: EnvProbeConfig{ID: "env-0", Backend: "mock"}})
	reps := reg.RunAll(context.Background())
	if len(reps) != 1 || !reps[0].Passed() || reps[0].Kind != KindEnvironment {
		t.Fatalf("unexpected env probe report: %+v", reps)
	}
	events, err := db.ListProbeEvents(context.Background(), string(KindEnvironment), 5)
	if err != nil {
		t.Fatal(err)
	}
	if len(events) != 1 || events[0].ProbeID != "env-0" {
		t.Fatalf("expected persisted KindEnvironment probe event, got %+v", events)
	}
}
