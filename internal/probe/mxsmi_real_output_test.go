package probe

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// The layouts below are copied from mx-smi 3.100.0 on a MetaX N260.
const (
	mxRealBanner = "mx-smi  version: 3.100.0\n\n=================== MetaX System Management Interface Log ===================\nTimestamp                                         : Thu Dec 31 07:47:25 2026\n\nAttached GPUs                                     : 1\n"
	mxRealTable  = "+---------------------------------------------------------------------------------+\n" +
		"| Process:                                                                        |\n" +
		"|  GPU                    PID         Process Name                 GPU Memory     |\n" +
		"|                                                                  Usage(MiB)     |\n" +
		"|=================================================================================|\n"
	mxRealEnd     = "+---------------------------------------------------------------------------------+\n\nEnd of Log\n"
	mxRealBusyRow = "|  0                  2079252         llama-server                 58066          |\n"
	mxRealIdleRow = "|  no process found                                                               |\n"
)

func mxRealUsage(gpu string) string {
	return mxRealBanner + "GPU#0  MXN260  0000:2a:00.0\n    Utilization\n" +
		"        GPU                                       : " + gpu + "\n" +
		"        VPUE                                      : 0 %\n" +
		"        VPUD                                      : 0 %\n\nEnd of Log\n"
}

func TestMxSmiRealProcessTableListsPIDs(t *testing.T) {
	pids, err := ParseMxSmiPIDList(mxRealBanner+mxRealTable+mxRealBusyRow+mxRealEnd, "")
	if err != nil || len(pids) != 1 || pids[0] != 2079252 {
		t.Fatalf("busy table: pids=%v err=%v", pids, err)
	}
	pids, err = ParseMxSmiPIDList(mxRealBanner+mxRealTable+mxRealIdleRow+mxRealEnd, "")
	if err != nil || len(pids) != 0 {
		t.Fatalf("idle table: pids=%v err=%v", pids, err)
	}
	// A row this parser cannot read must not look like an idle card.
	if pids, err = ParseMxSmiPIDList(mxRealTable+"|  llama-server  pid-hidden  58066  |\n"+mxRealEnd, ""); err == nil {
		t.Fatalf("unreadable row: pids=%v, want an error", pids)
	}
}

func TestMxSmiUsageReadsTheGPULineNotTheVideoEngines(t *testing.T) {
	if v, err := parseMxSmiUsage(mxRealUsage("97 %"), 0); err != nil || v != 97 {
		t.Fatalf("busy GPU: util=%d err=%v, want 97", v, err)
	}
	if v, err := parseMxSmiUsage(mxRealUsage("N/A"), 0); err == nil {
		t.Fatalf("unknown utilization: util=%d, want an error", v)
	}
	two := "GPU#0  MXC600\n    GPU : 3 %\n    VPUD : 0 %\nGPU#1  MXC600\n    GPU : 88 %\n    VPUD : 0 %\n"
	if v, err := parseMxSmiUsage(two, 1); err != nil || v != 88 {
		t.Fatalf("device 1: util=%d err=%v, want 88", v, err)
	}
	if v, err := parseMxSmiUsage(two, 2); err == nil {
		t.Fatalf("absent device: util=%d, want an error", v)
	}
}

func TestGPUProbeRejectsBusyMxSmiCard(t *testing.T) {
	dir := t.TempDir()
	for name, body := range map[string]string{"proc": mxRealBanner + mxRealTable + mxRealBusyRow + mxRealEnd, "usage": mxRealUsage("97 %")} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	script := "#!/bin/sh\ncase \"$*\" in\n*--show-process*) cat '" + dir + "/proc';;\n*--show-usage*) cat '" + dir + "/usage';;\n*) echo 'not support'; exit 1;;\nesac\n"
	if err := os.WriteFile(filepath.Join(dir, "mx-smi"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", dir+string(os.PathListSeparator)+os.Getenv("PATH"))
	gp, err := NewGPUProbe(GPUConfig{Backend: "mx-smi", MaxUtilPct: 10, Timeout: 30 * time.Second})
	if err != nil {
		t.Fatal(err)
	}
	rep := gp.Check(context.Background())
	reasons := strings.Join(rep.Reasons, "; ")
	if rep.Status != StatusFail || !strings.Contains(reasons, "foreign_compute_procs=1") || !strings.Contains(reasons, "util_percent=97") {
		t.Fatalf("busy card: status=%s reasons=%q", rep.Status, reasons)
	}
}
