package adapter

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestTransportThreeWayConsistencyFallbackAndContextCancel(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	src := filepath.Join(dir, "kern.c")
	if err := os.WriteFile(src, []byte("int k(int x) { return x + 1; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	bridge := filepath.Join(dir, "bridge.py")
	bridgeSrc := `#!/usr/bin/env python3
import json, sys, time

if "--resident" in sys.argv:
    fail_flag = "ok"
    if "--hang" in sys.argv:
        fail_flag = "hang"
    elif "--crash" in sys.argv:
        fail_flag = "crash"
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        rid = req.get("id", 0)
        if fail_flag == "hang":
            time.sleep(5)
            continue
        if fail_flag == "crash":
            sys.exit(2)
        cases = req.get("cases") or [req.get("case", 1)]
        if "cases" in req and req["cases"]:
            results = {}
            for cid in cases:
                results[str(cid)] = {
                    "schema": "kernel-agent-rsi-adapter/v1",
                    "correct": True,
                    "error_stage": "none",
                    "samples_us": [10.0 * cid, 10.5 * cid],
                    "native_signature": f"sig-{cid}",
                }
            sys.stdout.write(json.dumps({"id": rid, "ok": True, "results": results}) + "\n")
        else:
            cid = int(cases[0])
            sys.stdout.write(json.dumps({
                "id": rid,
                "ok": True,
                "result": {
                    "schema": "kernel-agent-rsi-adapter/v1",
                    "correct": True,
                    "error_stage": "none",
                    "samples_us": [10.0 * cid, 10.5 * cid],
                    "native_signature": f"sig-{cid}",
                },
            }) + "\n")
        sys.stdout.flush()
    sys.exit(0)

args = sys.argv[1:]
if "--cases" in args:
    raw_cases = args[args.index("--cases") + 1]
    cids = [int(x) for x in raw_cases.split(",") if x]
    results = {}
    for cid in cids:
        results[str(cid)] = {
            "schema": "kernel-agent-rsi-adapter/v1",
            "correct": True,
            "error_stage": "none",
            "samples_us": [10.0 * cid, 10.5 * cid],
            "native_signature": f"sig-{cid}",
        }
    print(json.dumps({"schema": "kernel-agent-rsi-adapter-multi/v1", "results": results}))
else:
    cid = int(args[args.index("--case") + 1])
    print(json.dumps({
        "schema": "kernel-agent-rsi-adapter/v1",
        "correct": True,
        "error_stage": "none",
        "samples_us": [10.0 * cid, 10.5 * cid],
        "native_signature": f"sig-{cid}",
    }))
`
	if err := os.WriteFile(bridge, []byte(bridgeSrc), 0o755); err != nil {
		t.Fatal(err)
	}

	singleRunner := &Runner{BridgeCmd: []string{"python3", bridge}, SupportsMultiCase: false}
	multiRunner := &Runner{BridgeCmd: []string{"python3", bridge}, SupportsMultiCase: true}
	rw := &ResidentWorker{Cmd: []string{"python3", bridge, "--resident"}, DeviceIndex: 911}
	defer func() { _ = rw.Close() }()

	// 1. Single, Multi, and Resident paths must return identical per-case latencies and signatures.
	tSingle := NewTransport(singleRunner, nil, false)
	tMulti := NewTransport(multiRunner, nil, false)
	tRes := NewTransport(multiRunner, rw, true)

	singleOut := map[int]MeasureResult{}
	for _, cid := range []int{1, 2} {
		r, err := tSingle.MeasureOne(MeasureRequest{Ctx: context.Background(), SourcePath: src, Case: cid, Mode: "public", Samples: 2, DeviceIndex: 911, CacheRoot: dir})
		if err != nil {
			t.Fatalf("single MeasureOne(%d): %v", cid, err)
		}
		singleOut[cid] = r
	}
	multiOut, callsM, batchesM, err := tMulti.TryBatchMeasure(MultiMeasureRequest{Ctx: context.Background(), SourcePath: src, Cases: []int{1, 2}, Mode: "public", Samples: 2, DeviceIndex: 911, CacheRoot: dir})
	if err != nil || callsM != 1 || batchesM != 1 {
		t.Fatalf("multi TryBatchMeasure: calls=%d batches=%d err=%v", callsM, batchesM, err)
	}
	resOut, callsR, batchesR, err := tRes.TryBatchMeasure(MultiMeasureRequest{Ctx: context.Background(), SourcePath: src, Cases: []int{1, 2}, Mode: "public", Samples: 2, DeviceIndex: 911, CacheRoot: dir})
	if err != nil || callsR != 1 || batchesR != 1 {
		t.Fatalf("resident TryBatchMeasure: calls=%d batches=%d err=%v", callsR, batchesR, err)
	}
	for _, cid := range []int{1, 2} {
		b1, _ := json.Marshal(singleOut[cid].SamplesUs)
		b2, _ := json.Marshal(multiOut[cid].SamplesUs)
		b3, _ := json.Marshal(resOut[cid].SamplesUs)
		if string(b1) != string(b2) || string(b1) != string(b3) {
			t.Fatalf("case %d sample mismatch across transports: single=%s multi=%s resident=%s", cid, b1, b2, b3)
		}
	}

	// 2. Context cancellation during resident TryBatchMeasure / PreflightBatchT2 must return ctx error
	// instead of silently masking it as a fallback nil error.
	hangRW := &ResidentWorker{Cmd: []string{"python3", bridge, "--resident", "--hang"}, DeviceIndex: 912}
	defer func() { _ = hangRW.Close() }()
	tHang := NewTransport(multiRunner, hangRW, true)
	shortCtx, cancel := context.WithTimeout(context.Background(), 80*time.Millisecond)
	defer cancel()
	if _, _, _, cerr := tHang.TryBatchMeasure(MultiMeasureRequest{Ctx: shortCtx, SourcePath: src, Cases: []int{1, 2}, Mode: "public", Samples: 2, DeviceIndex: 912, CacheRoot: dir}); !errors.Is(cerr, context.DeadlineExceeded) {
		t.Fatalf("expected TryBatchMeasure to propagate context.DeadlineExceeded, got %v", cerr)
	}
	shortCtx2, cancel2 := context.WithTimeout(context.Background(), 80*time.Millisecond)
	defer cancel2()
	if _, fellBack, perr := tHang.PreflightBatchT2(MultiMeasureRequest{Ctx: shortCtx2, SourcePath: src, Cases: []int{1, 2}, Mode: "public", Samples: 2, DeviceIndex: 912, CacheRoot: dir}); fellBack || !errors.Is(perr, context.DeadlineExceeded) {
		t.Fatalf("expected PreflightBatchT2 to propagate context.DeadlineExceeded with fellBack=false, got fellBack=%v err=%v", fellBack, perr)
	}

	// 3. Non-cancellation resident crash cleanly releases resident worker and allows Runner fallback.
	crashRW := &ResidentWorker{Cmd: []string{"python3", bridge, "--resident", "--crash"}, DeviceIndex: 913}
	tCrash := NewTransport(singleRunner, crashRW, true)
	fallbackRes, ferr := tCrash.MeasureOne(MeasureRequest{Ctx: context.Background(), SourcePath: src, Case: 1, Mode: "public", Samples: 2, DeviceIndex: 913, CacheRoot: dir})
	if ferr != nil || len(fallbackRes.SamplesUs) != 2 || tCrash.ResidentActive() {
		t.Fatalf("expected clean fallback to singleRunner after resident crash, active=%v res=%+v err=%v", tCrash.ResidentActive(), fallbackRes, ferr)
	}
	if tCrash.Dropped == nil || tRes.Dropped != nil {
		t.Errorf("reason of the crash %v, reason of the live worker %v", tCrash.Dropped, tRes.Dropped)
	}
}
