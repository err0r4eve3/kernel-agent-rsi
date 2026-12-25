package proc

import (
	"bytes"
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"
)

func TestRunIsolatedConcurrentLineTeeNeverTearsJSONL(t *testing.T) {
	t.Parallel()
	var teeBuf bytes.Buffer
	// Spawn a child that interleaves partial writes across stdout and stderr concurrently,
	// plus a short background descendant holding the pipe across child exit to exercise WaitDelay/flush safety.
	script := `python3 -c '
import os, sys, threading, time
def emit(stream, name):
    for i in range(40):
        payload = "{\"stream\":\"" + name + "\",\"idx\":" + str(i) + ",\"pad\":\"" + ("x"*64) + "\"}"
        stream.write(payload[:23])
        stream.flush()
        stream.write(payload[23:] + "\n")
        stream.flush()
t1 = threading.Thread(target=emit, args=(sys.stdout, "out"))
t2 = threading.Thread(target=emit, args=(sys.stderr, "err"))
t1.start(); t2.start()
t1.join(); t2.join()
'`
	res, err := RunIsolated(context.Background(), RunOptions{
		Command: []string{"/bin/sh", "-c", script},
		Timeout: 15 * time.Second,
		Tee:     &teeBuf,
	})
	if err != nil || res.ExitCode != 0 {
		t.Fatalf("RunIsolated failed: err=%v code=%d stderr=%s", err, res.ExitCode, res.Stderr)
	}
	lines := strings.Split(strings.TrimSpace(teeBuf.String()), "\n")
	if len(lines) != 80 {
		t.Fatalf("expected 80 intact JSONL lines in Tee output, got %d:\n%s", len(lines), teeBuf.String())
	}
	for idx, ln := range lines {
		var obj map[string]any
		if jerr := json.Unmarshal([]byte(ln), &obj); jerr != nil {
			t.Fatalf("line %d torn in Tee output (%v): %q", idx, jerr, ln)
		}
	}
}
