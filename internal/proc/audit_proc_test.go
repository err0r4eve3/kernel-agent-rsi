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
	// Spawn a child that interleaves partial writes across stdout and stderr concurrently.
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

// A child that never ends its line must not fill the memory of this process.
func TestTheLineTeeHoldsABoundedLine(t *testing.T) {
	t.Parallel()
	var dst bytes.Buffer
	w := &lineStreamWriter{parent: &syncLineTee{dst: &dst}}
	chunk := bytes.Repeat([]byte("x"), 64<<10)
	for range 40 {
		if _, err := w.Write(chunk); err != nil {
			t.Fatal(err)
		}
		if w.buf.Len() > maxHeldLine {
			t.Fatalf("%d bytes wait for the end of the line", w.buf.Len())
		}
	}
	if err := w.flush(); err != nil || dst.Len() != 40*len(chunk) {
		t.Errorf("%d of %d bytes arrived (%v)", dst.Len(), 40*len(chunk), err)
	}
}
