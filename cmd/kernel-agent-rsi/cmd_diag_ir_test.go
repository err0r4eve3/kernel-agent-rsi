package main

import (
	"bytes"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestCmdDiagIRDiff(t *testing.T) {
	dir := t.TempDir()
	ctrl := filepath.Join(dir, "ctrl.s")
	cand := filepath.Join(dir, "cand.s")
	grouped := "v_add_f32 v0, v1, v2\nv_add_f32 v3, v4, v5\nv_xor_b32 v6, v7, v8\nv_xor_b32 v9, v10, v11\n"
	interleaved := "v_add_f32 v0, v1, v2\nv_xor_b32 v6, v7, v8\nv_add_f32 v3, v4, v5\nv_xor_b32 v9, v10, v11\n"
	if err := os.WriteFile(ctrl, []byte(grouped), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(cand, []byte(interleaved), 0o644); err != nil {
		t.Fatal(err)
	}

	origStdout := os.Stdout
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout = w
	cmdErr := cmdDiag([]string{"ir-diff", "--control-file", ctrl, "--file", cand, "--format", "auto", "--family", "interleave"})
	_ = w.Close()
	os.Stdout = origStdout
	if cmdErr != nil {
		t.Fatalf("cmdDiag ir-diff failed: %v", cmdErr)
	}
	var buf bytes.Buffer
	_, _ = io.Copy(&buf, r)
	_ = r.Close()

	var rep verify.IrDiffReport
	if err := json.Unmarshal(buf.Bytes(), &rep); err != nil {
		t.Fatalf("invalid JSON from diag ir-diff: %v\nraw=%s", err, buf.String())
	}
	if rep.Format != "amdgcn" || rep.IRNoOp || !rep.TransformationRealized {
		t.Fatalf("unexpected ir-diff report: %+v", rep)
	}
}
