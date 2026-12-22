package patch

import (
	"strings"
	"testing"
)

func TestHashlineFormatParseAndApply(t *testing.T) {
	src := strings.Join([]string{
		"__global__ void k(float* out) {",
		"    int tid = threadIdx.x;",
		"    float x = out[tid];",
		"    x = x * 2.0f;",
		"    out[tid] = x;",
		"}",
	}, "\n")

	formatted := FormatHashlines(src, 2, 4)
	flines := strings.Split(formatted, "\n")
	if len(flines) != 3 {
		t.Fatalf("expected 3 formatted lines, got %d: %q", len(flines), formatted)
	}
	anchor2 := strings.Split(flines[0], "|")[0]
	ln2, h2, err := ParseHashlineAnchor(anchor2)
	if err != nil || ln2 != 2 || len(h2) != 2 {
		t.Fatalf("ParseHashlineAnchor(%q) = (%d,%q,%v)", anchor2, ln2, h2, err)
	}

	h3 := ComputeLineHash("    float x = out[tid];")
	h4 := ComputeLineHash("    x = x * 2.0f;")
	h5 := ComputeLineHash("    out[tid] = x;")

	out, err := ApplyHashlineEdits(src, []HashlineOp{
		{Op: "replace", StartLine: 3, StartHash: h3, EndLine: 4, EndHash: h4, Content: "    float x = out[tid] * 4.0f;"},
		{Op: "ins_after", StartLine: 5, StartHash: h5, Content: "    // done"},
	})
	if err != nil {
		t.Fatalf("ApplyHashlineEdits unexpected error: %v", err)
	}
	if !strings.Contains(out, "float x = out[tid] * 4.0f;") || !strings.Contains(out, "// done") {
		t.Fatalf("unexpected patched source:\n%s", out)
	}

	// Delete & ins_before.
	out2, err := ApplyHashlineEdits(src, []HashlineOp{
		{Op: "del", StartLine: 4, StartHash: h4},
		{Op: "ins_before", StartLine: 2, StartHash: h2, Content: "    // header"},
	})
	if err != nil {
		t.Fatalf("del+ins_before failed: %v", err)
	}
	if strings.Contains(out2, "x * 2.0f") || !strings.Contains(out2, "// header") {
		t.Fatalf("unexpected out2:\n%s", out2)
	}

	// Same-line ins_after (index 0) + ins_before (index 1) must preserve ordering around line 2.
	out3, err := ApplyHashlineEdits(src, []HashlineOp{
		{Op: "ins_after", StartLine: 2, StartHash: h2, Content: "    // AFTER"},
		{Op: "ins_before", StartLine: 2, StartHash: h2, Content: "    // BEFORE"},
	})
	if err != nil {
		t.Fatalf("same-line ins_after+ins_before failed: %v", err)
	}
	wantOrder := "    // BEFORE\n    int tid = threadIdx.x;\n    // AFTER"
	if !strings.Contains(out3, wantOrder) {
		t.Fatalf("expected ordering:\n%s\ngot:\n%s", wantOrder, out3)
	}
}

func TestHashlineRejectsDriftAndOverlap(t *testing.T) {
	src := "line A\nline B\nline C\nline D"
	hB := ComputeLineHash("line B")
	hC := ComputeLineHash("line C")

	// Stale line number: line B's hash passed for line 1 must fail loudly with hint.
	_, err := ApplyHashlineEdits(src, []HashlineOp{
		{Op: "swap", StartLine: 1, StartHash: hB, Content: "line X"},
	})
	if err == nil || !strings.Contains(err.Error(), "hash mismatch") || !strings.Contains(err.Error(), "hint: hash") {
		t.Fatalf("expected loud drift error with hint, got: %v", err)
	}

	// Overlapping spans must be rejected.
	_, err = ApplyHashlineEdits(src, []HashlineOp{
		{Op: "replace", StartLine: 2, StartHash: hB, EndLine: 3, EndHash: hC, Content: "X"},
		{Op: "swap", StartLine: 3, StartHash: hC, Content: "Y"},
	})
	if err == nil || !strings.Contains(err.Error(), "overlapping") {
		t.Fatalf("expected overlap rejection, got: %v", err)
	}
}

func TestHashlineRejectsNegativeAndMismatchedEndLine(t *testing.T) {
	src := "line A\nline B\nline C"
	hB := ComputeLineHash("line B")
	if _, err := ApplyHashlineEdits(src, []HashlineOp{
		{Op: "replace", StartLine: 2, StartHash: hB, EndLine: -1, Content: "X"},
	}); err == nil {
		t.Fatalf("expected negative end_line rejection")
	}
	if _, err := ApplyHashlineEdits(src, []HashlineOp{
		{Op: "ins_after", StartLine: 2, StartHash: hB, EndLine: 3, Content: "X"},
	}); err == nil {
		t.Fatalf("expected mismatched end_line rejection on ins_after")
	}
}
