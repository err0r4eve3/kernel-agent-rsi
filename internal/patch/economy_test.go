package patch

import (
	"fmt"
	"strings"
	"testing"
)

func TestAnalyzeEditEchoThresholds(t *testing.T) {
	var lines []string
	for i := 0; i < 120; i++ {
		lines = append(lines, fmt.Sprintf("    val_%d = tl.load(ptr + %d * stride)", i, i))
	}
	parent := strings.Join(lines, "\n") + "\n"

	// 1. Minimal surgical hunk: clean pass.
	small := AnalyzeEditEcho([]EditOp{{
		Search:  "    val_10 = tl.load(ptr + 10 * stride)",
		Replace: "    val_10 = tl.load(ptr + 10 * stride, mask=m)",
	}}, parent)
	if small.ShouldWarn || small.HardReject {
		t.Fatalf("expected small hunk to pass cleanly, got %+v", small)
	}

	// 2. Medium unchanged echo (>=1600 replace bytes, >=60% unchanged): warn without hard reject.
	midBlock := strings.Join(lines[:50], "\n")
	midReplace := strings.Replace(midBlock, "val_10 = tl.load(ptr + 10 * stride)", "val_10 = tl.load(ptr + 10 * stride, mask=m)", 1)
	mid := AnalyzeEditEcho([]EditOp{{Search: midBlock, Replace: midReplace}}, parent)
	if !mid.ShouldWarn || mid.HardReject || !strings.Contains(mid.Reason, "[PatchEconomy]") {
		t.Fatalf("expected medium echo warning, got %+v", mid)
	}

	// 3. Whole-file echo with actual edit (>=85% coverage of >=2400B parent with >=70% unchanged lines): warn and allow.
	fullReplace := strings.Replace(parent, "val_10 = tl.load(ptr + 10 * stride)", "val_10 = tl.load(ptr + 10 * stride, mask=m)", 1)
	full := AnalyzeEditEcho([]EditOp{{Search: parent, Replace: fullReplace}}, parent)
	if full.HardReject || !full.ShouldWarn || !strings.Contains(full.Reason, "[PatchEconomy]") {
		t.Fatalf("expected whole-file echo with change to warn without hard reject, got %+v", full)
	}

	// 4. Zero-change echo: hard reject.
	noop := AnalyzeEditEcho([]EditOp{{Search: parent, Replace: parent + "\n"}}, parent)
	if !noop.HardReject {
		t.Fatalf("expected zero-change echo hard reject, got %+v", noop)
	}

	// 5. Reordering statements or changing Python indentation must NOT be hard-rejected as zero change.
	reorder := AnalyzeEditEcho([]EditOp{{
		Search:  "    a = 1\n    b = 2",
		Replace: "    b = 2\n    a = 1",
	}}, parent)
	if reorder.HardReject || reorder.ChangedLines == 0 {
		t.Fatalf("statement reorder should not hard-reject: %+v", reorder)
	}
	indentChange := AnalyzeEditEcho([]EditOp{{
		Search:  "    for i in range(4):\n        x = i\n        return x",
		Replace: "    for i in range(4):\n        x = i\n    return x",
	}}, parent)
	if indentChange.HardReject || indentChange.ChangedLines == 0 {
		t.Fatalf("Python indentation change should not hard-reject: %+v", indentChange)
	}
}

func TestNearestSnippetFindsMatchingWindow(t *testing.T) {
	src := "def a():\n    return 1\n\ndef hot_kernel(q, k):\n    acc = tl.zeros((16,), dtype=tl.float32)\n    return acc\n"
	snip := NearestSnippet(src, "acc = tl.zeros((32,), dtype=tl.float32)", 1)
	if !strings.Contains(snip, "5:     acc = tl.zeros") {
		t.Fatalf("expected nearest snippet around line 5, got:\n%s", snip)
	}
}
