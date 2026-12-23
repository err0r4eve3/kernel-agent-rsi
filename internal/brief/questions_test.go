package brief

import (
	"strings"
	"testing"
)

func TestSelectDiagnosticQuestionPriorityAndEmpty(t *testing.T) {
	if q := SelectDiagnosticQuestion(QuestionContext{}); q != "" {
		t.Fatalf("expected empty question with no trigger, got %q", q)
	}
	if q := SelectDiagnosticQuestion(QuestionContext{PlateauTurns: 2}); !strings.Contains(q, "Which bound binds") {
		t.Fatalf("expected plateau question, got %q", q)
	}
	if q := SelectDiagnosticQuestion(QuestionContext{PlateauTurns: 3, RepeatedFailCount: 2}); !strings.Contains(q, "already tried") {
		t.Fatalf("expected repeated-fail priority over plateau, got %q", q)
	}
	if q := SelectDiagnosticQuestion(QuestionContext{PlateauTurns: 3, HasRegisterOrOccFloor: true}); !strings.Contains(q, "register floor") {
		t.Fatalf("expected register floor priority, got %q", q)
	}
	if q := SelectDiagnosticQuestion(QuestionContext{HasRegisterOrOccFloor: true, HasTailRegression: true}); !strings.Contains(q, "losing scenarios") {
		t.Fatalf("expected tail regression priority, got %q", q)
	}
	if q := SelectDiagnosticQuestion(QuestionContext{HasTailRegression: true, HasAnomalySpeedup: true}); !strings.Contains(q, "noise") {
		t.Fatalf("expected anomaly priority, got %q", q)
	}
}

func TestBuildBriefIncludesDiagnosticQuestionAndKeepsStaticPrefixStable(t *testing.T) {
	p1 := BuildImmutablePrefixWithOptions(nil, ImmutablePrefixOptions{ArchSpecSummary: "warp=32"})
	p2 := BuildImmutablePrefixWithOptions(nil, ImmutablePrefixOptions{ArchSpecSummary: "warp=32"})
	if p1 != p2 {
		t.Fatalf("static prefix changed unexpectedly")
	}
	q := SelectDiagnosticQuestion(QuestionContext{PlateauTurns: 2})
	rep, err := Build(Config{
		Directive:          &Directive{ParentID: "it02", Family: "split_kv"},
		DiagnosticQuestion: q,
		MaxBytes:           2400,
	})
	if err != nil {
		t.Fatalf("Build failed: %v", err)
	}
	if !strings.Contains(rep.Markdown, "## Diagnostic Question") || !strings.Contains(rep.Markdown, q) {
		t.Fatalf("expected diagnostic question in dynamic brief:\n%s", rep.Markdown)
	}
	if strings.Contains(p1, "Diagnostic Question") || strings.Contains(p1, q) {
		t.Fatalf("diagnostic question must never leak into static prefix")
	}
}
