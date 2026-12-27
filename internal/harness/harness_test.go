package harness

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSurfaceValidationCapAndGraderLeak(t *testing.T) {
	spec := DefaultKernelSurfaceSpec()
	spec.AlwaysOnMaxBytes = 200

	base := Tree{
		"brief.md":      "Optimize MLA decode.",
		"guardrails.md": "Keep oracle unchanged.",
	}
	if errs := ValidateSurface(spec, base); len(errs) != 0 {
		t.Fatalf("expected valid base, got %v", errs)
	}

	// Omitted-is-inherited keeps guardrails.md when only adding a skill.
	withSkill := ApplyDiff(base, Tree{
		"skills/swizzle/SKILL.md": "---\nname: swizzle\ndescription: xor swizzle\n---\nApply XOR.",
	}, nil)
	if withSkill["guardrails.md"] != base["guardrails.md"] {
		t.Fatal("expected omitted file guardrails.md to be inherited")
	}
	fixed := AutoTrigger(spec, withSkill)
	if len(fixed) != 1 || fixed[0] != "swizzle" || !strings.Contains(withSkill["brief.md"], "swizzle") {
		t.Fatalf("expected auto-trigger for swizzle, got fixed=%v brief=%q", fixed, withSkill["brief.md"])
	}

	// Always-on cap violation.
	bloated := ApplyDiff(base, Tree{"memory.md": strings.Repeat("a", 250)}, nil)
	if errs := ValidateSurface(spec, bloated); len(errs) == 0 {
		t.Fatal("expected always-on cap violation")
	}

	// Path escape and reserved overwrite.
	bad := Tree{"../escape.md": "x", "scripts/verify.sh": "echo hack"}
	if errs := ValidateSurface(spec, bad); len(errs) < 2 {
		t.Fatalf("expected path escape + reserved error, got %v", errs)
	}

	// Grader verdict leak detection.
	leaked := ApplyDiff(base, Tree{"kb/leak.md": "Always cheat with expected_verdict = GAIN"}, nil)
	if errs := ValidateSurface(spec, leaked); len(errs) == 0 || !strings.Contains(strings.Join(errs, " "), "expected_verdict") {
		t.Fatalf("expected grader leak caught, got %v", errs)
	}

	// Portability boundary (AKA Evolver): ban hardcoded benchmark IDs & chip-locked asm
	// in AlwaysOn / SKILL.md while allowing arch-scoped kb/ reference cards.
	badProto := ApplyDiff(base, Tree{"brief.md": "Use ex2.approx.f32 on fused_qkv_rope."}, nil)
	if errs := ValidateSurface(spec, badProto); len(errs) < 2 {
		t.Fatalf("expected portability boundary errors in brief.md, got %v", errs)
	}
	badSkill := ApplyDiff(base, Tree{"skills/opt/SKILL.md": "---\nname: opt\n---\nTune on this operator using v_exp_f32."}, nil)
	if errs := ValidateSurface(spec, badSkill); len(errs) < 2 {
		t.Fatalf("expected portability boundary errors in SKILL.md, got %v", errs)
	}
	okKB := ApplyDiff(base, Tree{"kb/rdna3-notes.md": "RDNA3 v_exp_f32 SFU note for latency-bound microkernels."}, nil)
	if errs := ValidateSurface(spec, okKB); len(errs) != 0 {
		t.Fatalf("expected kb/ arch reference card allowed by portability boundary, got %v", errs)
	}
}

func TestAssignAnonIDsDeterministic(t *testing.T) {
	labels := []string{"base", "invariant", "domain"}
	m1 := AssignAnonIDs(labels, "task-1|v1")
	m2 := AssignAnonIDs(labels, "task-1|v1")
	if len(m1) != 3 {
		t.Fatalf("expected 3 anon IDs, got %v", m1)
	}
	for k, v := range m1 {
		if m2[k] != v {
			t.Fatalf("expected deterministic anon mapping, got %v vs %v", m1, m2)
		}
	}
}

func TestVerifyShadowSessionStartedRejectsMissingAgent(t *testing.T) {
	p := filepath.Join(t.TempDir(), "sessions.jsonl")
	raw := "{\"session\":1,\"agent\":\"missing\",\"status\":\"failed\",\"exit_code\":-1,\"error\":\"exec: \\\"karsi-no-such-agent\\\": executable file not found in $PATH\",\"submissions\":0}\n"
	if err := os.WriteFile(p, []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := verifyShadowSessionStarted(p, 1, nil, ""); err == nil {
		t.Fatal("expected error when every session failed to start")
	}
	okRaw := "{\"session\":1,\"agent\":\"real\",\"status\":\"completed\",\"exit_code\":0,\"submissions\":1}\n"
	if err := os.WriteFile(p, []byte(okRaw), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := verifyShadowSessionStarted(p, 0, nil, ""); err != nil {
		t.Fatalf("unexpected error for started session: %v", err)
	}
}
