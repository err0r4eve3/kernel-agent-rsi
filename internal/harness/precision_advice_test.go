package harness

import (
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// forbiddenPrecisionAdvice patterns catch prompt, KB, or skill statements that contradict the
// certified interval judge by banning dual-BF16 hi+lo splits or claiming single-BF16 always passes
// on D<=256 attention/GEMM.
var forbiddenPrecisionAdvice = []*regexp.Regexp{
	regexp.MustCompile(`(?i)never\s+split\s+(?:bf16\s+operands\s+into\s+)?hi\+lo`),
	regexp.MustCompile(`(?i)do\s+not\s+(?:use|split)\s+.*(?:dual-bf16|hi\s*[+/]\s*lo)`),
	regexp.MustCompile(`(?i)never\s+copy\s+dual-bf16`),
	regexp.MustCompile(`(?i)forbidden\s+on\s+standard\s+d\s*<=?\s*256`),
	regexp.MustCompile(`(?i)d\s*(?:<=|≤)\s*256.*(?:must\s+use\s+1\s+single-bf16|never\s+split|single-bf16\s+tl\.dot)`),
	regexp.MustCompile(`(?i)never\s+apply\s+(?:proactively\s+in\s+draft\s+kernels|without\s+an\s+observed\s+fail_check)`),
	regexp.MustCompile(`(?i)avoid\s+multi-segment\s+residual\s+splits\s+unless\s+single-segment\s+fails`),
	regexp.MustCompile(`(?i)enable\s+only\s+(?:when|after)\s+single-bf16\s+(?:actually\s+)?fails\s+.*tolerance`),
	regexp.MustCompile(`单段\s*BF16.*禁止拆分`),
}

func checkPrecisionAdviceText(label, text string) []string {
	var hits []string
	for _, re := range forbiddenPrecisionAdvice {
		if loc := re.FindString(text); loc != "" {
			hits = append(hits, label+": contradicts judge precision contract ("+loc+")")
		}
	}
	return hits
}

// TestGuidanceAgreesWithJudgePrecisionContract guarantees that prompts, KB cards, and skills
// never tell the agent to forbid dual-BF16 splitting or hard-code single-BF16 regardless of the judge.
func TestGuidanceAgreesWithJudgePrecisionContract(t *testing.T) {
	t.Parallel()

	var violations []string
	violations = append(violations, checkPrecisionAdviceText("DefaultCampaignPromptTemplate", DefaultCampaignPromptTemplate)...)
	for _, pol := range []string{"on_demand", "forced"} {
		for _, shell := range []bool{false, true} {
			for _, over := range []bool{false, true} {
				violations = append(violations, checkPrecisionAdviceText("RenderClaudeSystemPrompt", RenderClaudeSystemPrompt(pol, shell, over))...)
			}
		}
	}

	root := filepath.Join("..", "..")
	for _, dir := range []string{"kb", "skills"} {
		base := filepath.Join(root, dir)
		err := filepath.WalkDir(base, func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if d.IsDir() {
				return nil
			}
			ext := strings.ToLower(filepath.Ext(path))
			if ext != ".md" && ext != ".json" {
				return nil
			}
			raw, rerr := os.ReadFile(path)
			if rerr != nil {
				return rerr
			}
			rel, _ := filepath.Rel(root, path)
			violations = append(violations, checkPrecisionAdviceText(rel, string(raw))...)
			return nil
		})
		if err != nil {
			t.Fatalf("walk %s: %v", base, err)
		}
	}

	if len(violations) > 0 {
		t.Fatalf("found guidance contradicting judge precision contract:\n%s", strings.Join(violations, "\n"))
	}

	// Self-test: injecting the exact pre-2026-12-30 contradictory sentences must fail this check.
	historicalBad := []string{
		"use single-BF16 tl.dot with FP32 accumulators on D<=256 attention (NEVER split hi+lo residuals unless FAIL_CHECK precision fails)",
		"Standard D<=256 GQA/SWA decode MUST use 1 single-BF16 tl.dot for QK^T and 1 single-BF16 tl.dot for PV — NEVER copy Dual-BF16 q_lo/p_lo splitting",
		"avoid multi-segment residual splits unless single-segment fails tolerance",
		"D<=256 用单段 BF16，禁止拆分",
	}
	for _, sample := range historicalBad {
		if hits := checkPrecisionAdviceText("injected", sample); len(hits) == 0 {
			t.Fatalf("expected historical contradictory sentence to be caught: %q", sample)
		}
	}
}
