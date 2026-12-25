package search

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// Regression for review finding P1-statistics: the best candidate was never re-tested, so a
// lucky draw (winner's curse) became the reported champion. Here the candidate looks 20%
// faster on the loop's inputs but is identical on the fresh confirmation inputs.
func TestSummarizeMeasurementReasonsSurfacesForeignProcsInNoisyFriction(t *testing.T) {
	verdicts := []verify.VerdictResult{
		{
			Case:    1,
			Verdict: "NOISY",
			Reasons: []string{
				"control env[0]: 1 foreign compute process(es) shared the GPU during timing (foreign_procs_before)",
				"control env[1]: 1 foreign compute process(es) shared the GPU during timing (foreign_procs_before)",
				"candidate env[0]: 1 foreign compute process(es) shared the GPU during timing (foreign_procs_before)",
				"FWER Bonferroni adjusted (m=22, z=3.841)",
			},
		},
	}
	reason := summarizeMeasurementReasons(verdicts)
	if !strings.Contains(reason, "1 foreign compute process(es) shared the GPU") || strings.Contains(reason, "FWER Bonferroni") {
		t.Fatalf("unexpected measurement reason summary: %q", reason)
	}
	resBytes, _ := json.Marshal(ScoreOutcome{
		Verdict:    "NOISY",
		Reason:     reason,
		Diagnostic: reason,
	})
	sub := store.Submission{
		ID:         "rmsq-fp8-a100-s0002",
		CampaignID: "rmsq-fp8-a100",
		Seq:        2,
		Purpose:    "score",
		State:      store.SubmissionDone,
		ResultJSON: string(resBytes),
	}
	frics := submissionFrictions(nil, sub)
	if len(frics) != 1 || !strings.Contains(frics[0].Text, "1 foreign compute process(es)") {
		t.Fatalf("expected noisy friction to surface foreign compute process cause, got %+v", frics)
	}

	// Retrying a Retryable=true submission (historical fp8-fmoe-a100-s0004 -> s0005) must NOT trigger stuck-loop:duplicate-source,
	// whereas repeating a non-retryable terminal failure with identical source/purpose MUST trigger it.
	sRetry0 := store.Submission{
		ID: "fp8-fmoe-a100-s0004", CampaignID: "fp8-fmoe-a100", Seq: 4, Purpose: "score",
		SourceSHA256: "abc123", State: store.SubmissionDone, Retryable: true,
		ResultJSON: `{"verdict":"EVALUATION_ERROR"}`,
	}
	sRetry1 := store.Submission{
		ID: "fp8-fmoe-a100-s0005", CampaignID: "fp8-fmoe-a100", Seq: 5, Purpose: "score",
		SourceSHA256: "abc123", State: store.SubmissionDone, Retryable: false,
		ResultJSON: `{"verdict":"GAIN","accepted":true}`,
	}
	for _, f := range submissionFrictions([]store.Submission{sRetry0}, sRetry1) {
		if strings.Contains(f.Signature, "stuck-loop") {
			t.Fatalf("unexpected stuck-loop friction on legal retry of Retryable submission: %+v", f)
		}
	}
	sNonRetry0 := sRetry0
	sNonRetry0.Retryable = false
	sNonRetry0.ResultJSON = `{"verdict":"REGRESSION_VS_PARENT"}`
	gotDup := false
	for _, f := range submissionFrictions([]store.Submission{sNonRetry0}, sRetry1) {
		if f.Signature == "stuck-loop:duplicate-source" {
			gotDup = true
		}
	}
	if !gotDup {
		t.Fatalf("expected stuck-loop:duplicate-source when repeating non-retryable REGRESSION_VS_PARENT")
	}
}
