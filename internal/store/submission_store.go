package store

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"time"
)

// Submission states. An infra submission failed for a reason that is not the candidate's fault, so it
// gives its submission slot back. A void one was refused after it was queued.
const (
	SubmissionQueued  = "queued"
	SubmissionRunning = "running"
	SubmissionDone    = "done"
	SubmissionInfra   = "infra"
	SubmissionVoid    = "void"
)

// PurposeConfirm marks the champion's confirmation run, which no budget can block.
const PurposeConfirm = "confirm"

// MaxExemptT0Rejects is the maximum number of zero-GPU T0 instant rejects exempted per campaign
// before excess T0 rejects start consuming exploration quota slots.
const MaxExemptT0Rejects int64 = 6

// ErrBudgetExhausted reports that a campaign budget is used up.
var ErrBudgetExhausted = errors.New("campaign budget exhausted")

// CampaignContract holds what a campaign locks at its start. A nil budget is unlimited; 0 allows nothing.
type CampaignContract struct {
	CampaignID          string
	ConfigJSON          string
	BaselineSHA256      string
	HarnessVersionID    string
	SurfaceHash         string
	VerifierRulesSHA256 string
	MaxSubmissions      *int64
	MaxGPUMillis        *int64
	MaxWallMillis       *int64
	StartedAt           string
}

// ConstituentParent records one bucket-specialist parent folded into a synthesized router.
type ConstituentParent struct {
	ParentID     string `json:"parent_id"`
	SourceSHA256 string `json:"source_sha256,omitempty"`
	Cases        []int  `json:"cases,omitempty"`
}

// Submission mirrors a row in campaign_submissions.
type Submission struct {
	ID                 string              `json:"id"`
	CampaignID         string              `json:"campaign_id"`
	Seq                int64               `json:"seq"`
	DedupKey           string              `json:"-"`
	Attempt            int                 `json:"attempt"`
	Purpose            string              `json:"purpose"`
	ParentID           string              `json:"parent_id,omitempty"`
	ParentSHA256       string              `json:"parent_sha256,omitempty"`
	SourceSHA256       string              `json:"source_sha256"`
	SourceExt          string              `json:"source_ext,omitempty"`
	Family             string              `json:"family,omitempty"`
	Hypothesis         string              `json:"hypothesis,omitempty"`
	EvidenceRefs       []string            `json:"evidence_refs,omitempty"`
	ConstituentParents []ConstituentParent `json:"constituent_parents,omitempty"`
	PrunedSourceSHA256 string              `json:"pruned_source_sha256,omitempty"`
	InjectedContext    []string            `json:"injected_context,omitempty"`
	SettledAt          string              `json:"settled_attribution_at,omitempty"`
	CasesJSON          string              `json:"-"`
	State              string              `json:"state"`
	WorkerJob          string              `json:"worker_job,omitempty"`
	Retryable          bool                `json:"retryable,omitempty"`
	ZeroGPUT0          bool                `json:"zero_gpu_t0,omitempty"`
	QuotaExempt        bool                `json:"quota_exempt,omitempty"`
	ExemptReason       string              `json:"exempt_reason,omitempty"`
	GPUMillis          int64               `json:"gpu_ms"`
	GPULockWaitMillis  int64               `json:"gpu_lock_wait_ms,omitempty"`
	ResultJSON         string              `json:"-"`
	Reason             string              `json:"reason,omitempty"`
	CreatedAt          string              `json:"created_at"`
	StartedAt          string              `json:"started_at,omitempty"`
	FinishedAt         string              `json:"finished_at,omitempty"`
}

// Terminal reports whether the submission can no longer change.
func (s Submission) Terminal() bool {
	return s.State != SubmissionQueued && s.State != SubmissionRunning
}

// MaxFreeAblations is how many ablations of a campaign cost no submission. They diagnose and can never win.
const MaxFreeAblations = 12

// CampaignUsage is what a campaign has spent so far. Confirmation runs, same-hash score promotions
// of an already-evaluated quick source, the first MaxFreeAblations ablations and up to MaxExemptT0Rejects
// zero-GPU T0 rejects do not consume MaxSubmissions exploration quota. Their GPU time counts as usual.
type CampaignUsage struct {
	Submissions         int64 `json:"submissions"`
	T0Exempted          int64 `json:"t0_exempted,omitempty"`
	FreeScorePromotions int64 `json:"free_score_promotions,omitempty"`
	FreeAblations       int64 `json:"free_ablations,omitempty"`
	GPUMillis           int64 `json:"gpu_ms"`
	GPULockWaitMillis   int64 `json:"gpu_lock_wait_ms,omitempty"`
	WallMillis          int64 `json:"wall_ms"`
}

// SubmissionOutcome is what an evaluation reports back to the ledger.
type SubmissionOutcome struct {
	State             string // SubmissionDone, SubmissionInfra or SubmissionVoid
	Retryable         bool   // the same source may be submitted again, for example after a NOISY verdict
	ZeroGPUT0         bool   // rejected at T0 static lint/edit rules with zero GPU execution
	GPUMillis         int64
	GPULockWaitMillis int64
	ResultJSON        string
	Reason            string
}

const submissionCols = `id, campaign_id, seq, dedup_key, attempt, purpose, parent_id, parent_sha256, source_sha256,
	source_ext, family, hypothesis, evidence_refs_json, constituent_parents_json, pruned_source_sha256, injected_context_json, settled_attribution_at,
	cases_json, state, worker_job, retryable, zero_gpu_t0, quota_exempt, exempt_reason, gpu_ms, gpu_lock_wait_ms, result_json, reason,
	created_at, COALESCE(started_at, ''), COALESCE(finished_at, '')`

type submissionColPresence struct {
	zeroGPUT0          bool
	quotaExempt        bool
	evidenceRefs       bool
	constituentParents bool
	prunedSource       bool
	injectedContext    bool
	settledAt          bool
	exemptReason       bool
	gpuLockWait        bool
}

func formatSubmissionCols(p submissionColPresence) string {
	sel := func(has bool, col, fallback string) string {
		if has {
			return col
		}
		return fallback + " AS " + col
	}
	return fmt.Sprintf(`id, campaign_id, seq, dedup_key, attempt, purpose, parent_id, parent_sha256, source_sha256,
	source_ext, family, hypothesis, %s, %s, %s, %s, %s,
	cases_json, state, worker_job, retryable, %s, %s, %s, gpu_ms, %s, result_json, reason,
	created_at, COALESCE(started_at, ''), COALESCE(finished_at, '')`,
		sel(p.evidenceRefs, "evidence_refs_json", "'[]'"),
		sel(p.constituentParents, "constituent_parents_json", "'[]'"),
		sel(p.prunedSource, "pruned_source_sha256", "''"),
		sel(p.injectedContext, "injected_context_json", "'[]'"),
		sel(p.settledAt, "settled_attribution_at", "''"),
		sel(p.zeroGPUT0, "zero_gpu_t0", "0"),
		sel(p.quotaExempt, "quota_exempt", "0"),
		sel(p.exemptReason, "exempt_reason", "''"),
		sel(p.gpuLockWait, "gpu_lock_wait_ms", "0"),
	)
}
func scanSubmission(row interface{ Scan(dest ...any) error }) (Submission, error) {
	var s Submission
	var retryable, zeroGPUT0, quotaExempt int
	var evidenceJSON, parentsJSON, injectedJSON string
	err := row.Scan(&s.ID, &s.CampaignID, &s.Seq, &s.DedupKey, &s.Attempt, &s.Purpose, &s.ParentID, &s.ParentSHA256, &s.SourceSHA256,
		&s.SourceExt, &s.Family, &s.Hypothesis, &evidenceJSON, &parentsJSON, &s.PrunedSourceSHA256, &injectedJSON, &s.SettledAt,
		&s.CasesJSON, &s.State, &s.WorkerJob, &retryable, &zeroGPUT0, &quotaExempt, &s.ExemptReason, &s.GPUMillis, &s.GPULockWaitMillis, &s.ResultJSON, &s.Reason,
		&s.CreatedAt, &s.StartedAt, &s.FinishedAt)
	s.Retryable = retryable == 1
	s.ZeroGPUT0 = zeroGPUT0 == 1
	s.QuotaExempt = quotaExempt == 1
	if evidenceJSON != "" && evidenceJSON != "[]" {
		_ = json.Unmarshal([]byte(evidenceJSON), &s.EvidenceRefs)
	}
	if parentsJSON != "" && parentsJSON != "[]" {
		_ = json.Unmarshal([]byte(parentsJSON), &s.ConstituentParents)
	}
	if injectedJSON != "" && injectedJSON != "[]" {
		_ = json.Unmarshal([]byte(injectedJSON), &s.InjectedContext)
	}
	return s, err
}

// CreateCampaignContract locks the contract of an existing campaign. A second call for the same campaign fails.
func (d *DB) CreateCampaignContract(ctx context.Context, c CampaignContract) error {
	if c.CampaignID == "" || c.BaselineSHA256 == "" {
		return errors.New("campaign contract needs a campaign id and a baseline hash")
	}
	if c.ConfigJSON == "" {
		c.ConfigJSON = "{}"
	}
	if c.StartedAt == "" {
		c.StartedAt = nowUTC()
	}
	return d.WithTx(ctx, func(conn *sql.Conn) error {
		_, err := conn.ExecContext(ctx, `
			INSERT INTO campaign_contracts (
				campaign_id, config_json, baseline_sha256, harness_version_id, surface_hash, verifier_rules_sha256,
				max_submissions, max_gpu_ms, max_wall_ms, started_at
			) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			c.CampaignID, c.ConfigJSON, c.BaselineSHA256, c.HarnessVersionID, c.SurfaceHash, c.VerifierRulesSHA256,
			c.MaxSubmissions, c.MaxGPUMillis, c.MaxWallMillis, c.StartedAt)
		return err
	})
}

type rowQuerier interface {
	QueryRowContext(ctx context.Context, query string, args ...any) *sql.Row
	QueryContext(ctx context.Context, query string, args ...any) (*sql.Rows, error)
}

func getContract(ctx context.Context, q rowQuerier, campaignID string) (CampaignContract, error) {
	var c CampaignContract
	cols, _ := tableColumns(ctx, q, "campaign_contracts")
	hvExpr, shExpr, vrExpr := "''", "''", "''"
	if len(cols) == 0 || cols["harness_version_id"] {
		hvExpr = "harness_version_id"
	}
	if len(cols) == 0 || cols["surface_hash"] {
		shExpr = "surface_hash"
	}
	if len(cols) == 0 || cols["verifier_rules_sha256"] {
		vrExpr = "verifier_rules_sha256"
	}
	err := q.QueryRowContext(ctx, fmt.Sprintf(`
		SELECT campaign_id, config_json, baseline_sha256, %s, %s, %s, max_submissions, max_gpu_ms, max_wall_ms, started_at
		FROM campaign_contracts WHERE campaign_id = ?`, hvExpr, shExpr, vrExpr), campaignID).
		Scan(&c.CampaignID, &c.ConfigJSON, &c.BaselineSHA256, &c.HarnessVersionID, &c.SurfaceHash, &c.VerifierRulesSHA256,
			&c.MaxSubmissions, &c.MaxGPUMillis, &c.MaxWallMillis, &c.StartedAt)
	if errors.Is(err, sql.ErrNoRows) {
		return c, fmt.Errorf("campaign %q has no contract: start it first", campaignID)
	}
	return c, err
}

// GetCampaignContract returns the contract locked at the campaign's start.
func (d *DB) GetCampaignContract(ctx context.Context, campaignID string) (CampaignContract, error) {
	return getContract(ctx, d.sql, campaignID)
}

// ExtendCampaignBudget raises non-nil budget ceilings on an active campaign contract.
// Closed campaigns are always rejected so sealed reports remain immutable. Downward edits
// are allowed only when the campaign has zero submissions (used to slice a parent campaign
// into stage 1 of a multi-start run before any evaluation is queued); once submissions exist,
// ceilings may only stay equal or increase monotonically.
func (d *DB) ExtendCampaignBudget(ctx context.Context, campaignID string, maxSubmissions, maxGPUMillis, maxWallMillis *int64) (CampaignContract, error) {
	var updated CampaignContract
	err := d.WithTx(ctx, func(conn *sql.Conn) error {
		var state string
		if err := conn.QueryRowContext(ctx, `SELECT state FROM campaigns WHERE id = ?`, campaignID).Scan(&state); err != nil {
			if errors.Is(err, sql.ErrNoRows) {
				return fmt.Errorf("campaign %q not found", campaignID)
			}
			return err
		}
		if state != "active" {
			return fmt.Errorf("cannot extend budget of %s campaign %q", state, campaignID)
		}
		orig, err := getContract(ctx, conn, campaignID)
		if err != nil {
			return err
		}
		var subCount int64
		if err := conn.QueryRowContext(ctx, `SELECT COUNT(*) FROM campaign_submissions WHERE campaign_id = ?`, campaignID).Scan(&subCount); err != nil {
			return err
		}
		merge := func(name string, cur, next *int64) (*int64, error) {
			if next == nil {
				return cur, nil
			}
			if *next < 0 {
				return nil, fmt.Errorf("%s cannot be negative (%d)", name, *next)
			}
			if subCount > 0 && cur != nil && *next < *cur {
				return nil, fmt.Errorf("cannot lower %s from %d to %d after %d submission(s)", name, *cur, *next, subCount)
			}
			v := *next
			return &v, nil
		}
		nextSubs, err := merge("max_submissions", orig.MaxSubmissions, maxSubmissions)
		if err != nil {
			return err
		}
		nextGPU, err := merge("max_gpu_ms", orig.MaxGPUMillis, maxGPUMillis)
		if err != nil {
			return err
		}
		nextWall, err := merge("max_wall_ms", orig.MaxWallMillis, maxWallMillis)
		if err != nil {
			return err
		}
		if _, err := conn.ExecContext(ctx, `
			UPDATE campaign_contracts
			SET max_submissions = ?, max_gpu_ms = ?, max_wall_ms = ?
			WHERE campaign_id = ?`,
			nextSubs, nextGPU, nextWall, campaignID); err != nil {
			return err
		}
		updated, err = getContract(ctx, conn, campaignID)
		return err
	})
	return updated, err
}

func queryTableHasCols(ctx context.Context, q interface {
	QueryContext(ctx context.Context, query string, args ...any) (*sql.Rows, error)
}) submissionColPresence {
	cols, err := tableColumns(ctx, q, "campaign_submissions")
	if err != nil || len(cols) == 0 {
		return submissionColPresence{
			zeroGPUT0: true, quotaExempt: true, evidenceRefs: true,
			constituentParents: true, prunedSource: true, injectedContext: true,
			settledAt: true, exemptReason: true, gpuLockWait: true,
		}
	}
	return submissionColPresence{
		zeroGPUT0:          cols["zero_gpu_t0"],
		quotaExempt:        cols["quota_exempt"],
		evidenceRefs:       cols["evidence_refs_json"],
		constituentParents: cols["constituent_parents_json"],
		prunedSource:       cols["pruned_source_sha256"],
		injectedContext:    cols["injected_context_json"],
		settledAt:          cols["settled_attribution_at"],
		exemptReason:       cols["exempt_reason"],
		gpuLockWait:        cols["gpu_lock_wait_ms"],
	}
}

func getUsage(ctx context.Context, q rowQuerier, c CampaignContract) (CampaignUsage, error) {
	p := queryTableHasCols(ctx, q)
	zCol, pZCol, qCol, lwCol := "0", "0", "0", "0"
	if p.zeroGPUT0 {
		zCol, pZCol = "zero_gpu_t0", "p.zero_gpu_t0"
	}
	if p.quotaExempt {
		qCol = "quota_exempt"
	}
	if p.gpuLockWait {
		lwCol = "gpu_lock_wait_ms"
	}
	var u CampaignUsage
	var gpuSubs, freeScore, t0Total, ablations int64
	query := fmt.Sprintf(`
		SELECT
			COALESCE(SUM(CASE
				WHEN state NOT IN ('infra', 'void') AND %s = 0 THEN 1
				ELSE 0
			END), 0),
			COALESCE(SUM(CASE
				WHEN purpose = 'score'
				 AND state NOT IN ('infra', 'void')
				 AND %s = 0
				 AND (
					%s = 1
					OR EXISTS (
						SELECT 1 FROM campaign_submissions p
						WHERE p.campaign_id = campaign_submissions.campaign_id
						  AND p.source_sha256 = campaign_submissions.source_sha256
						  AND p.purpose = 'quick'
						  AND p.state NOT IN ('infra', 'void')
						  AND %s = 0
					)
				 ) THEN 1
				ELSE 0
			END), 0),
			COALESCE(SUM(CASE
				WHEN state NOT IN ('infra', 'void') AND %s = 1 THEN 1
				ELSE 0
			END), 0),
			COALESCE(SUM(CASE
				WHEN purpose = 'ablate' AND state NOT IN ('infra', 'void') AND %s = 0 THEN 1
				ELSE 0
			END), 0),
			COALESCE(SUM(CASE WHEN state <> 'infra' THEN gpu_ms ELSE 0 END), 0),
			COALESCE(SUM(%s), 0)
		FROM campaign_submissions
		WHERE campaign_id = ? AND purpose <> 'confirm'`, zCol, zCol, qCol, pZCol, zCol, zCol, lwCol)
	err := q.QueryRowContext(ctx, query, c.CampaignID).
		Scan(&gpuSubs, &freeScore, &t0Total, &ablations, &u.GPUMillis, &u.GPULockWaitMillis)
	if err != nil {
		return u, err
	}
	var hasSched int
	if err := q.QueryRowContext(ctx, `SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'scheduler_jobs'`).Scan(&hasSched); err == nil && hasSched > 0 {
		var meteredGPUMs int64
		if err := q.QueryRowContext(ctx, `
			SELECT COALESCE(SUM(duration_ms), 0)
			FROM scheduler_jobs
			WHERE campaign_id = ? AND slot IN (?, ?)`,
			c.CampaignID, SweepGPUMeterSlot, ProfileGPUMeterSlot,
		).Scan(&meteredGPUMs); err != nil {
			return u, err
		}
		u.GPUMillis += meteredGPUMs
		var schedLockWaitMs int64
		if err := q.QueryRowContext(ctx, `
			SELECT COALESCE(SUM(duration_ms), 0)
			FROM scheduler_jobs
			WHERE campaign_id = ? AND kind = 'gpu' AND slot = ?`,
			c.CampaignID, GPULockWaitMeterSlot,
		).Scan(&schedLockWaitMs); err != nil {
			return u, err
		}
		u.GPULockWaitMillis += schedLockWaitMs
	}
	u.FreeScorePromotions = freeScore
	u.T0Exempted = min(t0Total, MaxExemptT0Rejects)
	t0Charged := max(int64(0), t0Total-MaxExemptT0Rejects)
	u.FreeAblations = min(ablations, MaxFreeAblations)
	u.Submissions = max(int64(0), gpuSubs-freeScore-u.FreeAblations) + t0Charged

	start, err := time.Parse(time.RFC3339Nano, c.StartedAt)
	if err != nil {
		return u, fmt.Errorf("campaign start time: %w", err)
	}
	var closedAt sql.NullString
	if err := q.QueryRowContext(ctx, `SELECT closed_at FROM campaigns WHERE id = ?`, c.CampaignID).Scan(&closedAt); err == nil && closedAt.Valid && closedAt.String != "" {
		if closedTime, perr := time.Parse(time.RFC3339Nano, closedAt.String); perr == nil {
			rawWall := max(int64(0), closedTime.Sub(start).Milliseconds())
			u.WallMillis = max(int64(0), rawWall-u.GPULockWaitMillis)
			return u, nil
		}
	}
	rawWall := max(int64(0), time.Since(start).Milliseconds())
	u.WallMillis = max(int64(0), rawWall-u.GPULockWaitMillis)
	return u, nil
}

// hasQuickForHash says whether a score of this source is free. An ablation does not count: it is free itself, so
// that ablate followed by score would get around the submission budget.
func hasQuickForHash(ctx context.Context, q rowQuerier, campaignID, sourceSHA string) bool {
	if campaignID == "" || sourceSHA == "" {
		return false
	}
	var exists int
	err := q.QueryRowContext(ctx, `
		SELECT 1 FROM campaign_submissions
		WHERE campaign_id = ?
		  AND source_sha256 = ?
		  AND purpose = 'quick'
		  AND state NOT IN ('infra', 'void')
		  AND zero_gpu_t0 = 0
		LIMIT 1`, campaignID, sourceSHA).Scan(&exists)
	return err == nil && exists == 1
}

// GetCampaignUsage returns what the campaign has spent.
func (d *DB) GetCampaignUsage(ctx context.Context, campaignID string) (CampaignUsage, error) {
	c, err := d.GetCampaignContract(ctx, campaignID)
	if err != nil {
		return CampaignUsage{}, err
	}
	return getUsage(ctx, d.sql, c)
}

// checkTimeBudgets covers the budgets that running work consumes.
func checkTimeBudgets(c CampaignContract, u CampaignUsage) error {
	if c.MaxGPUMillis != nil && u.GPUMillis >= *c.MaxGPUMillis {
		return fmt.Errorf("%w: GPU time %d ms of %d ms used", ErrBudgetExhausted, u.GPUMillis, *c.MaxGPUMillis)
	}
	if c.MaxWallMillis != nil && u.WallMillis >= *c.MaxWallMillis {
		return fmt.Errorf("%w: wall clock %d ms of %d ms used", ErrBudgetExhausted, u.WallMillis, *c.MaxWallMillis)
	}
	return nil
}

func isReusableSubmission(last Submission) bool {
	return !last.Terminal() || (last.State == SubmissionDone && !last.Retryable)
}

// HasReusableSubmission reports whether ReserveSubmission would return an existing submission
// for (campaignID, dedupKey) rather than inserting a new queued row.
func (d *DB) HasReusableSubmission(ctx context.Context, campaignID, dedupKey string) (bool, error) {
	cols := d.submissionSelectCols(ctx)
	last, err := scanSubmission(d.sql.QueryRowContext(ctx, `SELECT `+cols+`
		FROM campaign_submissions WHERE campaign_id = ? AND dedup_key = ? ORDER BY attempt DESC LIMIT 1`, campaignID, dedupKey))
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	return isReusableSubmission(last), nil
}

// ReserveSubmission queues s and charges its submission slot in one transaction. When the same work is
// already in the ledger and cannot be repeated, it returns that row and created=false.
func (d *DB) ReserveSubmission(ctx context.Context, s Submission) (out Submission, created bool, err error) {
	if s.CampaignID == "" || s.DedupKey == "" || s.SourceSHA256 == "" {
		return out, false, errors.New("submission needs a campaign, a dedup key and a source hash")
	}
	if s.CasesJSON == "" {
		s.CasesJSON = "[]"
	}
	err = d.WithTx(ctx, func(conn *sql.Conn) error {
		c, err := getContract(ctx, conn, s.CampaignID)
		if err != nil {
			return err
		}
		last, err := scanSubmission(conn.QueryRowContext(ctx, `SELECT `+submissionCols+`
			FROM campaign_submissions WHERE campaign_id = ? AND dedup_key = ? ORDER BY attempt DESC LIMIT 1`, s.CampaignID, s.DedupKey))
		switch {
		case err == nil:
			if isReusableSubmission(last) {
				out = last
				return nil
			}
		case !errors.Is(err, sql.ErrNoRows):
			return err
		}
		var state string
		if err := conn.QueryRowContext(ctx, `SELECT state FROM campaigns WHERE id = ?`, s.CampaignID).Scan(&state); err != nil {
			return err
		}
		if state != "active" {
			return fmt.Errorf("campaign %q is %s", s.CampaignID, state)
		}
		if s.Purpose != PurposeConfirm {
			u, err := getUsage(ctx, conn, c)
			if err != nil {
				return err
			}
			freeSameHashScore := s.Purpose == "score" && (s.QuotaExempt || hasQuickForHash(ctx, conn, s.CampaignID, s.SourceSHA256))
			if !freeSameHashScore && c.MaxSubmissions != nil && u.Submissions >= *c.MaxSubmissions {
				return fmt.Errorf("%w: %d of %d submissions used", ErrBudgetExhausted, u.Submissions, *c.MaxSubmissions)
			}
			if err := checkTimeBudgets(c, u); err != nil {
				return err
			}
		}
		if err := conn.QueryRowContext(ctx, `SELECT COALESCE(MAX(seq), 0) + 1 FROM campaign_submissions WHERE campaign_id = ?`, s.CampaignID).Scan(&s.Seq); err != nil {
			return err
		}
		s.Attempt = last.Attempt + 1
		s.ID = fmt.Sprintf("%s-s%04d", s.CampaignID, s.Seq)
		s.State = SubmissionQueued
		s.CreatedAt = nowUTC()
		s.ResultJSON = "{}"
		quotaExemptInt := 0
		if s.QuotaExempt {
			quotaExemptInt = 1
		}
		evJSON := "[]"
		if len(s.EvidenceRefs) > 0 {
			if b, merr := json.Marshal(s.EvidenceRefs); merr == nil {
				evJSON = string(b)
			}
		}
		cpJSON := "[]"
		if len(s.ConstituentParents) > 0 {
			if b, merr := json.Marshal(s.ConstituentParents); merr == nil {
				cpJSON = string(b)
			}
		}
		injJSON := "[]"
		if len(s.InjectedContext) > 0 {
			if b, merr := json.Marshal(s.InjectedContext); merr == nil {
				injJSON = string(b)
			}
		}
		_, err = conn.ExecContext(ctx, `
			INSERT INTO campaign_submissions (id, campaign_id, seq, dedup_key, attempt, purpose, parent_id, parent_sha256,
				source_sha256, source_ext, family, hypothesis, evidence_refs_json, constituent_parents_json, pruned_source_sha256,
				injected_context_json, cases_json, state, quota_exempt, exempt_reason, created_at)
			VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			s.ID, s.CampaignID, s.Seq, s.DedupKey, s.Attempt, s.Purpose, s.ParentID, s.ParentSHA256,
			s.SourceSHA256, s.SourceExt, s.Family, s.Hypothesis, evJSON, cpJSON, s.PrunedSourceSHA256,
			injJSON, s.CasesJSON, s.State, quotaExemptInt, s.ExemptReason, s.CreatedAt)
		out, created = s, err == nil
		return err
	})
	return out, created, err
}

// queuedSubmissionPriorityOrder orders queued work by decision value before FIFO seq:
// confirm -> synthesized bucket-router score -> score -> quick -> ablate -> other.
const queuedSubmissionPriorityOrder = `CASE purpose
		WHEN 'confirm' THEN 0
		WHEN 'score' THEN 1
		WHEN 'quick' THEN 2
		WHEN 'ablate' THEN 3
		ELSE 4
	END,
	CASE WHEN purpose = 'score' AND family = 'bucket_router_synthesis' THEN 0 ELSE 1 END,
	seq`

// ClaimNextSubmission hands the highest-priority queued submission to a worker job (confirm,
// synthesized router score, score, quick, ablate; FIFO by seq within each tier). A submission that
// no longer fits the time budgets becomes void instead. ok is false when the queue is empty.
func (d *DB) ClaimNextSubmission(ctx context.Context, campaignID, workerJob string) (s Submission, ok bool, err error) {
	err = d.WithTx(ctx, func(conn *sql.Conn) error {
		c, err := getContract(ctx, conn, campaignID)
		if err != nil {
			return err
		}
		for {
			s, err = scanSubmission(conn.QueryRowContext(ctx, `SELECT `+submissionCols+`
				FROM campaign_submissions WHERE campaign_id = ? AND state = 'queued'
				ORDER BY `+queuedSubmissionPriorityOrder+` LIMIT 1`, campaignID))
			if errors.Is(err, sql.ErrNoRows) {
				s = Submission{}
				return nil
			}
			if err != nil {
				return err
			}
			now := nowUTC()
			if s.Purpose != PurposeConfirm {
				u, err := getUsage(ctx, conn, c)
				if err != nil {
					return err
				}
				if budgetErr := checkTimeBudgets(c, u); budgetErr != nil {
					if _, err := conn.ExecContext(ctx, `UPDATE campaign_submissions SET state = 'void', reason = ?, finished_at = ? WHERE id = ?`,
						budgetErr.Error(), now, s.ID); err != nil {
						return err
					}
					continue
				}
			}
			s.State, s.WorkerJob, s.StartedAt = SubmissionRunning, workerJob, now
			_, err = conn.ExecContext(ctx, `UPDATE campaign_submissions SET state = 'running', worker_job = ?, started_at = ? WHERE id = ?`,
				workerJob, now, s.ID)
			ok = err == nil
			return err
		}
	})
	return s, ok, err
}

// FinishSubmission records the outcome of a submission once. It returns false when the row was already
// terminal, so a late or repeated report changes nothing.
func (d *DB) FinishSubmission(ctx context.Context, id string, o SubmissionOutcome) (bool, error) {
	if o.State != SubmissionDone && o.State != SubmissionInfra && o.State != SubmissionVoid {
		return false, fmt.Errorf("invalid terminal submission state %q", o.State)
	}
	if o.State != SubmissionDone && o.Reason == "" {
		return false, fmt.Errorf("submission %s: a %s outcome needs a reason", id, o.State)
	}
	if o.ResultJSON == "" {
		o.ResultJSON = "{}"
	}
	changed := false
	err := d.WithTx(ctx, func(conn *sql.Conn) error {
		res, err := conn.ExecContext(ctx, `
			UPDATE campaign_submissions SET state = ?, retryable = ?, zero_gpu_t0 = ?, gpu_ms = ?, gpu_lock_wait_ms = ?, result_json = ?, reason = ?, finished_at = ?
			WHERE id = ? AND state IN ('queued', 'running')`,
			o.State, boolToInt(o.Retryable), boolToInt(o.ZeroGPUT0), o.GPUMillis, o.GPULockWaitMillis, o.ResultJSON, o.Reason, nowUTC(), id)
		if err != nil {
			return err
		}
		n, err := res.RowsAffected()
		changed = n == 1
		return err
	})
	return changed, err
}

// GetSubmission returns one submission.
func (d *DB) GetSubmission(ctx context.Context, id string) (Submission, error) {
	cols := d.submissionSelectCols(ctx)
	s, err := scanSubmission(d.sql.QueryRowContext(ctx, `SELECT `+cols+` FROM campaign_submissions WHERE id = ?`, id))
	if errors.Is(err, sql.ErrNoRows) {
		return s, fmt.Errorf("submission %q not found", id)
	}
	return s, err
}

// submissionSelectCols replaces the columns that a ledger from before schema 6 or 7 lacks. A read-only audit
// never migrates such a ledger.
func (d *DB) submissionSelectCols(ctx context.Context) string {
	return formatSubmissionCols(queryTableHasCols(ctx, d.sql))
}

// ListCampaignIDs lists all campaign IDs present in campaigns or campaign_submissions in chronological order.
func (d *DB) ListCampaignIDs(ctx context.Context) ([]string, error) {
	rows, err := d.sql.QueryContext(ctx, `SELECT id FROM campaigns ORDER BY created_at ASC, id ASC`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	seen := make(map[string]bool)
	var out []string
	for rows.Next() {
		var id string
		if err := rows.Scan(&id); err != nil {
			return nil, err
		}
		if id != "" && !seen[id] {
			seen[id] = true
			out = append(out, id)
		}
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	if len(out) > 0 {
		return out, nil
	}
	srows, err := d.sql.QueryContext(ctx, `SELECT DISTINCT campaign_id FROM campaign_submissions ORDER BY campaign_id ASC`)
	if err != nil {
		return out, nil
	}
	defer srows.Close()
	for srows.Next() {
		var id string
		if err := srows.Scan(&id); err == nil && id != "" && !seen[id] {
			seen[id] = true
			out = append(out, id)
		}
	}
	return out, srows.Err()
}

// ListSubmissions returns submissions in submission order, optionally filtered by campaignID and/or state.
func (d *DB) ListSubmissions(ctx context.Context, campaignID, state string) ([]Submission, error) {
	cols := d.submissionSelectCols(ctx)
	rows, err := d.sql.QueryContext(ctx, `SELECT `+cols+`
		FROM campaign_submissions
		WHERE (? = '' OR campaign_id = ?) AND (? = '' OR state = ?)
		ORDER BY campaign_id, seq`, campaignID, campaignID, state, state)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Submission
	for rows.Next() {
		s, err := scanSubmission(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, s)
	}
	return out, rows.Err()
}

// ListQueuedByPriority returns queued submissions for campaignID ordered by the same decision
// priority used by ClaimNextSubmission (confirm -> synth score -> score -> quick -> ablate -> seq).
func (d *DB) ListQueuedByPriority(ctx context.Context, campaignID string) ([]Submission, error) {
	cols := d.submissionSelectCols(ctx)
	rows, err := d.sql.QueryContext(ctx, `SELECT `+cols+`
		FROM campaign_submissions
		WHERE campaign_id = ? AND state = 'queued'
		ORDER BY `+queuedSubmissionPriorityOrder, campaignID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Submission
	for rows.Next() {
		s, err := scanSubmission(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, s)
	}
	return out, rows.Err()
}

// ActiveCampaigns lists the externally driven campaigns that still accept work, newest first.
func (d *DB) ActiveCampaigns(ctx context.Context) ([]string, error) {
	rows, err := d.sql.QueryContext(ctx, `SELECT c.id FROM campaigns c JOIN campaign_contracts k ON k.campaign_id = c.id
		WHERE c.state = 'active' ORDER BY c.created_at DESC, c.id`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []string
	for rows.Next() {
		var id string
		if err := rows.Scan(&id); err != nil {
			return nil, err
		}
		out = append(out, id)
	}
	return out, rows.Err()
}
