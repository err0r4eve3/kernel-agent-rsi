package campaign

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync/atomic"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/queue"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// Submission purposes an agent may ask for. store.PurposeConfirm is reserved for the engine.
const (
	PurposeQuick  = "quick"  // short measurement against the parent and the baseline
	PurposeScore  = "score"  // the full funnel; the only purpose that can move the champion
	PurposeAblate = "ablate" // timing of a deliberately incomplete kernel; never a candidate
)

// ErrTampered reports that a file locked at the campaign's start, or a stored source copy, has changed.
var ErrTampered = errors.New("sealed file changed")

// campaignIDPattern keeps the ID usable as a directory name, a job ID and a submission ID prefix.
var campaignIDPattern = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$`)

// Budget limits a campaign. A nil field is unlimited; 0 allows nothing.
type Budget struct {
	MaxSubmissions *int64 `json:"max_submissions,omitempty"`
	MaxGPUSeconds  *int64 `json:"max_gpu_seconds,omitempty"`
	MaxWallSeconds *int64 `json:"max_wall_seconds,omitempty"`
}

// StartOptions describes a new externally driven campaign.
type StartOptions struct {
	ID                  string
	Dir                 string // campaign directory: source copies and the worker queue
	BaselinePath        string
	ConfigJSON          string            // locked evaluation settings; workers read them back from the ledger
	SealFiles           []string          // absolute paths of the adapter, harness and checker files
	SnapshotFiles       map[string][]byte // files written into Dir only after campaign ID reservation succeeds
	HarnessVersionID    string
	SurfaceHash         string
	VerifierRulesSHA256 string
	Budget              Budget
}

// Ledger is the durable state of one externally driven campaign. Any process may open it at any time.
type Ledger struct {
	DB  *store.DB
	ID  string
	Dir string
	// WorkerCmd starts a process that calls RunWorker for this campaign. It outlives the submitter.
	// The worker reads its job ID from the last argument, which Pump appends.
	WorkerCmd []string
}

func millis(sec *int64) *int64 {
	if sec == nil {
		return nil
	}
	ms := *sec * 1000
	return &ms
}

// StartLedger creates the campaign, stores the baseline copy and pins every judge file.
func StartLedger(ctx context.Context, db *store.DB, o StartOptions) (*Ledger, error) {
	if !campaignIDPattern.MatchString(o.ID) {
		return nil, fmt.Errorf("campaign id %q must be 1-64 letters, digits, '-' or '_'", o.ID)
	}
	if len(o.SealFiles) == 0 {
		return nil, errors.New("a campaign needs at least one adapter file to seal")
	}
	for _, b := range []*int64{o.Budget.MaxSubmissions, o.Budget.MaxGPUSeconds, o.Budget.MaxWallSeconds} {
		if b != nil && *b < 0 {
			return nil, fmt.Errorf("a budget cannot be negative (%d)", *b)
		}
	}
	dir, err := filepath.Abs(o.Dir)
	if err != nil {
		return nil, err
	}
	if _, err := os.Stat(o.BaselinePath); err != nil {
		return nil, fmt.Errorf("store baseline: %w", err)
	}
	for _, f := range o.SealFiles {
		if !filepath.IsAbs(f) {
			return nil, fmt.Errorf("sealed file %q must be an absolute path", f)
		}
	}
	for p := range o.SnapshotFiles {
		if !filepath.IsAbs(p) {
			return nil, fmt.Errorf("snapshot file %q must be an absolute path", p)
		}
	}
	// Atomically claim the campaign ID BEFORE creating directories or writing snapshots so a duplicate
	// StartLedger call can never clobber an active campaign's sealed files.
	if err := db.CreateCampaign(ctx, store.Campaign{ID: o.ID, State: "active"}); err != nil {
		return nil, fmt.Errorf("create campaign %q (does it already exist?): %w", o.ID, err)
	}
	rollback := func(cause error) error {
		if rerr := db.DeleteUnstartedCampaign(context.WithoutCancel(ctx), o.ID); rerr != nil {
			return fmt.Errorf("%w (rollback unstarted campaign %q: %v)", cause, o.ID, rerr)
		}
		return cause
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, rollback(err)
	}
	for p, content := range o.SnapshotFiles {
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			return nil, rollback(fmt.Errorf("create snapshot dir %s: %w", filepath.Dir(p), err))
		}
		if err := proc.WriteFileAtomic(p, content, 0o644); err != nil {
			return nil, rollback(fmt.Errorf("write snapshot %s: %w", p, err))
		}
	}
	l := &Ledger{DB: db, ID: o.ID, Dir: dir}
	sha, ext, err := l.putSource(o.BaselinePath)
	if err != nil {
		return nil, rollback(fmt.Errorf("store baseline: %w", err))
	}
	sealed := append(slices.Clone(o.SealFiles), l.SourcePath(sha, ext))
	rels := make([]string, 0, len(sealed))
	for _, f := range sealed {
		rels = append(rels, strings.TrimPrefix(filepath.Clean(f), "/"))
	}
	if b, rerr := os.ReadFile(l.SourcePath(sha, ext)); rerr == nil {
		if merr := db.PutCampaignSource(ctx, store.CampaignSource{
			CampaignID: o.ID, SHA256: sha, Ext: ext, Role: "baseline", Content: string(b),
		}); merr != nil {
			return nil, rollback(fmt.Errorf("mirror baseline source: %w", merr))
		}
	}
	if _, err := db.RecordSealedManifest(ctx, o.ID, "/", rels); err != nil {
		return nil, rollback(err)
	}
	// The contract row makes the campaign usable, so it is written last.
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID: o.ID, ConfigJSON: o.ConfigJSON, BaselineSHA256: sha,
		HarnessVersionID: o.HarnessVersionID, SurfaceHash: o.SurfaceHash, VerifierRulesSHA256: o.VerifierRulesSHA256,
		MaxSubmissions: o.Budget.MaxSubmissions, MaxGPUMillis: millis(o.Budget.MaxGPUSeconds), MaxWallMillis: millis(o.Budget.MaxWallSeconds),
	}); err != nil {
		return nil, rollback(err)
	}
	return l, nil
}

// OpenLedger attaches to a campaign that StartLedger created.
func OpenLedger(ctx context.Context, db *store.DB, dir, id string) (*Ledger, store.CampaignContract, error) {
	c, err := db.GetCampaignContract(ctx, id)
	if err != nil {
		return nil, c, err
	}
	abs, err := filepath.Abs(dir)
	return &Ledger{DB: db, ID: id, Dir: abs}, c, err
}

func sourceHash(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

// SourcePath is where the ledger keeps its read-only copy of a source.
func (l *Ledger) SourcePath(sha, ext string) string {
	return filepath.Join(l.Dir, "sources", sha+ext)
}

// StoreSourceRole copies path into the content-addressed source store and mirrors its content into SQLite campaign_sources.
func (l *Ledger) StoreSourceRole(ctx context.Context, path, role string) (sha, ext string, err error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return "", "", err
	}
	return l.storeSourceBytesRole(ctx, b, filepath.Ext(path), path, role)
}

func (l *Ledger) storeSourceBytesRole(ctx context.Context, b []byte, ext, label, role string) (sha, outExt string, err error) {
	if len(b) == 0 {
		return "", "", fmt.Errorf("%s is empty", label)
	}
	sha, outExt = sourceHash(b), ext
	dst := l.SourcePath(sha, outExt)
	if old, rerr := os.ReadFile(dst); rerr == nil {
		if sourceHash(old) != sha {
			return "", "", fmt.Errorf("%w: %s", ErrTampered, dst)
		}
	} else if werr := proc.WriteFileAtomic(dst, b, 0o444); werr != nil {
		return "", "", werr
	}
	if l.DB != nil && l.ID != "" {
		if merr := l.DB.PutCampaignSource(ctx, store.CampaignSource{
			CampaignID: l.ID, SHA256: sha, Ext: outExt, Role: role, Content: string(b),
		}); merr != nil {
			return "", "", merr
		}
	}
	return sha, outExt, nil
}

// SealFiles pins additional runtime artifacts (workloads.json, candidate sources, report.json, paired.json)
// into sealed_manifests as the campaign progresses.
func (l *Ledger) SealFiles(ctx context.Context, paths ...string) error {
	if l == nil || l.DB == nil || l.ID == "" || len(paths) == 0 {
		return nil
	}
	rels := make([]string, 0, len(paths))
	for _, p := range paths {
		if strings.TrimSpace(p) == "" {
			continue
		}
		abs, err := filepath.Abs(p)
		if err != nil {
			return err
		}
		if st, err := os.Stat(abs); err != nil || !st.Mode().IsRegular() {
			continue
		}
		rels = append(rels, strings.TrimPrefix(filepath.Clean(abs), "/"))
	}
	if len(rels) == 0 {
		return nil
	}
	slices.Sort(rels)
	rels = slices.Compact(rels)
	_, err := l.DB.RecordSealedManifest(ctx, l.ID, "/", rels)
	return err
}

// putSource copies path into the content-addressed source store and returns its hash and extension.
func (l *Ledger) putSource(path string) (sha, ext string, err error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return "", "", err
	}
	if len(b) == 0 {
		return "", "", fmt.Errorf("%s is empty", path)
	}
	sha, ext = sourceHash(b), filepath.Ext(path)
	dst := l.SourcePath(sha, ext)
	if old, err := os.ReadFile(dst); err == nil {
		if sourceHash(old) != sha {
			return "", "", fmt.Errorf("%w: %s", ErrTampered, dst)
		}
		return sha, ext, nil
	}
	return sha, ext, proc.WriteFileAtomic(dst, b, 0o444)
}

// VerifySealed fails with ErrTampered, naming the files, when a judge file, the baseline, or the source or
// parent copy of a given submission differs from what the ledger recorded.
func (l *Ledger) VerifySealed(ctx context.Context, sources ...store.Submission) error {
	bad, err := l.DB.VerifySealedManifests(ctx, l.ID, "/")
	if err != nil && len(bad) == 0 {
		return err
	}
	for i := range bad {
		bad[i] = "/" + bad[i]
	}
	check := func(sha, ext string) {
		p := l.SourcePath(sha, ext)
		if b, err := os.ReadFile(p); err != nil {
			bad = append(bad, fmt.Sprintf("%s: unreadable (%v)", p, err))
		} else if sourceHash(b) != sha {
			bad = append(bad, p+": sha256 mismatch")
		}
	}
	for _, s := range sources {
		check(s.SourceSHA256, s.SourceExt)
		if s.ParentSHA256 != "" {
			check(s.ParentSHA256, s.SourceExt)
		}
	}
	if len(bad) > 0 {
		return fmt.Errorf("%w: %s", ErrTampered, strings.Join(bad, "; "))
	}
	return nil
}

// SubmitRequest is one piece of work for the campaign.
type SubmitRequest struct {
	Path               string
	SourceBytes        []byte // optional pre-read snapshot; prevents TOCTOU second read of Path
	SourceExt          string // optional extension used when SourceBytes is supplied
	Purpose            string
	ParentID           string
	ParentSHA          string
	Family             string
	Hypothesis         string
	EvidenceRefs       []string
	ConstituentParents []store.ConstituentParent
	InjectedContext    []string
	Cases              []int
	QuotaExempt        bool
	ExemptReason       string
	GateSignature      string // optional acceptance-gate signature so relaxed gates can retest prior hashes
}

// SubmissionDedupKey builds the canonical dedup key and normalized cases JSON used by both
// Ledger.Submit and admission-time idempotency checks.
func SubmissionDedupKey(purpose, sha, parentSHA string, cases []int, gateSig string) (dedupKey, casesJSON string, err error) {
	norm := append([]int{}, cases...) // never null in the ledger
	slices.Sort(norm)
	norm = slices.Compact(norm)
	cj, err := json.Marshal(norm)
	if err != nil {
		return "", "", err
	}
	dedupParts := []string{purpose, sha, parentSHA, string(cj)}
	if gateSig != "" {
		dedupParts = append(dedupParts, "gate="+gateSig)
	}
	return strings.Join(dedupParts, "|"), string(cj), nil
}

// Submit copies the source, charges the budget, queues the work and makes sure a worker runs. Work that
// is already in the ledger returns the existing submission and created=false.
func (l *Ledger) Submit(ctx context.Context, r SubmitRequest) (s store.Submission, created bool, err error) {
	switch r.Purpose {
	case PurposeQuick, PurposeScore, PurposeAblate, store.PurposeConfirm:
	default:
		return s, false, fmt.Errorf("purpose %q must be quick, score or ablate", r.Purpose)
	}
	if err := l.VerifySealed(ctx); err != nil {
		return s, false, err
	}
	role := "candidate"
	if r.Purpose == store.PurposeConfirm {
		role = "confirm"
	} else if r.Purpose == PurposeAblate {
		role = "ablate"
	}
	var sha, ext string
	if len(r.SourceBytes) > 0 {
		outExt := r.SourceExt
		if outExt == "" {
			outExt = filepath.Ext(r.Path)
		}
		sha, ext, err = l.storeSourceBytesRole(ctx, r.SourceBytes, outExt, r.Path, role)
	} else {
		sha, ext, err = l.StoreSourceRole(ctx, r.Path, role)
	}
	if err != nil {
		return s, false, fmt.Errorf("store candidate: %w", err)
	}
	if err := l.SealFiles(ctx, l.SourcePath(sha, ext)); err != nil {
		return s, false, fmt.Errorf("seal candidate: %w", err)
	}
	if r.ParentSHA != "" {
		if _, err := os.Stat(l.SourcePath(r.ParentSHA, ext)); err != nil {
			return s, false, fmt.Errorf("parent %s has no stored %q source in this campaign: %w", r.ParentSHA, ext, err)
		}
	}
	dedupKey, casesJSON, err := SubmissionDedupKey(r.Purpose, sha, r.ParentSHA, r.Cases, r.GateSignature)
	if err != nil {
		return s, false, err
	}
	s, created, err = l.DB.ReserveSubmission(ctx, store.Submission{
		CampaignID: l.ID, DedupKey: dedupKey,
		Purpose: r.Purpose, ParentID: r.ParentID, ParentSHA256: r.ParentSHA, SourceSHA256: sha, SourceExt: ext,
		Family: r.Family, Hypothesis: r.Hypothesis, EvidenceRefs: r.EvidenceRefs,
		ConstituentParents: r.ConstituentParents, InjectedContext: r.InjectedContext,
		CasesJSON: casesJSON, QuotaExempt: r.QuotaExempt, ExemptReason: r.ExemptReason,
	})
	if err != nil {
		return s, false, err
	}
	return s, created, l.Pump(ctx)
}

func (l *Ledger) queue() (*queue.Queue, error) {
	return queue.Open(filepath.Join(l.Dir, "queue"))
}

// Pump settles submissions whose worker died and starts a worker when work is waiting. Every ledger call
// from a client runs it, because no daemon does.
func (l *Ledger) Pump(ctx context.Context) error {
	if err := os.MkdirAll(l.Dir, 0o755); err == nil {
		if unlock, lerr := proc.LockFile(ctx, filepath.Join(l.Dir, "pump.lock")); lerr == nil {
			defer unlock()
		}
	}
	q, err := l.queue()
	if err != nil {
		return err
	}
	// Read the running submissions before the job list. In the other order, a worker that another client
	// starts in between would look unknown, and its live submission would be settled as dead.
	running, err := l.DB.ListSubmissions(ctx, l.ID, store.SubmissionRunning)
	if err != nil {
		return err
	}
	st, err := q.Tick()
	if err != nil {
		return err
	}
	jobs := make(map[string]queue.Job, len(st.Jobs))
	for _, j := range st.Jobs {
		jobs[j.ID] = j
	}
	settledDeadWorker := false
	for _, s := range running {
		j, known := jobs[s.WorkerJob]
		if known && (j.State == queue.StateRunning || j.State == queue.StateQueued) {
			continue
		}
		settledDeadWorker = true
		reason := fmt.Sprintf("worker %s ended before it reported a result", s.WorkerJob)
		if tail := logTail(j.AttemptDir); tail != "" {
			reason += ": " + tail
		}
		if _, err := l.DB.FinishSubmission(context.WithoutCancel(ctx), s.ID, store.SubmissionOutcome{State: store.SubmissionInfra, Reason: reason, GPUMillis: l.spentBeforeDeath(s)}); err != nil {
			return err
		}
	}
	if settledDeadWorker {
		_, _ = l.DB.CloseStaleSchedulerJobs(context.WithoutCancel(ctx), l.ID, "worker exited before job completion")
	}
	waiting, err := l.DB.ListQueuedByPriority(ctx, l.ID)
	if err != nil || st.RunningCount+st.QueuedCount > 0 {
		return err
	}
	// A worker job is named after the highest-priority submission waiting for it, matching ClaimNextSubmission.
	// While that one still waits, its ended jobs are workers that could not even start.
	for len(waiting) > 0 {
		prefix, failed, last := waiting[0].ID+"-w", 0, queue.Job{}
		for _, j := range st.Jobs {
			if strings.HasPrefix(j.ID, prefix) {
				failed++
				last = j
			}
		}
		if failed < maxWorkerStarts {
			break
		}
		reason := fmt.Sprintf("the evaluation worker could not start %d times", failed)
		if tail := logTail(last.AttemptDir); tail != "" {
			reason += ": " + tail
		}
		if _, err := l.DB.FinishSubmission(ctx, waiting[0].ID, store.SubmissionOutcome{State: store.SubmissionInfra, Reason: reason}); err != nil {
			return err
		}
		waiting = waiting[1:]
	}
	if len(waiting) == 0 {
		return nil
	}
	if len(l.WorkerCmd) == 0 {
		return errors.New("campaign ledger has no worker command")
	}
	// The job ID names the oldest waiting submission, so two clients that pump at once ask for the same
	// job and the queue refuses the second.
	jobID := fmt.Sprintf("%s-w%d", waiting[0].ID, len(st.Jobs)+1)
	if _, err := q.Enqueue(queue.EnqueueRequest{ID: jobID, Command: append(slices.Clone(l.WorkerCmd), jobID)}); err != nil {
		if now, serr := q.Status(); serr == nil && slices.ContainsFunc(now.Jobs, func(j queue.Job) bool { return j.ID == jobID }) {
			return nil
		}
		return err
	}
	_, err = q.Tick()
	return err
}

// maxWorkerStarts is how many workers may fail before they claim anything.
const maxWorkerStarts = 3

const heartbeatInterval = 2 * time.Second

func (l *Ledger) heartbeatPath() string { return filepath.Join(l.Dir, "worker.alive") }

// beat shows until stop is called that the worker lives.
func (l *Ledger) beat() (stop func()) {
	touch := func() { _ = os.WriteFile(l.heartbeatPath(), nil, 0o644) }
	touch()
	done := make(chan struct{})
	go func() {
		t := time.NewTicker(heartbeatInterval)
		defer t.Stop()
		for {
			select {
			case <-done:
				return
			case <-t.C:
				touch()
			}
		}
	}()
	return func() { close(done) }
}

// spentBeforeDeath estimates the GPU time of a submission whose worker never reported it. It ends at the
// last heartbeat, because the campaign may have been left alone for hours since then.
func (l *Ledger) spentBeforeDeath(s store.Submission) int64 {
	start, err := time.Parse(time.RFC3339Nano, s.StartedAt)
	if err != nil {
		return 0
	}
	st, err := os.Stat(l.heartbeatPath())
	if err != nil {
		return 0
	}
	return max(0, st.ModTime().Sub(start).Milliseconds())
}

func logTail(attemptDir string) string {
	if attemptDir == "" {
		return ""
	}
	b, err := os.ReadFile(filepath.Join(attemptDir, "job.log"))
	if err != nil {
		return ""
	}
	const keep = 600
	return strings.TrimSpace(string(b[max(0, len(b)-keep):]))
}

func (l *Ledger) settlingPath(id string) string {
	return filepath.Join(l.Dir, "settling", id)
}

func (l *Ledger) markSettling(id, jobID string) (func(), error) {
	p := l.settlingPath(id)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return nil, err
	}
	if err := proc.WriteFileAtomic(p, []byte(jobID), 0o644); err != nil {
		return nil, err
	}
	return func() { _ = os.Remove(p) }, nil
}

func (l *Ledger) isSettling(id string) bool {
	p := l.settlingPath(id)
	b, err := os.ReadFile(p)
	if err != nil {
		return false
	}
	jobID := strings.TrimSpace(string(b))
	if q, qerr := l.queue(); qerr == nil {
		if st, serr := q.Status(); serr == nil {
			if !slices.ContainsFunc(st.Jobs, func(j queue.Job) bool { return j.ID == jobID && j.State == queue.StateRunning }) {
				_ = os.Remove(p)
				return false
			}
		}
	}
	return true
}

// A wait reads the submission often, which costs one indexed query. It pumps rarely while the submission runs:
// a pump takes two locks and starts a ps, on the machine that is taking the measurement.
const (
	waitPollMin     = 5 * time.Millisecond
	waitPollMax     = 50 * time.Millisecond
	waitPumpRunning = 500 * time.Millisecond
)

// Wait returns the submission once it is terminal (and its post-acceptance hooks settled) or wait has passed.
func (l *Ledger) Wait(ctx context.Context, id string, wait time.Duration) (store.Submission, error) {
	began := time.Now()
	deadline := began.Add(wait)
	var pumped time.Time
	pumpEvery := time.Duration(0)
	for {
		if time.Since(pumped) >= pumpEvery {
			if err := l.Pump(ctx); err != nil {
				return store.Submission{}, err
			}
			pumped = time.Now()
		}
		s, err := l.DB.GetSubmission(ctx, id)
		if err != nil {
			return s, err
		}
		if s.CampaignID != l.ID {
			return store.Submission{}, fmt.Errorf("submission %q belongs to another campaign", id)
		}
		if (s.Terminal() && !l.isSettling(id)) || !time.Now().Before(deadline) {
			return s, nil
		}
		pumpEvery = waitPollMax // a queued submission may need a worker
		if s.State == store.SubmissionRunning {
			pumpEvery = waitPumpRunning
		}
		// A long evaluation does not need a fast answer: the pause grows to 1/50 of the time waited.
		pause := min(max(waitPollMin, time.Since(began)/50), waitPollMax, time.Until(deadline))
		select {
		case <-ctx.Done():
			return s, ctx.Err()
		case <-time.After(pause):
		}
	}
}

// Stop voids queued and currently running submissions (so user-initiated stops never charge infra GPU ms)
// and terminates active worker jobs.
func (l *Ledger) Stop(ctx context.Context, reason string) error {
	return l.stopSubmissions(ctx, reason, false)
}

// StopSearch voids queued and running non-confirmation search submissions while keeping any active
// PurposeConfirm re-test running so repeated campaign_finish(stop=true) calls join the in-flight re-test.
func (l *Ledger) StopSearch(ctx context.Context, reason string) error {
	return l.stopSubmissions(ctx, reason, true)
}

func (l *Ledger) stopSubmissions(ctx context.Context, reason string, preserveConfirm bool) error {
	if strings.TrimSpace(reason) == "" {
		reason = "stopped"
	}
	settleCtx := context.WithoutCancel(ctx)
	open, err := l.DB.ListSubmissions(settleCtx, l.ID, "")
	if err != nil {
		return err
	}
	keepWorker := false
	for _, s := range open {
		if s.State == store.SubmissionQueued || s.State == store.SubmissionRunning {
			if preserveConfirm && s.Purpose == store.PurposeConfirm {
				keepWorker = true
				continue
			}
			if _, err := l.DB.FinishSubmission(settleCtx, s.ID, store.SubmissionOutcome{State: store.SubmissionVoid, Reason: reason}); err != nil {
				return err
			}
		}
	}
	if keepWorker {
		return l.Pump(settleCtx)
	}
	q, err := l.queue()
	if err != nil {
		return err
	}
	st, err := q.Tick()
	if err != nil {
		return err
	}
	for _, j := range st.Jobs {
		if j.State == queue.StateRunning || j.State == queue.StateQueued {
			if err := q.Kill(j.ID); err != nil {
				return err
			}
		}
	}
	if _, cerr := l.DB.CloseStaleSchedulerJobs(settleCtx, l.ID, reason); cerr != nil {
		return cerr
	}
	return l.Pump(settleCtx)
}

// Evaluation is the outcome of one submission, together with what may only happen once it counts.
type Evaluation struct {
	store.SubmissionOutcome
	// OnAccepted runs after the ledger recorded the outcome as done. A refused result never gets there. It
	// gets a context of its own, because the one of the evaluation has ended with the time limit.
	OnAccepted func(ctx context.Context)
}

// EvalFunc evaluates one submission from the ledger's copy of its source. An error means the environment
// failed; everything the candidate did wrong belongs in the outcome.
type EvalFunc func(ctx context.Context, s store.Submission, sourcePath string) (Evaluation, error)

// RunWorker evaluates waiting submissions in order until none is left. It checks the seal before and after
// each evaluation, and stops an evaluation that outlives the campaign's time budgets.
func (l *Ledger) RunWorker(ctx context.Context, jobID string, eval EvalFunc) error {
	c, err := l.DB.GetCampaignContract(ctx, l.ID)
	if err != nil {
		return err
	}
	defer l.beat()()
	for ctx.Err() == nil {
		s, ok, err := l.DB.ClaimNextSubmission(ctx, l.ID, jobID)
		if err != nil || !ok {
			return err
		}
		out, err := l.evalOne(ctx, c, s, eval)
		if err != nil {
			return err
		}
		var clearSettling func()
		if out.State == store.SubmissionDone && out.OnAccepted != nil {
			var serr error
			clearSettling, serr = l.markSettling(s.ID, jobID)
			if serr != nil {
				return fmt.Errorf("mark settling %s: %w", s.ID, serr)
			}
		}
		settleCtx, cancelSettle := context.WithTimeout(context.WithoutCancel(ctx), 15*time.Second)
		settled, err := l.DB.FinishSubmission(settleCtx, s.ID, out.SubmissionOutcome)
		if err != nil {
			cancelSettle()
			if clearSettling != nil {
				clearSettling()
			}
			return err
		}
		if settled && out.State == store.SubmissionDone && out.OnAccepted != nil {
			out.OnAccepted(settleCtx)
		}
		cancelSettle()
		if clearSettling != nil {
			clearSettling()
		}
	}
	return ctx.Err()
}

func (l *Ledger) evalOne(ctx context.Context, c store.CampaignContract, s store.Submission, eval EvalFunc) (Evaluation, error) {
	refuse := func(state, reason string, gpuMillis int64) (Evaluation, error) {
		return Evaluation{SubmissionOutcome: store.SubmissionOutcome{State: state, Reason: reason, GPUMillis: gpuMillis}}, nil
	}
	if err := l.VerifySealed(ctx, s); err != nil {
		return refuse(store.SubmissionVoid, err.Error(), 0)
	}
	limit, bounded, err := l.submissionTimeLeft(ctx, c, s)
	if err != nil {
		return Evaluation{}, err
	}
	var lockWaitMs atomic.Int64
	runCtx := proc.WithLockWaitTracker(ctx, &lockWaitMs)
	var budgetTimedOut atomic.Bool
	var stopWatchdog func()
	if bounded {
		var cancel context.CancelFunc
		runCtx, cancel = context.WithCancel(runCtx)
		watchCtx := runCtx
		watchDone := runCtx.Done()
		done := make(chan struct{})
		go func() {
			defer close(done)
			limitMs := limit.Milliseconds()
			startWatch := time.Now()
			startWatchUTC := time.Now().UTC()
			timer := time.NewTimer(limit)
			defer timer.Stop()
			for {
				select {
				case <-watchDone:
					return
				case <-timer.C:
					liveWait := proc.MergeTimeSpansMillis(proc.CurrentLockWaitSpans(watchCtx), startWatchUTC, time.Now().UTC())
					if liveWait == 0 {
						liveWait = proc.CurrentLockWaitMillis(watchCtx)
					}
					netMs := time.Since(startWatch).Milliseconds() - liveWait
					if netMs >= limitMs {
						budgetTimedOut.Store(true)
						cancel()
						return
					}
					rem := time.Duration(limitMs-netMs) * time.Millisecond
					if rem < time.Millisecond {
						rem = time.Millisecond
					}
					timer.Reset(rem)
				}
			}
		}()
		stopWatchdog = func() {
			cancel()
			<-done
		}
	}
	start := time.Now()
	startUTC := time.Now().UTC()
	out, evalErr := eval(runCtx, s, l.SourcePath(s.SourceSHA256, s.SourceExt))
	endUTC := time.Now().UTC()
	if stopWatchdog != nil {
		stopWatchdog()
	}
	spans := proc.CompletedLockWaitSpans(runCtx)
	waited := proc.MergeTimeSpansMillis(spans, startUTC, endUTC)
	if waited == 0 {
		waited = lockWaitMs.Load()
	}
	if len(spans) > 0 && l.DB != nil {
		if rerr := l.DB.RecordGPULockWaitSpans(context.WithoutCancel(ctx), l.ID, "sub-lock-"+s.ID, s.ID, spans); rerr != nil {
			return Evaluation{}, fmt.Errorf("record gpu lock wait spans: %w", rerr)
		}
	}
	out.GPULockWaitMillis += waited
	if !out.ZeroGPUT0 {
		if out.GPUMillis == 0 {
			out.GPUMillis = time.Since(start).Milliseconds()
		}
		if waited > 0 && out.GPUMillis > 0 {
			out.GPUMillis = max(int64(1), out.GPUMillis-waited)
		}
	}
	switch sealErr := l.VerifySealed(ctx, s); {
	case sealErr != nil:
		ev, _ := refuse(store.SubmissionVoid, sealErr.Error(), out.GPUMillis)
		ev.GPULockWaitMillis = out.GPULockWaitMillis
		return ev, nil
	case budgetTimedOut.Load() || errors.Is(runCtx.Err(), context.DeadlineExceeded):
		ev, _ := refuse(store.SubmissionVoid, "stopped: the campaign's time budget ran out during this evaluation", out.GPUMillis)
		ev.GPULockWaitMillis = out.GPULockWaitMillis
		return ev, nil
	case evalErr != nil:
		ev, _ := refuse(store.SubmissionInfra, evalErr.Error(), out.GPUMillis)
		ev.GPULockWaitMillis = out.GPULockWaitMillis
		return ev, nil
	case out.State == "":
		out.State = store.SubmissionDone
	}
	return out, nil
}

// TimeLeft is how long a submission of this purpose may run. Confirmation runs have no limit.
func (l *Ledger) TimeLeft(ctx context.Context, c store.CampaignContract, purpose string) (left time.Duration, bounded bool, err error) {
	if purpose == store.PurposeConfirm || c.MaxGPUMillis == nil && c.MaxWallMillis == nil {
		return 0, false, nil
	}
	u, err := l.DB.GetCampaignUsage(ctx, l.ID)
	if err != nil {
		return 0, false, err
	}
	ms := int64(1) << 53
	if c.MaxGPUMillis != nil {
		ms = min(ms, *c.MaxGPUMillis-u.GPUMillis)
	}
	if c.MaxWallMillis != nil {
		ms = min(ms, *c.MaxWallMillis-u.WallMillis)
	}
	// The cap keeps the conversion to nanoseconds from overflowing.
	return time.Duration(min(ms, int64(365*24*time.Hour/time.Millisecond))) * time.Millisecond, true, nil
}
