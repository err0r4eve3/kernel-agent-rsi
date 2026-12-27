package search

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

const (
	bucketShardsFilename = "bucket_shards.json"
	bucketShardsLockname = "bucket_shards.lock"
	autoSynthLockname    = "auto_synth.lock"
	maxAutoSynthWaitSec  = 45
)

var (
	bucketShardsMu sync.Mutex
	autoSynthMu    sync.Mutex
)

// BucketShard describes the physical shape-bucket ownership slice assigned to one parallel worker.
type BucketShard struct {
	WorkerID    string          `json:"worker_id"`
	Label       string          `json:"label"`
	Cases       []int           `json:"cases"`
	BaselineUs  map[int]float64 `json:"baseline_us,omitempty"`
	BestID      string          `json:"best_id,omitempty"`
	BestSHA     string          `json:"best_sha,omitempty"`
	BestGeomean float64         `json:"best_geomean,omitempty"`
	BestGainPct float64         `json:"best_gain_pct,omitempty"`
	BestCasesUs map[int]float64 `json:"best_cases_us,omitempty"`
}

// BucketShardManifest persists disjoint worker shape ownership and auto-synthesis deduplication state.
type BucketShardManifest struct {
	Schema            string        `json:"schema"`
	TotalWorkers      int           `json:"total_workers"`
	RequestedWorkers  int           `json:"requested_workers"`
	SingleChainCapped bool          `json:"single_chain_capped,omitempty"`
	Shards            []BucketShard `json:"shards"`
	LastAutoSynthKey  string        `json:"last_auto_synth_key,omitempty"`
	UpdatedAt         string        `json:"updated_at"`
}

// WorkerRouteStatePath returns a worker-isolated route_state file when workerID is set,
// preventing one worker's plateau_escape failures from cold-restarting a peer's hot session.
func WorkerRouteStatePath(campaignDir, workerID string) string {
	wid := strings.TrimSpace(workerID)
	if wid == "" || campaignDir == "" {
		return gateway.RouteStatePath(campaignDir)
	}
	return filepath.Join(campaignDir, fmt.Sprintf("route_state-w%s.json", campaignSlug(wid)))
}

func writeRouteStateFile(path string, st gateway.RouteState) error {
	if strings.TrimSpace(path) == "" {
		return nil
	}
	if st.Schema == "" {
		st.Schema = "karsi-route-state/v1"
	}
	if st.UpdatedAt == "" {
		st.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	b, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return err
	}
	tmpFile, err := os.CreateTemp(dir, ".route-state-*.tmp")
	if err != nil {
		return err
	}
	tmp := tmpFile.Name()
	if _, err := tmpFile.Write(append(b, '\n')); err != nil {
		_ = tmpFile.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := tmpFile.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	_ = os.Chmod(tmp, 0o644)
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
}

func workloadElementCount(wc adapter.WorkloadCase) int64 {
	var total int64
	for _, t := range wc.Tensors {
		if t.NumEl > 0 {
			total += t.NumEl
			continue
		}
		if len(t.Shape) == 0 {
			continue
		}
		prod := int64(1)
		for _, d := range t.Shape {
			if d > 0 {
				prod *= d
			}
		}
		total += prod
	}
	return total
}

func bucketLabel(idx, total int) string {
	switch {
	case total <= 1:
		return "all_shapes"
	case total == 2 && idx == 0:
		return "small/decode"
	case total == 2 && idx == 1:
		return "large/prefill"
	case total == 3 && idx == 0:
		return "small/decode"
	case total == 3 && idx == 1:
		return "medium"
	case total == 3 && idx == 2:
		return "large/prefill"
	default:
		return fmt.Sprintf("bucket-%d", idx+1)
	}
}

// BuildBucketShards partitions campaign cases into disjoint physical load buckets ordered by
// baseline latency (when available), else workload element count, else case ID.
// When len(cases) < totalWorkers, effective workers are capped to len(cases) so two workers
// never race on the exact same single shape chain.
func BuildBucketShards(cases []CampaignCase, workloads []adapter.WorkloadCase, requestedWorkers int) BucketShardManifest {
	req := max(1, requestedWorkers)
	effective := min(req, max(1, len(cases)))
	m := BucketShardManifest{
		Schema:            "karsi-bucket-shards/v1",
		TotalWorkers:      effective,
		RequestedWorkers:  req,
		SingleChainCapped: req > effective,
		UpdatedAt:         time.Now().UTC().Format(time.RFC3339),
	}
	if len(cases) == 0 {
		return m
	}

	wlByCase := make(map[int]int64, len(workloads))
	for _, wc := range workloads {
		if n := workloadElementCount(wc); n > 0 {
			wlByCase[wc.Case] = n
		}
	}
	hasBaseline := false
	hasWorkload := false
	for _, cc := range cases {
		if cc.BaselineUs > 0 {
			hasBaseline = true
		}
		if wlByCase[cc.Case] > 0 {
			hasWorkload = true
		}
	}

	ordered := slices.Clone(cases)
	slices.SortStableFunc(ordered, func(a, b CampaignCase) int {
		if hasBaseline {
			ab, bb := a.BaselineUs, b.BaselineUs
			if ab > 0 && bb > 0 && math.Abs(ab-bb) > 1e-6 {
				if ab < bb {
					return -1
				}
				return 1
			}
		}
		if hasWorkload {
			aw, bw := wlByCase[a.Case], wlByCase[b.Case]
			if aw > 0 && bw > 0 && aw != bw {
				if aw < bw {
					return -1
				}
				return 1
			}
		}
		return a.Case - b.Case
	})

	n := len(ordered)
	m.Shards = make([]BucketShard, 0, effective)
	for i := 0; i < effective; i++ {
		start := (i * n) / effective
		end := ((i + 1) * n) / effective
		if start >= n {
			break
		}
		if end <= start {
			end = min(n, start+1)
		}
		shardCases := make([]int, 0, end-start)
		baseMap := make(map[int]float64, end-start)
		for _, cc := range ordered[start:end] {
			shardCases = append(shardCases, cc.Case)
			if cc.BaselineUs > 0 {
				baseMap[cc.Case] = cc.BaselineUs
			}
		}
		if len(baseMap) == 0 {
			baseMap = nil
		}
		m.Shards = append(m.Shards, BucketShard{
			WorkerID:   fmt.Sprintf("%d", i+1),
			Label:      bucketLabel(i, effective),
			Cases:      shardCases,
			BaselineUs: baseMap,
		})
	}
	return m
}

func lockBucketShards(campaignDir string) func() {
	bucketShardsMu.Lock()
	if campaignDir == "" {
		return func() { bucketShardsMu.Unlock() }
	}
	_ = os.MkdirAll(campaignDir, 0o755)
	unlockFile, err := proc.LockFile(context.Background(), filepath.Join(campaignDir, bucketShardsLockname))
	if err != nil {
		return func() { bucketShardsMu.Unlock() }
	}
	return func() {
		unlockFile()
		bucketShardsMu.Unlock()
	}
}

func loadBucketShardsLocked(campaignDir string) (BucketShardManifest, bool) {
	if campaignDir == "" {
		return BucketShardManifest{}, false
	}
	b, err := os.ReadFile(filepath.Join(campaignDir, bucketShardsFilename))
	if err != nil || len(b) == 0 {
		return BucketShardManifest{}, false
	}
	var m BucketShardManifest
	if json.Unmarshal(b, &m) != nil || len(m.Shards) == 0 {
		return BucketShardManifest{}, false
	}
	return m, true
}

func saveBucketShardsLocked(campaignDir string, m BucketShardManifest) error {
	if campaignDir == "" {
		return nil
	}
	if m.Schema == "" {
		m.Schema = "karsi-bucket-shards/v1"
	}
	m.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	b, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	tmpFile, err := os.CreateTemp(campaignDir, ".bucket-shards-*.tmp")
	if err != nil {
		return err
	}
	tmp := tmpFile.Name()
	if _, err := tmpFile.Write(append(b, '\n')); err != nil {
		_ = tmpFile.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := tmpFile.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	_ = os.Chmod(tmp, 0o644)
	if err := os.Rename(tmp, filepath.Join(campaignDir, bucketShardsFilename)); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
}

// SaveBucketShards atomically persists the sharded worker ownership manifest under flock.
func SaveBucketShards(campaignDir string, m BucketShardManifest) error {
	unlock := lockBucketShards(campaignDir)
	defer unlock()
	// Preserve existing shard winners/LastAutoSynthKey if resuming the exact same shard topology.
	if prev, ok := loadBucketShardsLocked(campaignDir); ok && prev.TotalWorkers == m.TotalWorkers && len(prev.Shards) == len(m.Shards) {
		same := true
		for i := range prev.Shards {
			if prev.Shards[i].WorkerID != m.Shards[i].WorkerID || !slices.Equal(prev.Shards[i].Cases, m.Shards[i].Cases) {
				same = false
				break
			}
		}
		if same {
			for i := range m.Shards {
				if m.Shards[i].BestID == "" {
					m.Shards[i].BestID = prev.Shards[i].BestID
					m.Shards[i].BestSHA = prev.Shards[i].BestSHA
					m.Shards[i].BestGeomean = prev.Shards[i].BestGeomean
					m.Shards[i].BestGainPct = prev.Shards[i].BestGainPct
					m.Shards[i].BestCasesUs = prev.Shards[i].BestCasesUs
				}
			}
			if m.LastAutoSynthKey == "" {
				m.LastAutoSynthKey = prev.LastAutoSynthKey
			}
		}
	}
	return saveBucketShardsLocked(campaignDir, m)
}

// LoadBucketShards reads bucket_shards.json from campaignDir if present.
func LoadBucketShards(campaignDir string) (BucketShardManifest, bool) {
	unlock := lockBucketShards(campaignDir)
	defer unlock()
	return loadBucketShardsLocked(campaignDir)
}

// ShardForWorker returns the physical bucket shard assigned to workerID.
func ShardForWorker(campaignDir, workerID string) (BucketShard, BucketShardManifest, bool) {
	wid := strings.TrimSpace(workerID)
	if wid == "" || campaignDir == "" {
		return BucketShard{}, BucketShardManifest{}, false
	}
	m, ok := LoadBucketShards(campaignDir)
	if !ok {
		return BucketShard{}, BucketShardManifest{}, false
	}
	for _, sh := range m.Shards {
		if sh.WorkerID == wid {
			return sh, m, true
		}
	}
	return BucketShard{}, m, false
}

// ScopeShardedQuickCases physically enforces sharded bucket ownership on purpose="quick":
// omitting cases auto-scopes to the worker's owned shard; requesting exclusively peer cases fails
// closed at 0 quota so parallel workers cannot race on the same shape chain.
func ScopeShardedQuickCases(shard BucketShard, m BucketShardManifest, purpose string, reqCases []int) ([]int, error) {
	if m.TotalWorkers <= 1 || purpose != campaign.PurposeQuick || len(shard.Cases) == 0 {
		return reqCases, nil
	}
	if len(reqCases) == 0 {
		return slices.Clone(shard.Cases), nil
	}
	for _, cid := range reqCases {
		if slices.Contains(shard.Cases, cid) {
			return reqCases, nil
		}
	}
	var peerCases []int
	for _, sh := range m.Shards {
		if sh.WorkerID != shard.WorkerID {
			peerCases = append(peerCases, sh.Cases...)
		}
	}
	return nil, fmt.Errorf(
		"bucket ownership violation: worker %s (%s) owns cases %v, peer owns %v; omit cases to auto-scope quick screening to your shard or include at least one owned case",
		shard.WorkerID, shard.Label, shard.Cases, peerCases,
	)
}

func shardGeomean(shardCases []int, baseMap, candMap map[int]float64) (float64, bool) {
	if len(shardCases) == 0 {
		return 0, false
	}
	var logSum float64
	for _, cid := range shardCases {
		ru, cu := baseMap[cid], candMap[cid]
		if ru <= 0 || cu <= 0 {
			return 0, false
		}
		logSum += math.Log(ru / cu)
	}
	return math.Exp(logSum / float64(len(shardCases))), true
}

func recordShardBestAndCheckSynthReady(
	campaignDir, workerID string,
	sub store.Submission,
	cases []int,
	rootBase map[int]float64,
	headroomFloor float64,
) (ownedShard *BucketShard, updated bool, synthReady bool, synthKey string) {
	wid := strings.TrimSpace(workerID)
	if wid == "" || campaignDir == "" {
		return nil, false, false, ""
	}
	unlock := lockBucketShards(campaignDir)
	defer unlock()
	m, ok := loadBucketShardsLocked(campaignDir)
	if !ok || m.TotalWorkers <= 1 {
		return nil, false, false, ""
	}
	idx := -1
	for i := range m.Shards {
		if m.Shards[i].WorkerID == wid {
			idx = i
			break
		}
	}
	if idx < 0 {
		return nil, false, false, ""
	}

	dirty := false
	if sub.Terminal() && sub.State == store.SubmissionDone && !sub.ZeroGPUT0 &&
		sub.Purpose == campaign.PurposeScore && sub.Family != "bucket_router_synthesis" &&
		submissionPassedCorrectness(sub) {
		candLats := extractSubmissionCaseLatencies(sub.ResultJSON, cases)
		baseMap := rootBase
		if len(baseMap) < len(cases) {
			baseMap = extractScoreBaselineUs(sub.ResultJSON, cases)
		}
		if len(baseMap) < len(cases) && len(m.Shards[idx].BaselineUs) > 0 {
			baseMap = m.Shards[idx].BaselineUs
		}
		if len(candLats) == len(cases) {
			if sGeo, gOK := shardGeomean(m.Shards[idx].Cases, baseMap, candLats); gOK {
				prevBest := m.Shards[idx].BestGeomean
				if prevBest == 0 {
					prevBest = 1.0
				}
				if sGeo > prevBest+0.005 || (m.Shards[idx].BestID == "" && sGeo >= 1.005) {
					m.Shards[idx].BestID = sub.ID
					m.Shards[idx].BestSHA = sub.SourceSHA256
					m.Shards[idx].BestGeomean = round3(sGeo)
					m.Shards[idx].BestGainPct = round3(memory.ReductionPctFromSpeedup(sGeo))
					m.Shards[idx].BestCasesUs = copyCaseLatencies(candLats, cases)
					dirty = true
					updated = true
				}
			}
		}
	}
	if dirty {
		_ = saveBucketShardsLocked(campaignDir, m)
	}
	cp := m.Shards[idx]
	ownedShard = &cp

	// Check complementary shard readiness across >=2 distinct workers/SHAs.
	if len(cases) < 2 {
		return ownedShard, updated, false, ""
	}
	type winnerRef struct {
		workerID string
		sha      string
		lats     map[int]float64
	}
	var winners []winnerRef
	uniqueSHAs := make(map[string]bool)
	for _, sh := range m.Shards {
		if sh.BestSHA != "" && len(sh.BestCasesUs) == len(cases) {
			winners = append(winners, winnerRef{workerID: sh.WorkerID, sha: sh.BestSHA, lats: sh.BestCasesUs})
			uniqueSHAs[sh.BestSHA] = true
		}
	}
	if len(winners) < 2 || len(uniqueSHAs) < 2 {
		return ownedShard, updated, false, ""
	}
	baseMap := rootBase
	if len(baseMap) < len(cases) {
		merged := make(map[int]float64, len(cases))
		for _, sh := range m.Shards {
			for k, v := range sh.BaselineUs {
				if v > 0 {
					merged[k] = v
				}
			}
		}
		if len(merged) == len(cases) {
			baseMap = merged
		}
	}
	if len(baseMap) < len(cases) {
		return ownedShard, updated, false, ""
	}
	bestSingle := 1.0
	for _, w := range winners {
		if g, ok := shardGeomean(cases, baseMap, w.lats); ok && g > bestSingle {
			bestSingle = g
		}
	}
	oracleLats := make(map[int]float64, len(cases))
	for _, cid := range cases {
		bestU := baseMap[cid]
		for _, w := range winners {
			if u := w.lats[cid]; u > 0 && u < bestU {
				bestU = u
			}
		}
		oracleLats[cid] = bestU
	}
	oracleGeo, ok := shardGeomean(cases, baseMap, oracleLats)
	if !ok {
		return ownedShard, updated, false, ""
	}
	if headroomFloor <= 0 {
		headroomFloor = 1.5
	}
	if oracleGeo <= bestSingle*(1.0+headroomFloor/100.0) {
		return ownedShard, updated, false, ""
	}
	parts := make([]string, 0, len(winners))
	for _, w := range winners {
		short := w.sha
		if len(short) > 12 {
			short = short[:12]
		}
		parts = append(parts, w.workerID+":"+short)
	}
	sort.Strings(parts)
	synthKey = strings.Join(parts, "+")
	if synthKey == m.LastAutoSynthKey {
		return ownedShard, updated, false, ""
	}
	return ownedShard, updated, true, synthKey
}

func extractScoreBaselineUs(resultJSON string, cases []int) map[int]float64 {
	var doc struct {
		Cases []struct {
			Case       int     `json:"case"`
			BaselineUs float64 `json:"baseline_us"`
		} `json:"cases"`
	}
	if json.Unmarshal([]byte(resultJSON), &doc) != nil || len(doc.Cases) < len(cases) {
		return nil
	}
	m := make(map[int]float64, len(doc.Cases))
	for _, row := range doc.Cases {
		if row.BaselineUs > 0 {
			m[row.Case] = row.BaselineUs
		}
	}
	if !hasCompleteLatencies(m, cases) {
		return nil
	}
	return copyCaseLatencies(m, cases)
}

func claimAutoSynth(campaignDir, synthKey string) (release func(), claimed bool) {
	if !autoSynthMu.TryLock() {
		return nil, false
	}
	lockPath := filepath.Join(campaignDir, autoSynthLockname)
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		autoSynthMu.Unlock()
		return nil, false
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		_ = f.Close()
		autoSynthMu.Unlock()
		return nil, false
	}
	unlock := lockBucketShards(campaignDir)
	m, ok := loadBucketShardsLocked(campaignDir)
	if !ok || m.LastAutoSynthKey == synthKey {
		unlock()
		_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
		_ = f.Close()
		autoSynthMu.Unlock()
		return nil, false
	}
	m.LastAutoSynthKey = synthKey
	_ = saveBucketShardsLocked(campaignDir, m)
	unlock()
	return func() {
		_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
		_ = f.Close()
		autoSynthMu.Unlock()
	}, true
}

func (s *CampaignService) tryAutoSynthesizeShardedTeam(ctx context.Context, o *openCampaign, sub store.Submission, out *SubmissionReply) {
	if out == nil || s.WorkerID == "" || sub.Family == "bucket_router_synthesis" {
		return
	}
	cases := o.spec.Optimize.Cases
	var rootBase map[int]float64
	if subs, err := o.DB.ListSubmissions(ctx, o.ID, store.SubmissionDone); err == nil {
		rootBase = extractRootBaseFromSubmissions(subs, cases)
	}
	pol := s.activeHintPolicy()
	owned, shardUpdated, ready, synthKey := recordShardBestAndCheckSynthReady(o.Dir, s.WorkerID, sub, cases, rootBase, pol.SynthHeadroomPct)
	if owned != nil {
		if out.NextState == nil {
			out.NextState = &SubmissionNextState{ParentID: nonEmpty(sub.ParentID, "root")}
		}
		out.NextState.OwnedBucketCases = slices.Clone(owned.Cases)
		out.NextState.OwnedBucketLabel = owned.Label
		out.NextState.OwnedBucketBestID = owned.BestID
		out.NextState.OwnedBucketGainPct = owned.BestGainPct
	}
	if shardUpdated && owned != nil && len(owned.Cases) > 0 && out.NextState != nil {
		if !slices.Contains(out.NextState.ComplementaryWinCases, owned.Cases[0]) && owned.BestID == sub.ID {
			out.NextState.ComplementaryWinCases = slices.Clone(owned.Cases)
		}
	}
	if !ready || !isSynthesizableExt(filepath.Ext(o.baseline)) || ctx.Err() != nil {
		return
	}
	release, claimed := claimAutoSynth(o.Dir, synthKey)
	if !claimed {
		return
	}
	defer release()

	ws := min(maxAutoSynthWaitSec, max(15, int(s.wait(nil)/time.Second)))
	raw, err := s.sweepWithOpts(ctx, tools.CampaignSweepArgs{
		Campaign:    o.ID,
		Mode:        "synthesize",
		WaitSeconds: &ws,
		Promote:     true,
	}, sweepAutoBucket)
	if err != nil {
		return
	}
	rep, ok := raw.(CampaignSweepReply)
	if !ok || !rep.Synthesized || rep.PromotedSubmission == nil {
		return
	}
	if out.NextState == nil {
		out.NextState = &SubmissionNextState{ParentID: nonEmpty(sub.ParentID, "root")}
	}
	out.NextState.AutoSynthesizedID = rep.PromotedSubmission.ID
	synthNote := fmt.Sprintf(
		"[TeamAutoSynth] Merged complementary shard winners into %s (%.3fx geomean, variants=%v); keep optimizing your owned shard %v.",
		rep.PromotedSubmission.ID, rep.GeomeanSpeedup, rep.SelectedVariants, owned.Cases,
	)
	out.hints = tools.ClampHints(append([]string{synthNote}, out.hints...))
}

func shardByWorker(m BucketShardManifest, workerID string) (*BucketShard, bool) {
	wid := strings.TrimSpace(workerID)
	if wid == "" {
		return nil, false
	}
	for i := range m.Shards {
		if m.Shards[i].WorkerID == wid {
			return &m.Shards[i], true
		}
	}
	return nil, false
}

// teamBestMessage formats a shard-aware TeamBest broadcast so parallel workers on disjoint shape
// buckets never overwrite their specialized shard parent with a peer's complementary kernel.
func teamBestMessage(campaignDir, senderWorkerID, bestID string, bestGain float64, family string) string {
	if senderWorkerID != "" {
		if m, ok := LoadBucketShards(campaignDir); ok && m.TotalWorkers > 1 {
			if sh, ok := shardByWorker(m, senderWorkerID); ok {
				return fmt.Sprintf(
					"[TeamBest] Peer(w%s, %s=%v) promoted %s (+%.1f%% global, family=%s). Keep optimizing your own shard; complementary winners auto-synthesize.",
					senderWorkerID, sh.Label, sh.Cases, bestID, bestGain, nonEmpty(family, "general"),
				)
			}
		}
	}
	return fmt.Sprintf(
		"[TeamBest] Peer promoted %s (+%.1f%% vs baseline, family=%s). Sync via campaign_restore_parent(path=<file>, parent=%q) or target complementary buckets.",
		bestID, bestGain, nonEmpty(family, "general"), bestID,
	)
}
