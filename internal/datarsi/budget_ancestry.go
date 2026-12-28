package datarsi

import (
	"bufio"
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// AncestryReuseStats quantifies greedy best-parent vs older-archive-parent improvements (arXiv:2612.36303 §4.5).
type AncestryReuseStats struct {
	ImprovingSubmissions     int     `json:"improving_submissions"`
	GreedyBestParents        int     `json:"greedy_best_parents"`
	OlderArchiveParents      int     `json:"older_archive_parents"`
	OlderParentSharePct      float64 `json:"older_parent_share_pct"`
	LargeImprovements        int     `json:"large_improvements"`
	LargeOlderArchiveParents int     `json:"large_older_archive_parents"`
	LargeOlderSharePct       float64 `json:"large_older_share_pct"`
}

// SessionTokenLedger aggregates billed-equivalent token usage from sessions/sessions.jsonl and session logs.
type SessionTokenLedger struct {
	Sessions                   int     `json:"sessions"`
	APICalls                   int     `json:"api_calls"`
	UncachedInputTokens        int     `json:"uncached_input_tokens"`
	CacheCreationTokens        int     `json:"cache_creation_tokens"`
	CacheReadTokens            int     `json:"cache_read_tokens"`
	OutputTokens               int     `json:"output_tokens"`
	BilledEquivalentTokens     float64 `json:"billed_equivalent_tokens"`
	BilledTokensPerValidSubmit float64 `json:"billed_tokens_per_valid_submit"`
}

// BudgetPoint represents one evaluated candidate along a run's candidate, token, and GPU budget frontier.
type BudgetPoint struct {
	CandidateIndex         int     `json:"candidate_index"`
	CumulativeBilledTokens float64 `json:"cumulative_billed_tokens"`
	CumulativeGPUSeconds   float64 `json:"cumulative_gpu_seconds,omitempty"`
	Score                  float64 `json:"score"`
}

// ArmBudgetCurve groups the evaluated trajectory points for one harness/model arm.
type ArmBudgetCurve struct {
	Arm    string        `json:"arm"`
	Points []BudgetPoint `json:"points"`
}

// DualBudgetComparison compares harness rankings under matched candidate count K, billed tokens B, and GPU time T.
type DualBudgetComparison struct {
	CommonCandidateCap    int                `json:"common_candidate_cap"`
	TokenBudget           float64            `json:"token_budget"`
	GPUBudgetSeconds      float64            `json:"gpu_budget_seconds,omitempty"`
	ScoreAtCandidates     map[string]float64 `json:"score_at_candidates"`
	ScoreAtTokenBudget    map[string]float64 `json:"score_at_token_budget"`
	ScoreAtGPUBudget      map[string]float64 `json:"score_at_gpu_budget,omitempty"`
	LateThirdGainSharePct map[string]float64 `json:"late_third_gain_share_pct,omitempty"`
	RankByCandidates      []string           `json:"rank_by_candidates"`
	RankByTokenBudget     []string           `json:"rank_by_token_budget"`
	RankByGPUBudget       []string           `json:"rank_by_gpu_budget,omitempty"`
	LeaderFlipped         bool               `json:"leader_flipped"`
	FlippedPairs          int                `json:"flipped_pairs"`
	CandVsGPUFlippedPairs int                `json:"cand_vs_gpu_flipped_pairs,omitempty"`
	TotalPairs            int                `json:"total_pairs"`
}

type improveEvent struct {
	delta       float64
	olderParent bool
}

func computeAncestryReuse(subs []store.Submission, parsed []rawTrajectoryResult) AncestryReuseStats {
	var st AncestryReuseStats
	bestSpeedup := 1.0
	bestSubID := "root"
	var events []improveEvent
	totalGain := 0.0

	for i, s := range subs {
		if s.State != store.SubmissionDone || (s.Purpose != "score" && s.Purpose != "quick") {
			continue
		}
		r := parsed[i]
		ok := r.Accepted || r.Verdict == "GAIN" || r.Verdict == "PASS_FASTER"
		if !ok {
			continue
		}
		spd := quickCandidateSpeedup(r)
		if spd <= bestSpeedup+1e-6 {
			continue
		}
		parent := strings.TrimSpace(s.ParentID)
		isGreedy := parent == "" || parent == bestSubID || (bestSubID == "root" && parent == "root")
		delta := spd - bestSpeedup
		events = append(events, improveEvent{delta: delta, olderParent: !isGreedy})
		totalGain += delta
		st.ImprovingSubmissions++
		if isGreedy {
			st.GreedyBestParents++
		} else {
			st.OlderArchiveParents++
		}
		bestSpeedup = spd
		bestSubID = s.ID
	}

	if st.ImprovingSubmissions > 0 {
		st.OlderParentSharePct = roundAudit(100.0 * float64(st.OlderArchiveParents) / float64(st.ImprovingSubmissions))
	}
	for _, ev := range events {
		if totalGain > 0 && ev.delta >= 0.10*totalGain {
			st.LargeImprovements++
			if ev.olderParent {
				st.LargeOlderArchiveParents++
			}
		}
	}
	if st.LargeImprovements > 0 {
		st.LargeOlderSharePct = roundAudit(100.0 * float64(st.LargeOlderArchiveParents) / float64(st.LargeImprovements))
	}
	return st
}

// BilledEquivalentTokens computes API-cost-aligned token units:
// uncached + 1.25*cacheCreate + 0.10*cacheRead + 3.0*output.
func BilledEquivalentTokens(uncached, cacheCreate, cacheRead, output int) float64 {
	return float64(uncached) + 1.25*float64(cacheCreate) + 0.10*float64(cacheRead) + 3.0*float64(output)
}

type rawUsage struct {
	InputTokens         int `json:"input_tokens"`
	PromptTokens        int `json:"prompt_tokens"`
	CacheCreationTokens int `json:"cache_creation_input_tokens"`
	CacheReadTokens     int `json:"cache_read_input_tokens"`
	CachedInputTokens   int `json:"cached_input_tokens"`
	CachedTokens        int `json:"cached_tokens"`
	OutputTokens        int `json:"output_tokens"`
	CompletionTokens    int `json:"completion_tokens"`
	PromptDetails       struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
}

func (u rawUsage) hasAny() bool {
	return u.InputTokens > 0 || u.PromptTokens > 0 || u.CacheCreationTokens > 0 ||
		u.CacheReadTokens > 0 || u.CachedInputTokens > 0 || u.CachedTokens > 0 ||
		u.OutputTokens > 0 || u.CompletionTokens > 0 || u.PromptDetails.CachedTokens > 0
}

func (u rawUsage) addInto(dst *SessionTokenLedger) {
	in := u.InputTokens
	if in == 0 {
		in = u.PromptTokens
	}
	cacheRead := u.CacheReadTokens
	if cacheRead == 0 {
		cacheRead = max(u.CachedInputTokens, max(u.CachedTokens, u.PromptDetails.CachedTokens))
	}
	// Codex turn.completed embeds cached_input_tokens inside input_tokens;
	// OpenAI-style prompt_tokens includes cached_tokens; Claude input_tokens is already uncached.
	uncached := in
	if u.CachedInputTokens > 0 && u.InputTokens >= u.CachedInputTokens {
		uncached = u.InputTokens - u.CachedInputTokens
	} else if u.InputTokens == 0 && u.PromptTokens > 0 && cacheRead > 0 && u.PromptTokens >= cacheRead {
		uncached = u.PromptTokens - cacheRead
	}
	out := u.OutputTokens
	if out == 0 {
		out = u.CompletionTokens
	}
	dst.UncachedInputTokens += uncached
	dst.CacheCreationTokens += u.CacheCreationTokens
	dst.CacheReadTokens += cacheRead
	dst.OutputTokens += out
}

// ParseUsageJSON parses a single JSON usage object (Claude, Codex, or OpenAI format) into a SessionTokenLedger.
func ParseUsageJSON(raw json.RawMessage) SessionTokenLedger {
	var out SessionTokenLedger
	if len(raw) == 0 {
		return out
	}
	var u rawUsage
	if json.Unmarshal(raw, &u) == nil && u.hasAny() {
		u.addInto(&out)
		out.APICalls = 1
	}
	return out
}

// ParseSessionLogUsage parses all JSONL events in a Claude Code or Codex session log into a SessionTokenLedger.
func ParseSessionLogUsage(path string) (SessionTokenLedger, bool) {
	var out SessionTokenLedger
	ok := parseSessionLogUsage(path, false, &out)
	return out, ok
}

// ParseLatestTurnUsage parses the latest single-turn prompt/output usage in a Claude Code or Codex
// session log using the exact same normalization rules as ParseSessionLogUsage. When only a cumulative
// Claude `result` summary exists with num_turns > 1, token totals are divided by num_turns so economic
// context-window rollover never misreads cumulative multi-turn cache reads as a single turn's replay size.
func ParseLatestTurnUsage(path string) (SessionTokenLedger, bool) {
	var out SessionTokenLedger
	ok := parseSessionLogUsage(path, true, &out)
	return out, ok
}

func parseSessionLogUsage(path string, latestOnly bool, dst *SessionTokenLedger) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	var resultLedger SessionTokenLedger
	resultTurns := 0
	foundAssistant := false
	foundResult := false
	for sc.Scan() {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 || line[0] != '{' {
			continue
		}
		var ev struct {
			Type     string   `json:"type"`
			NumTurns int      `json:"num_turns"`
			Usage    rawUsage `json:"usage"`
			Message  struct {
				Usage rawUsage `json:"usage"`
			} `json:"message"`
		}
		if json.Unmarshal(line, &ev) != nil {
			continue
		}
		if ev.Type == "assistant" && ev.Message.Usage.hasAny() {
			if latestOnly {
				*dst = SessionTokenLedger{APICalls: 1}
				ev.Message.Usage.addInto(dst)
			} else {
				ev.Message.Usage.addInto(dst)
				dst.APICalls++
			}
			foundAssistant = true
		} else if ev.Type == "result" && ev.Usage.hasAny() {
			if latestOnly {
				resultLedger = SessionTokenLedger{APICalls: 1}
				resultTurns = max(1, ev.NumTurns)
				ev.Usage.addInto(&resultLedger)
			} else {
				ev.Usage.addInto(&resultLedger)
				resultLedger.APICalls++
			}
			foundResult = true
		} else if ev.Usage.hasAny() {
			if latestOnly {
				*dst = SessionTokenLedger{APICalls: 1}
				ev.Usage.addInto(dst)
			} else {
				ev.Usage.addInto(dst)
				dst.APICalls++
			}
			foundAssistant = true
		}
	}
	if !foundAssistant && foundResult {
		div := 1
		if latestOnly && resultTurns > 1 {
			div = resultTurns
		}
		dst.UncachedInputTokens += resultLedger.UncachedInputTokens / div
		dst.CacheCreationTokens += resultLedger.CacheCreationTokens / div
		dst.CacheReadTokens += resultLedger.CacheReadTokens / div
		dst.OutputTokens += resultLedger.OutputTokens / div
		dst.APICalls += resultLedger.APICalls
		return true
	}
	return foundAssistant
}

// LoadSessionTokenLedger aggregates billed-equivalent token usage from sessions/sessions.jsonl
// and orphan session .log files inside campaignDir.
func LoadSessionTokenLedger(campaignDir string, validSubs int) *SessionTokenLedger {
	return computeSessionTokenLedger(campaignDir, validSubs)
}

// UsageSourceGateway marks session usage that the campaign gateway counted from the model replies.
const UsageSourceGateway = "gateway"

// SessionRecord is the token accounting part of one line of sessions/sessions.jsonl.
type SessionRecord struct {
	Submissions         int             `json:"submissions"`
	Log                 string          `json:"log"`
	Usage               json.RawMessage `json:"usage"`
	UsageSource         string          `json:"usage_source"`
	Requests            int             `json:"requests"`             // model requests with known usage
	UnmeteredRequests   int             `json:"unmetered_requests"`   // complete replies without usage
	InterruptedRequests int             `json:"interrupted_requests"` // replies cut off before their usage
	Orphan              bool            `json:"-"`                    // a log that no journal line names
}

// ReadSessionRecords returns the last journal line of every session in sessDir, then the logs that a
// killed launcher left without a line. Log paths point into sessDir when the campaign was moved.
func ReadSessionRecords(sessDir string) []SessionRecord {
	var out []SessionRecord
	index := make(map[string]int)
	if raw, err := os.ReadFile(filepath.Join(sessDir, "sessions.jsonl")); err == nil {
		for _, line := range bytes.Split(raw, []byte("\n")) {
			var rec SessionRecord
			if len(bytes.TrimSpace(line)) == 0 || json.Unmarshal(line, &rec) != nil {
				continue
			}
			if rec.Log == "" {
				out = append(out, rec)
				continue
			}
			base := filepath.Base(rec.Log)
			if _, err := os.Stat(rec.Log); err != nil || !filepath.IsAbs(rec.Log) {
				rec.Log = filepath.Join(sessDir, base)
			}
			if i, ok := index[base]; ok {
				out[i] = rec
				continue
			}
			index[base] = len(out)
			out = append(out, rec)
		}
	}
	entries, _ := os.ReadDir(sessDir)
	for _, ent := range entries {
		if _, ok := index[ent.Name()]; !ok && !ent.IsDir() && strings.HasSuffix(ent.Name(), ".log") {
			out = append(out, SessionRecord{Log: filepath.Join(sessDir, ent.Name()), Orphan: true})
		}
	}
	return out
}

// Tokens returns the usage of the session. The launcher names the gateway as the source when its count
// is the better one; otherwise the agent's own log comes before the journal line.
func (r SessionRecord) Tokens() SessionTokenLedger {
	led := ParseUsageJSON(r.Usage)
	if r.UsageSource == UsageSourceGateway && led.APICalls > 0 {
		led.APICalls = max(1, r.Requests)
		return led
	}
	if fromLog, ok := ParseSessionLogUsage(r.Log); ok {
		return fromLog
	}
	return led
}

func computeSessionTokenLedger(campaignDir string, validSubs int) *SessionTokenLedger {
	if campaignDir == "" {
		return nil
	}
	ledger := &SessionTokenLedger{}
	for _, rec := range ReadSessionRecords(filepath.Join(campaignDir, "sessions")) {
		led := rec.Tokens()
		if rec.Orphan && led.APICalls == 0 {
			continue
		}
		ledger.Sessions++
		ledger.APICalls += led.APICalls
		ledger.UncachedInputTokens += led.UncachedInputTokens
		ledger.CacheCreationTokens += led.CacheCreationTokens
		ledger.CacheReadTokens += led.CacheReadTokens
		ledger.OutputTokens += led.OutputTokens
	}
	total := ledger.UncachedInputTokens + ledger.CacheCreationTokens + ledger.CacheReadTokens + ledger.OutputTokens
	if total == 0 {
		return nil
	}
	ledger.BilledEquivalentTokens = roundAudit(BilledEquivalentTokens(
		ledger.UncachedInputTokens, ledger.CacheCreationTokens, ledger.CacheReadTokens, ledger.OutputTokens,
	))
	if validSubs > 0 {
		ledger.BilledTokensPerValidSubmit = roundAudit(ledger.BilledEquivalentTokens / float64(validSubs))
	}
	return ledger
}

// CompareDualBudgetArms ranks arms under matched candidate count K, billed tokens B, and GPU seconds T.
func CompareDualBudgetArms(arms []ArmBudgetCurve, candCap int, tokenBudget float64) DualBudgetComparison {
	res := DualBudgetComparison{
		ScoreAtCandidates:     make(map[string]float64, len(arms)),
		ScoreAtTokenBudget:    make(map[string]float64, len(arms)),
		ScoreAtGPUBudget:      make(map[string]float64, len(arms)),
		LateThirdGainSharePct: make(map[string]float64, len(arms)),
	}
	if len(arms) == 0 {
		return res
	}
	if tokenBudget <= 0 {
		for _, a := range arms {
			for _, p := range a.Points {
				if p.CumulativeBilledTokens > tokenBudget {
					tokenBudget = p.CumulativeBilledTokens
				}
			}
		}
	}
	gpuBudget := math.MaxFloat64
	for _, a := range arms {
		maxG := 0.0
		for _, p := range a.Points {
			if p.CumulativeGPUSeconds > maxG {
				maxG = p.CumulativeGPUSeconds
			}
		}
		if maxG > 0 && maxG < gpuBudget {
			gpuBudget = maxG
		}
	}
	if gpuBudget == math.MaxFloat64 {
		gpuBudget = 0
	}
	if candCap <= 0 {
		minCount := 0
		for _, a := range arms {
			n := 0
			for _, p := range a.Points {
				if tokenBudget <= 0 || p.CumulativeBilledTokens <= tokenBudget+1e-9 {
					n++
				}
			}
			if minCount == 0 || (n > 0 && n < minCount) {
				minCount = n
			}
		}
		candCap = minCount
	}
	res.CommonCandidateCap = candCap
	res.TokenBudget = roundAudit(tokenBudget)
	res.GPUBudgetSeconds = roundAudit(gpuBudget)

	names := make([]string, 0, len(arms))
	for _, a := range arms {
		names = append(names, a.Arm)
		bestCand, bestTok, bestGPU := 0.0, 0.0, 0.0
		for _, p := range a.Points {
			if p.CandidateIndex <= candCap && p.Score > bestCand {
				bestCand = p.Score
			}
			if (tokenBudget <= 0 || p.CumulativeBilledTokens <= tokenBudget+1e-9) && p.Score > bestTok {
				bestTok = p.Score
			}
			if (gpuBudget <= 0 || p.CumulativeGPUSeconds <= gpuBudget+1e-9) && p.Score > bestGPU {
				bestGPU = p.Score
			}
		}
		res.ScoreAtCandidates[a.Arm] = bestCand
		res.ScoreAtTokenBudget[a.Arm] = bestTok
		res.ScoreAtGPUBudget[a.Arm] = bestGPU
		res.LateThirdGainSharePct[a.Arm] = roundAudit(computeLateThirdGainPct(a.Points))
	}

	res.RankByCandidates = sortArmsDesc(names, res.ScoreAtCandidates)
	res.RankByTokenBudget = sortArmsDesc(names, res.ScoreAtTokenBudget)
	res.RankByGPUBudget = sortArmsDesc(names, res.ScoreAtGPUBudget)

	topCand := topArmSet(names, res.ScoreAtCandidates)
	topTok := topArmSet(names, res.ScoreAtTokenBudget)
	res.LeaderFlipped = !equalStringSets(topCand, topTok)

	for i := 0; i < len(names); i++ {
		for j := i + 1; j < len(names); j++ {
			a, b := names[i], names[j]
			res.TotalPairs++
			dc := res.ScoreAtCandidates[a] - res.ScoreAtCandidates[b]
			dt := res.ScoreAtTokenBudget[a] - res.ScoreAtTokenBudget[b]
			if (dc > 1e-6 && dt < -1e-6) || (dc < -1e-6 && dt > 1e-6) {
				res.FlippedPairs++
			}
			dg := res.ScoreAtGPUBudget[a] - res.ScoreAtGPUBudget[b]
			if (dc > 1e-6 && dg < -1e-6) || (dc < -1e-6 && dg > 1e-6) {
				res.CandVsGPUFlippedPairs++
			}
		}
	}
	return res
}

func computeLateThirdGainPct(pts []BudgetPoint) float64 {
	if len(pts) < 2 {
		return 0
	}
	base := pts[0].Score
	if base > 1.0 {
		base = 1.0
	}
	maxAll := base
	maxG := 0.0
	for _, p := range pts {
		if p.Score > maxAll {
			maxAll = p.Score
		}
		if p.CumulativeGPUSeconds > maxG {
			maxG = p.CumulativeGPUSeconds
		}
	}
	totalGain := maxAll - base
	if totalGain <= 1e-9 {
		return 0
	}
	maxEarly := base
	if maxG > 0 {
		cutoff := maxG * (2.0 / 3.0)
		for _, p := range pts {
			if p.CumulativeGPUSeconds <= cutoff+1e-9 && p.Score > maxEarly {
				maxEarly = p.Score
			}
		}
	} else {
		cutoffIdx := (len(pts) * 2) / 3
		if cutoffIdx < 1 {
			cutoffIdx = 1
		}
		for i := 0; i < cutoffIdx; i++ {
			if pts[i].Score > maxEarly {
				maxEarly = pts[i].Score
			}
		}
	}
	late := maxAll - maxEarly
	if late <= 0 {
		return 0
	}
	return 100.0 * late / totalGain
}

func sortArmsDesc(names []string, scores map[string]float64) []string {
	out := slices.Clone(names)
	slices.SortFunc(out, func(a, b string) int {
		if math.Abs(scores[a]-scores[b]) <= 1e-6 {
			return strings.Compare(a, b)
		}
		if scores[a] > scores[b] {
			return -1
		}
		return 1
	})
	return out
}

func topArmSet(names []string, scores map[string]float64) map[string]bool {
	best := -math.MaxFloat64
	for _, n := range names {
		if scores[n] > best {
			best = scores[n]
		}
	}
	out := make(map[string]bool)
	for _, n := range names {
		if math.Abs(scores[n]-best) <= 1e-6 {
			out[n] = true
		}
	}
	return out
}

func equalStringSets(a, b map[string]bool) bool {
	if len(a) != len(b) {
		return false
	}
	for k := range a {
		if !b[k] {
			return false
		}
	}
	return true
}
