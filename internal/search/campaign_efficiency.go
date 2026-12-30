package search

import (
	"bufio"
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// CampaignEfficiency quantifies external coding-agent trajectory efficiency across sessions
// and submissions (Siemens Fuse EDA × NeMo Gym v0.7.1 harness-tuning metrics: turns per valid
// submission, tool-call density, T0/compile/schema reject rate, infra/void faults, and
// billed-equivalent cache-aware token accounting from arXiv:2612.36303 §4.2).
type CampaignEfficiency struct {
	SessionsRun                  int      `json:"sessions_run,omitempty"`
	IdleSessions                 int      `json:"idle_sessions,omitempty"`
	AgentTurns                   int      `json:"agent_turns,omitempty"`
	ToolCalls                    int      `json:"tool_calls,omitempty"`
	UncachedInputTokens          int      `json:"uncached_input_tokens,omitempty"`
	CacheCreationTokens          int      `json:"cache_creation_tokens,omitempty"`
	CachedInputTokens            int      `json:"cached_input_tokens,omitempty"`
	OutputTokens                 int      `json:"output_tokens,omitempty"`
	BilledEquivalentTokens       float64  `json:"billed_equivalent_tokens,omitempty"`
	UnmeteredSessions            int      `json:"unmetered_sessions,omitempty"`   // the agent worked, but no token count exists
	UnmeteredRequests            int      `json:"unmetered_requests,omitempty"`   // complete replies without usage
	InterruptedRequests          int      `json:"interrupted_requests,omitempty"` // cut-off replies; the token counts are then a lower bound
	UncachedTokensPerValidSubmit *float64 `json:"uncached_tokens_per_valid_submit,omitempty"`
	TotalSubmissions             int      `json:"total_submissions"`
	ScoreSubmissions             int      `json:"score_submissions"`
	AblateSubmissions            int      `json:"ablate_submissions,omitempty"`
	ValidTimedSubmissions        int      `json:"valid_timed_submissions"`
	RejectedSubmissions          int      `json:"rejected_submissions"`
	RejectRate                   float64  `json:"reject_rate"`
	InfraOrVoidSubmissions       int      `json:"infra_or_void_submissions,omitempty"`
	TurnsPerSubmission           *float64 `json:"turns_per_submission,omitempty"`
	TurnsPerValidSubmit          *float64 `json:"turns_per_valid_submit,omitempty"`
}

// ComputeCampaignEfficiency inspects ledger submissions and optional `sessions/sessions.jsonl`
// + per-session JSONL stream logs (`codex exec --json` / `claude --output-format stream-json`).
func ComputeCampaignEfficiency(campaignDir string, subs []store.Submission) *CampaignEfficiency {
	eff := &CampaignEfficiency{}

	for _, sub := range subs {
		if sub.Purpose == store.PurposeConfirm {
			continue
		}
		if sub.State == store.SubmissionInfra || sub.State == store.SubmissionVoid {
			eff.InfraOrVoidSubmissions++
			continue
		}
		if sub.State != store.SubmissionDone {
			continue
		}
		if sub.Purpose == "ablate" {
			// Ablations skip correctness checks on purpose and must never inflate valid_timed_submissions.
			eff.AblateSubmissions++
			continue
		}
		eff.TotalSubmissions++
		if sub.Purpose == "score" {
			eff.ScoreSubmissions++
		}
		verdict, errStage, _ := parseSubmissionDiag(sub)
		if isRejectedSubmissionVerdict(verdict, errStage) {
			eff.RejectedSubmissions++
		} else {
			eff.ValidTimedSubmissions++
		}
	}

	if eff.TotalSubmissions > 0 {
		eff.RejectRate = float64(eff.RejectedSubmissions) / float64(eff.TotalSubmissions)
	}

	if campaignDir != "" {
		sessDir := filepath.Join(campaignDir, "sessions")
		readSessionJournal(sessDir, eff)
	}

	if eff.UncachedInputTokens > 0 || eff.CacheCreationTokens > 0 || eff.CachedInputTokens > 0 || eff.OutputTokens > 0 {
		eff.BilledEquivalentTokens = datarsi.BilledEquivalentTokens(
			eff.UncachedInputTokens, eff.CacheCreationTokens, eff.CachedInputTokens, eff.OutputTokens,
		)
		if eff.ValidTimedSubmissions > 0 {
			v := float64(eff.UncachedInputTokens) / float64(eff.ValidTimedSubmissions)
			eff.UncachedTokensPerValidSubmit = &v
		}
	}

	if eff.AgentTurns > 0 {
		if eff.TotalSubmissions > 0 {
			v := float64(eff.AgentTurns) / float64(eff.TotalSubmissions)
			eff.TurnsPerSubmission = &v
		}
		if eff.ValidTimedSubmissions > 0 {
			v := float64(eff.AgentTurns) / float64(eff.ValidTimedSubmissions)
			eff.TurnsPerValidSubmit = &v
		}
	}

	if eff.TotalSubmissions == 0 && eff.AblateSubmissions == 0 && eff.InfraOrVoidSubmissions == 0 && eff.SessionsRun == 0 && eff.AgentTurns == 0 {
		return nil
	}
	return eff
}

func isRejectedSubmissionVerdict(verdict, errStage string) bool {
	switch verify.CanonicalVerdict(verdict, errStage) {
	case "REJECTED_T0", "REJECTED_BY_EDIT_RULES", "COMPILE_ERROR", "SANITIZER_ERROR", "INCORRECT", "SUSPICIOUS_TOO_FAST", "CHECK_MEASUREMENT":
		return true
	}
	switch strings.ToLower(strings.TrimSpace(errStage)) {
	case "t0_lint", "lint", "compile", "sanitizer", "check", "corner_check", "stateful_integrity", "storage_overlap", "output_layout", "dtype_mismatch", "candidate_oom", "post_bench_replay", "oracle", "identical_binary", "isa_noop", "resource_cliff", "thread_guard", "candidate_preflight":
		return true
	}
	return false
}

func readSessionJournal(sessDir string, eff *CampaignEfficiency) {
	for _, rec := range datarsi.ReadSessionRecords(sessDir) {
		turns, tools := countSessionLogMetrics(rec.Log)
		led := rec.Tokens()
		if rec.Orphan && turns == 0 && tools == 0 && led.APICalls == 0 {
			continue
		}
		eff.SessionsRun++
		if !rec.Orphan && rec.Submissions <= 0 {
			eff.IdleSessions++
		}
		eff.AgentTurns += turns
		eff.ToolCalls += tools
		eff.UncachedInputTokens += led.UncachedInputTokens
		eff.CacheCreationTokens += led.CacheCreationTokens
		eff.CachedInputTokens += led.CacheReadTokens
		eff.OutputTokens += led.OutputTokens
		eff.InterruptedRequests += rec.InterruptedRequests
		if rec.UsageSource == datarsi.UsageSourceGateway {
			eff.UnmeteredRequests += rec.UnmeteredRequests
		}
		cutOff := rec.InterruptedRequests > 0 && rec.UnmeteredRequests == 0 // the audit already calls this a lower bound
		if led.APICalls == 0 && (turns > 0 || tools > 0) && !cutOff {
			eff.UnmeteredSessions++
		}
	}
}

// GatewayMeter sums what the gateway counted for a run of requests.
type GatewayMeter struct {
	Tokens      datarsi.SessionTokenLedger
	Unmetered   int // complete replies without usage
	Interrupted int // replies cut off before their usage
}

// Billed returns the billed-equivalent tokens of the counted requests.
func (m GatewayMeter) Billed() float64 {
	t := m.Tokens
	return datarsi.BilledEquivalentTokens(t.UncachedInputTokens, t.CacheCreationTokens, t.CacheReadTokens, t.OutputTokens)
}

// MeterGatewayEvents sums the generation requests in evs. It normalizes each request on its own,
// because Anthropic and OpenAI count cached input differently.
func MeterGatewayEvents(evs []gateway.AuditEvent) GatewayMeter {
	var m GatewayMeter
	for _, ev := range evs {
		if !ev.MeteredGeneration() {
			continue
		}
		raw, _ := json.Marshal(ev.Usage)
		led := datarsi.ParseUsageJSON(raw)
		switch {
		case led.APICalls > 0:
			m.Tokens.APICalls++
			m.Tokens.UncachedInputTokens += led.UncachedInputTokens
			m.Tokens.CacheCreationTokens += led.CacheCreationTokens
			m.Tokens.CacheReadTokens += led.CacheReadTokens
			m.Tokens.OutputTokens += led.OutputTokens
		case !ev.Interrupted:
			m.Unmetered++
		}
		if ev.Interrupted {
			m.Interrupted++
		}
	}
	return m
}

// countSessionLogMetrics counts assistant turns and tool calls in a Codex or Claude Code JSONL session log.
func countSessionLogMetrics(logPath string) (turns, toolCalls int) {
	f, err := os.Open(logPath)
	if err != nil {
		return 0, 0
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 || line[0] != '{' {
			continue
		}
		var ev struct {
			Type string `json:"type"`
			Item struct {
				Type string `json:"type"`
			} `json:"item"`
			Message struct {
				Content []struct {
					Type string `json:"type"`
				} `json:"content"`
			} `json:"message"`
		}
		if json.Unmarshal(line, &ev) != nil {
			continue
		}
		switch ev.Type {
		case "turn.completed", "turn_completed":
			turns++
		case "assistant":
			turns++
			for _, c := range ev.Message.Content {
				if c.Type == "tool_use" {
					toolCalls++
				}
			}
		case "function_call", "tool_call":
			toolCalls++
		case "item.completed":
			switch ev.Item.Type {
			case "mcp_tool_call", "command_execution", "function_call", "tool_call":
				toolCalls++
			}
		}
	}
	return turns, toolCalls
}
