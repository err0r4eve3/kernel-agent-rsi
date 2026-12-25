package search

import (
	"bufio"
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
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
	switch strings.ToUpper(strings.TrimSpace(verdict)) {
	case "REJECTED_T0", "COMPILE_ERROR", "SANITIZER_ERROR", "INCORRECT", "SUSPICIOUS_TOO_FAST", "CHECK_MEASUREMENT":
		return true
	}
	switch strings.ToLower(strings.TrimSpace(errStage)) {
	case "t0_lint", "lint", "compile", "sanitizer", "check", "corner_check", "stateful_integrity", "storage_overlap", "output_layout", "dtype_mismatch", "candidate_oom", "post_bench_replay", "oracle", "identical_binary", "isa_noop", "resource_cliff", "thread_guard", "candidate_preflight":
		return true
	}
	return false
}

func readSessionJournal(sessDir string, eff *CampaignEfficiency) {
	journalPath := filepath.Join(sessDir, "sessions.jsonl")
	raw, err := os.ReadFile(journalPath)
	if err != nil {
		return
	}
	seenLogs := map[string]bool{}
	sc := bufio.NewScanner(bytes.NewReader(raw))
	sc.Buffer(make([]byte, 0, 64*1024), 2*1024*1024)
	for sc.Scan() {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		var rec struct {
			Submissions int             `json:"submissions"`
			Log         string          `json:"log"`
			Usage       json.RawMessage `json:"usage"`
		}
		if json.Unmarshal(line, &rec) != nil {
			continue
		}
		eff.SessionsRun++
		if rec.Submissions <= 0 {
			eff.IdleSessions++
		}
		logPath := rec.Log
		if logPath != "" {
			if !filepath.IsAbs(logPath) {
				logPath = filepath.Join(sessDir, filepath.Base(logPath))
			} else if _, serr := os.Stat(logPath); serr != nil {
				alt := filepath.Join(sessDir, filepath.Base(logPath))
				if _, aerr := os.Stat(alt); aerr == nil {
					logPath = alt
				}
			}
		}
		if logPath != "" && !seenLogs[logPath] {
			seenLogs[logPath] = true
			turns, tools, unc, ccr, cac, outTok := countSessionLogMetrics(logPath)
			eff.AgentTurns += turns
			eff.ToolCalls += tools
			if unc > 0 || ccr > 0 || cac > 0 || outTok > 0 {
				eff.UncachedInputTokens += unc
				eff.CacheCreationTokens += ccr
				eff.CachedInputTokens += cac
				eff.OutputTokens += outTok
			} else if len(rec.Usage) > 0 {
				u, cc, c, o := parseEfficiencyUsage(rec.Usage)
				eff.UncachedInputTokens += u
				eff.CacheCreationTokens += cc
				eff.CachedInputTokens += c
				eff.OutputTokens += o
			}
		} else if len(rec.Usage) > 0 {
			u, cc, c, o := parseEfficiencyUsage(rec.Usage)
			eff.UncachedInputTokens += u
			eff.CacheCreationTokens += cc
			eff.CachedInputTokens += c
			eff.OutputTokens += o
		}
	}
}

func parseEfficiencyUsage(raw json.RawMessage) (uncached, cacheCreate, cached, out int) {
	var u struct {
		InputTokens              int `json:"input_tokens"`
		CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
		CacheReadInputTokens     int `json:"cache_read_input_tokens"`
		CachedInputTokens        int `json:"cached_input_tokens"`
		CachedTokens             int `json:"cached_tokens"`
		OutputTokens             int `json:"output_tokens"`
		PromptTokens             int `json:"prompt_tokens"`
		CompletionTokens         int `json:"completion_tokens"`
	}
	if json.Unmarshal(raw, &u) != nil {
		return 0, 0, 0, 0
	}
	out = u.OutputTokens
	if out == 0 {
		out = u.CompletionTokens
	}
	if u.CacheCreationInputTokens > 0 || u.CacheReadInputTokens > 0 {
		return u.InputTokens, u.CacheCreationInputTokens, u.CacheReadInputTokens, out
	}
	cac := u.CachedInputTokens
	if cac == 0 {
		cac = u.CachedTokens
	}
	if cac > 0 {
		in := u.InputTokens
		if in == 0 {
			in = u.PromptTokens
		}
		unc := in - cac
		if unc < 0 {
			unc = 0
		}
		return unc, 0, cac, out
	}
	if u.InputTokens > 0 {
		return u.InputTokens, 0, 0, out
	}
	return u.PromptTokens, 0, 0, out
}

// countSessionLogMetrics extracts assistant turn, tool-call, and cache-aware token counts from Codex CLI
// and Claude Code JSONL session logs (summing multiple resumed `result` events only when assistant turns lack usage).
func countSessionLogMetrics(logPath string) (turns, toolCalls, uncached, cacheCreate, cached, outTok int) {
	f, err := os.Open(logPath)
	if err != nil {
		return 0, 0, 0, 0, 0, 0
	}
	defer f.Close()
	var resUnc, resCcr, resCac, resOut int
	hasTurnTok := false
	hasResultTok := false
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 || line[0] != '{' {
			continue
		}
		var ev struct {
			Type  string          `json:"type"`
			Usage json.RawMessage `json:"usage"`
			Item  struct {
				Type string `json:"type"`
			} `json:"item"`
			Message struct {
				Role    string          `json:"role"`
				Usage   json.RawMessage `json:"usage"`
				Content []struct {
					Type string `json:"type"`
				} `json:"content"`
			} `json:"message"`
		}
		if json.Unmarshal(line, &ev) != nil {
			continue
		}
		switch ev.Type {
		case "result":
			if len(ev.Usage) > 0 {
				u, cc, c, o := parseEfficiencyUsage(ev.Usage)
				if u > 0 || cc > 0 || c > 0 || o > 0 {
					resUnc += u
					resCcr += cc
					resCac += c
					resOut += o
					hasResultTok = true
				}
			}
		case "turn.completed", "turn_completed":
			turns++
			if len(ev.Usage) > 0 {
				u, cc, c, o := parseEfficiencyUsage(ev.Usage)
				if u > 0 || cc > 0 || c > 0 || o > 0 {
					uncached += u
					cacheCreate += cc
					cached += c
					outTok += o
					hasTurnTok = true
				}
			}
		case "assistant":
			turns++
			for _, c := range ev.Message.Content {
				if c.Type == "tool_use" {
					toolCalls++
				}
			}
			if len(ev.Message.Usage) > 0 {
				u, cc, c, o := parseEfficiencyUsage(ev.Message.Usage)
				if u > 0 || cc > 0 || c > 0 || o > 0 {
					uncached += u
					cacheCreate += cc
					cached += c
					outTok += o
					hasTurnTok = true
				}
			}
		case "function_call", "tool_call":
			toolCalls++
		case "item.completed":
			switch ev.Item.Type {
			case "mcp_tool_call", "command_execution", "function_call", "tool_call":
				toolCalls++
			case "agent_message":
			}
		}
	}
	if !hasTurnTok && hasResultTok {
		return turns, toolCalls, resUnc, resCcr, resCac, resOut
	}
	return turns, toolCalls, uncached, cacheCreate, cached, outTok
}
