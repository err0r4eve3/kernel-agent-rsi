package search

import (
	"bufio"
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// CampaignEfficiency quantifies external coding-agent trajectory efficiency across sessions
// and submissions (Siemens Fuse EDA × NeMo Gym v0.7.1 harness-tuning metrics: turns per valid
// submission, tool-call density, T0/compile/schema reject rate, and infra/void faults).
type CampaignEfficiency struct {
	SessionsRun            int      `json:"sessions_run,omitempty"`
	IdleSessions           int      `json:"idle_sessions,omitempty"`
	AgentTurns             int      `json:"agent_turns,omitempty"`
	ToolCalls              int      `json:"tool_calls,omitempty"`
	TotalSubmissions       int      `json:"total_submissions"`
	ScoreSubmissions       int      `json:"score_submissions"`
	AblateSubmissions      int      `json:"ablate_submissions,omitempty"`
	ValidTimedSubmissions  int      `json:"valid_timed_submissions"`
	RejectedSubmissions    int      `json:"rejected_submissions"`
	RejectRate             float64  `json:"reject_rate"`
	InfraOrVoidSubmissions int      `json:"infra_or_void_submissions,omitempty"`
	TurnsPerSubmission     *float64 `json:"turns_per_submission,omitempty"`
	TurnsPerValidSubmit    *float64 `json:"turns_per_valid_submit,omitempty"`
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
			Submissions int    `json:"submissions"`
			Log         string `json:"log"`
		}
		if json.Unmarshal(line, &rec) != nil {
			continue
		}
		eff.SessionsRun++
		if rec.Submissions <= 0 {
			eff.IdleSessions++
		}
		logPath := rec.Log
		if logPath != "" && !filepath.IsAbs(logPath) {
			logPath = filepath.Join(sessDir, filepath.Base(logPath))
		}
		if logPath != "" && !seenLogs[logPath] {
			seenLogs[logPath] = true
			turns, tools := countSessionLogTurnsAndTools(logPath)
			eff.AgentTurns += turns
			eff.ToolCalls += tools
		}
	}
}

// countSessionLogTurnsAndTools extracts assistant turn and tool-call counts from Codex CLI
// (`turn.completed`, `mcp_tool_call`, `command_execution`, `function_call`) and Claude Code
// (`type:"assistant"` with `content[].type:"tool_use"`) JSONL session logs.
func countSessionLogTurnsAndTools(logPath string) (turns, toolCalls int) {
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
				Role    string `json:"role"`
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
			case "agent_message":
				// Codex emits turn.completed per turn; only count agent_message if no turn.completed is used.
			}
		}
	}
	return turns, toolCalls
}
