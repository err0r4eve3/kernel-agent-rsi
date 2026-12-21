package search

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"strings"
	"syscall"
	"time"
)

// ProposalRequest is the low-entropy structured input sent to any Proposer (karsi-propose/v1).
type ProposalRequest struct {
	Schema          string `json:"schema"`
	Iteration       int    `json:"iteration"`
	RepairAttempt   int    `json:"repair_attempt"`
	ParentID        string `json:"parent_id"`
	ParentSource    string `json:"parent_source"`
	DiagnosticTrace string `json:"diagnostic_trace,omitempty"`
	ClosedFamilies  string `json:"closed_families,omitempty"`
	KBContext       string `json:"kb_context,omitempty"`
	MemoryContext   string `json:"memory_context,omitempty"`
	ProfileSummary  string `json:"profile_summary,omitempty"`
}

// ProposalResponse contains one proposed single-variable candidate edit.
type ProposalResponse struct {
	CandidateSource string  `json:"candidate_source"`
	Family          string  `json:"family,omitempty"`
	Hypothesis      string  `json:"hypothesis,omitempty"`
	FeatureX        int     `json:"feature_x,omitempty"`
	FeatureY        int     `json:"feature_y,omitempty"`
	InputTokens     int     `json:"input_tokens,omitempty"`
	OutputTokens    int     `json:"output_tokens,omitempty"`
	CostUSD         float64 `json:"cost_usd,omitempty"`
}

// Proposer decouples candidate synthesis (external command, LLM API, or mock) from the evaluator.
type Proposer interface {
	Propose(ctx context.Context, req ProposalRequest) (ProposalResponse, error)
}

// CmdProposer invokes an external executable over stdin/stdout JSON (karsi-propose/v1)
// in its own POSIX process group.
type CmdProposer struct {
	Cmd     []string
	Timeout time.Duration
}

func (p *CmdProposer) Propose(ctx context.Context, req ProposalRequest) (ProposalResponse, error) {
	if len(p.Cmd) == 0 {
		return ProposalResponse{}, fmt.Errorf("CmdProposer command is empty")
	}
	req.Schema = "karsi-propose/v1"
	payload, err := json.Marshal(req)
	if err != nil {
		return ProposalResponse{}, err
	}
	timeout := p.Timeout
	if timeout <= 0 {
		timeout = 60 * time.Second
	}
	cctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	cmd := exec.Command(p.Cmd[0], p.Cmd[1:]...)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Stdin = bytes.NewReader(payload)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Start(); err != nil {
		return ProposalResponse{}, err
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	select {
	case werr := <-done:
		if werr != nil {
			return ProposalResponse{}, fmt.Errorf("proposer failed: %w (stderr=%s)", werr, stderr.String())
		}
	case <-cctx.Done():
		if cmd.Process != nil {
			_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
		}
		<-done
		return ProposalResponse{}, cctx.Err()
	}

	var resp ProposalResponse
	if err := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &resp); err != nil {
		return ProposalResponse{}, fmt.Errorf("invalid proposer JSON: %w (raw=%s)", err, stdout.String())
	}
	if strings.TrimSpace(resp.CandidateSource) == "" {
		return ProposalResponse{}, fmt.Errorf("proposer returned empty candidate_source")
	}
	return resp, nil
}

// OpenAICompatProposer calls any OpenAI-compatible /v1/chat/completions endpoint using stdlib net/http.
// API key is read strictly from env var KARSI_LLM_API_KEY and never persisted or logged.
type OpenAICompatProposer struct {
	BaseURL string
	Model   string
	Timeout time.Duration
}

func (p *OpenAICompatProposer) Propose(ctx context.Context, req ProposalRequest) (ProposalResponse, error) {
	apiKey := os.Getenv("KARSI_LLM_API_KEY")
	if apiKey == "" {
		return ProposalResponse{}, fmt.Errorf("KARSI_LLM_API_KEY environment variable is required")
	}
	base := strings.TrimRight(p.BaseURL, "/")
	if base == "" {
		base = "https://api.openai.com/v1"
	}
	model := p.Model
	if model == "" {
		model = "gpt-4.1-mini"
	}
	sys := "Return ONLY a JSON object with keys: candidate_source, family, hypothesis, feature_x, feature_y."
	user, _ := json.Marshal(req)
	body, _ := json.Marshal(map[string]any{
		"model": model,
		"messages": []map[string]string{
			{"role": "system", "content": sys},
			{"role": "user", "content": string(user)},
		},
		"temperature": 0.4,
	})
	timeout := p.Timeout
	if timeout <= 0 {
		timeout = 90 * time.Second
	}
	cctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	hreq, err := http.NewRequestWithContext(cctx, http.MethodPost, base+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return ProposalResponse{}, err
	}
	hreq.Header.Set("Authorization", "Bearer "+apiKey)
	hreq.Header.Set("Content-Type", "application/json")
	hresp, err := http.DefaultClient.Do(hreq)
	if err != nil {
		return ProposalResponse{}, err
	}
	defer hresp.Body.Close()
	raw, _ := io.ReadAll(hresp.Body)
	if hresp.StatusCode >= 300 {
		return ProposalResponse{}, fmt.Errorf("LLM endpoint HTTP %d", hresp.StatusCode)
	}
	var parsed struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil || len(parsed.Choices) == 0 {
		return ProposalResponse{}, fmt.Errorf("failed to parse LLM response")
	}
	content := strings.TrimSpace(parsed.Choices[0].Message.Content)
	content = strings.TrimPrefix(content, "```json")
	content = strings.TrimPrefix(content, "```")
	content = strings.TrimSuffix(content, "```")
	var out ProposalResponse
	if err := json.Unmarshal([]byte(strings.TrimSpace(content)), &out); err != nil {
		return ProposalResponse{}, fmt.Errorf("LLM content was not valid ProposalResponse JSON: %w", err)
	}
	out.InputTokens = parsed.Usage.PromptTokens
	out.OutputTokens = parsed.Usage.CompletionTokens
	return out, nil
}

// MockProposer executes deterministic scripted proposals for zero-GPU CI and demo runs.
type MockProposer struct {
	Fn func(req ProposalRequest) ProposalResponse
}

func (m *MockProposer) Propose(_ context.Context, req ProposalRequest) (ProposalResponse, error) {
	if m.Fn != nil {
		return m.Fn(req), nil
	}
	return ProposalResponse{
		CandidateSource: req.ParentSource,
		Family:          "noop",
		Hypothesis:      "default mock proposal",
	}, nil
}
