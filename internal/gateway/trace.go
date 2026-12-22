package gateway

import (
	"encoding/json"
	"os"
	"sync"
	"time"
)

// TraceRecord is one HTTP attempt as the model saw and answered it. Headers and keys are never recorded.
type TraceRecord struct {
	Timestamp     string          `json:"timestamp"`
	Role          string          `json:"role"`
	Model         string          `json:"model"`
	Status        int             `json:"status"`
	Request       json.RawMessage `json:"request"`
	Content       string          `json:"content"`
	Reasoning     string          `json:"reasoning,omitempty"`
	FinishReason  string          `json:"finish_reason,omitempty"`
	AbortedReason string          `json:"aborted_reason,omitempty"`
	Usage         LLMUsage        `json:"usage"`
	TotalMs       int64           `json:"total_ms"`
	Error         string          `json:"error,omitempty"`
}

// traceMu serializes appends from Planner, Executor, and prefetch calls that share one trace file.
var traceMu sync.Mutex

// appendTrace writes one JSON line. Tracing is best effort: it never fails an LLM call.
func appendTrace(path string, rec TraceRecord) {
	if path == "" {
		return
	}
	rec.Timestamp = time.Now().UTC().Format(time.RFC3339Nano)
	line, err := json.Marshal(rec)
	if err != nil {
		return
	}
	traceMu.Lock()
	defer traceMu.Unlock()
	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		return
	}
	defer f.Close()
	_, _ = f.Write(append(line, '\n'))
}
