package session

import (
	"encoding/json"
	"io"
	"os"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const (
	lastMessageTail  = 64 << 10
	lastMessageBytes = 300
)

// lastAgentMessage returns the last text or error in the log of an agent session, so that the launcher can say why a
// session failed, for example because the agent is not logged in. Agents log one JSON event in each line; a line that
// is no JSON is text of the command itself.
func lastAgentMessage(logPath string) string {
	f, err := os.Open(logPath)
	if err != nil {
		return ""
	}
	defer f.Close()
	cut := false
	if fi, serr := f.Stat(); serr == nil && fi.Size() > lastMessageTail {
		cut = true
		if _, err := f.Seek(-lastMessageTail, io.SeekEnd); err != nil {
			return ""
		}
	}
	b, err := io.ReadAll(f)
	if err != nil {
		return ""
	}
	lines := strings.Split(string(b), "\n")
	if cut {
		lines = lines[1:] // the tail can start inside an event, whose rest reads like plain text
	}
	for i := len(lines) - 1; i >= 0; i-- {
		line := strings.TrimSpace(lines[i])
		if line == "" {
			continue
		}
		if msg := eventMessage(line); msg != "" {
			return verify.ClipHead(gateway.RedactErrorString(strings.Join(strings.Fields(msg), " ")), lastMessageBytes)
		}
	}
	return ""
}

func eventMessage(line string) string {
	if !strings.HasPrefix(line, "{") {
		return line
	}
	var ev struct {
		Result  string          `json:"result"`
		Message json.RawMessage `json:"message"`
		Error   json.RawMessage `json:"error"`
		Item    struct {
			Text    string `json:"text"`
			Message string `json:"message"`
		} `json:"item"`
	}
	if json.Unmarshal([]byte(line), &ev) != nil {
		return ""
	}
	for _, s := range []string{ev.Result, rawText(ev.Error), rawText(ev.Message), ev.Item.Text, ev.Item.Message} {
		if s != "" {
			return s
		}
	}
	return ""
}

// rawText reads a string, an object with a message, or a chat message with text blocks.
func rawText(raw json.RawMessage) string {
	var s string
	if len(raw) == 0 || json.Unmarshal(raw, &s) == nil {
		return s
	}
	var obj struct {
		Message string `json:"message"`
		Content []struct {
			Text string `json:"text"`
		} `json:"content"`
	}
	if json.Unmarshal(raw, &obj) != nil {
		return ""
	}
	if obj.Message != "" {
		return obj.Message
	}
	for i := len(obj.Content) - 1; i >= 0; i-- {
		if obj.Content[i].Text != "" {
			return obj.Content[i].Text
		}
	}
	return ""
}
