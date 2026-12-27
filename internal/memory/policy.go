package memory

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

const PolicyFile = "policy.json"

// Policy configures optional store-level governance rules stored in policy.json.
type Policy struct {
	NoteWriter    string   `json:"note_writer,omitempty"`    // "" | "all" | "dream"
	ExternalTools []string `json:"external_tools,omitempty"` // default: ["WebFetch", "WebSearch"]
}

// DreamOnlyNotes reports whether direct agent note writes are disabled so only
// offline dream/consolidation passes author L1 notes.
func (p Policy) DreamOnlyNotes() bool {
	return strings.EqualFold(strings.TrimSpace(p.NoteWriter), "dream")
}

// IsExternalTool reports whether tool matches the configured external-content
// tool list (defaulting to WebFetch and WebSearch). Entries are case-insensitive
// and support a trailing '*' prefix wildcard.
func (p Policy) IsExternalTool(tool string) bool {
	tool = strings.TrimSpace(tool)
	if tool == "" {
		return false
	}
	lowerTool := strings.ToLower(tool)
	tools := p.ExternalTools
	if len(tools) == 0 {
		tools = []string{"WebFetch", "WebSearch"}
	}
	for _, pat := range tools {
		pat = strings.ToLower(strings.TrimSpace(pat))
		if pat == "" {
			continue
		}
		if strings.HasSuffix(pat, "*") {
			if strings.HasPrefix(lowerTool, strings.TrimSuffix(pat, "*")) {
				return true
			}
			continue
		}
		if lowerTool == pat {
			return true
		}
	}
	return false
}

// Policy reads policy.json from the store root. A missing file yields the zero Policy.
func (s *Store) Policy() (Policy, error) {
	b, err := os.ReadFile(filepath.Join(s.Root, PolicyFile))
	if errors.Is(err, os.ErrNotExist) {
		return Policy{}, nil
	}
	if err != nil {
		return Policy{}, err
	}
	var p Policy
	if err := json.Unmarshal(b, &p); err != nil {
		return Policy{}, err
	}
	return p, nil
}

// SetPolicy atomically writes policy.json to the store root.
func (s *Store) SetPolicy(p Policy) error {
	b, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return err
	}
	return proc.WriteFileAtomic(filepath.Join(s.Root, PolicyFile), append(b, '\n'), 0o644)
}

// DreamOnlyNotes returns whether store policy restricts note authoring to dream passes.
// Fails closed (returns true) when policy.json exists but cannot be read or parsed.
func (s *Store) DreamOnlyNotes() bool {
	p, err := s.Policy()
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return false
		}
		return true
	}
	return p.DreamOnlyNotes()
}

func (s *Store) policyHash() string {
	b, err := os.ReadFile(filepath.Join(s.Root, PolicyFile))
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}
