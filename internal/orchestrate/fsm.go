package orchestrate

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"strings"
)

const (
	fsmMaxConsecBlocks = 2
	fsmMaxConsecErrors = 2
)

type fsmDecision struct {
	block        bool
	terminate    bool
	syntheticErr string
	hint         string
}

// episodeFSM enforces pure-Go anti-idling guards inside one interactive GPU tool micro-loop:
//   - blocks duplicate read_hashlines (start_line, end_line, activeSourceHash) slices
//   - blocks quick_eval when the active source is unchanged or exact (source, cases) was already evaluated
//   - aborts early after 2 consecutive anti-idling blocks or 2 consecutive patch/compile errors
//   - nudges final-turn convergence toward quick_eval / submit_candidate without mutating tools[]
type episodeFSM struct {
	maxTurns      int
	readRanges    map[[32]byte]int
	evaluatedKeys map[string]bool
	hasPending    bool
	lastEvalHash  string
	consecBlocks  int
	consecErrors  int
}

func newEpisodeFSM(maxTurns int) *episodeFSM {
	return &episodeFSM{
		maxTurns:      maxTurns,
		readRanges:    make(map[[32]byte]int),
		evaluatedKeys: make(map[string]bool),
	}
}

func canonicalCasesKey(cases []int) string {
	if len(cases) == 0 {
		return "ALL"
	}
	cp := append([]int(nil), cases...)
	sort.Ints(cp)
	parts := make([]string, len(cp))
	for i, c := range cp {
		parts[i] = strconv.Itoa(c)
	}
	return strings.Join(parts, ",")
}

func readRangeKey(startLine, endLine int, srcHash string) [32]byte {
	return sha256.Sum256([]byte(fmt.Sprintf("%d:%d:%s", startLine, endLine, srcHash)))
}

func (f *episodeFSM) failBlock(msg string) fsmDecision {
	f.consecBlocks++
	if f.consecBlocks >= fsmMaxConsecBlocks {
		return fsmDecision{
			block:        true,
			terminate:    true,
			syntheticErr: "aborted: 2 consecutive anti-idling blocks (" + msg + ")",
		}
	}
	return fsmDecision{
		block:        true,
		syntheticErr: msg,
	}
}

func (f *episodeFSM) beforeToolCall(turn int, tool string, rawArgs json.RawMessage, activeHash string, hasBestEval bool) fsmDecision {
	// Final-turn hard guard: stop pure exploration when nothing is pending to evaluate.
	if f.maxTurns >= 2 && turn >= f.maxTurns && !f.hasPending && !hasBestEval {
		if tool == "read_hashlines" || tool == "kb_search" || tool == "code_slice" {
			return fsmDecision{
				block:        true,
				terminate:    true,
				syntheticErr: "aborted: final turn reached with no pending edit or evaluation",
			}
		}
	}

	switch tool {
	case "read_hashlines":
		var args struct {
			StartLine int    `json:"start_line"`
			EndLine   int    `json:"end_line"`
			Source    string `json:"source"`
		}
		_ = json.Unmarshal(rawArgs, &args)
		srcHash := activeHash
		if strings.TrimSpace(args.Source) != "" {
			srcHash = CanonicalSourceHash(args.Source)
		}
		k := readRangeKey(args.StartLine, args.EndLine, srcHash)
		if prevTurn, seen := f.readRanges[k]; seen {
			return f.failBlock(fmt.Sprintf("identical read_hashlines slice already in context from turn %d", prevTurn))
		}
		f.readRanges[k] = turn

	case "quick_eval":
		var args struct {
			Cases  []int  `json:"cases"`
			Source string `json:"source"`
		}
		_ = json.Unmarshal(rawArgs, &args)
		explicitSrc := strings.TrimSpace(args.Source) != ""
		targetHash := activeHash
		if explicitSrc {
			targetHash = CanonicalSourceHash(args.Source)
		} else if !f.hasPending {
			return f.failBlock("BLOCKED: kernel source unchanged since baseline or last quick_eval; edit first")
		}
		evalKey := targetHash + "|" + canonicalCasesKey(args.Cases)
		if f.evaluatedKeys[evalKey] {
			return f.failBlock("BLOCKED: exact same (source, cases) was already evaluated in this episode")
		}
	}

	f.consecBlocks = 0
	return fsmDecision{}
}

func (f *episodeFSM) onLintChecked(ok bool, patchedHash string) fsmDecision {
	if !ok {
		f.consecErrors++
		if f.consecErrors >= fsmMaxConsecErrors {
			return fsmDecision{
				terminate:    true,
				syntheticErr: "aborted: 2 consecutive patch/compile errors",
			}
		}
		return fsmDecision{}
	}
	f.consecErrors = 0
	if patchedHash != "" && patchedHash != f.lastEvalHash {
		f.hasPending = true
	}
	return fsmDecision{}
}

func (f *episodeFSM) onQuickEvalDone(explicitSrc bool, targetHash string, cases []int, passed bool, errorStage string) fsmDecision {
	evalKey := targetHash + "|" + canonicalCasesKey(cases)
	f.evaluatedKeys[evalKey] = true
	if !explicitSrc {
		f.lastEvalHash = targetHash
		f.hasPending = false
	}
	if !passed && (errorStage == "compile" || errorStage == "lint" || errorStage == "lock") {
		f.consecErrors++
		if f.consecErrors >= fsmMaxConsecErrors {
			return fsmDecision{
				terminate:    true,
				syntheticErr: "aborted: 2 consecutive patch/compile errors",
			}
		}
		return fsmDecision{}
	}
	f.consecErrors = 0
	return fsmDecision{}
}

func (f *episodeFSM) finalTurnHint(turn int) string {
	if f.maxTurns >= 2 && turn == f.maxTurns-1 && f.hasPending {
		return "Next turn is your final turn; call quick_eval or submit_candidate."
	}
	return ""
}
