// Package relay connects an air-gapped intranet optimization campaign to an external strong
// model through a human: the campaign state is exported as a redacted, size-capped digest, the
// human pastes it into the external model, and the reply is parsed back into hypothesis cards
// that a weak intranet model executes one at a time under edit guardrails.
package relay

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

// Card statuses.
const (
	StatusPending = "pending" // queued, not started
	StatusActive  = "active"  // the weak model is currently proposing candidates for it
	StatusTried   = "tried"   // attempt budget spent, waiting for `sync` to read results
	StatusGain    = "gain"    // at least one correct candidate with positive gain
	StatusNoGain  = "no_gain" // attempts spent, no correct candidate with positive gain
	StatusSkipped = "skipped" // dropped by the human
)

// DefaultMaxAttempts is the proposal budget per card when the advisor gives none.
const DefaultMaxAttempts = 4

// Card is one externally advised hypothesis that the weak model implements.
type Card struct {
	ID              string            `json:"id"`
	Title           string            `json:"title"`
	Family          string            `json:"family,omitempty"`
	TargetCases     []int             `json:"target_cases,omitempty"`
	Rationale       string            `json:"rationale,omitempty"`
	Steps           []string          `json:"steps,omitempty"`
	Params          map[string]string `json:"params,omitempty"`
	ExpectedGainPct float64           `json:"expected_gain_pct,omitempty"`
	KillIf          string            `json:"kill_if,omitempty"`
	MaxAttempts     int               `json:"max_attempts,omitempty"`

	Status    string      `json:"status"`
	Attempts  int         `json:"attempts"`
	Origin    string      `json:"origin,omitempty"`
	CreatedAt string      `json:"created_at,omitempty"`
	Result    *CardResult `json:"result,omitempty"`
}

// CardResult aggregates the evaluated candidates tagged with this card's ID.
type CardResult struct {
	Candidates    int            `json:"candidates"`
	Valid         int            `json:"valid"`
	BestGainPct   float64        `json:"best_gain_pct"`
	BestCandidate string         `json:"best_candidate,omitempty"`
	Confirmed     *bool          `json:"confirmed,omitempty"`
	Verdicts      map[string]int `json:"verdicts,omitempty"`
}

// advisorCard is the lenient wire format accepted from the external model.
type advisorCard struct {
	ID              any               `json:"id"`
	Title           string            `json:"title"`
	Hypothesis      string            `json:"hypothesis"`
	Family          string            `json:"family"`
	TargetCases     any               `json:"target_cases"`
	Cases           any               `json:"cases"`
	Rationale       string            `json:"rationale"`
	Why             string            `json:"why"`
	Steps           any               `json:"steps"`
	Params          map[string]any    `json:"params"`
	ExpectedGainPct any               `json:"expected_gain_pct"`
	KillIf          string            `json:"kill_if"`
	MaxAttempts     int               `json:"max_attempts"`
	Extra           map[string]string `json:"-"`
}

var (
	fenceRe   = regexp.MustCompile("(?s)```(?:json|JSON)?\\s*(.*?)```")
	headingRe = regexp.MustCompile(`^(?:#{1,4}\s*|\*\*)?\s*(?:H(\d+)|假设\s*(\d+)|(\d+)[.)、])\s*[:：.、\-—]*\s*(.*?)\**\s*$`)
	kvRe      = regexp.MustCompile(`^\s*[-*]?\s*\**([A-Za-z_\p{Han}]+)\**\s*[:：]\s*(.*)$`)
	bulletRe  = regexp.MustCompile(`^\s*(?:[-*]|\d+[.)、])\s+(.*)$`)
	intRe     = regexp.MustCompile(`-?\d+`)
	numRe     = regexp.MustCompile(`-?\d+(?:\.\d+)?`)
)

// ParseAdvice converts an external model reply into cards. It accepts, in order of preference:
// a JSON array of cards, a JSON object with a "hypotheses"/"cards" array (fenced or bare), or
// Markdown blocks headed "H1: title" / "### 1. title" with "family: ..." style key lines.
func ParseAdvice(text string) ([]Card, error) {
	text = strings.TrimSpace(text)
	if text == "" {
		return nil, fmt.Errorf("empty advice")
	}
	var blobs []string
	for _, m := range fenceRe.FindAllStringSubmatch(text, -1) {
		blobs = append(blobs, strings.TrimSpace(m[1]))
	}
	blobs = append(blobs, text)
	if i, j := strings.IndexAny(text, "[{"), strings.LastIndexAny(text, "]}"); i >= 0 && j > i {
		blobs = append(blobs, text[i:j+1])
	}
	for _, b := range blobs {
		if cards, ok := parseJSONCards(b); ok && len(cards) > 0 {
			return cards, nil
		}
	}
	cards := parseMarkdownCards(text)
	if len(cards) == 0 {
		return nil, fmt.Errorf("no hypothesis found: reply with the JSON block requested in the digest")
	}
	return cards, nil
}

func parseJSONCards(blob string) ([]Card, bool) {
	blob = strings.TrimSpace(blob)
	blob = regexp.MustCompile(`,(\s*[}\]])`).ReplaceAllString(blob, "$1")
	var arr []advisorCard
	if err := json.Unmarshal([]byte(blob), &arr); err != nil {
		var obj map[string]json.RawMessage
		if err2 := json.Unmarshal([]byte(blob), &obj); err2 != nil {
			return nil, false
		}
		var raw json.RawMessage
		for _, k := range []string{"hypotheses", "cards", "proposals", "ideas"} {
			if v, ok := obj[k]; ok {
				raw = v
				break
			}
		}
		if raw == nil {
			var one advisorCard
			if json.Unmarshal([]byte(blob), &one) != nil || (one.Title == "" && one.Hypothesis == "") {
				return nil, false
			}
			arr = []advisorCard{one}
		} else if json.Unmarshal(raw, &arr) != nil {
			return nil, false
		}
	}
	var out []Card
	for _, a := range arr {
		c := Card{
			Title:       firstNonEmpty(a.Title, a.Hypothesis),
			Family:      normFamily(a.Family),
			Rationale:   firstNonEmpty(a.Rationale, a.Why),
			KillIf:      a.KillIf,
			MaxAttempts: a.MaxAttempts,
		}
		c.TargetCases = anyInts(a.TargetCases)
		if len(c.TargetCases) == 0 {
			c.TargetCases = anyInts(a.Cases)
		}
		c.Steps = anyStrings(a.Steps)
		if len(a.Params) > 0 {
			c.Params = map[string]string{}
			for k, v := range a.Params {
				c.Params[k] = fmt.Sprint(v)
			}
		}
		if f, ok := anyFloat(a.ExpectedGainPct); ok {
			c.ExpectedGainPct = f
		}
		if c.Title == "" {
			continue
		}
		out = append(out, c)
	}
	return out, true
}

func parseMarkdownCards(text string) []Card {
	var out []Card
	var cur *Card
	lastKey := ""
	flush := func() {
		if cur != nil && cur.Title != "" {
			out = append(out, *cur)
		}
		cur = nil
	}
	for _, line := range strings.Split(text, "\n") {
		trim := strings.TrimSpace(line)
		if trim == "" {
			continue
		}
		if m := headingRe.FindStringSubmatch(trim); m != nil && strings.TrimSpace(m[4]) != "" &&
			(strings.HasPrefix(trim, "#") || strings.HasPrefix(trim, "H") || strings.HasPrefix(trim, "假设") || strings.HasPrefix(trim, "**")) {
			flush()
			cur = &Card{Title: strings.Trim(strings.TrimSpace(m[4]), "*")}
			lastKey = ""
			continue
		}
		if cur == nil {
			continue
		}
		if m := kvRe.FindStringSubmatch(trim); m != nil {
			key := canonicalKey(m[1])
			val := strings.TrimSpace(m[2])
			if key != "" {
				lastKey = key
				applyKV(cur, key, val)
				continue
			}
		}
		if m := bulletRe.FindStringSubmatch(line); m != nil {
			switch lastKey {
			case "steps", "":
				cur.Steps = append(cur.Steps, strings.TrimSpace(m[1]))
			case "params":
				applyKV(cur, "params", m[1])
			case "rationale":
				cur.Rationale = strings.TrimSpace(cur.Rationale + " " + m[1])
			}
			continue
		}
		if lastKey == "rationale" || lastKey == "" {
			cur.Rationale = strings.TrimSpace(cur.Rationale + " " + trim)
		}
	}
	flush()
	return out
}

func canonicalKey(k string) string {
	switch strings.ToLower(strings.TrimSpace(k)) {
	case "family", "方向", "家族", "类别", "类型":
		return "family"
	case "cases", "target_cases", "case", "形状", "目标形状", "目标":
		return "cases"
	case "why", "rationale", "reason", "理由", "依据", "原因":
		return "rationale"
	case "steps", "how", "plan", "步骤", "做法", "实现":
		return "steps"
	case "params", "parameters", "参数":
		return "params"
	case "expect", "expected", "expected_gain_pct", "gain", "预期", "预期收益":
		return "expect"
	case "kill", "kill_if", "stop", "放弃条件", "停止条件":
		return "kill"
	case "max_attempts", "attempts", "尝试次数", "次数":
		return "attempts"
	}
	return ""
}

func applyKV(c *Card, key, val string) {
	switch key {
	case "family":
		c.Family = normFamily(val)
	case "cases":
		c.TargetCases = anyInts(val)
	case "rationale":
		c.Rationale = strings.TrimSpace(c.Rationale + " " + val)
	case "steps":
		if val != "" {
			c.Steps = append(c.Steps, val)
		}
	case "params":
		for _, part := range strings.FieldsFunc(val, func(r rune) bool { return r == ',' || r == ';' || r == '，' }) {
			kv := strings.SplitN(part, "=", 2)
			if len(kv) != 2 {
				kv = strings.SplitN(part, ":", 2)
			}
			if len(kv) == 2 {
				if c.Params == nil {
					c.Params = map[string]string{}
				}
				c.Params[strings.TrimSpace(kv[0])] = strings.TrimSpace(kv[1])
			}
		}
	case "expect":
		if f, ok := anyFloat(val); ok {
			c.ExpectedGainPct = f
		}
	case "kill":
		c.KillIf = val
	case "attempts":
		if n := anyInts(val); len(n) > 0 {
			c.MaxAttempts = n[0]
		}
	}
}

var familyCleanRe = regexp.MustCompile(`[^a-z0-9_]+`)

func normFamily(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	s = familyCleanRe.ReplaceAllString(s, "_")
	return strings.Trim(s, "_")
}

func firstNonEmpty(xs ...string) string {
	for _, x := range xs {
		if strings.TrimSpace(x) != "" {
			return strings.TrimSpace(x)
		}
	}
	return ""
}

func anyInts(v any) []int {
	var out []int
	switch t := v.(type) {
	case nil:
	case []any:
		for _, e := range t {
			out = append(out, anyInts(e)...)
		}
	case float64:
		out = append(out, int(t))
	case string:
		for _, m := range intRe.FindAllString(t, -1) {
			if n, err := strconv.Atoi(m); err == nil {
				out = append(out, n)
			}
		}
	}
	return out
}

func anyStrings(v any) []string {
	switch t := v.(type) {
	case string:
		if strings.TrimSpace(t) == "" {
			return nil
		}
		return []string{strings.TrimSpace(t)}
	case []any:
		var out []string
		for _, e := range t {
			out = append(out, anyStrings(e)...)
		}
		return out
	}
	return nil
}

func anyFloat(v any) (float64, bool) {
	switch t := v.(type) {
	case float64:
		return t, true
	case string:
		if m := numRe.FindString(t); m != "" {
			f, err := strconv.ParseFloat(m, 64)
			return f, err == nil
		}
	}
	return 0, false
}

// PromptText renders the card as the instruction block injected into the weak model's request.
func (c Card) PromptText() string {
	var b strings.Builder
	fmt.Fprintf(&b, "[EXTERNAL HYPOTHESIS %s] %s\n", c.ID, c.Title)
	if c.Family != "" {
		fmt.Fprintf(&b, "family: %s\n", c.Family)
	}
	if len(c.TargetCases) > 0 {
		fmt.Fprintf(&b, "target cases: %s\n", joinInts(c.TargetCases))
	}
	if c.Rationale != "" {
		fmt.Fprintf(&b, "why: %s\n", c.Rationale)
	}
	for i, s := range c.Steps {
		fmt.Fprintf(&b, "step %d: %s\n", i+1, s)
	}
	if len(c.Params) > 0 {
		fmt.Fprintf(&b, "params: %s\n", joinParams(c.Params))
	}
	fmt.Fprintf(&b, "attempt %d of %d for this hypothesis.\n", c.Attempts+1, c.maxAttempts())
	b.WriteString("Implement ONLY this hypothesis, one small change per proposal, as SEARCH/REPLACE edits " +
		"copied verbatim from the parent source. Do not rewrite the whole file. Do not touch tolerances, " +
		"timing, reference or check code.\n")
	return b.String()
}

func (c Card) maxAttempts() int {
	if c.MaxAttempts > 0 {
		return c.MaxAttempts
	}
	return DefaultMaxAttempts
}

func joinInts(xs []int) string {
	parts := make([]string, len(xs))
	for i, x := range xs {
		parts[i] = strconv.Itoa(x)
	}
	return strings.Join(parts, ",")
}

func joinParams(m map[string]string) string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sortStrings(keys)
	parts := make([]string, len(keys))
	for i, k := range keys {
		parts[i] = k + "=" + m[k]
	}
	return strings.Join(parts, ", ")
}
