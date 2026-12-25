package datarsi

import (
	"cmp"
	"context"
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

const (
	rsiLayerCandidate = "candidate"
	rsiWindow         = 5             // rounds that decide the state
	rsiMinRounds      = rsiWindow + 1 // fewer rounds cannot show a trend
)

// Layer states. Residual is the summed change of the last rsiWindow rounds, Peak the largest such sum.
const (
	RSIStateNoHistory = "NO HISTORY" // the ledger holds no rounds for this layer
	RSIStateWarming   = "WARMING"    // fewer than rsiMinRounds rounds
	RSIStateActive    = "ACTIVE"     // Residual is above half of Peak
	RSIStateNarrowing = "NARROWING"  // Residual fell to half of Peak or less
	RSIStateSettled   = "SETTLED"    // Residual is within the layer's tolerance
)

// RSICount is one named counter of a layer.
type RSICount struct {
	Label string  `json:"label"`
	Value float64 `json:"value"`
}

// RSILayer reports how one layer iterates and whether its changes are dying out.
type RSILayer struct {
	Key        string     `json:"key"`
	Name       string     `json:"name"`
	State      string     `json:"state"`
	Rounds     int        `json:"rounds"`
	Unit       string     `json:"unit"`
	Residual   float64    `json:"residual"`
	Peak       float64    `json:"peak"`
	Changes    []float64  `json:"changes"` // change per round, oldest first
	Counts     []RSICount `json:"counts"`
	Promotions int        `json:"promotions"`
	Latest     string     `json:"latest,omitempty"`

	lastScale float64 // eased height of the newest round while animating; 0 = full height
}

// RSIBoard is the five-layer view, lowest layer first.
type RSIBoard struct {
	Layers  []RSILayer `json:"layers"`
	Running bool       `json:"running"`
	Step    int        `json:"step"`  // history steps included
	Total   int        `json:"total"` // history steps recorded
	Replay  bool       `json:"replay,omitempty"`
}

type rsiEvent struct {
	layer, kind, subject string
	delta                float64
	at                   time.Time
}

// RSIHistory is the time-ordered record behind RSIBoard. Board(n) folds the first n steps, so a replay and
// the live view share one calculation.
type RSIHistory struct {
	events  []rsiEvent
	ends    []int              // ends[i] = events included after step i+1; events of one instant form one step
	base    map[string]float64 // counts that existed before the event history began
	running bool
}

// LoadRSIHistory joins the submissions already loaded in suite with the recorded RSI events of the same ledgers.
func LoadRSIHistory(ctx context.Context, dbInputs []string, campaignFilter string, suite BoardSuite) (RSIHistory, error) {
	h := RSIHistory{base: map[string]float64{}}
	selected := map[string]bool{}
	for _, c := range suite.Campaigns {
		selected[c.DBPath+"\x00"+c.CampaignID] = true
		h.running = h.running || hasPendingStep(c)
		h.events = append(h.events, candidateEvents(c)...)
	}
	paths, err := DiscoverLedgerDBPaths(dbInputs)
	if err != nil {
		return h, err
	}
	for _, p := range paths {
		keep := func(scope string) bool {
			return campaignFilter == "" || scope == "" || scope == "global" || selected[p+"\x00"+scope]
		}
		if err := h.addLedger(ctx, p, keep); err != nil {
			return h, fmt.Errorf("read RSI history %s: %w", p, err)
		}
	}
	slices.SortStableFunc(h.events, func(a, b rsiEvent) int { return a.at.Compare(b.at) })
	for i := range h.events {
		if i+1 == len(h.events) || !h.events[i+1].at.Equal(h.events[i].at) {
			h.ends = append(h.ends, i+1)
		}
	}
	return h, nil
}

// candidateEvents turns finished submissions into rounds. The change of a round is ln(new best / old best).
func candidateEvents(c CampaignBoard) []rsiEvent {
	var out []rsiEvent
	best := 1.0
	for _, s := range c.Steps {
		at, ok := parseTS(s.at)
		if !ok || s.State != store.SubmissionDone {
			continue
		}
		ev := rsiEvent{layer: rsiLayerCandidate, kind: "round", subject: fmt.Sprintf("#%d %s", s.Seq, s.Tag), at: at}
		switch {
		case s.Kind == "confirm_ok":
			ev.kind = "confirmed"
		case s.Kind == "confirm_fail":
			ev.kind = "flipped"
		case s.Purpose == "ablate" || s.Kind == "t0": // no attempt at a faster kernel was timed
			continue
		case s.RatchetSpeedup > best:
			ev.kind, ev.delta, best = "best", math.Log(s.RatchetSpeedup/best), s.RatchetSpeedup
		}
		out = append(out, ev)
	}
	return out
}

func (h *RSIHistory) addLedger(ctx context.Context, path string, keep func(scope string) bool) error {
	db, err := store.OpenReadOnly(path)
	if err != nil {
		return err
	}
	defer db.Close()
	evs, err := db.ListRSIEvents(ctx)
	if err != nil {
		return err
	}
	levels, err := db.ListRSILevels(ctx)
	if err != nil {
		return err
	}
	for _, lv := range levels {
		if keep(lv.Scope) {
			h.base[lv.Layer+"/"+lv.Kind] += lv.Value
		}
	}
	for _, ev := range evs {
		at, ok := parseTS(ev.CreatedAt)
		if !ok || !keep(ev.Scope) {
			continue
		}
		e := rsiEvent{layer: ev.Layer, kind: ev.Kind, subject: cmp.Or(ev.SubjectID, ev.Scope), delta: ev.Delta, at: at}
		if k := e.levelKey(); k != "" {
			h.base[k] -= ev.Delta
		}
		h.events = append(h.events, e)
	}
	return nil
}

// levelKey names the present-size counter that the event moves, or "" when no state table backs it.
func (e rsiEvent) levelKey() string {
	switch e.layer + "/" + e.kind {
	case "experience/add", "experience/retire", "experience/revive", "experience/remove":
		return "experience/active"
	case "experience/helpful", "experience/harmful", "failure/grow", "failure/escalate", "harness/adopt":
		return e.layer + "/" + e.kind
	}
	return ""
}

// Steps returns how many steps a replay has.
func (h RSIHistory) Steps() int { return len(h.ends) }

// Board folds the first n steps.
func (h RSIHistory) Board(n int) RSIBoard {
	n = clampInt(n, 0, len(h.ends))
	end := 0
	if n > 0 {
		end = h.ends[n-1]
	}
	sum, seen := map[string]float64{}, map[string]int{}
	for k, v := range h.base {
		sum[k] = v
	}
	rounds, latest, promos := map[string][]float64{}, map[string]string{}, map[string]int{}
	bump := func(layer string, change float64) { // adds to the open round, or opens the first one
		if r := rounds[layer]; len(r) > 0 {
			r[len(r)-1] += change
		} else {
			rounds[layer] = []float64{change}
		}
	}
	for _, e := range h.events[:end] {
		key := e.layer + "/" + e.kind
		seen[key]++
		if k := e.levelKey(); k != "" {
			sum[k] += e.delta
		}
		switch key {
		case "candidate/best", "candidate/round":
			rounds[e.layer] = append(rounds[e.layer], e.delta)
			// The playbook has no rounds of its own: each finished submission is one chance to change it.
			if len(rounds[store.RSILayerExperience]) > 0 {
				rounds[store.RSILayerExperience] = append(rounds[store.RSILayerExperience], 0)
			}
		case "experience/add", "experience/retire", "experience/revive", "experience/remove":
			bump(e.layer, 1)
		case "failure/scan":
			rounds[e.layer] = append(rounds[e.layer], 0)
		case "failure/grow":
			bump(e.layer, max(0, e.delta))
		case "harness/adopt", "harness/reject", "gate/pass", "gate/fail":
			rounds[e.layer] = append(rounds[e.layer], e.delta)
		}
		switch key {
		case "candidate/best", "experience/add", "experience/revive", "failure/escalate", "harness/adopt", "gate/apply":
			if e.delta > 0 {
				promos[e.layer]++
			}
		}
		if e.kind != "scan" {
			latest[e.layer] = e.kind + " " + e.subject
		}
	}
	count := func(label string, v float64) RSICount { return RSICount{label, v} }
	hits := func(key string) RSICount { return RSICount{key[slices.Index([]byte(key), '/')+1:], float64(seen[key])} }
	layer := func(key, name, unit string, tolerance float64, counts ...RSICount) RSILayer {
		l := RSILayer{Key: key, Name: name, Unit: unit, Changes: rounds[key], Counts: counts, Promotions: promos[key], Latest: latest[key]}
		l.Rounds = len(l.Changes)
		l.Residual, l.Peak, l.State = rsiConvergence(l.Changes, tolerance)
		return l
	}
	return RSIBoard{
		Step: n, Total: len(h.ends), Running: h.running && n == len(h.ends),
		Layers: []RSILayer{
			// Tolerance: 1% total gain is within timing noise; one playbook edit in five rounds is upkeep.
			layer(rsiLayerCandidate, "Candidates", "ln gain", 0.01,
				hits("candidate/best"), hits("candidate/confirmed"), hits("candidate/flipped")),
			layer(store.RSILayerExperience, "Playbook", "edits", 1,
				count("active", sum["experience/active"]), hits("experience/retire"),
				count("helpful", sum["experience/helpful"]), count("harmful", sum["experience/harmful"])),
			layer(store.RSILayerFailure, "Failure rules", "new failures", 0,
				count("failures", sum["failure/grow"]), count("escalated", sum["failure/escalate"])),
			layer(store.RSILayerHarness, "Harness", "adoptions", 0,
				count("adopted", sum["harness/adopt"]), hits("harness/reject")),
			layer(store.RSILayerGate, "Memory gate", "regressions", 0,
				hits("gate/pass"), hits("gate/fail"), hits("gate/apply"), hits("gate/evict")),
		},
	}
}

// rsiConvergence compares the last window of changes with the largest window in the history.
func rsiConvergence(changes []float64, tolerance float64) (residual, peak float64, state string) {
	for i := range changes {
		residual = 0
		for _, c := range changes[max(0, i+1-rsiWindow) : i+1] {
			residual += c
		}
		peak = max(peak, residual)
	}
	switch {
	case len(changes) == 0:
		state = RSIStateNoHistory
	case len(changes) < rsiMinRounds:
		state = RSIStateWarming
	case residual <= tolerance:
		state = RSIStateSettled
	case residual <= peak/2:
		state = RSIStateNarrowing
	default:
		state = RSIStateActive
	}
	return residual, peak, state
}
