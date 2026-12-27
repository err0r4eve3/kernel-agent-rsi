package evo

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"sort"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// PhaseTiming tracks per-stage wall time and token usage (distilled from MaxKernel timing_callbacks.py).
type PhaseTiming struct {
	LLMMs            int64 `json:"llm_ms,omitempty"`
	CompileMs        int64 `json:"compile_ms,omitempty"`
	CheckMs          int64 `json:"check_ms,omitempty"`
	BenchMs          int64 `json:"bench_ms,omitempty"`
	OverheadMs       int64 `json:"overhead_ms,omitempty"`
	PromptTokens     int   `json:"prompt_tokens,omitempty"`
	CompletionTokens int   `json:"completion_tokens,omitempty"`
}

// Node represents one candidate in the unified FunSearch + MaxKernel + PyGlove archive.
type Node struct {
	ID           string          `json:"id"`
	ParentID     string          `json:"parent_id,omitempty"`
	Island       int             `json:"island"`
	Family       string          `json:"family,omitempty"`
	Strategy     string          `json:"strategy,omitempty"`
	Code         string          `json:"code,omitempty"`
	CodeLen      int             `json:"code_len"`
	DNA          DNA             `json:"dna,omitempty"`
	CaseSpeedups map[int]float64 `json:"case_speedups,omitempty"`
	Objective    float64         `json:"objective"`
	Valid        bool            `json:"valid"`
	Regressed    bool            `json:"regressed,omitempty"`
	Depth        int             `json:"depth"`
	Visits       int             `json:"visits"`
	TotalValue   float64         `json:"total_value"`
	Timing       PhaseTiming     `json:"timing,omitempty"`
	Seq          int             `json:"seq"`
	ClusterSig   string          `json:"cluster_sig,omitempty"`
}

// PopulationConfig tunes FunSearch islands/clusters/annealing, MaxKernel beam gate,
// PyGlove regularized evolution age window, and AlphaEvolve dual-speed Cascade.
type PopulationConfig struct {
	NumIslands          int
	ResetInterval       int
	KeepFactor          float64 // MaxKernel parent regression gate (e.g. 1.0 requires beating parent)
	EnforceBeamGate     bool    // when true, nodes failing KeepFactor are marked Regressed
	BeamWidth           int
	MaxPopulationAge    int // >0 enables PyGlove Regularized Evolution aging eviction
	CascadePlateauTurns int // AlphaEvolve plateau turns before escalating "fast" -> "strong"
	SigQuantStep        float64
	Seed                int64
}

// DefaultPopulationConfig returns sensible defaults combining the four frameworks.
func DefaultPopulationConfig() PopulationConfig {
	return PopulationConfig{
		NumIslands:          4,
		ResetInterval:       20,
		KeepFactor:          1.0,
		EnforceBeamGate:     false,
		BeamWidth:           3,
		MaxPopulationAge:    0,
		CascadePlateauTurns: 3,
		SigQuantStep:        0.5,
		Seed:                42,
	}
}

type cluster struct {
	sig      string
	score    float64
	programs []*Node
}

type island struct {
	id        int
	clusters  map[string]*cluster
	bestScore float64
	bestNode  *Node
}

func newIsland(id int) *island {
	return &island{
		id:        id,
		clusters:  make(map[string]*cluster),
		bestScore: math.Inf(-1),
	}
}

func (isl *island) register(n *Node) {
	sig := n.ClusterSig
	cl, ok := isl.clusters[sig]
	if !ok {
		cl = &cluster{sig: sig, score: n.Objective}
		isl.clusters[sig] = cl
	}
	cl.programs = append(cl.programs, n)
	if n.Objective > cl.score {
		cl.score = n.Objective
	}
	if n.Objective > isl.bestScore {
		isl.bestScore = n.Objective
		isl.bestNode = n
	}
}

// Population manages FunSearch islands/clusters, MaxKernel search graph & beam gate,
// PyGlove aging eviction, and AlphaEvolve dual-speed model escalation.
type Population struct {
	cfg          PopulationConfig
	rng          *rand.Rand
	nodes        []*Node
	byID         map[string]*Node
	islands      []*island
	bestNode     *Node
	seq          int
	plateauTurns int
	resetsCount  int
}

// NewPopulation initializes a Population archive.
func NewPopulation(cfg PopulationConfig) *Population {
	def := DefaultPopulationConfig()
	if cfg.NumIslands <= 0 {
		cfg.NumIslands = def.NumIslands
	}
	if cfg.ResetInterval <= 0 {
		cfg.ResetInterval = def.ResetInterval
	}
	if cfg.KeepFactor <= 0 {
		cfg.KeepFactor = def.KeepFactor
	}
	if cfg.BeamWidth <= 0 {
		cfg.BeamWidth = def.BeamWidth
	}
	if cfg.CascadePlateauTurns <= 0 {
		cfg.CascadePlateauTurns = def.CascadePlateauTurns
	}
	if cfg.SigQuantStep <= 0 {
		cfg.SigQuantStep = def.SigQuantStep
	}
	if cfg.Seed == 0 {
		cfg.Seed = def.Seed
	}
	islands := make([]*island, cfg.NumIslands)
	for i := range islands {
		islands[i] = newIsland(i)
	}
	return &Population{
		cfg:     cfg,
		rng:     rand.New(rand.NewSource(cfg.Seed)),
		byID:    make(map[string]*Node),
		islands: islands,
	}
}

// Signature builds FunSearch's canonical multi-case score signature using quantized bins.
func (p *Population) Signature(caseSpeedups map[int]float64) string {
	if len(caseSpeedups) == 0 {
		return "scalar"
	}
	keys := make([]int, 0, len(caseSpeedups))
	for k := range caseSpeedups {
		keys = append(keys, k)
	}
	sort.Ints(keys)
	step := p.cfg.SigQuantStep
	parts := make([]string, len(keys))
	for i, k := range keys {
		q := math.Round(caseSpeedups[k]/step) * step
		parts[i] = strconv.Itoa(k) + ":" + strconv.FormatFloat(q, 'f', 1, 64)
	}
	return strings.Join(parts, ",")
}

// Best returns the highest-objective valid, non-regressed node.
func (p *Population) Best() *Node { return p.bestNode }

// ResetsCount returns how many times ResetWeakIslands has fired.
func (p *Population) ResetsCount() int { return p.resetsCount }

// CascadeTier implements AlphaEvolve's dual-speed LLM selection ("fast" vs "strong").
func (p *Population) CascadeTier() string {
	if p.plateauTurns >= p.cfg.CascadePlateauTurns {
		return "strong"
	}
	return "fast"
}

// Record inserts a node into the full lineage graph and, if valid and passing the optional
// MaxKernel Parent Regression Gate, admits it into its island cluster.
func (p *Population) Record(n Node) (accepted bool, reason string) {
	cp := n
	if cp.CodeLen == 0 && cp.Code != "" {
		cp.CodeLen = len(cp.Code)
	}
	if cp.Visits <= 0 {
		cp.Visits = 1
	}
	if cp.Seq == 0 {
		cp.Seq = p.seq
		p.seq++
	} else if cp.Seq >= p.seq {
		p.seq = cp.Seq + 1
	}
	if cp.ClusterSig == "" {
		if len(cp.CaseSpeedups) > 0 {
			cp.ClusterSig = p.Signature(cp.CaseSpeedups)
		} else {
			q := math.Round(cp.Objective/p.cfg.SigQuantStep) * p.cfg.SigQuantStep
			cp.ClusterSig = "obj:" + strconv.FormatFloat(q, 'f', 1, 64)
		}
	}
	if cp.ParentID != "" {
		if parent, ok := p.byID[cp.ParentID]; ok {
			if cp.Depth == 0 {
				cp.Depth = parent.Depth + 1
			}
			// MaxKernel Parent Regression Gate: keep lineage node but block regressed branches from beam/clusters.
			if p.cfg.EnforceBeamGate && cp.Valid && parent.Valid && parent.Objective > 0 {
				threshold := parent.Objective * p.cfg.KeepFactor
				if cp.Objective <= threshold {
					cp.Regressed = true
					reason = fmt.Sprintf("parent regression gate: %.3f <= %.3f (parent %.3f * keep_factor %.2f)",
						cp.Objective, threshold, parent.Objective, p.cfg.KeepFactor)
				}
			}
			parent.Visits++
			if cp.Valid && cp.Objective > 0 {
				parent.TotalValue += cp.Objective
			}
		}
	}

	node := &cp
	p.nodes = append(p.nodes, node)
	p.byID[node.ID] = node

	if !node.Valid {
		p.plateauTurns++
		if reason == "" {
			reason = "invalid candidate"
		}
		return false, reason
	}
	if node.Regressed {
		p.plateauTurns++
		return false, reason
	}

	islIdx := node.Island % len(p.islands)
	if islIdx < 0 {
		islIdx = 0
	}
	p.islands[islIdx].register(node)

	if p.bestNode == nil || node.Objective > p.bestNode.Objective {
		p.bestNode = node
		p.plateauTurns = 0
	} else {
		p.plateauTurns++
	}

	if p.cfg.MaxPopulationAge > 0 {
		p.evictAged()
	}
	if p.cfg.ResetInterval > 0 && p.seq > 0 && p.seq%p.cfg.ResetInterval == 0 {
		p.ResetWeakIslands()
	}
	return true, "accepted"
}

// evictAged removes old non-elite members from clusters (PyGlove Regularized Evolution)
// and recomputes island statistics so ResetWeakIslands never resurrects evicted nodes.
func (p *Population) evictAged() {
	cutoff := p.seq - p.cfg.MaxPopulationAge
	for _, isl := range p.islands {
		isl.bestScore = math.Inf(-1)
		isl.bestNode = nil
		for sig, cl := range isl.clusters {
			kept := cl.programs[:0]
			for _, pr := range cl.programs {
				if pr.Seq >= cutoff || (p.bestNode != nil && pr.ID == p.bestNode.ID) {
					kept = append(kept, pr)
				}
			}
			if len(kept) == 0 {
				delete(isl.clusters, sig)
				continue
			}
			cl.programs = kept
			cl.score = math.Inf(-1)
			for _, pr := range kept {
				if pr.Objective > cl.score {
					cl.score = pr.Objective
				}
				if isl.bestNode == nil || pr.Objective > isl.bestScore {
					isl.bestScore = pr.Objective
					isl.bestNode = pr
				}
			}
		}
	}
}

// ResetWeakIslands drops the bottom half of islands (by bestScore) and reseeds them
// with elites drawn from the winning half (distilled from FunSearch ProgramsDatabase.reset_islands).
func (p *Population) ResetWeakIslands() int {
	n := len(p.islands)
	if n < 2 {
		return 0
	}
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool {
		return p.islands[order[i]].bestScore < p.islands[order[j]].bestScore
	})
	half := n / 2
	survivors := order[half:]
	resetCount := 0
	for _, weakIdx := range order[:half] {
		donorIdx := survivors[p.rng.Intn(len(survivors))]
		donor := p.islands[donorIdx].bestNode
		p.islands[weakIdx] = newIsland(weakIdx)
		if donor != nil {
			seedCopy := *donor
			seedCopy.Island = weakIdx
			p.islands[weakIdx].register(&seedCopy)
			resetCount++
		}
	}
	p.resetsCount++
	return resetCount
}

// LoadFromStore replays persisted search nodes from SQLite into the Population.
func (p *Population) LoadFromStore(ctx context.Context, db *store.DB, campaignID string) error {
	recs, err := db.ListSearchNodes(ctx, campaignID)
	if err != nil {
		return err
	}
	for _, r := range recs {
		dna, err := DecodeDNAJSON(r.DNAJSON)
		if err != nil {
			return err
		}
		var caseMap map[int]float64
		if strings.TrimSpace(r.CaseSpeedupsJSON) != "" && r.CaseSpeedupsJSON != "null" {
			_ = json.Unmarshal([]byte(r.CaseSpeedupsJSON), &caseMap)
		}
		var timing PhaseTiming
		if strings.TrimSpace(r.PhaseTimingJSON) != "" && r.PhaseTimingJSON != "null" {
			_ = json.Unmarshal([]byte(r.PhaseTimingJSON), &timing)
		}
		n := Node{
			ID:           r.NodeID,
			ParentID:     r.ParentID,
			Island:       r.IslandID,
			ClusterSig:   r.ClusterSig,
			Family:       r.Family,
			Strategy:     r.Strategy,
			DNA:          dna,
			CodeLen:      r.CodeLen,
			CaseSpeedups: caseMap,
			Objective:    r.SpeedupPct,
			Valid:        r.Valid,
			Regressed:    r.Regressed,
			Depth:        r.Depth,
			Visits:       r.Visits,
			TotalValue:   r.TotalValue,
			Timing:       timing,
			Seq:          r.Seq,
		}
		improved := false
		// Replay directly without re-triggering side-effect resets against historical seq.
		node := &n
		p.nodes = append(p.nodes, node)
		p.byID[node.ID] = node
		if node.Seq >= p.seq {
			p.seq = node.Seq + 1
		}
		if node.Valid && !node.Regressed {
			islIdx := node.Island % len(p.islands)
			if islIdx < 0 {
				islIdx = 0
			}
			p.islands[islIdx].register(node)
			if p.bestNode == nil || node.Objective > p.bestNode.Objective {
				p.bestNode, improved = node, true
			}
		}
		if p.plateauTurns++; improved {
			p.plateauTurns = 0
		}
	}
	return nil
}
