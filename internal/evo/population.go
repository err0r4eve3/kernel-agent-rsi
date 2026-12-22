package evo

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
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

// TotalMs sums all tracked wall-clock stages.
func (t PhaseTiming) TotalMs() int64 {
	return t.LLMMs + t.CompileMs + t.CheckMs + t.BenchMs + t.OverheadMs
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

// BranchTask describes one (parent node, untried strategy) pair emitted by beam search.
type BranchTask struct {
	Parent   *Node
	Strategy string
}

// PopulationConfig tunes FunSearch islands/clusters/annealing, MaxKernel beam gate,
// PyGlove regularized evolution age window, and AlphaEvolve dual-speed Cascade.
type PopulationConfig struct {
	NumIslands          int
	ResetInterval       int
	TempInit            float64
	TempPeriod          int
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
		TempInit:            0.1,
		TempPeriod:          10,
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

func (c *cluster) sampleSimpler(rng *rand.Rand) *Node {
	if len(c.programs) == 1 {
		return c.programs[0]
	}
	minL := c.programs[0].CodeLen
	maxL := c.programs[0].CodeLen
	for _, p := range c.programs[1:] {
		if p.CodeLen < minL {
			minL = p.CodeLen
		}
		if p.CodeLen > maxL {
			maxL = p.CodeLen
		}
	}
	// FunSearch simplicity bias: softmax(-normalized_lengths, T=1.0).
	logits := make([]float64, len(c.programs))
	denom := float64(maxL-minL) + 1e-6
	if maxL == minL {
		return c.programs[rng.Intn(len(c.programs))]
	}
	for i, p := range c.programs {
		norm := float64(p.CodeLen-minL) / denom
		logits[i] = -norm
	}
	probs := softmax(logits, 1.0)
	return c.programs[sampleCategorical(rng, probs)]
}

type island struct {
	id          int
	clusters    map[string]*cluster
	numPrograms int
	bestScore   float64
	bestNode    *Node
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
	isl.numPrograms++
	if n.Objective > isl.bestScore {
		isl.bestScore = n.Objective
		isl.bestNode = n
	}
}

// Population manages FunSearch islands/clusters, MaxKernel search graph & beam gate,
// PyGlove aging eviction, and AlphaEvolve dual-speed model escalation.
type Population struct {
	cfg           PopulationConfig
	rng           *rand.Rand
	nodes         []*Node
	byID          map[string]*Node
	islands       []*island
	triedStrategy map[string]bool
	bestNode      *Node
	seq           int
	plateauTurns  int
	resetsCount   int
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
	if cfg.TempInit <= 0 {
		cfg.TempInit = def.TempInit
	}
	if cfg.TempPeriod <= 0 {
		cfg.TempPeriod = def.TempPeriod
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
		cfg:           cfg,
		rng:           rand.New(rand.NewSource(cfg.Seed)),
		byID:          make(map[string]*Node),
		islands:       islands,
		triedStrategy: make(map[string]bool),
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

// PlateauTurns returns consecutive recorded evaluations without improving Best.
func (p *Population) PlateauTurns() int { return p.plateauTurns }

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
	if cp.Strategy != "" && cp.ParentID != "" {
		p.triedStrategy[cp.ParentID+"|"+cp.Strategy] = true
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
		isl.numPrograms = 0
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
				isl.numPrograms++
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

// IslandTemperature exposes FunSearch's cyclic annealing schedule for islandID.
func (p *Population) IslandTemperature(islandID int) float64 {
	if islandID < 0 {
		islandID = 0
	}
	isl := p.islands[islandID%len(p.islands)]
	period := p.cfg.TempPeriod
	rem := isl.numPrograms % period
	temp := p.cfg.TempInit * (1.0 - float64(rem)/float64(period))
	if temp < 1e-4 {
		temp = 1e-4
	}
	return temp
}

// SamplePromptBatch selects up to k programs from islandID via annealed cluster softmax
// and intra-cluster simplicity bias, sorted ascending by Objective for _v0 -> _v1 prompting.
func (p *Population) SamplePromptBatch(islandID, k int) []*Node {
	if k <= 0 {
		k = 2
	}
	if islandID < 0 {
		islandID = 0
	}
	isl := p.islands[islandID%len(p.islands)]
	if len(isl.clusters) == 0 {
		if p.bestNode != nil {
			return []*Node{p.bestNode}
		}
		return nil
	}
	sigs := make([]string, 0, len(isl.clusters))
	for s := range isl.clusters {
		sigs = append(sigs, s)
	}
	sort.Strings(sigs)

	scores := make([]float64, len(sigs))
	for i, s := range sigs {
		scores[i] = isl.clusters[s].score
	}
	probs := softmax(scores, p.IslandTemperature(islandID))

	take := k
	if take > len(sigs) {
		take = len(sigs)
	}
	picked := make([]*Node, 0, take)
	chosen := make(map[string]bool)
	for attempt := 0; attempt < take*6 && len(picked) < take; attempt++ {
		idx := sampleCategorical(p.rng, probs)
		sig := sigs[idx]
		if chosen[sig] && len(chosen) < len(sigs) {
			continue
		}
		chosen[sig] = true
		picked = append(picked, isl.clusters[sig].sampleSimpler(p.rng))
	}
	sort.Slice(picked, func(i, j int) bool {
		if picked[i].Objective != picked[j].Objective {
			return picked[i].Objective < picked[j].Objective
		}
		return picked[i].CodeLen > picked[j].CodeLen
	})
	return picked
}

// FormatProgressivePrompt emits FunSearch's ascending _v0 -> _v1 -> ... -> _vN few-shot context.
func FormatProgressivePrompt(nodes []*Node) string {
	var sb strings.Builder
	for i, n := range nodes {
		if i == 0 {
			sb.WriteString(fmt.Sprintf("// variant_v%d (id=%s, objective=%.3f, len=%d)\n", i, n.ID, n.Objective, n.CodeLen))
		} else {
			sb.WriteString(fmt.Sprintf("// variant_v%d: Improved version of variant_v%d (id=%s, objective=%.3f, len=%d, strategy=%s)\n",
				i, i-1, n.ID, n.Objective, n.CodeLen, n.Strategy))
		}
		if strings.TrimSpace(n.Code) != "" {
			sb.WriteString(n.Code)
			if !strings.HasSuffix(n.Code, "\n") {
				sb.WriteByte('\n')
			}
		}
		sb.WriteByte('\n')
	}
	sb.WriteString(fmt.Sprintf("// variant_v%d: Propose an improved version of variant_v%d.\n", len(nodes), maxInt(0, len(nodes)-1)))
	return sb.String()
}

// BeamFrontier returns top BeamWidth valid, non-regressed nodes ordered by Objective descending.
func (p *Population) BeamFrontier() []*Node {
	var valid []*Node
	for _, n := range p.nodes {
		if n.Valid && !n.Regressed {
			valid = append(valid, n)
		}
	}
	sort.Slice(valid, func(i, j int) bool {
		if valid[i].Objective != valid[j].Objective {
			return valid[i].Objective > valid[j].Objective
		}
		return valid[i].CodeLen < valid[j].CodeLen
	})
	if len(valid) > p.cfg.BeamWidth {
		valid = valid[:p.cfg.BeamWidth]
	}
	return valid
}

// SelectBeamBranches assigns up to branchesPerNode untried strategies per frontier node
// (distilled from MaxKernel auto_search/algorithms/beam_search.py).
func (p *Population) SelectBeamBranches(strategies []string, branchesPerNode int) []BranchTask {
	if branchesPerNode <= 0 {
		branchesPerNode = 2
	}
	frontier := p.BeamFrontier()
	var tasks []BranchTask
	for _, node := range frontier {
		added := 0
		for _, strat := range strategies {
			if added >= branchesPerNode {
				break
			}
			key := node.ID + "|" + strat
			if p.triedStrategy[key] {
				continue
			}
			tasks = append(tasks, BranchTask{Parent: node, Strategy: strat})
			added++
		}
	}
	return tasks
}

// ResumeFromNode returns any historical node for branching (MaxKernel --resume_node_id).
func (p *Population) ResumeFromNode(nodeID string) (*Node, error) {
	n, ok := p.byID[nodeID]
	if !ok {
		return nil, fmt.Errorf("node %q not found in population", nodeID)
	}
	return n, nil
}

// SaveNodeToStore persists node n into SQLite search_nodes.
func (p *Population) SaveNodeToStore(ctx context.Context, db *store.DB, campaignID string, n Node) error {
	dnaJSON, err := n.DNA.EncodeJSON()
	if err != nil {
		return err
	}
	caseJSON, err := json.Marshal(n.CaseSpeedups)
	if err != nil {
		return err
	}
	timingJSON, err := json.Marshal(n.Timing)
	if err != nil {
		return err
	}
	hash := ""
	if n.Code != "" {
		sum := sha256.Sum256([]byte(n.Code))
		hash = hex.EncodeToString(sum[:])
	}
	codeLen := n.CodeLen
	if codeLen == 0 {
		codeLen = len(n.Code)
	}
	return db.UpsertSearchNode(ctx, store.SearchNodeRecord{
		CampaignID:       campaignID,
		NodeID:           n.ID,
		ParentID:         n.ParentID,
		IslandID:         n.Island,
		ClusterSig:       n.ClusterSig,
		Family:           n.Family,
		Strategy:         n.Strategy,
		DNAJSON:          dnaJSON,
		CodeHash:         hash,
		CodeLen:          codeLen,
		Depth:            n.Depth,
		SpeedupPct:       n.Objective,
		Valid:            n.Valid,
		Regressed:        n.Regressed,
		Visits:           n.Visits,
		TotalValue:       n.TotalValue,
		CaseSpeedupsJSON: string(caseJSON),
		PhaseTimingJSON:  string(timingJSON),
		Seq:              n.Seq,
	})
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
		// Replay directly without re-triggering side-effect resets against historical seq.
		node := &n
		p.nodes = append(p.nodes, node)
		p.byID[node.ID] = node
		if node.Seq >= p.seq {
			p.seq = node.Seq + 1
		}
		if node.ParentID != "" && node.Strategy != "" {
			p.triedStrategy[node.ParentID+"|"+node.Strategy] = true
		}
		if node.Valid && !node.Regressed {
			islIdx := node.Island % len(p.islands)
			if islIdx < 0 {
				islIdx = 0
			}
			p.islands[islIdx].register(node)
			if p.bestNode == nil || node.Objective > p.bestNode.Objective {
				p.bestNode = node
			}
		}
	}
	return nil
}

func softmax(logits []float64, temp float64) []float64 {
	if len(logits) == 0 {
		return nil
	}
	if temp <= 1e-6 {
		temp = 1e-6
	}
	maxV := logits[0] / temp
	for _, v := range logits[1:] {
		if sv := v / temp; sv > maxV {
			maxV = sv
		}
	}
	probs := make([]float64, len(logits))
	sum := 0.0
	for i, v := range logits {
		e := math.Exp((v / temp) - maxV)
		probs[i] = e
		sum += e
	}
	if sum <= 0 || math.IsNaN(sum) || math.IsInf(sum, 0) {
		for i := range probs {
			probs[i] = 1.0 / float64(len(probs))
		}
		return probs
	}
	for i := range probs {
		probs[i] /= sum
	}
	return probs
}

func sampleCategorical(rng *rand.Rand, probs []float64) int {
	u := rng.Float64()
	cum := 0.0
	for i, pr := range probs {
		cum += pr
		if u <= cum {
			return i
		}
	}
	return len(probs) - 1
}
