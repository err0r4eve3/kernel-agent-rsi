package evo

import (
	"hash/fnv"
	"math"
	"math/rand"
	"sort"
	"strings"
	"sync"
	"unicode"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
)

// stripCommentsForShingles drops C/C++ line and block comments so comment-only edits
// cannot spoof ShinkaEvolve novelty rejection.
func stripCommentsForShingles(code string) string {
	var b strings.Builder
	b.Grow(len(code))
	n := len(code)
	isPy := patch.IsPython(code)
	for i := 0; i < n; {
		if !isPy && i+1 < n && code[i] == '/' && code[i+1] == '/' {
			for i < n && code[i] != '\n' {
				i++
			}
			b.WriteByte(' ')
			continue
		}
		if !isPy && i+1 < n && code[i] == '/' && code[i+1] == '*' {
			i += 2
			for i+1 < n && !(code[i] == '*' && code[i+1] == '/') {
				i++
			}
			if i+1 < n {
				i += 2
			}
			b.WriteByte(' ')
			continue
		}
		b.WriteByte(code[i])
		i++
	}
	return b.String()
}

func tokenizeCode(code string) []string {
	clean := stripCommentsForShingles(code)
	var toks []string
	var cur strings.Builder
	flush := func() {
		if cur.Len() > 0 {
			toks = append(toks, cur.String())
			cur.Reset()
		}
	}
	for _, r := range clean {
		switch {
		case unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_':
			cur.WriteRune(r)
		case unicode.IsSpace(r):
			flush()
		default:
			flush()
			toks = append(toks, string(r))
		}
	}
	flush()
	return toks
}

// TokenShingles extracts k-gram token FNV-1a 64-bit hashes (default k=4).
func TokenShingles(code string, k int) map[uint64]struct{} {
	if k <= 0 {
		k = 4
	}
	toks := tokenizeCode(code)
	out := make(map[uint64]struct{})
	if len(toks) == 0 {
		return out
	}
	if len(toks) < k {
		h := fnv.New64a()
		for _, t := range toks {
			_, _ = h.Write([]byte(t))
			_, _ = h.Write([]byte{0})
		}
		out[h.Sum64()] = struct{}{}
		return out
	}
	for i := 0; i <= len(toks)-k; i++ {
		h := fnv.New64a()
		for j := 0; j < k; j++ {
			_, _ = h.Write([]byte(toks[i+j]))
			_, _ = h.Write([]byte{0})
		}
		out[h.Sum64()] = struct{}{}
	}
	return out
}

// CodeJaccardSimilarity returns the [0, 1] lexical k-gram overlap between two kernel snippets.
func CodeJaccardSimilarity(a, b string, k int) float64 {
	sa := TokenShingles(a, k)
	sb := TokenShingles(b, k)
	if len(sa) == 0 && len(sb) == 0 {
		return 1.0
	}
	if len(sa) == 0 || len(sb) == 0 {
		return 0.0
	}
	if len(sa) > len(sb) {
		sa, sb = sb, sa
	}
	inter := 0
	for h := range sa {
		if _, ok := sb[h]; ok {
			inter++
		}
	}
	union := len(sa) + len(sb) - inter
	if union == 0 {
		return 0.0
	}
	return float64(inter) / float64(union)
}

// NoveltyGate implements ShinkaEvolve (ICLR 2026) code novelty rejection-sampling.
type NoveltyGate struct {
	K             int
	MaxSimilarity float64
}

// Check returns novel=false when candidate matches any archived program at or above MaxSimilarity.
func (g NoveltyGate) Check(candidate string, archive []string) (novel bool, maxSim float64, nearestIdx int) {
	k := g.K
	if k <= 0 {
		k = 4
	}
	thresh := g.MaxSimilarity
	if thresh <= 0 {
		thresh = 0.90
	}
	nearestIdx = -1
	for i, prev := range archive {
		sim := CodeJaccardSimilarity(candidate, prev, k)
		if sim > maxSim {
			maxSim = sim
			nearestIdx = i
		}
	}
	return maxSim < thresh, maxSim, nearestIdx
}

// BehaviorCoords captures KernelFoundry (ICML 2026) hardware-aware MAP-Elites coordinates.
type BehaviorCoords struct {
	RegBucket    int    `json:"reg_bucket"`    // 0:<64, 1:64..127, 2:128..191, 3:>=192
	SMEMBucket   int    `json:"smem_bucket"`   // 0:<=16KiB, 1:<=32KiB, 2:<=48KiB, 3:>48KiB
	TacticFamily string `json:"tactic_family"` // e.g. "split_kv", "direct_frag", "vec4"
}

// BucketizeBehavior maps raw register/shared-memory usage to discrete occupancy-aligned buckets.
func BucketizeBehavior(regsPerThread, smemBytes int, tactic string) BehaviorCoords {
	rb := 3
	switch {
	case regsPerThread < 64:
		rb = 0
	case regsPerThread < 128:
		rb = 1
	case regsPerThread < 192:
		rb = 2
	}
	sb := 3
	switch {
	case smemBytes <= 16*1024:
		sb = 0
	case smemBytes <= 32*1024:
		sb = 1
	case smemBytes <= 48*1024:
		sb = 2
	}
	if strings.TrimSpace(tactic) == "" {
		tactic = "default"
	}
	return BehaviorCoords{
		RegBucket:    rb,
		SMEMBucket:   sb,
		TacticFamily: strings.ToLower(strings.TrimSpace(tactic)),
	}
}

// BehaviorGrid retains the best valid candidate per hardware behavior cell.
type BehaviorGrid struct {
	mu    sync.RWMutex
	cells map[BehaviorCoords]*Node
}

// NewBehaviorGrid creates an empty hardware-behavior MAP-Elites archive.
func NewBehaviorGrid() *BehaviorGrid {
	return &BehaviorGrid{cells: make(map[BehaviorCoords]*Node)}
}

// Insert places node into coords if valid and strictly better than the current occupant.
func (g *BehaviorGrid) Insert(node *Node, coords BehaviorCoords) bool {
	if node == nil || !node.Valid || node.Regressed || math.IsNaN(node.Objective) || math.IsInf(node.Objective, 0) {
		return false
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if cur, ok := g.cells[coords]; ok && cur.Objective >= node.Objective {
		return false
	}
	g.cells[coords] = node
	return true
}

// Elites returns all cell champions sorted by objective descending.
func (g *BehaviorGrid) Elites() []*Node {
	g.mu.RLock()
	defer g.mu.RUnlock()
	out := make([]*Node, 0, len(g.cells))
	for _, n := range g.cells {
		out = append(out, n)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Objective != out[j].Objective {
			return out[i].Objective > out[j].Objective
		}
		return out[i].ID < out[j].ID
	})
	return out
}

// SampleElite uniformly picks one surviving behavior-cell champion.
func (g *BehaviorGrid) SampleElite(rng *rand.Rand) *Node {
	elites := g.Elites()
	if len(elites) == 0 {
		return nil
	}
	if rng == nil {
		return elites[0]
	}
	return elites[rng.Intn(len(elites))]
}

// ParetoFrontByCase returns non-dominated valid nodes across per-case speedups
// plus the single-case champion map for router synthesis / orthogonal crossover.
func ParetoFrontByCase(nodes []*Node) (front []*Node, perCaseBest map[int]*Node) {
	perCaseBest = make(map[int]*Node)
	var valid []*Node
	for _, n := range nodes {
		if n == nil || !n.Valid || n.Regressed || len(n.CaseSpeedups) == 0 {
			continue
		}
		valid = append(valid, n)
		for cid, sp := range n.CaseSpeedups {
			if cur, ok := perCaseBest[cid]; !ok || sp > cur.CaseSpeedups[cid] {
				perCaseBest[cid] = n
			}
		}
	}
	seen := make(map[string]bool)
	for i, a := range valid {
		dominated := false
		for j, b := range valid {
			if i == j {
				continue
			}
			if strictlyDominates(b.CaseSpeedups, a.CaseSpeedups) {
				dominated = true
				break
			}
		}
		if !dominated && !seen[a.ID] {
			seen[a.ID] = true
			front = append(front, a)
		}
	}
	sort.Slice(front, func(i, j int) bool { return front[i].ID < front[j].ID })
	return front, perCaseBest
}

func strictlyDominates(b, a map[int]float64) bool {
	strictBetter := false
	for cid, va := range a {
		if math.IsNaN(va) {
			return false
		}
		vb, ok := b[cid]
		if !ok || math.IsNaN(vb) || vb < va {
			return false
		}
		if vb > va {
			strictBetter = true
		}
	}
	return strictBetter
}

// EntropicUtility computes TTT-Discover's numerically stable entropic objective:
// J_beta = (1/beta) * log(mean(exp(beta * r_i))). As beta -> 0, it converges to the mean;
// larger beta exponentially favors rare tail breakthroughs.
func EntropicUtility(rewards []float64, beta float64) float64 {
	var finite []float64
	for _, r := range rewards {
		if !math.IsNaN(r) && !math.IsInf(r, 0) {
			finite = append(finite, r)
		}
	}
	if len(finite) == 0 {
		return 0.0
	}
	if math.Abs(beta) < 1e-6 {
		sum := 0.0
		for _, r := range finite {
			sum += r
		}
		return sum / float64(len(finite))
	}
	maxScaled := beta * finite[0]
	for _, r := range finite[1:] {
		if sr := beta * r; sr > maxScaled {
			maxScaled = sr
		}
	}
	sumExp := 0.0
	for _, r := range finite {
		sumExp += math.Exp(beta*r - maxScaled)
	}
	return (maxScaled + math.Log(sumExp/float64(len(finite)))) / beta
}

// EntropicPUCTScore combines TTT-Discover entropic utility with PUCT exploration bonus.
func EntropicPUCTScore(rewards []float64, prior float64, visits, parentVisits int, beta, cPUCT float64) float64 {
	u := EntropicUtility(rewards, beta)
	if visits < 0 {
		visits = 0
	}
	if parentVisits < 1 {
		parentVisits = 1
	}
	return u + cPUCT*prior*math.Sqrt(float64(parentVisits))/float64(1+visits)
}

// SearchPolicy defines an Arbor-style pluggable parent selection strategy.
type SearchPolicy interface {
	Name() string
	SelectParent(nodes []*Node, rng *rand.Rand) *Node
}

// EntropicPUCTPolicy selects parents optimizing tail-weighted entropic utility + exploration.
type EntropicPUCTPolicy struct {
	Beta  float64
	CPUCT float64
}

func (p EntropicPUCTPolicy) Name() string { return "entropic_puct" }

func (p EntropicPUCTPolicy) SelectParent(nodes []*Node, _ *rand.Rand) *Node {
	beta := p.Beta
	if beta == 0 {
		beta = 2.0
	}
	c := p.CPUCT
	if c == 0 {
		c = 1.0
	}
	totalVisits := 0
	for _, n := range nodes {
		if n != nil && n.Valid && !n.Regressed {
			v := n.Visits
			if v < 1 {
				v = 1
			}
			totalVisits += v
		}
	}
	var best *Node
	bestScore := math.Inf(-1)
	for _, n := range nodes {
		if n == nil || !n.Valid || n.Regressed {
			continue
		}
		rewards := make([]float64, 0, 1+len(n.CaseSpeedups))
		if len(n.CaseSpeedups) > 0 {
			for _, sp := range n.CaseSpeedups {
				rewards = append(rewards, sp)
			}
		} else {
			rewards = append(rewards, n.Objective)
		}
		sc := EntropicPUCTScore(rewards, 1.0, n.Visits, totalVisits, beta, c)
		if sc > bestScore {
			bestScore = sc
			best = n
		}
	}
	return best
}

// DeepSweepPolicy biases selection toward deep frontier nodes for aggressive rewrites.
type DeepSweepPolicy struct{}

func (DeepSweepPolicy) Name() string { return "deep_sweep" }

func (DeepSweepPolicy) SelectParent(nodes []*Node, _ *rand.Rand) *Node {
	var best *Node
	for _, n := range nodes {
		if n == nil || !n.Valid || n.Regressed {
			continue
		}
		if best == nil || n.Depth > best.Depth || (n.Depth == best.Depth && n.Objective > best.Objective) {
			best = n
		}
	}
	return best
}

// BanditExplorePolicy balances mean objective against low visit count (UCB1-style).
type BanditExplorePolicy struct{ C float64 }

func (p BanditExplorePolicy) Name() string { return "bandit_explore" }

func (p BanditExplorePolicy) SelectParent(nodes []*Node, _ *rand.Rand) *Node {
	c := p.C
	if c <= 0 {
		c = 1.414
	}
	total := 0
	for _, n := range nodes {
		if n != nil && n.Valid && !n.Regressed {
			total += maxInt(1, n.Visits)
		}
	}
	var best *Node
	bestScore := math.Inf(-1)
	for _, n := range nodes {
		if n == nil || !n.Valid || n.Regressed {
			continue
		}
		v := maxInt(1, n.Visits)
		sc := n.Objective + c*math.Sqrt(math.Log(float64(maxInt(2, total)))/float64(v))
		if sc > bestScore {
			bestScore = sc
			best = n
		}
	}
	return best
}

type banditArm struct {
	pulls int
	sum   float64
}

// EnsembleBandit implements ShinkaEvolve's UCB1 model/strategy arm selector.
type EnsembleBandit struct {
	mu    sync.Mutex
	arms  []string
	stats map[string]*banditArm
	total int
	C     float64
}

// NewEnsembleBandit constructs a thread-safe UCB1 selector over the named arms.
func NewEnsembleBandit(arms []string, c float64) *EnsembleBandit {
	if c <= 0 {
		c = 1.414
	}
	stats := make(map[string]*banditArm, len(arms))
	ordered := make([]string, 0, len(arms))
	for _, a := range arms {
		if _, dup := stats[a]; !dup && a != "" {
			stats[a] = &banditArm{}
			ordered = append(ordered, a)
		}
	}
	return &EnsembleBandit{arms: ordered, stats: stats, C: c}
}

// Record updates the arm's empirical reward-per-cost estimate.
func (b *EnsembleBandit) Record(arm string, reward float64) {
	b.mu.Lock()
	defer b.mu.Unlock()
	st, ok := b.stats[arm]
	if !ok {
		st = &banditArm{}
		b.stats[arm] = st
		b.arms = append(b.arms, arm)
	}
	st.pulls++
	st.sum += reward
	b.total++
}

// Select returns an unpulled arm first, then the highest UCB1 arm.
func (b *EnsembleBandit) Select() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	if len(b.arms) == 0 {
		return ""
	}
	for _, a := range b.arms {
		if b.stats[a].pulls == 0 {
			return a
		}
	}
	logN := math.Log(float64(maxInt(2, b.total)))
	bestArm := b.arms[0]
	bestScore := math.Inf(-1)
	for _, a := range b.arms {
		st := b.stats[a]
		mean := st.sum / float64(st.pulls)
		sc := mean + b.C*math.Sqrt(logN/float64(st.pulls))
		if sc > bestScore {
			bestScore = sc
			bestArm = a
		}
	}
	return bestArm
}
