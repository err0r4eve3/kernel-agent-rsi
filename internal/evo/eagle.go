package evo

import (
	"context"
	"math"
	"math/rand"
	"sort"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// EagleConfig preserves OSS Vizier's Eagle Strategy / Firefly defaults
// (distilled from vizier/_src/algorithms/designers/eagle_strategy/eagle_strategy_utils.py).
type EagleConfig struct {
	Gravity                  float64
	NegativeGravity          float64
	Visibility               float64
	CategoricalVisibility    float64
	DiscreteVisibility       float64
	Perturbation             float64
	PerturbationLowerBound   float64
	CategoricalPerturbFactor float64
	DiscretePerturbFactor    float64
	MaxPerturbation          float64
	PenalizeFactor           float64
	ExploreRate              float64
	InfeasibleForceFactor    float64
	PoolSizeFactor           float64
	MaxPoolSize              int
	WarmupTrials             int
	Seed                     int64
}

// DefaultEagleConfig returns Vizier-aligned defaults tuned for mixed/conditional kernel spaces.
func DefaultEagleConfig() EagleConfig {
	return EagleConfig{
		Gravity:                  1.0,
		NegativeGravity:          0.02,
		Visibility:               3.0,
		CategoricalVisibility:    0.2,
		DiscreteVisibility:       1.0,
		Perturbation:             0.1,
		PerturbationLowerBound:   1e-3,
		CategoricalPerturbFactor: 25.0,
		DiscretePerturbFactor:    10.0,
		MaxPerturbation:          0.5,
		PenalizeFactor:           0.9,
		ExploreRate:              1.0,
		InfeasibleForceFactor:    0.5,
		PoolSizeFactor:           1.2,
		MaxPoolSize:              200,
		Seed:                     42,
	}
}

// Scalarizer reduces multi-objective vectors into a single scalar score to maximize
// (distilled from OSS Vizier's scalarizing_designer.py).
type Scalarizer struct {
	Mode    string    // "weighted_sum" | "chebyshev"
	Weights []float64 // positive weights summing to 1 (normalized automatically)
}

// scalarObjective computes a scalar score (higher is better) for objectives.
func (sc Scalarizer) scalarObjective(objectives []float64) float64 {
	if len(objectives) == 0 {
		return 0
	}
	w := sc.Weights
	if len(w) != len(objectives) {
		w = make([]float64, len(objectives))
		for i := range w {
			w[i] = 1.0 / float64(len(objectives))
		}
	}
	sumW := 0.0
	for _, x := range w {
		if x > 0 {
			sumW += x
		}
	}
	if sumW <= 0 {
		sumW = 1.0
	}
	weightedSum := 0.0
	for i, v := range objectives {
		wi := w[i] / sumW
		if wi < 0 {
			wi = 0
		}
		weightedSum += wi * v
	}
	if sc.Mode == "chebyshev" {
		// Standard inverse-weight augmented Chebyshev (maximization): higher weight means
		// that objective is more important, so a candidate only scores high when its
		// weighted regret from zero/utopia is balanced (weighted_sum dominates direction
		// while min term penalizes collapsing any objective proportionally to its weight).
		// Using (1-wi) for the floor term ensures higher weight actually prioritizes objective i.
		// Ref: scalarized(v) = min_i(v_i / max(w_i, eps)) would invert preference; instead
		// for maximization over non-negative gains with reference 0 we use the weighted linear
		// projection adjusted by weighted worst shortfall from the ideal 1.0*max.
		maxV := objectives[0]
		for _, v := range objectives[1:] {
			if v > maxV {
				maxV = v
			}
		}
		worstRegret := 0.0
		for i, v := range objectives {
			wi := w[i] / sumW
			if wi < 0 {
				wi = 0
			}
			regret := wi * (maxV - v)
			if regret > worstRegret {
				worstRegret = regret
			}
		}
		return (maxV - worstRegret) + 0.05*weightedSum
	}
	return weightedSum
}

// randomChebyshevScalarizer draws positive simplex weights for Pareto frontier sweeps.
func randomChebyshevScalarizer(rng *rand.Rand, n int) Scalarizer {
	w := make([]float64, n)
	sum := 0.0
	for i := range w {
		// Exponential(1) normalized gives uniform Dirichlet(1,...,1) weights.
		v := -math.Log(math.Max(1e-12, rng.Float64()))
		w[i] = v
		sum += v
	}
	for i := range w {
		w[i] /= sum
	}
	return Scalarizer{Mode: "chebyshev", Weights: w}
}

// Firefly is a single active cluster center inside EagleOptimizer's pool.
type Firefly struct {
	ID           int
	Perturbation float64
	Generation   int
	Objective    float64
	Feasible     bool
	DNA          DNA
}

// EagleOptimizer performs derivative-free mixed/conditional optimization without
// truncating discrete/combinatorial spaces or requiring matrix inversion/SciPy.
type EagleOptimizer struct {
	space      Space
	cfg        EagleConfig
	rng        *rand.Rand
	pool       []Firefly
	infeasible []DNA
	nextFlyID  int
	nextTrial  int
	cursor     int
	seenHash   map[string]bool
	bestFly    *Firefly
	maxPool    int
	warmup     int
}

// NewEagleOptimizer constructs an Eagle Strategy optimizer over space.
func NewEagleOptimizer(space Space, cfg EagleConfig) (*EagleOptimizer, error) {
	if err := space.Validate(); err != nil {
		return nil, err
	}
	def := DefaultEagleConfig()
	if cfg.Gravity == 0 {
		cfg.Gravity = def.Gravity
	}
	if cfg.NegativeGravity == 0 {
		cfg.NegativeGravity = def.NegativeGravity
	}
	if cfg.Visibility == 0 {
		cfg.Visibility = def.Visibility
	}
	if cfg.CategoricalVisibility == 0 {
		cfg.CategoricalVisibility = def.CategoricalVisibility
	}
	if cfg.DiscreteVisibility == 0 {
		cfg.DiscreteVisibility = def.DiscreteVisibility
	}
	if cfg.Perturbation == 0 {
		cfg.Perturbation = def.Perturbation
	}
	if cfg.PerturbationLowerBound == 0 {
		cfg.PerturbationLowerBound = def.PerturbationLowerBound
	}
	if cfg.CategoricalPerturbFactor == 0 {
		cfg.CategoricalPerturbFactor = def.CategoricalPerturbFactor
	}
	if cfg.DiscretePerturbFactor == 0 {
		cfg.DiscretePerturbFactor = def.DiscretePerturbFactor
	}
	if cfg.MaxPerturbation == 0 {
		cfg.MaxPerturbation = def.MaxPerturbation
	}
	if cfg.PenalizeFactor == 0 {
		cfg.PenalizeFactor = def.PenalizeFactor
	}
	if cfg.ExploreRate == 0 {
		cfg.ExploreRate = def.ExploreRate
	}
	if cfg.MaxPoolSize <= 0 {
		cfg.MaxPoolSize = def.MaxPoolSize
	}
	if cfg.PoolSizeFactor <= 0 {
		cfg.PoolSizeFactor = def.PoolSizeFactor
	}
	if cfg.Seed == 0 {
		cfg.Seed = def.Seed
	}
	dim := space.MaxDim()
	if dim < 1 {
		dim = 1
	}
	warmup := cfg.WarmupTrials
	if warmup <= 0 {
		warmup = dim + 2
		if warmup < 4 {
			warmup = 4
		}
	}
	maxPool := int(math.Ceil(float64(dim) * cfg.PoolSizeFactor * 4))
	if maxPool < 8 {
		maxPool = 8
	}
	if maxPool > cfg.MaxPoolSize {
		maxPool = cfg.MaxPoolSize
	}
	return &EagleOptimizer{
		space:     space,
		cfg:       cfg,
		rng:       rand.New(rand.NewSource(cfg.Seed)),
		nextFlyID: 1,
		seenHash:  make(map[string]bool),
		maxPool:   maxPool,
		warmup:    warmup,
	}, nil
}

// poolSize returns the current number of active fireflies.
func (e *EagleOptimizer) poolSize() int { return len(e.pool) }

// Best returns the highest-objective feasible firefly observed so far.
func (e *EagleOptimizer) Best() (Firefly, bool) {
	if e.bestFly == nil {
		return Firefly{}, false
	}
	cp := *e.bestFly
	cp.DNA = cp.DNA.Clone()
	return cp, true
}

// Suggest proposes the next DNA candidate along with its (trialID, parentFlyID).
// During warmup it uses a Halton quasi-random sequence; afterwards it uses Eagle
// attraction toward brighter fireflies and repulsion from darker/infeasible points.
func (e *EagleOptimizer) Suggest() (trialID int, parentFlyID int, dna DNA) {
	trialID = e.nextTrial
	e.nextTrial++

	if trialID < e.warmup || len(e.pool) == 0 {
		dim := e.space.MaxDim()
		if dim < 1 {
			dim = 1
		}
		for attempt := 0; attempt < 8; attempt++ {
			u := haltonPoint(trialID+1+attempt*17, dim)
			cand := e.space.SampleFromUnit(u)
			if h := e.space.CanonicalHash(cand); !e.seenHash[h] || attempt == 7 {
				return trialID, 0, cand
			}
		}
	}

	parent := e.pool[e.cursor%len(e.pool)]
	e.cursor++

	var cand DNA
	for attempt := 0; attempt < 6; attempt++ {
		cand = e.proposeFromParent(parent)
		h := e.space.CanonicalHash(cand)
		if !e.seenHash[h] {
			break
		}
		// Escalate perturbation on duplicate collisions.
		parent.Perturbation = math.Min(e.cfg.MaxPerturbation, parent.Perturbation*1.5)
	}
	return trialID, parent.ID, cand
}

// Update incorporates a completed evaluation into the FireflyPool and infeasible set.
func (e *EagleOptimizer) Update(trialID, parentFlyID int, dna DNA, objective float64, feasible bool) {
	clean := e.space.Sanitize(e.rng, dna)
	e.seenHash[e.space.CanonicalHash(clean)] = true

	if !feasible {
		e.infeasible = append(e.infeasible, clean)
		if len(e.infeasible) > 64 {
			e.infeasible = e.infeasible[len(e.infeasible)-64:]
		}
		e.penalizeParent(parentFlyID)
		return
	}

	if math.IsNaN(objective) || math.IsInf(objective, 0) {
		return
	}
	if e.bestFly == nil || objective > e.bestFly.Objective {
		bf := Firefly{
			ID:           parentFlyID,
			Perturbation: e.cfg.Perturbation,
			Generation:   0,
			Objective:    objective,
			Feasible:     true,
			DNA:          clean.Clone(),
		}
		e.bestFly = &bf
	}

	idx := e.findFlyIndex(parentFlyID)
	if idx >= 0 {
		pf := &e.pool[idx]
		if objective > pf.Objective {
			pf.Objective = objective
			pf.DNA = clean.Clone()
			pf.Generation++
			pf.Perturbation = e.cfg.Perturbation
			return
		}
		// No improvement: decay perturbation and drop stale flies (keeping >= 1).
		pf.Perturbation *= e.cfg.PenalizeFactor
		if pf.Perturbation < e.cfg.PerturbationLowerBound && len(e.pool) > 1 {
			e.pool = append(e.pool[:idx], e.pool[idx+1:]...)
		}
		// Also admit genuinely distinct good points if pool has capacity.
		if len(e.pool) < e.maxPool && e.isFarEnough(clean) {
			e.addFly(clean, objective)
		}
		return
	}

	if len(e.pool) < e.maxPool {
		e.addFly(clean, objective)
		return
	}
	// Replace the weakest feasible firefly if the newcomer beats it.
	worstIdx := 0
	for i := 1; i < len(e.pool); i++ {
		if e.pool[i].Objective < e.pool[worstIdx].Objective {
			worstIdx = i
		}
	}
	if objective > e.pool[worstIdx].Objective {
		e.pool[worstIdx] = Firefly{
			ID:           e.nextFlyID,
			Perturbation: e.cfg.Perturbation,
			Generation:   0,
			Objective:    objective,
			Feasible:     true,
			DNA:          clean.Clone(),
		}
		e.nextFlyID++
	}
}

func (e *EagleOptimizer) addFly(dna DNA, obj float64) {
	id := e.nextFlyID
	e.nextFlyID++
	e.pool = append(e.pool, Firefly{
		ID:           id,
		Perturbation: e.cfg.Perturbation,
		Generation:   0,
		Objective:    obj,
		Feasible:     true,
		DNA:          dna.Clone(),
	})
}

func (e *EagleOptimizer) findFlyIndex(flyID int) int {
	for i := range e.pool {
		if e.pool[i].ID == flyID {
			return i
		}
	}
	return -1
}

func (e *EagleOptimizer) penalizeParent(parentFlyID int) {
	idx := e.findFlyIndex(parentFlyID)
	if idx < 0 {
		return
	}
	e.pool[idx].Perturbation *= e.cfg.PenalizeFactor
	if e.pool[idx].Perturbation < e.cfg.PerturbationLowerBound && len(e.pool) > 1 {
		e.pool = append(e.pool[:idx], e.pool[idx+1:]...)
	}
}

func (e *EagleOptimizer) isFarEnough(dna DNA) bool {
	for _, f := range e.pool {
		d2 := e.canonicalDistSqByType(dna, f.DNA)
		total := 0.0
		for _, v := range d2 {
			total += v
		}
		if total < 0.05 {
			return false
		}
	}
	return true
}

func (e *EagleOptimizer) proposeFromParent(parent Firefly) DNA {
	cand := parent.DNA.Clone()
	// Start from parent's active specs and compute net pull weights from peers + infeasible points.
	active := e.space.ActiveSpecs(cand)
	dof := make(map[ParamType]int)
	for _, sp := range active {
		dof[sp.Type]++
	}

	// Accumulate attraction/repulsion in normalized [0,1] coordinates for numeric params.
	numShift := make(map[string]float64)
	catCopyProb := make(map[string]string)
	catBestWeight := make(map[string]float64)

	applyPeer := func(peerDNA DNA, peerObj float64, feasible bool) {
		isBetter := feasible && peerObj > parent.Objective
		var dir float64
		switch {
		case !feasible:
			dir = -e.cfg.InfeasibleForceFactor
		case isBetter:
			dir = e.cfg.Gravity
		default:
			dir = -e.cfg.NegativeGravity
		}
		if dir == 0 {
			return
		}
		d2ByType := e.canonicalDistSqByType(peerDNA, parent.DNA)
		weights := make(map[ParamType]float64, 5)
		for pt, d2 := range d2ByType {
			deg := dof[pt]
			if deg == 0 {
				continue
			}
			scaled := (d2 / float64(deg)) * 10.0
			vis := e.visibilityForType(pt)
			weights[pt] = math.Exp(-vis*scaled) * dir
		}

		for _, sp := range active {
			w := weights[sp.Type]
			if w == 0 {
				continue
			}
			switch sp.Type {
			case ParamFloat, ParamInt, ParamDiscrete:
				pVal, okP := e.toUnit(sp, parent.DNA[sp.Name])
				oVal, okO := e.toUnit(sp, peerDNA[sp.Name])
				if okP && okO {
					delta := oVal - pVal
					if !feasible && math.Abs(delta) < 1e-6 {
						delta = (e.rng.Float64() - 0.5) * 0.4
					}
					numShift[sp.Name] += w * delta
				}
			case ParamCategorical, ParamOneOf:
				if isBetter && w > catBestWeight[sp.Name] {
					if sv, ok := peerDNA[sp.Name].(string); ok {
						catBestWeight[sp.Name] = w
						catCopyProb[sp.Name] = sv
					}
				}
			}
		}
	}

	for _, f := range e.pool {
		if f.ID == parent.ID {
			continue
		}
		applyPeer(f.DNA, f.Objective, f.Feasible)
	}
	for _, inf := range e.infeasible {
		applyPeer(inf, math.Inf(-1), false)
	}

	// Apply shifted coordinates + adaptive perturbation.
	perturb := math.Min(e.cfg.MaxPerturbation, parent.Perturbation*e.cfg.ExploreRate)
	for _, sp := range active {
		switch sp.Type {
		case ParamFloat, ParamInt, ParamDiscrete:
			u, ok := e.toUnit(sp, parent.DNA[sp.Name])
			if !ok {
				cand[sp.Name] = sampleSpecRandom(e.rng, sp)
				continue
			}
			shift := math.Max(-0.5, math.Min(0.5, numShift[sp.Name]))
			scale := perturb
			if sp.Type == ParamDiscrete {
				scale = math.Min(e.cfg.MaxPerturbation, perturb*math.Max(1.0, e.cfg.DiscretePerturbFactor/float64(maxInt(1, len(sp.DiscreteVals))*5)))
			}
			nextU := u + shift + e.rng.NormFloat64()*scale
			nextU = math.Max(0.0, math.Min(1.0, nextU))
			cand[sp.Name] = e.fromUnit(sp, nextU)
		case ParamCategorical, ParamOneOf:
			if chosen, ok := catCopyProb[sp.Name]; ok && e.rng.Float64() < math.Min(0.75, catBestWeight[sp.Name]) {
				cand[sp.Name] = chosen
			} else if e.rng.Float64() < math.Min(0.85, perturb*e.cfg.CategoricalPerturbFactor*0.15) {
				cand[sp.Name] = sampleSpecRandom(e.rng, sp)
			}
		}
	}

	// Re-sanitize in case a OneOf branch switched (drops stale keys, samples new child genes).
	return e.space.Sanitize(e.rng, cand)
}

func (e *EagleOptimizer) visibilityForType(pt ParamType) float64 {
	switch pt {
	case ParamCategorical, ParamOneOf:
		return e.cfg.CategoricalVisibility
	case ParamDiscrete, ParamInt:
		return e.cfg.DiscreteVisibility
	default:
		return e.cfg.Visibility
	}
}

func (e *EagleOptimizer) canonicalDistSqByType(a, b DNA) map[ParamType]float64 {
	out := map[ParamType]float64{
		ParamFloat:       0,
		ParamInt:         0,
		ParamDiscrete:    0,
		ParamCategorical: 0,
		ParamOneOf:       0,
	}
	for _, sp := range e.space.ActiveSpecs(b) {
		va, okA := a[sp.Name]
		vb, okB := b[sp.Name]
		if !okA || !okB {
			out[sp.Type] += 1.0
			continue
		}
		switch sp.Type {
		case ParamCategorical, ParamOneOf:
			if va != vb {
				out[sp.Type] += 1.0
			}
		default:
			ua, ok1 := e.toUnit(sp, va)
			ub, ok2 := e.toUnit(sp, vb)
			if ok1 && ok2 {
				d := ua - ub
				out[sp.Type] += d * d
			} else {
				out[sp.Type] += 1.0
			}
		}
	}
	return out
}

func (e *EagleOptimizer) toUnit(sp ParamSpec, v any) (float64, bool) {
	switch sp.Type {
	case ParamFloat, ParamInt:
		fv, ok := toFloat(v)
		if !ok {
			return 0, false
		}
		if sp.Max == sp.Min {
			return 0.5, true
		}
		return math.Max(0, math.Min(1, (fv-sp.Min)/(sp.Max-sp.Min))), true
	case ParamDiscrete:
		fv, ok := toFloat(v)
		if !ok || len(sp.DiscreteVals) == 0 {
			return 0, false
		}
		if len(sp.DiscreteVals) == 1 {
			return 0.5, true
		}
		idx := 0
		bestD := math.Abs(fv - sp.DiscreteVals[0])
		for i, d := range sp.DiscreteVals {
			if diff := math.Abs(fv - d); diff < bestD {
				bestD = diff
				idx = i
			}
		}
		return float64(idx) / float64(len(sp.DiscreteVals)-1), true
	default:
		return 0, false
	}
}

func (e *EagleOptimizer) fromUnit(sp ParamSpec, u float64) any {
	u = math.Max(0, math.Min(1, u))
	switch sp.Type {
	case ParamFloat:
		return sp.Min + u*(sp.Max-sp.Min)
	case ParamInt:
		return math.Max(sp.Min, math.Min(sp.Max, math.Round(sp.Min+u*(sp.Max-sp.Min))))
	case ParamDiscrete:
		if len(sp.DiscreteVals) == 1 {
			return sp.DiscreteVals[0]
		}
		idx := int(math.Round(u * float64(len(sp.DiscreteVals)-1)))
		if idx < 0 {
			idx = 0
		}
		if idx >= len(sp.DiscreteVals) {
			idx = len(sp.DiscreteVals) - 1
		}
		return sp.DiscreteVals[idx]
	default:
		return nil
	}
}

// SaveToStore persists the FireflyPool into SQLite for crash-safe resumption.
func (e *EagleOptimizer) SaveToStore(ctx context.Context, db *store.DB, studyID string) error {
	records := make([]store.FireflyRecord, 0, len(e.pool))
	for _, f := range e.pool {
		dj, err := f.DNA.EncodeJSON()
		if err != nil {
			return err
		}
		records = append(records, store.FireflyRecord{
			StudyID:      studyID,
			FlyID:        f.ID,
			Perturbation: f.Perturbation,
			Generation:   f.Generation,
			Objective:    f.Objective,
			Feasible:     f.Feasible,
			DNAJSON:      dj,
		})
	}
	return db.SaveFireflyPool(ctx, studyID, records)
}

// LoadFromStore restores the FireflyPool and best fly from SQLite.
func (e *EagleOptimizer) LoadFromStore(ctx context.Context, db *store.DB, studyID string) error {
	records, err := db.LoadFireflyPool(ctx, studyID)
	if err != nil {
		return err
	}
	e.pool = e.pool[:0]
	e.bestFly = nil
	maxID := 0
	for _, r := range records {
		dna, err := DecodeDNAJSON(r.DNAJSON)
		if err != nil {
			return err
		}
		clean := e.space.Sanitize(e.rng, dna)
		f := Firefly{
			ID:           r.FlyID,
			Perturbation: r.Perturbation,
			Generation:   r.Generation,
			Objective:    r.Objective,
			Feasible:     r.Feasible,
			DNA:          clean,
		}
		e.pool = append(e.pool, f)
		e.seenHash[e.space.CanonicalHash(clean)] = true
		if r.FlyID > maxID {
			maxID = r.FlyID
		}
		if r.Feasible && (e.bestFly == nil || r.Objective > e.bestFly.Objective) {
			cp := f
			cp.DNA = f.DNA.Clone()
			e.bestFly = &cp
		}
	}
	e.nextFlyID = maxID + 1
	e.nextTrial = len(e.pool)
	// Keep sorted order deterministic.
	sort.Slice(e.pool, func(i, j int) bool { return e.pool[i].ID < e.pool[j].ID })
	return nil
}

// haltonPoint generates a dim-dimensional point from the Halton quasi-random sequence.
func haltonPoint(index, dim int) []float64 {
	primes := []int{2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53}
	out := make([]float64, dim)
	for d := 0; d < dim; d++ {
		base := primes[d%len(primes)]
		f := 1.0
		r := 0.0
		i := index
		for i > 0 {
			f /= float64(base)
			r += f * float64(i%base)
			i /= base
		}
		out[d] = r
	}
	return out
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
