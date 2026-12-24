package evo

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"sort"
	"strconv"
	"strings"
)

// ParamType mirrors PyGlove/Vizier typed search primitives.
type ParamType string

const (
	ParamCategorical ParamType = "categorical"
	ParamDiscrete    ParamType = "discrete"
	ParamInt         ParamType = "int"
	ParamFloat       ParamType = "float"
	ParamOneOf       ParamType = "one_of" // conditional branching with nested child specs
)

// ParamSpec defines one gene in a hierarchical conditional search space.
type ParamSpec struct {
	Name         string                 `json:"name"`
	Type         ParamType              `json:"type"`
	Categories   []string               `json:"categories,omitempty"`
	DiscreteVals []float64              `json:"discrete_vals,omitempty"`
	Min          float64                `json:"min,omitempty"`
	Max          float64                `json:"max,omitempty"`
	Branches     map[string][]ParamSpec `json:"branches,omitempty"` // used when Type == ParamOneOf
}

// Space defines a symbolic conditional parameter space (distilled from PyGlove geno/hyper).
type Space struct {
	Params []ParamSpec `json:"params"`
}

// DNA maps active parameter names to concrete values (string for categorical/one_of, float64 for numeric).
type DNA map[string]any

// Clone returns a shallow copy of the DNA map.
func (d DNA) Clone() DNA {
	out := make(DNA, len(d))
	for k, v := range d {
		out[k] = v
	}
	return out
}

// Validate checks for duplicate names, empty choice sets, and invalid numeric bounds.
func (s Space) Validate() error {
	seen := make(map[string]bool)
	var walk func(specs []ParamSpec) error
	walk = func(specs []ParamSpec) error {
		for _, sp := range specs {
			if strings.TrimSpace(sp.Name) == "" {
				return fmt.Errorf("parameter name must not be empty")
			}
			if seen[sp.Name] {
				return fmt.Errorf("duplicate parameter name %q", sp.Name)
			}
			seen[sp.Name] = true
			switch sp.Type {
			case ParamCategorical:
				if len(sp.Categories) == 0 {
					return fmt.Errorf("categorical param %q requires at least one choice", sp.Name)
				}
			case ParamDiscrete:
				if len(sp.DiscreteVals) == 0 {
					return fmt.Errorf("discrete param %q requires at least one value", sp.Name)
				}
			case ParamInt, ParamFloat:
				if sp.Max < sp.Min {
					return fmt.Errorf("numeric param %q has max (%g) < min (%g)", sp.Name, sp.Max, sp.Min)
				}
			case ParamOneOf:
				if len(sp.Branches) == 0 {
					return fmt.Errorf("one_of param %q requires at least one branch", sp.Name)
				}
				keys := sortedBranchKeys(sp.Branches)
				for _, bk := range keys {
					if err := walk(sp.Branches[bk]); err != nil {
						return err
					}
				}
			default:
				return fmt.Errorf("unknown param type %q for %q", sp.Type, sp.Name)
			}
		}
		return nil
	}
	return walk(s.Params)
}

func sortedBranchKeys(m map[string][]ParamSpec) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

// ActiveSpecs returns only the parameter specs active under dna's selected OneOf branches.
func (s Space) ActiveSpecs(dna DNA) []ParamSpec {
	var out []ParamSpec
	var walk func(specs []ParamSpec)
	walk = func(specs []ParamSpec) {
		for _, sp := range specs {
			out = append(out, sp)
			if sp.Type == ParamOneOf {
				choice, ok := dna[sp.Name].(string)
				if !ok || sp.Branches[choice] == nil {
					keys := sortedBranchKeys(sp.Branches)
					if len(keys) > 0 {
						choice = keys[0]
					}
				}
				if children, ok := sp.Branches[choice]; ok {
					walk(children)
				}
			}
		}
	}
	walk(s.Params)
	return out
}

// MaxDim returns an upper bound on active dimensions (used for low-discrepancy warmup sequences).
func (s Space) MaxDim() int {
	n := 0
	var walk func(specs []ParamSpec)
	walk = func(specs []ParamSpec) {
		for _, sp := range specs {
			n++
			if sp.Type == ParamOneOf {
				for _, bk := range sortedBranchKeys(sp.Branches) {
					walk(sp.Branches[bk])
				}
			}
		}
	}
	walk(s.Params)
	return n
}

func sampleSpecRandom(rng *rand.Rand, sp ParamSpec) any {
	switch sp.Type {
	case ParamCategorical:
		return sp.Categories[rng.Intn(len(sp.Categories))]
	case ParamDiscrete:
		return sp.DiscreteVals[rng.Intn(len(sp.DiscreteVals))]
	case ParamInt:
		lo := int(math.Round(sp.Min))
		hi := int(math.Round(sp.Max))
		if hi <= lo {
			return float64(lo)
		}
		span := hi - lo + 1
		if span <= 0 {
			return float64(lo)
		}
		return float64(lo + rng.Intn(span))
	case ParamFloat:
		return sp.Min + rng.Float64()*(sp.Max-sp.Min)
	case ParamOneOf:
		keys := sortedBranchKeys(sp.Branches)
		return keys[rng.Intn(len(keys))]
	default:
		return nil
	}
}

func sampleSpecUnit(u float64, sp ParamSpec) any {
	if math.IsNaN(u) || u < 0 {
		u = 0
	}
	if u >= 1 || math.IsInf(u, 1) {
		u = math.Nextafter(1.0, 0.0)
	}
	switch sp.Type {
	case ParamCategorical:
		return sp.Categories[int(u*float64(len(sp.Categories)))]
	case ParamDiscrete:
		return sp.DiscreteVals[int(u*float64(len(sp.DiscreteVals)))]
	case ParamInt:
		lo := int(math.Round(sp.Min))
		hi := int(math.Round(sp.Max))
		if hi <= lo {
			return float64(lo)
		}
		return float64(lo + int(u*float64(hi-lo+1)))
	case ParamFloat:
		return sp.Min + u*(sp.Max-sp.Min)
	case ParamOneOf:
		keys := sortedBranchKeys(sp.Branches)
		return keys[int(u*float64(len(keys)))]
	default:
		return nil
	}
}

// sampleRandom draws a complete, valid DNA containing only active branch genes.
func (s Space) sampleRandom(rng *rand.Rand) DNA {
	dna := make(DNA)
	var walk func(specs []ParamSpec)
	walk = func(specs []ParamSpec) {
		for _, sp := range specs {
			v := sampleSpecRandom(rng, sp)
			dna[sp.Name] = v
			if sp.Type == ParamOneOf {
				if bk, ok := v.(string); ok {
					walk(sp.Branches[bk])
				}
			}
		}
	}
	walk(s.Params)
	return dna
}

// SampleFromUnit maps a unit hypercube vector [0,1)^d (e.g. Halton sequence) into a valid DNA.
func (s Space) SampleFromUnit(u []float64) DNA {
	dna := make(DNA)
	idx := 0
	nextU := func() float64 {
		if len(u) == 0 {
			return 0.5
		}
		val := u[idx%len(u)]
		idx++
		return val
	}
	var walk func(specs []ParamSpec)
	walk = func(specs []ParamSpec) {
		for _, sp := range specs {
			v := sampleSpecUnit(nextU(), sp)
			dna[sp.Name] = v
			if sp.Type == ParamOneOf {
				if bk, ok := v.(string); ok {
					walk(sp.Branches[bk])
				}
			}
		}
	}
	walk(s.Params)
	return dna
}

// Sanitize strips inactive branch entries and fills any missing active genes with valid values.
func (s Space) Sanitize(rng *rand.Rand, dna DNA) DNA {
	clean := make(DNA)
	var walk func(specs []ParamSpec)
	walk = func(specs []ParamSpec) {
		for _, sp := range specs {
			val, ok := dna[sp.Name]
			if !ok || !isValidForSpec(sp, val) {
				val = sampleSpecRandom(rng, sp)
			}
			clean[sp.Name] = normalizeForSpec(sp, val)
			if sp.Type == ParamOneOf {
				if bk, ok := clean[sp.Name].(string); ok {
					walk(sp.Branches[bk])
				}
			}
		}
	}
	walk(s.Params)
	return clean
}

func isValidForSpec(sp ParamSpec, val any) bool {
	switch sp.Type {
	case ParamCategorical:
		sv, ok := val.(string)
		if !ok {
			return false
		}
		for _, c := range sp.Categories {
			if c == sv {
				return true
			}
		}
		return false
	case ParamOneOf:
		sv, ok := val.(string)
		if !ok {
			return false
		}
		_, exists := sp.Branches[sv]
		return exists
	case ParamDiscrete:
		fv, ok := toFloat(val)
		if !ok {
			return false
		}
		for _, d := range sp.DiscreteVals {
			if d == fv {
				return true
			}
		}
		return false
	case ParamInt, ParamFloat:
		fv, ok := toFloat(val)
		return ok && !math.IsNaN(fv) && !math.IsInf(fv, 0)
	default:
		return false
	}
}

func normalizeForSpec(sp ParamSpec, val any) any {
	switch sp.Type {
	case ParamInt:
		fv, _ := toFloat(val)
		clamped := math.Max(sp.Min, math.Min(sp.Max, math.Round(fv)))
		return clamped
	case ParamFloat:
		fv, _ := toFloat(val)
		return math.Max(sp.Min, math.Min(sp.Max, fv))
	case ParamDiscrete:
		fv, _ := toFloat(val)
		best := sp.DiscreteVals[0]
		bestD := math.Abs(fv - best)
		for _, d := range sp.DiscreteVals[1:] {
			if diff := math.Abs(fv - d); diff < bestD {
				best = d
				bestD = diff
			}
		}
		return best
	default:
		return val
	}
}

// mutate perturbs active genes with probability rate; flipping a OneOf branch automatically
// samples valid parameters for the new branch and discards genes from the old branch.
func (s Space) mutate(rng *rand.Rand, parent DNA, rate float64) DNA {
	if rate <= 0 {
		rate = 0.25
	}
	child := make(DNA)
	var walk func(specs []ParamSpec)
	walk = func(specs []ParamSpec) {
		for _, sp := range specs {
			prev, ok := parent[sp.Name]
			if !ok || !isValidForSpec(sp, prev) || rng.Float64() < rate {
				child[sp.Name] = sampleSpecRandom(rng, sp)
			} else {
				child[sp.Name] = normalizeForSpec(sp, prev)
			}
			if sp.Type == ParamOneOf {
				if bk, ok := child[sp.Name].(string); ok {
					walk(sp.Branches[bk])
				}
			}
		}
	}
	walk(s.Params)
	return child
}

// CanonicalHash computes a deterministic SHA-256 over active genes only,
// so stale inactive branch keys never break deduplication.
func (s Space) CanonicalHash(dna DNA) string {
	active := s.ActiveSpecs(dna)
	parts := make([]string, 0, len(active))
	for _, sp := range active {
		parts = append(parts, sp.Name+"="+formatValue(sp, dna[sp.Name]))
	}
	sort.Strings(parts)
	sum := sha256.Sum256([]byte(strings.Join(parts, "|")))
	return hex.EncodeToString(sum[:])
}

// FlattenActive converts active genes to string key-value pairs for kernel template rendering.
func (s Space) FlattenActive(dna DNA) map[string]string {
	active := s.ActiveSpecs(dna)
	out := make(map[string]string, len(active))
	for _, sp := range active {
		out[sp.Name] = formatValue(sp, dna[sp.Name])
	}
	return out
}

// EncodeJSON serializes DNA for SQLite persistence.
func (d DNA) EncodeJSON() (string, error) {
	b, err := json.Marshal(d)
	if err != nil {
		return "", err
	}
	return string(b), nil
}

// DecodeDNAJSON parses persisted DNA JSON.
func DecodeDNAJSON(raw string) (DNA, error) {
	var d DNA
	if strings.TrimSpace(raw) == "" {
		return DNA{}, nil
	}
	if err := json.Unmarshal([]byte(raw), &d); err != nil {
		return nil, err
	}
	return d, nil
}

func toFloat(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case float32:
		return float64(x), true
	case int:
		return float64(x), true
	case int64:
		return float64(x), true
	case uint:
		return float64(x), true
	case json.Number:
		f, err := x.Float64()
		return f, err == nil
	default:
		return 0, false
	}
}

func formatValue(sp ParamSpec, v any) string {
	switch sp.Type {
	case ParamCategorical, ParamOneOf:
		if sv, ok := v.(string); ok {
			return sv
		}
		return fmt.Sprintf("%v", v)
	case ParamInt:
		if fv, ok := toFloat(v); ok {
			return strconv.FormatInt(int64(math.Round(fv)), 10)
		}
		return fmt.Sprintf("%v", v)
	case ParamDiscrete, ParamFloat:
		if fv, ok := toFloat(v); ok {
			return strconv.FormatFloat(fv, 'g', -1, 64)
		}
		return fmt.Sprintf("%v", v)
	default:
		return fmt.Sprintf("%v", v)
	}
}
