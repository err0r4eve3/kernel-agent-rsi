package adapter

import (
	"encoding/json"
	"os"
	"slices"
	"strings"
)

// DeriveWorkloadTags summarizes a WorkloadReport into canonical applicability tags
// (such as non_unit_stride, sparse_valid, scattered_access, short_row, long_row and dtypes)
// for cross-campaign playbook screening and behavioral rubric checks.
func DeriveWorkloadTags(rep WorkloadReport) []string {
	if !rep.Available {
		return nil
	}
	seen := make(map[string]bool)
	add := func(tag string) {
		tag = strings.ToLower(strings.TrimSpace(tag))
		if tag != "" {
			seen[tag] = true
		}
	}
	for _, tg := range rep.Tags {
		add(tg)
	}
	for _, c := range rep.Cases {
		if c.Route != "" {
			add("route_" + c.Route)
		}
		for _, tg := range c.Tags {
			add(tg)
		}
		for _, t := range c.Tensors {
			if dt := strings.ToLower(strings.TrimSpace(t.DType)); dt != "" {
				add(dt)
			}
			if len(t.Stride) > 0 {
				if t.Stride[len(t.Stride)-1] != 1 {
					add("non_unit_stride")
				} else {
					add("unit_stride")
				}
			}
			if t.ValidFraction != nil && !t.SyntheticValues {
				if *t.ValidFraction < 0.60 {
					add("sparse_valid")
				} else if *t.ValidFraction >= 0.95 {
					add("dense_valid")
				}
			}
			if t.ConsecutiveFraction != nil && *t.ConsecutiveFraction < 0.70 {
				add("scattered_access")
			}
			for _, k := range []string{"p50", "mean", "median", "max"} {
				if v, ok := t.RowLength[k]; ok && v > 0 {
					if v < 128 {
						add("short_row")
					} else if v >= 2048 {
						add("long_row")
					}
					break
				}
			}
		}
	}
	out := make([]string, 0, len(seen))
	for tag := range seen {
		out = append(out, tag)
	}
	slices.Sort(out)
	return out
}

// LoadWorkloadTags reads a saved workloads.json file (or returns nil when absent or unavailable).
func LoadWorkloadTags(path string) []string {
	if strings.TrimSpace(path) == "" {
		return nil
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	var rep WorkloadReport
	if json.Unmarshal(b, &rep) != nil {
		return nil
	}
	return DeriveWorkloadTags(rep)
}
