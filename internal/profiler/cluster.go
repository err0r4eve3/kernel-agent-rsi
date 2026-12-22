package profiler

import (
	"math"
	"sort"
)

// ClusterBehavior5D captures counter-free, cross-platform static/runtime kernel
// features used to cluster candidates before invoking expensive vendor profilers.
type ClusterBehavior5D struct {
	ID                   string
	NormLatency          float64
	RegsPerThread        int
	OnchipSRAMBytes      int
	ThreadsPerBlock      int
	TheoreticalOccupancy float64
}

func (p ClusterBehavior5D) vec() [5]float64 {
	return [5]float64{
		p.NormLatency,
		float64(p.RegsPerThread),
		float64(p.OnchipSRAMBytes),
		float64(p.ThreadsPerBlock),
		p.TheoreticalOccupancy,
	}
}

func sqDist5D(a, b [5]float64) float64 {
	var s float64
	for i := 0; i < 5; i++ {
		d := a[i] - b[i]
		s += d * d
	}
	return s
}

// SelectProfileCentroids deterministically clusters 5D behavior points into k clusters
// using min-max normalization + farthest-first initialization + K-means refinement, and
// returns the medoid (nearest real candidate) ID of each non-empty cluster plus a
// point-ID -> cluster-index map. When len(points) <= k, all IDs are returned.
func SelectProfileCentroids(points []ClusterBehavior5D, k int) ([]string, map[string]int) {
	assignments := make(map[string]int, len(points))
	if len(points) == 0 {
		return nil, assignments
	}
	// Stable ordering by ID ensures deterministic clustering regardless of map iteration.
	sorted := make([]ClusterBehavior5D, len(points))
	copy(sorted, points)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].ID < sorted[j].ID })

	if k <= 0 {
		k = 3
	}
	if len(sorted) <= k {
		ids := make([]string, len(sorted))
		for i, p := range sorted {
			ids[i] = p.ID
			assignments[p.ID] = i
		}
		return ids, assignments
	}

	raw := make([][5]float64, len(sorted))
	var mins, maxs [5]float64
	for d := 0; d < 5; d++ {
		mins[d] = math.Inf(1)
		maxs[d] = math.Inf(-1)
	}
	for i, p := range sorted {
		v := p.vec()
		for d := 0; d < 5; d++ {
			if math.IsNaN(v[d]) || math.IsInf(v[d], 0) {
				v[d] = 0
			}
		}
		raw[i] = v
		for d := 0; d < 5; d++ {
			if v[d] < mins[d] {
				mins[d] = v[d]
			}
			if v[d] > maxs[d] {
				maxs[d] = v[d]
			}
		}
	}
	norm := make([][5]float64, len(sorted))
	for i := range raw {
		for d := 0; d < 5; d++ {
			span := maxs[d] - mins[d]
			if span > 0 && !math.IsNaN(span) && !math.IsInf(span, 0) {
				val := (raw[i][d] - mins[d]) / span
				if !math.IsNaN(val) && !math.IsInf(val, 0) {
					norm[i][d] = val
				}
			}
		}
	}

	// Deterministic farthest-first seeding starting from index 0.
	centers := make([][5]float64, 0, k)
	centers = append(centers, norm[0])
	chosen := map[int]bool{0: true}
	for len(centers) < k {
		bestIdx := -1
		bestDist := -1.0
		for i := range norm {
			if chosen[i] {
				continue
			}
			minD := math.Inf(1)
			for _, c := range centers {
				if d := sqDist5D(norm[i], c); d < minD {
					minD = d
				}
			}
			if minD > bestDist {
				bestDist = minD
				bestIdx = i
			}
		}
		if bestIdx < 0 {
			break
		}
		chosen[bestIdx] = true
		centers = append(centers, norm[bestIdx])
	}

	labels := make([]int, len(norm))
	for iter := 0; iter < 16; iter++ {
		changed := false
		for i := range norm {
			bestC := 0
			bestD := sqDist5D(norm[i], centers[0])
			for c := 1; c < len(centers); c++ {
				if d := sqDist5D(norm[i], centers[c]); d < bestD {
					bestD = d
					bestC = c
				}
			}
			if labels[i] != bestC {
				labels[i] = bestC
				changed = true
			}
		}
		if !changed && iter > 0 {
			break
		}
		var sums [][5]float64
		sums = make([][5]float64, len(centers))
		counts := make([]int, len(centers))
		for i, c := range labels {
			counts[c]++
			for d := 0; d < 5; d++ {
				sums[c][d] += norm[i][d]
			}
		}
		for c := range centers {
			if counts[c] == 0 {
				continue
			}
			for d := 0; d < 5; d++ {
				centers[c][d] = sums[c][d] / float64(counts[c])
			}
		}
	}

	// Pick medoid (nearest real point) for each non-empty cluster.
	medoids := make([]string, 0, len(centers))
	for c := range centers {
		bestIdx := -1
		bestD := math.Inf(1)
		for i, lbl := range labels {
			if lbl != c {
				continue
			}
			d := sqDist5D(norm[i], centers[c])
			if d < bestD {
				bestD = d
				bestIdx = i
			}
		}
		if bestIdx >= 0 {
			medoids = append(medoids, sorted[bestIdx].ID)
		}
	}
	for i, p := range sorted {
		assignments[p.ID] = labels[i]
	}
	sort.Strings(medoids)
	return medoids, assignments
}
