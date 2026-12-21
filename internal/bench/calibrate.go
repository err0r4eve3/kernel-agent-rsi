package bench

import (
	"fmt"
	"math"
	"sort"
)

// ProxyAnchor pairs a ground-truth target-hardware delta (%) with a local proxy measurement delta (%).
type ProxyAnchor struct {
	Name          string  `json:"name"`
	TrueDeltaPct  float64 `json:"true_delta_pct"`
	ProxyDeltaPct float64 `json:"proxy_delta_pct"`
}

// ProxyCalibrationReport summarizes Day-0 3-anchor proxy calibration validity.
type ProxyCalibrationReport struct {
	AnchorCount    int     `json:"anchor_count"`
	SpearmanRho    float64 `json:"spearman_rho"`
	ConcordancePct float64 `json:"concordance_pct"`
	SignFlips      int     `json:"sign_flips"`
	Verdict        string  `json:"verdict"` // PASS | REJECT_PROXY
	Reason         string  `json:"reason,omitempty"`
}

func averageRanks(vals []float64) []float64 {
	n := len(vals)
	idx := make([]int, n)
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(i, j int) bool { return vals[idx[i]] < vals[idx[j]] })
	ranks := make([]float64, n)
	for i := 0; i < n; {
		j := i + 1
		for j < n && vals[idx[j]] == vals[idx[i]] {
			j++
		}
		avg := float64(i+j-1)/2.0 + 1.0
		for k := i; k < j; k++ {
			ranks[idx[k]] = avg
		}
		i = j
	}
	return ranks
}

func pearson(x, y []float64) float64 {
	n := float64(len(x))
	if n < 2 {
		return 0
	}
	var sx, sy float64
	for i := range x {
		sx += x[i]
		sy += y[i]
	}
	mx, my := sx/n, sy/n
	var num, dx2, dy2 float64
	for i := range x {
		dx := x[i] - mx
		dy := y[i] - my
		num += dx * dy
		dx2 += dx * dx
		dy2 += dy * dy
	}
	den := math.Sqrt(dx2 * dy2)
	if den == 0 {
		return 0
	}
	return num / den
}

// CalibrateProxy validates a local proxy against >=3 known target-hardware anchors
// (Spearman rank correlation, pairwise concordance, and sign flips on |delta| >= 2%).
func CalibrateProxy(anchors []ProxyAnchor) (ProxyCalibrationReport, error) {
	if len(anchors) < 3 {
		return ProxyCalibrationReport{}, fmt.Errorf("calibrate-proxy requires at least 3 anchors, got %d", len(anchors))
	}
	truth := make([]float64, len(anchors))
	proxy := make([]float64, len(anchors))
	signFlips := 0
	for i, a := range anchors {
		truth[i] = a.TrueDeltaPct
		proxy[i] = a.ProxyDeltaPct
		if math.Abs(a.TrueDeltaPct) >= 2.0 && ((a.TrueDeltaPct > 0 && a.ProxyDeltaPct < 0) || (a.TrueDeltaPct < 0 && a.ProxyDeltaPct > 0)) {
			signFlips++
		}
	}
	rho := pearson(averageRanks(truth), averageRanks(proxy))
	concordant := 0
	totalPairs := 0
	for i := 0; i < len(anchors); i++ {
		for j := i + 1; j < len(anchors); j++ {
			dt := truth[i] - truth[j]
			dp := proxy[i] - proxy[j]
			if dt == 0 || dp == 0 {
				continue
			}
			totalPairs++
			if (dt > 0 && dp > 0) || (dt < 0 && dp < 0) {
				concordant++
			}
		}
	}
	concPct := 0.0
	if totalPairs > 0 {
		concPct = 100.0 * float64(concordant) / float64(totalPairs)
	}
	rep := ProxyCalibrationReport{
		AnchorCount:    len(anchors),
		SpearmanRho:    math.Round(rho*10000) / 10000,
		ConcordancePct: math.Round(concPct*100) / 100,
		SignFlips:      signFlips,
	}
	if rep.SpearmanRho >= 0.80 && signFlips == 0 {
		rep.Verdict = "PASS"
	} else {
		rep.Verdict = "REJECT_PROXY"
		rep.Reason = fmt.Sprintf("rho=%.3f (need >=0.80) or sign_flips=%d (need 0)", rep.SpearmanRho, signFlips)
	}
	return rep, nil
}
