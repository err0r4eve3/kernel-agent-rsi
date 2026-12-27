package search

import (
	"fmt"
	"math/rand"
	"sort"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func renderTemplate(tmpl string, params map[string]string) string {
	out, _, err := patch.ApplyParamOverrides(tmpl, params)
	if err == nil {
		return out
	}
	// Preserve fallback replacement for partial templates that contain only `{{KEY}}`.
	res := tmpl
	for k, v := range params {
		res = strings.ReplaceAll(res, "{{"+k+"}}", v)
	}
	return res
}

func orderedParamKeys(params map[string][]string) []string {
	keys := make([]string, 0, len(params))
	for k := range params {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func totalSpaceSize(space TuneSpace) int {
	if len(space.Params) == 0 {
		return 0
	}
	prod := 1
	for _, vals := range space.Params {
		if len(vals) == 0 {
			continue
		}
		if prod > 1_000_000/len(vals) {
			return 1_000_000
		}
		prod *= len(vals)
	}
	return prod
}

func bindInferredTuneSpace(space TuneSpace) TuneSpace {
	findKey := func(candidates ...string) string {
		for _, cand := range candidates {
			for k := range space.Params {
				if strings.EqualFold(k, cand) {
					return k
				}
			}
		}
		return ""
	}
	if space.ThreadsParam == "" {
		space.ThreadsParam = findKey("THREADS", "BLOCK_THREADS", "NUM_THREADS", "THREADS_PER_BLOCK")
	}
	if space.SmemParam == "" {
		space.SmemParam = findKey("SMEM_BYTES", "SHARED_BYTES", "SHARED_MEM", "SMEM")
	}
	if space.RegsParam == "" {
		space.RegsParam = findKey("MAXNREG", "REGS_PER_THREAD", "NUM_REGS")
	}
	return space
}

func checkStaticFeasibility(params map[string]string, space TuneSpace, arch *verify.ArchSpec) (bool, string) {
	if arch == nil {
		return true, ""
	}
	space = bindInferredTuneSpace(space)
	if space.ThreadsParam != "" {
		if raw, ok := params[space.ThreadsParam]; ok {
			t, err := strconv.ParseUint(strings.TrimSpace(raw), 10, 64)
			if err != nil || t == 0 {
				return false, fmt.Sprintf("invalid %s=%q", space.ThreadsParam, raw)
			}
			if arch.MaxThreadsPerCU != nil && *arch.MaxThreadsPerCU > 0 && t > *arch.MaxThreadsPerCU {
				return false, fmt.Sprintf("%s=%d > max_threads_per_cu=%d", space.ThreadsParam, t, *arch.MaxThreadsPerCU)
			}
			if arch.WarpSize != nil && *arch.WarpSize > 0 && t%*arch.WarpSize != 0 {
				return false, fmt.Sprintf("%s=%d not divisible by warp_size=%d", space.ThreadsParam, t, *arch.WarpSize)
			}
		}
	}
	for k, raw := range params {
		if !strings.EqualFold(k, "num_warps") {
			continue
		}
		w, err := strconv.ParseUint(strings.TrimSpace(raw), 10, 64)
		if err != nil || w == 0 {
			return false, fmt.Sprintf("invalid %s=%q", k, raw)
		}
		warpSize := uint64(32)
		if arch.WarpSize != nil && *arch.WarpSize > 0 {
			warpSize = *arch.WarpSize
		}
		if arch.MaxThreadsPerCU != nil && *arch.MaxThreadsPerCU > 0 && w*warpSize > *arch.MaxThreadsPerCU {
			return false, fmt.Sprintf("%s=%d (%d threads) > max_threads_per_cu=%d", k, w, w*warpSize, *arch.MaxThreadsPerCU)
		}
	}
	if space.SmemParam != "" {
		if raw, ok := params[space.SmemParam]; ok {
			s, err := strconv.ParseUint(strings.TrimSpace(raw), 10, 64)
			if err != nil {
				return false, fmt.Sprintf("invalid %s=%q", space.SmemParam, raw)
			}
			if arch.MaxSharedMemPerWorkgroupBytes != nil && *arch.MaxSharedMemPerWorkgroupBytes > 0 && s > *arch.MaxSharedMemPerWorkgroupBytes {
				return false, fmt.Sprintf("%s=%d > max_shared_mem_per_workgroup_bytes=%d", space.SmemParam, s, *arch.MaxSharedMemPerWorkgroupBytes)
			}
			if arch.MaxSharedMemPerCUBytes != nil && *arch.MaxSharedMemPerCUBytes > 0 && s > *arch.MaxSharedMemPerCUBytes {
				return false, fmt.Sprintf("%s=%d > max_shared_mem_per_cu_bytes=%d", space.SmemParam, s, *arch.MaxSharedMemPerCUBytes)
			}
		}
	}
	if space.RegsParam != "" && space.ThreadsParam != "" && arch.MaxRegsPerCU != nil && *arch.MaxRegsPerCU > 0 {
		rawR, okR := params[space.RegsParam]
		rawT, okT := params[space.ThreadsParam]
		if okR && okT {
			r, errR := strconv.ParseUint(strings.TrimSpace(rawR), 10, 64)
			t, errT := strconv.ParseUint(strings.TrimSpace(rawT), 10, 64)
			if errR != nil || errT != nil || r == 0 || t == 0 {
				return false, fmt.Sprintf("invalid %s=%q or %s=%q", space.ThreadsParam, rawT, space.RegsParam, rawR)
			}
			if t > (*arch.MaxRegsPerCU)/r {
				return false, fmt.Sprintf("%s*%s=%d > max_regs_per_cu=%d", space.ThreadsParam, space.RegsParam, t*r, *arch.MaxRegsPerCU)
			}
		}
	}
	return true, ""
}

func expandGrid(space TuneSpace) []map[string]string {
	keys := orderedParamKeys(space.Params)
	if len(keys) == 0 {
		return nil
	}
	var out []map[string]string
	var rec func(idx int, cur map[string]string)
	rec = func(idx int, cur map[string]string) {
		if space.MaxTrials > 0 && len(out) >= space.MaxTrials {
			return
		}
		if idx == len(keys) {
			cp := make(map[string]string, len(cur))
			for k, v := range cur {
				cp[k] = v
			}
			out = append(out, cp)
			return
		}
		k := keys[idx]
		for _, v := range space.Params[k] {
			cur[k] = v
			rec(idx+1, cur)
			if space.MaxTrials > 0 && len(out) >= space.MaxTrials {
				return
			}
		}
	}
	rec(0, map[string]string{})
	return out
}

func expandRandom(space TuneSpace) []map[string]string {
	keys := orderedParamKeys(space.Params)
	if len(keys) == 0 {
		return nil
	}
	n := space.MaxTrials
	if n <= 0 {
		n = 8
	}
	seed := space.Seed
	if seed == 0 {
		seed = 42
	}
	rng := rand.New(rand.NewSource(seed))
	out := make([]map[string]string, 0, n)
	seen := make(map[string]bool)
	for i := 0; i < n*4 && len(out) < n; i++ {
		cfg := make(map[string]string, len(keys))
		var sig strings.Builder
		for _, k := range keys {
			vals := space.Params[k]
			if len(vals) == 0 {
				continue
			}
			v := vals[rng.Intn(len(vals))]
			cfg[k] = v
			sig.WriteString(k + "=" + v + ";")
		}
		if !seen[sig.String()] {
			seen[sig.String()] = true
			out = append(out, cfg)
		}
	}
	return out
}

func paramsKey(p map[string]string) string {
	keys := make([]string, 0, len(p))
	for k := range p {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	parts := make([]string, len(keys))
	for i, k := range keys {
		parts[i] = k + "=" + p[k]
	}
	return strings.Join(parts, ",")
}
