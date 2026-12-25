package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

type stringListFlag []string

func (f *stringListFlag) String() string { return strings.Join(*f, ",") }
func (f *stringListFlag) Set(v string) error {
	*f = append(*f, v)
	return nil
}

func splitCSV(s string) []string {
	var out []string
	for _, p := range strings.Split(s, ",") {
		if t := strings.TrimSpace(p); t != "" {
			out = append(out, t)
		}
	}
	return out
}

func openStoreDB(path string) (*store.DB, error) {
	p := strings.TrimSpace(path)
	if p == "" {
		p = store.CampaignsDBPath("")
	}
	return store.Open(p)
}

func isDisabledPath(v string) bool {
	s := strings.ToLower(strings.TrimSpace(v))
	return s == "none" || s == "off" || s == "false" || s == "disabled"
}

func loadOptimizeKB(kbDir string) *kb.Store {
	var kbs *kb.Store
	if resolvedKB := kb.DiscoverDir(kbDir); resolvedKB != "" {
		if _, serr := os.Stat(resolvedKB); serr == nil {
			kbs, _ = kb.Load(resolvedKB)
		}
	}
	return kbs
}

func expandProfileCmdVars(cmd []string, specDir, configDir string) []string {
	out := make([]string, len(cmd))
	for i, a := range cmd {
		if specDir != "" {
			a = strings.ReplaceAll(a, "{spec_dir}", specDir)
		}
		if configDir != "" {
			a = strings.ReplaceAll(a, "{config_dir}", configDir)
		}
		out[i] = a
	}
	return out
}

func parseCaseList(raw string) ([]int, error) {
	var cases []int
	for _, s := range strings.Split(raw, ",") {
		s = strings.TrimSpace(s)
		if s == "" {
			continue
		}
		n, err := strconv.Atoi(s)
		if err != nil {
			return nil, err
		}
		cases = append(cases, n)
	}
	return cases, nil
}

func resolveAdapterRunner(adapterSpec, adapterCmdJSON string) (*adapter.Runner, error) {
	self, err := os.Executable()
	if err != nil {
		return nil, err
	}
	if adapterCmdJSON != "" {
		var cmd []string
		if err := json.Unmarshal([]byte(adapterCmdJSON), &cmd); err != nil {
			return nil, fmt.Errorf("invalid --adapter-cmd JSON array: %w", err)
		}
		if len(cmd) == 0 {
			return nil, fmt.Errorf("--adapter-cmd must be nonempty")
		}
		return &adapter.Runner{BridgeCmd: cmd}, nil
	}
	if adapterSpec != "" {
		supportsMulti := false
		if sb, rerr := os.ReadFile(adapterSpec); rerr == nil {
			var spec adapter.CmdAdapterSpec
			if jerr := json.Unmarshal(sb, &spec); jerr == nil {
				supportsMulti = len(spec.BenchMultiCmd) > 0 || len(spec.CheckMultiCmd) > 0
			}
		}
		return &adapter.Runner{
			BridgeCmd:         []string{self, "adapter-cmd", "--spec", adapterSpec},
			SupportsMultiCase: supportsMulti,
		}, nil
	}
	return &adapter.Runner{BridgeCmd: []string{self, "adapter-synthetic"}}, nil
}
