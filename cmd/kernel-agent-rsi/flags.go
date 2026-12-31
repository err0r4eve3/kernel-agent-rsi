package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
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
	} else if st, err := os.Stat(p); err == nil && st.IsDir() {
		p = store.CampaignsDBPath(p)
	}
	return store.Open(p)
}

func loadOptimizeKB(kbDir string) (*kb.Store, error) {
	resolvedKB := kb.DiscoverDir(kbDir)
	if resolvedKB == "" {
		return nil, nil
	}
	if _, err := os.Stat(resolvedKB); err != nil {
		return nil, nil
	}
	return kb.Load(resolvedKB)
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

func sameResolvedPath(a, b string) bool {
	aa, err1 := filepath.Abs(a)
	ab, err2 := filepath.Abs(b)
	if err1 != nil || err2 != nil {
		return a == b
	}
	if ra, err := filepath.EvalSymlinks(aa); err == nil {
		aa = ra
	}
	if rb, err := filepath.EvalSymlinks(ab); err == nil {
		ab = rb
	}
	return aa == ab
}

func resolveCampaignLockedAdapter(adapterSpec, adapterCmdJSON string, sc tools.CampaignScope, hasCamp bool) (*adapter.Runner, error) {
	if hasCamp && (sc.AdapterSpec != "" || len(sc.AdapterCmd) > 0) {
		if adapterSpec != "" && sc.AdapterSpec != "" && !sameResolvedPath(adapterSpec, sc.AdapterSpec) {
			return nil, fmt.Errorf("--adapter-spec %s disagrees with active campaign %s locked adapter %s", adapterSpec, sc.CampaignID, sc.AdapterSpec)
		}
		if adapterCmdJSON != "" && len(sc.AdapterCmd) > 0 {
			lockedJSON, _ := json.Marshal(sc.AdapterCmd)
			if strings.TrimSpace(adapterCmdJSON) != string(lockedJSON) {
				return nil, fmt.Errorf("--adapter-cmd disagrees with active campaign %s locked adapter command", sc.CampaignID)
			}
		}
		if adapterSpec == "" && adapterCmdJSON == "" {
			adapterSpec = sc.AdapterSpec
			if len(sc.AdapterCmd) > 0 {
				b, err := json.Marshal(sc.AdapterCmd)
				if err != nil {
					return nil, err
				}
				adapterCmdJSON = string(b)
			}
		}
	}
	return resolveAdapterRunner(adapterSpec, adapterCmdJSON)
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

// flagsFor returns a flag set that holds only the flags of all that sub reads. An option of another
// subcommand is then an error instead of a setting that silently does nothing.
func flagsFor(all *flag.FlagSet, sub string, bySub map[string]string) (*flag.FlagSet, error) {
	names, ok := bySub[sub]
	if !ok {
		return nil, fmt.Errorf("unknown %s subcommand", all.Name())
	}
	fs := flag.NewFlagSet(all.Name(), all.ErrorHandling())
	for _, name := range strings.Fields(names) {
		f := all.Lookup(name)
		if f == nil {
			return nil, fmt.Errorf("%s: flag --%s is listed but not defined", all.Name(), name)
		}
		fs.Var(f.Value, f.Name, f.Usage)
	}
	return fs, nil
}

// flagWasSet reports whether the command line set the flag.
func flagWasSet(fs *flag.FlagSet, name string) bool {
	set := false
	fs.Visit(func(f *flag.Flag) { set = set || f.Name == name })
	return set
}
