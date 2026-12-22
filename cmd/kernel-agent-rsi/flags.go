package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
)

// headerFlags collects repeatable "Name: value" HTTP header flags.
type headerFlags struct {
	m map[string]string
}

func (h *headerFlags) String() string {
	if h == nil || len(h.m) == 0 {
		return ""
	}
	keys := make([]string, 0, len(h.m))
	for k := range h.m {
		keys = append(keys, k)
	}
	return strings.Join(keys, ",") // header values are never printed
}

func (h *headerFlags) Set(v string) error {
	parts := strings.SplitN(v, ":", 2)
	if len(parts) != 2 || strings.TrimSpace(parts[0]) == "" {
		return fmt.Errorf("invalid header %q (want 'Name: value')", v)
	}
	if h.m == nil {
		h.m = map[string]string{}
	}
	h.m[strings.TrimSpace(parts[0])] = strings.TrimSpace(parts[1])
	return nil
}

type stringListFlag []string

func (f *stringListFlag) String() string { return strings.Join(*f, ",") }
func (f *stringListFlag) Set(v string) error {
	*f = append(*f, v)
	return nil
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
