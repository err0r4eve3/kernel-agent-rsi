package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/signal"
	"syscall"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
)

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	cmd := os.Args[1]
	args := os.Args[2:]
	var err error
	switch cmd {
	case "selftest":
		err = cmdSelftest()
	case "leak-check":
		err = cmdLeakCheck(args)
	case "demo":
		err = cmdDemo()
	case "doctor":
		err = cmdDoctor(args)
	case "init":
		err = cmdInit(args)
	case "lint":
		err = cmdLint(args)
	case "memory":
		err = cmdMemory(args)
	case "hw":
		err = cmdHW(args)
	case "profile":
		err = cmdProfile(args)
	case "diag":
		err = cmdDiag(args)
	case "kb":
		err = cmdKB(args)
	case "brief":
		err = cmdBrief(args)
	case "patch":
		err = cmdPatch(args)
	case "screen":
		err = cmdScreen(args)
	case "replay":
		err = cmdReplay(args)
	case "autotune":
		err = cmdAutotune(args)
	case "optimize":
		err = cmdOptimize(args)
	case "campaign":
		err = cmdCampaign(args)
	case "probe":
		err = cmdProbe(args)
	case "bench":
		err = cmdBench(args)
	case "queue":
		err = cmdQueue(args)
	case "rsi":
		err = cmdRSI(args)
	case "mcp":
		err = cmdMCP(args)
	case "adapter-synthetic":
		err = adapter.RunSyntheticCLI(args, os.Stdout)
	case "adapter-cmd":
		err = adapter.RunCmdAdapterCLI(args, os.Stdout)
	case "-h", "--help", "help":
		usage()
		return
	default:
		fmt.Fprintf(os.Stderr, "unknown command: %s\n", cmd)
		usage()
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}

// interruptContext is canceled by Ctrl-C or SIGTERM, so that a command stops its evaluation processes
// before it exits. They run in their own process groups and do not receive the terminal's signal.
func interruptContext() (context.Context, context.CancelFunc) {
	return signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
}

func usage() {
	fmt.Println(`kernel-agent-rsi (Go control plane + Rust karsi-verify core, zero CGO / zero Python)

Commands:
  selftest                       Run Rust Variant Zoo + lint + UQ self-tests
  leak-check [path]              Scan path for secrets/home paths (--selftest, --patterns-file)
  demo                           Run zero-GPU end-to-end Go+Rust walkthrough (incl. funnel)
  doctor                         Run container/host environment, GPU lock, toolchain, SQLite, and adapter preflight checks
  init                           Scaffold a T0-verified evaluation adapter and baseline kernel (--backend triton|cuda|maca|c)
  lint kernel|memory|ledger      Run unified Rust mechanical linter
  memory append|verify|reindex|note|l0|recall|diff|regrade|closed-index|mixed-effects|export-rlvr|rewind-import|set-policy|export-bundle|import-bundle
  hw probe|list|show|record|import|export  Hardware fingerprint & empirical metrics KB (public + local)
  profile                        Run or parse official profilers (ncu|nsys|mcprofiler|rocprofv3|custom)
  diag ptxas|sanitizer|compiler|resource-diff|numerical|ir  Parse compiler/sanitizer logs, resource diff, numerical failure, or IR
  kb search|list                 Search read-only hardware/Kernel-Zoo knowledge base cards
  brief                          Build single-turn byte-capped context pack for slow LLMs
  patch                          Apply surgical SEARCH/REPLACE edits or --param K=V overrides
  screen                         Run T0 -> [compile-only] -> T1 -> T2 funnel
  replay                         Judge recorded screens again under other promotion policies (zero GPU)
  autotune                       Hardware-pruned multi-fidelity parameter sweep
  campaign start|next|submit|sweep|result|finish|friction|export|run|hook|worker|migrate-arch  Kernel campaign driven by an external coding agent
  optimize                       Autonomous search loop (slow-LLM SSE, prefetch, bandit, router)
  probe                          Run unified L0 probes (host, gpu) and optionally persist to SQLite
  bench amdahl|flashinfer-import|swe-kernel-import|byte-floor|roofline|attention-roofline|router-fit|router-select|calibrate-proxy|schedule-plan
  queue enqueue|tick|drain|status|cancel|collect|pool-status
  rsi enforcers|dream|gate|apply|rollback
  mcp                            Run stdio MCP JSON-RPC 2.0 server
  adapter-synthetic              Built-in pure-Go synthetic adapter (preflight|measure)
  adapter-cmd                    Built-in pure-Go process-isolated GPU command adapter`)
}

func printJSON(v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	fmt.Println(string(b))
	return nil
}
