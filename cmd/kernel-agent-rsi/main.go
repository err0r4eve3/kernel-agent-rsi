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
	if os.Args[1] == "-h" || os.Args[1] == "--help" || os.Args[1] == "help" {
		usage()
		return
	}
	if err := dispatch(os.Args[1:]); err != nil {
		if err == errUnknownTopCommand {
			usage()
			os.Exit(2)
		}
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}

var errUnknownTopCommand = fmt.Errorf("unknown command")

func dispatch(argv []string) error {
	if len(argv) == 0 {
		return errUnknownTopCommand
	}
	cmd := argv[0]
	args := argv[1:]
	switch cmd {
	case "selftest":
		return cmdSelftest()
	case "leak-check":
		return cmdLeakCheck(args)
	case "demo":
		return cmdDemo()
	case "doctor":
		return cmdDoctor(args)
	case "init":
		return cmdInit(args)
	case "lint":
		return cmdLint(args)
	case "memory":
		return cmdMemory(args)
	case "hw":
		return cmdHW(args)
	case "profile":
		return cmdProfile(args)
	case "diag":
		return cmdDiag(args)
	case "kb":
		return cmdKB(args)
	case "brief":
		return cmdBrief(args)
	case "patch":
		return cmdPatch(args)
	case "screen":
		return cmdScreen(args)
	case "replay":
		return cmdReplay(args)
	case "autotune":
		return cmdAutotune(args)
	case "campaign":
		return cmdCampaign(args)
	case "top", "board":
		return cmdTop(args)
	case "explain":
		return cmdExplain(args)
	case "gc":
		return cmdGC(args)
	case "review":
		return cmdReview(args)
	case "harness":
		return cmdHarness(args)
	case "gateway":
		return cmdGateway(args)
	case "probe":
		return cmdProbe(args)
	case "bench":
		return cmdBench(args)
	case "queue":
		return cmdQueue(args)
	case "rsi":
		return cmdRSI(args)
	case "mcp":
		return cmdMCP(args)
	case "adapter-synthetic":
		return adapter.RunSyntheticCLI(args, os.Stdout)
	case "adapter-cmd":
		return adapter.RunCmdAdapterCLI(args, os.Stdout)
	case "-h", "--help", "help":
		usage()
		return nil
	default:
		fmt.Fprintf(os.Stderr, "unknown command: %s\n", cmd)
		return errUnknownTopCommand
	}
}

// interruptContext is canceled by Ctrl-C or SIGTERM, so that a command stops its evaluation processes
// before it exits. They run in their own process groups and do not receive the terminal's signal.
func interruptContext() (context.Context, context.CancelFunc) {
	return signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
}

func usage() {
	fmt.Println(`kernel-agent-rsi — unified Go control plane + Rust karsi-verify core (zero CGO / zero Python, runtime root .karsi/)

Commands:
  selftest                       Run Rust Variant Zoo + lint + UQ self-tests
  leak-check [path]              Scan path for secrets/home paths (--selftest, --patterns-file)
  demo                           Run zero-GPU end-to-end Go+Rust walkthrough (incl. funnel)
  doctor                         Run container/host environment, GPU lock, toolchain, SQLite, and adapter preflight checks
  init                           Scaffold a T0-verified evaluation adapter and baseline kernel (--backend triton|cuda|maca|c)
  lint kernel|memory|ledger|kb|retro  Run unified Rust mechanical linter
  memory append|verify|reindex|note|l0|recall|diff|regrade|closed-index|mixed-effects|export-rlvr|rewind-import|set-policy|export-bundle|import-bundle
  hw probe|list|show|record|import|export  Hardware fingerprint & empirical metrics KB (public + local)
  profile                        Run or parse official profilers (ncu|nsys|mcprofiler|rocprofv3|custom)
  diag ptxas|sanitizer|compiler|resource-diff|numerical|ir|ir-diff  Parse compiler/sanitizer logs, resource diff, numerical failure, or IR
  kb search|get|list             Search or fetch read-only hardware/Kernel-Zoo knowledge base cards
  brief                          Build single-turn byte-capped context pack
  patch                          Apply surgical SEARCH/REPLACE edits or --param K=V overrides
  screen                         Run T0 -> [compile-only] -> T1 -> T2 funnel
  replay                         Judge recorded screens again under other promotion policies (zero GPU)
  autotune                       Hardware-pruned multi-fidelity parameter sweep
  campaign start|next|submit|restore-parent|sweep|result|finish|friction|export|audit|trace|run|hook|worker|migrate-arch  Kernel campaign driven by an external coding agent
  top                            Low-attention campaign TUI & summary table (--db [--table|--once|--json|--no-motion|--rsi|--replay])
  board                          Alias for top
  explain                        Render white-box causal attribution waterfall (--run-dir [--json])
  gc                             Prune closed-campaign scratch artifacts, stale telemetry rows, and VACUUM SQLite (--root|--db)
  review claim|stop|list         Adversarial claim and stop verification against raw artifacts
  harness validate|experience-put|experience-search  Harness surface validation and FTS5 experience store
  gateway serve                  Start credential-injecting outbound HTTP security gateway
  probe                          Run unified L0 probes (host, gpu) and optionally persist to SQLite
  bench amdahl|headroom|flashinfer-import|swe-kernel-import|byte-floor|roofline|attention-roofline|router-fit|router-select|calibrate-proxy|schedule-plan
  queue enqueue|tick|drain|status|cancel|collect|pool-status
  rsi enforcers|dream|gate|apply|ingest|curate|active-context|transfer|rubrics|audit-trajectory|friction-export|distill|audit|export|regrade-rebuild|evolve-rules|evolve-harness|eval-corpus|flywheel|retro|rollback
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
