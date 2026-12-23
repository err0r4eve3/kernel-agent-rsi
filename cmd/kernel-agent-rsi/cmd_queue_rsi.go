package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/mcp"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/queue"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/runner"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func cmdQueue(args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: queue <enqueue|tick|drain|status|cancel|collect|pool-status> [flags]")
	}
	sub := args[0]
	fs := flag.NewFlagSet("queue "+sub, flag.ExitOnError)
	dir := fs.String("dir", ".karsi-queue", "queue directory")
	id := fs.String("id", "", "job ID")
	cmdJSON := fs.String("cmd-json", "", "JSON array command")
	transport := fs.String("transport", "local", "local|ssh")
	sshHost := fs.String("ssh-host", "", "SSH host for remote transport")
	remoteDir := fs.String("remote-dir", "", "remote directory for SSH transport")
	slotsStr := fs.String("slots", "slot-0", "comma-separated pool slot names")
	attemptDir := fs.String("attempt-dir", "", "attempt directory for collect")
	destDir := fs.String("dest-dir", "", "destination directory for collect")
	timeout := fs.Duration("timeout", 60*time.Second, "drain timeout")
	_ = fs.Parse(args[1:])

	if sub == "collect" {
		out := *destDir
		if out == "" {
			out = filepath.Join(*attemptDir, "collected")
		}
		sum, err := runner.Collect(*attemptDir, out)
		if err != nil {
			return err
		}
		return printJSON(sum)
	}
	if sub == "pool-status" {
		slots := strings.Split(*slotsStr, ",")
		pool, err := queue.OpenPool(*dir, slots)
		if err != nil {
			return err
		}
		st, err := pool.Status()
		if err != nil {
			return err
		}
		return printJSON(st)
	}

	q, err := queue.Open(*dir)
	if err != nil {
		return err
	}
	switch sub {
	case "enqueue":
		var cmd []string
		if err := json.Unmarshal([]byte(*cmdJSON), &cmd); err != nil {
			return err
		}
		job, err := q.Enqueue(queue.EnqueueRequest{
			ID:        *id,
			Command:   cmd,
			Transport: *transport,
			SSHHost:   *sshHost,
			RemoteDir: *remoteDir,
		})
		if err != nil {
			return err
		}
		return printJSON(job)
	case "tick":
		rep, err := q.Tick()
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "drain":
		rep, err := q.Drain(*timeout, 100*time.Millisecond)
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "status":
		rep, err := q.Status()
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "cancel":
		if err := q.Cancel(*id); err != nil {
			return err
		}
		return printJSON(map[string]any{"canceled": *id})
	default:
		return fmt.Errorf("unknown queue subcommand %q", sub)
	}
}

func cmdRSI(args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: rsi <enforcers|dream|gate|apply|rollback> [flags]")
	}
	sub := args[0]
	fs := flag.NewFlagSet("rsi "+sub, flag.ExitOnError)
	root := fs.String("root", ".karsi-memory", "memory store root")
	runID := fs.String("run-id", "", "staging/gate run ID")
	staging := fs.String("staging-dir", "", "staging directory")
	casesFile := fs.String("cases", "", "replay cases JSON file")
	requireNoMemFail := fs.Bool("require-no-memory-fail", true, "reject cases that pass under no_memory control arm")
	strictSources := fs.Bool("strict-sources", false, "require sources frontmatter on staged notes")
	_ = fs.Parse(args[1:])

	if sub == "enforcers" {
		reg, err := rsi.OpenEnforcerRegistry(filepath.Join(*root, "enforcers.json"))
		if err != nil {
			return err
		}
		if len(reg.Entries) == 0 {
			for _, e := range rsi.DefaultEnforcers() {
				_ = reg.Upsert(e, false)
			}
			_ = reg.Save()
		}
		return printJSON(reg.Entries)
	}

	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	st, err := memory.Open(*root, c)
	if err != nil {
		return err
	}
	defer st.Close()

	switch sub {
	case "dream":
		res, err := rsi.Dream(st, *runID, rsi.DeterministicSynthesizer)
		if err != nil {
			return err
		}
		return printJSON(res)
	case "gate":
		var cases []rsi.ReplayCase
		if *casesFile != "" {
			b, err := os.ReadFile(*casesFile)
			if err != nil {
				return err
			}
			if err := json.Unmarshal(b, &cases); err != nil {
				return err
			}
		}
		rec, err := rsi.RunGate(st, rsi.GateConfig{
			RunID:               *runID,
			StagingDir:          *staging,
			Cases:               cases,
			RequireNoMemoryFail: *requireNoMemFail,
			StrictSources:       *strictSources,
		})
		if err != nil {
			return err
		}
		if err := printJSON(rec); err != nil {
			return err
		}
		if !rec.Passed {
			os.Exit(1)
		}
		return nil
	case "apply":
		if err := rsi.Apply(st, *runID); err != nil {
			return err
		}
		return printJSON(map[string]any{"applied": *runID})
	case "rollback":
		if err := rsi.Rollback(st, *runID); err != nil {
			return err
		}
		return printJSON(map[string]any{"rolled_back": *runID})
	default:
		return fmt.Errorf("unknown rsi subcommand %q", sub)
	}
}

func cmdMCP(args []string) error {
	fs := flag.NewFlagSet("mcp", flag.ExitOnError)
	root := fs.String("root", ".karsi-memory", "memory store root")
	qdir := fs.String("queue-dir", ".karsi-queue", "queue directory")
	kbDir := fs.String("kb-dir", "", "read-only knowledge base directory (auto-discovers KARSI_KB_DIR, ./kb, or bundle kb/)")
	adapterSpec := fs.String("adapter-spec", "", "optional JSON spec path for process-isolated adapter-cmd")
	adapterCmdJSON := fs.String("adapter-cmd", "", "optional JSON array custom adapter executable")
	campaignRoot := fs.String("campaign-root", defaultCampaignRoot(), "directory of all campaigns (env KARSI_CAMPAIGN_ROOT)")
	toolSet := fs.String("tools", "campaign", "campaign (campaign, knowledge, hardware and profile tools) or all")
	noFinish := fs.Bool("no-finish", false, "leave out campaign_finish; campaign run re-tests and closes the campaign itself")
	roots := []string{"."}
	fs.Func("allow-root", "extra directory that tool path arguments may read and write, besides the working directory (repeatable)", func(v string) error {
		if v == "" {
			return fmt.Errorf("directory is empty")
		}
		roots = append(roots, v)
		return nil
	})
	_ = fs.Parse(args)
	if *toolSet != "campaign" && *toolSet != "all" {
		return fmt.Errorf("--tools must be campaign or all, not %q", *toolSet)
	}
	campaigns, err := newCampaignService(*campaignRoot, campaignJudge{adapterSpec: *adapterSpec, adapterCmdJSON: *adapterCmdJSON, kbDir: *kbDir})
	if err != nil {
		return err
	}
	// Agents read the parent sources and full reports there.
	roots = append(roots, campaigns.Root)

	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	st, err := memory.Open(*root, c)
	if err != nil {
		return err
	}
	defer st.Close()
	q, err := queue.Open(*qdir)
	if err != nil {
		return err
	}
	ar, err := resolveAdapterRunner(*adapterSpec, *adapterCmdJSON)
	if err != nil {
		return err
	}
	srv := &mcp.Server{Memory: st, Verifier: c, Queue: q, Adapter: ar, KBDir: kb.DiscoverDir(*kbDir), Roots: roots,
		Campaigns: campaigns, Focused: *toolSet == "campaign", NoFinish: *noFinish}
	return srv.Serve(os.Stdin, os.Stdout)
}
