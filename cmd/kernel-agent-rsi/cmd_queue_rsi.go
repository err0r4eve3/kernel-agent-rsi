package main

import (
	"bytes"
	"encoding/json"
	"errors"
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
	writeCfg := fs.String("write-config", "", "upsert kernel-agent-rsi into an MCP JSON config file (e.g. ~/.gemini/config/mcp_config.json) and exit")
	var extraRoots []string
	roots := []string{"."}
	fs.Func("allow-root", "extra directory that tool path arguments may read and write, besides the working directory (repeatable)", func(v string) error {
		if v == "" {
			return fmt.Errorf("directory is empty")
		}
		extraRoots = append(extraRoots, v)
		roots = append(roots, v)
		return nil
	})
	_ = fs.Parse(args)
	if *toolSet != "campaign" && *toolSet != "all" {
		return fmt.Errorf("--tools must be campaign or all, not %q", *toolSet)
	}
	if *writeCfg != "" {
		return writeMCPClientConfig(fs, *writeCfg, *kbDir, *adapterSpec, *adapterCmdJSON, *toolSet, *noFinish, extraRoots)
	}
	campaigns, err := newCampaignService(*campaignRoot, campaignJudge{adapterSpec: *adapterSpec, adapterCmdJSON: *adapterCmdJSON, kbDir: *kbDir})
	if err != nil {
		return err
	}
	// Agents read the parent sources and full reports there.
	roots = append(roots, campaigns.Root)

	rootExplicit := false
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "root" {
			rootExplicit = true
		}
	})
	memRoot := *root
	if !rootExplicit && *toolSet == "campaign" {
		memRoot = filepath.Join(campaigns.Root, "memory")
	}

	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	st, err := memory.Open(memRoot, c)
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

func writeMCPClientConfig(fs *flag.FlagSet, cfgPath, kbDir, adapterSpec, adapterCmdJSON, toolSet string, noFinish bool, extraRoots []string) error {
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	cmdPath, err := filepath.Abs(exe)
	if err != nil {
		return err
	}
	if cmdOverride := strings.TrimSpace(os.Getenv("KARSI_MCP_COMMAND")); cmdOverride != "" {
		if cmdPath, err = filepath.Abs(cmdOverride); err != nil {
			return err
		}
	}
	setFlags := map[string]string{}
	fs.Visit(func(f *flag.Flag) { setFlags[f.Name] = f.Value.String() })

	serverArgs := []string{"mcp"}
	for _, name := range []string{"root", "queue-dir", "campaign-root", "kb-dir"} {
		if v, ok := setFlags[name]; ok && v != "" {
			abs, aerr := filepath.Abs(v)
			if aerr != nil {
				return aerr
			}
			serverArgs = append(serverArgs, "--"+name, abs)
		}
	}
	if adapterSpec != "" {
		absSpec, aerr := filepath.Abs(adapterSpec)
		if aerr != nil {
			return aerr
		}
		if _, serr := os.Stat(absSpec); serr != nil {
			return fmt.Errorf("adapter spec not found: %w", serr)
		}
		serverArgs = append(serverArgs, "--adapter-spec", absSpec)
	}
	if adapterCmdJSON != "" {
		serverArgs = append(serverArgs, "--adapter-cmd", adapterCmdJSON)
	}
	if _, ok := setFlags["tools"]; ok {
		serverArgs = append(serverArgs, "--tools", toolSet)
	}
	if noFinish {
		serverArgs = append(serverArgs, "--no-finish")
	}
	for _, r := range extraRoots {
		absRoot, aerr := filepath.Abs(r)
		if aerr != nil {
			return aerr
		}
		serverArgs = append(serverArgs, "--allow-root", absRoot)
	}

	envMap := map[string]string{}
	if home := strings.TrimSpace(os.Getenv("KARSI_HOME")); home != "" {
		if abs, aerr := filepath.Abs(home); aerr == nil {
			envMap["KARSI_HOME"] = abs
		}
	}
	if resolvedKB := kb.DiscoverDir(kbDir); resolvedKB != "" {
		if abs, aerr := filepath.Abs(resolvedKB); aerr == nil {
			if info, serr := os.Stat(abs); serr == nil && info.IsDir() {
				envMap["KARSI_KB_DIR"] = abs
			}
		}
	}
	if pubHW := memory.DiscoverPublicHardwareDir(""); pubHW != "" {
		if abs, aerr := filepath.Abs(pubHW); aerr == nil {
			if info, serr := os.Stat(abs); serr == nil && info.IsDir() {
				envMap["KARSI_HARDWARE_DIR"] = abs
			}
		}
	}
	if vbin, verr := verify.DiscoverBinary(""); verr == nil && vbin != "" {
		if abs, aerr := filepath.Abs(vbin); aerr == nil {
			envMap["KARSI_VERIFY_BIN"] = abs
		}
	}

	entry := map[string]any{"command": cmdPath, "args": serverArgs}
	if len(envMap) > 0 {
		entry["env"] = envMap
	}
	absCfg, err := upsertMCPServersJSON(cfgPath, mcpServerName, entry)
	if err != nil {
		return err
	}
	return printJSON(map[string]any{"ok": true, "config": absCfg, "server": mcpServerName, "command": cmdPath, "args": serverArgs})
}

func upsertMCPServersJSON(cfgPath, serverName string, entry map[string]any) (string, error) {
	absCfg, err := filepath.Abs(cfgPath)
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(filepath.Dir(absCfg), 0o755); err != nil {
		return "", err
	}
	doc := map[string]any{}
	if _, lerr := os.Lstat(absCfg); lerr == nil {
		raw, rerr := os.ReadFile(absCfg)
		if rerr != nil && !errors.Is(rerr, os.ErrNotExist) {
			return "", rerr
		}
		if len(bytes.TrimSpace(raw)) > 0 {
			if err := json.Unmarshal(raw, &doc); err != nil {
				return "", fmt.Errorf("invalid JSON in %s: %w", absCfg, err)
			}
			if berr := os.WriteFile(absCfg+".bak.karsi", raw, 0o600); berr != nil {
				return "", berr
			}
		}
	}
	var servers map[string]any
	if existing, ok := doc["mcpServers"]; ok && existing != nil {
		servers, ok = existing.(map[string]any)
		if !ok {
			return "", fmt.Errorf("%s: mcpServers must be a JSON object", absCfg)
		}
	} else {
		servers = map[string]any{}
	}
	servers[serverName] = entry
	doc["mcpServers"] = servers
	out, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return "", err
	}
	if err := os.WriteFile(absCfg, append(out, '\n'), 0o644); err != nil {
		return "", err
	}
	return absCfg, nil
}
