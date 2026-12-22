// Command karsi-relay bridges an air-gapped intranet campaign and an external strong model
// through a human, and runs the weak intranet model under hypothesis cards and edit guardrails.
//
//	karsi-relay serve   --queue q.json --config cfg.json --summary out/optimize-summary.json
//	karsi-relay digest  --queue q.json --config cfg.json --summary ... [--goal "..."]
//	karsi-relay ingest  --queue q.json < advisor_reply.txt
//	karsi-relay queue   --queue q.json
//	karsi-relay skip    --queue q.json H3
//	karsi-relay sync    --queue q.json --summary out/optimize-summary.json
//	karsi-relay export  --queue q.json --format aka H3
//	karsi-relay propose --queue q.json --inner openai --base-url http://glm:8000/v1 --model glm-5.3
//	    (used as: kernel-agent-rsi optimize --proposer cmd --proposer-cmd '["karsi-relay","propose",...]')
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/relay"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
)

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	var err error
	switch os.Args[1] {
	case "serve":
		err = cmdServe(os.Args[2:])
	case "digest":
		err = cmdDigest(os.Args[2:])
	case "ingest":
		err = cmdIngest(os.Args[2:])
	case "queue":
		err = cmdQueue(os.Args[2:])
	case "skip":
		err = cmdSkip(os.Args[2:])
	case "sync":
		err = cmdSync(os.Args[2:])
	case "export":
		err = cmdExport(os.Args[2:])
	case "propose":
		err = cmdPropose(os.Args[2:])
	case "-h", "--help", "help":
		usage()
		return
	default:
		err = fmt.Errorf("unknown subcommand %q", os.Args[1])
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "karsi-relay:", err)
		if errors.Is(err, search.ErrUnusableReply) {
			os.Exit(search.ExitUnusableReply)
		}
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprint(os.Stderr, `karsi-relay: human relay between an intranet weak model and an external strong model

  serve    local web console (digest, paste reply, queue)      --addr 127.0.0.1:8765 [--allow-host NAME]
  digest   print the redacted consult package for the external model
  ingest   parse an advisor reply from stdin (or --file) into queued cards
  queue    list cards
  skip     drop a card:            skip H3
  sync     fold optimize-summary.json results into the cards
  export   print a card for AKA:   export --format aka H3
  propose  karsi-propose/v1 cmd proposer: card injection + guardrails around the weak model

Common flags: --queue PATH (default relay/queue.json)
`)
}

type common struct {
	queue, config, summary, goal, goalFile string
	terms                                  string
	maxBytes                               int
	shapes                                 bool
}

func commonFlags(fs *flag.FlagSet) *common {
	c := &common{}
	fs.StringVar(&c.queue, "queue", "relay/queue.json", "hypothesis queue file")
	fs.StringVar(&c.config, "config", "", "optimize config JSON (cases, workloads)")
	fs.StringVar(&c.summary, "summary", "", "optimize-summary.json of the current run")
	fs.StringVar(&c.goal, "goal", "", "goal and constraints text for the digest")
	fs.StringVar(&c.goalFile, "goal-file", "", "read the goal text from this file")
	fs.StringVar(&c.terms, "redact-term", "", "comma-separated extra terms to mask in the digest")
	fs.IntVar(&c.maxBytes, "max-bytes", 6000, "digest size cap")
	fs.BoolVar(&c.shapes, "include-shapes", false, "include workload dimensions in the digest")
	return c
}

func (c *common) digestInput() (relay.DigestInput, error) {
	goal := c.goal
	if c.goalFile != "" {
		raw, err := os.ReadFile(c.goalFile)
		if err != nil {
			return relay.DigestInput{}, err
		}
		goal = string(raw)
	}
	var terms []string
	for _, t := range strings.Split(c.terms, ",") {
		if strings.TrimSpace(t) != "" {
			terms = append(terms, t)
		}
	}
	return relay.DigestInput{
		Goal: goal, ConfigPath: c.config, SummaryPath: c.summary, Queue: relay.Queue{Path: c.queue},
		RedactTerms: terms, MaxBytes: c.maxBytes, IncludeShape: c.shapes,
	}, nil
}

func cmdServe(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ExitOnError)
	c := commonFlags(fs)
	addr := fs.String("addr", "127.0.0.1:8765", "listen address (keep it on loopback: no authentication)")
	allow := fs.String("allow-host", "", "comma-separated extra host names or IPs browsers may use to reach the console")
	_ = fs.Parse(args)
	in, err := c.digestInput()
	if err != nil {
		return err
	}
	srv := &relay.Server{Digest: in, SummaryPath: c.summary, AllowedHosts: allowedHosts(*addr, *allow)}
	fmt.Fprintf(os.Stderr, "karsi-relay console: http://%s\n", *addr)
	return (&http.Server{Addr: *addr, Handler: srv.Handler(), ReadHeaderTimeout: 10 * time.Second}).ListenAndServe()
}

// allowedHosts lists the listen host (when it names one) and the operator's --allow-host values.
// A wildcard listen address names no host, so remote access then needs --allow-host.
func allowedHosts(addr, allow string) []string {
	var out []string
	if host, _, err := net.SplitHostPort(addr); err == nil && host != "" && host != "0.0.0.0" && host != "::" {
		out = append(out, host)
	}
	for _, h := range strings.Split(allow, ",") {
		if h = strings.TrimSpace(h); h != "" {
			out = append(out, h)
		}
	}
	return out
}

func cmdDigest(args []string) error {
	fs := flag.NewFlagSet("digest", flag.ExitOnError)
	c := commonFlags(fs)
	_ = fs.Parse(args)
	in, err := c.digestInput()
	if err != nil {
		return err
	}
	text, err := relay.BuildDigest(in)
	if err != nil {
		return err
	}
	fmt.Print(text)
	return nil
}

func cmdIngest(args []string) error {
	fs := flag.NewFlagSet("ingest", flag.ExitOnError)
	c := commonFlags(fs)
	file := fs.String("file", "", "advisor reply file (default stdin)")
	dry := fs.Bool("dry-run", false, "parse and print, do not enqueue")
	origin := fs.String("origin", "advisor", "origin label stored on the cards")
	_ = fs.Parse(args)
	var raw []byte
	var err error
	if *file != "" {
		raw, err = os.ReadFile(*file)
	} else {
		raw, err = io.ReadAll(os.Stdin)
	}
	if err != nil {
		return err
	}
	cards, err := relay.ParseAdvice(string(raw))
	if err != nil {
		return err
	}
	if !*dry {
		if cards, err = (relay.Queue{Path: c.queue}).Enqueue(cards, *origin); err != nil {
			return err
		}
	}
	for _, cd := range cards {
		fmt.Printf("%-4s %-10s %s\n", firstOr(cd.ID, "-"), firstOr(cd.Family, "-"), cd.Title)
	}
	return nil
}

func cmdQueue(args []string) error {
	fs := flag.NewFlagSet("queue", flag.ExitOnError)
	c := commonFlags(fs)
	asJSON := fs.Bool("json", false, "print JSON")
	_ = fs.Parse(args)
	cards, err := relay.Queue{Path: c.queue}.Load()
	if err != nil {
		return err
	}
	if *asJSON {
		return json.NewEncoder(os.Stdout).Encode(cards)
	}
	for _, cd := range cards {
		res := ""
		if r := cd.Result; r != nil {
			res = fmt.Sprintf("%d cand, %d correct, best %.2f%%", r.Candidates, r.Valid, r.BestGainPct)
		}
		fmt.Printf("%-4s %-8s %d/%-2d %-12s %s  %s\n", cd.ID, cd.Status, cd.Attempts, maxAtt(cd), firstOr(cd.Family, "-"), cd.Title, res)
	}
	return nil
}

func cmdSkip(args []string) error {
	fs := flag.NewFlagSet("skip", flag.ExitOnError)
	c := commonFlags(fs)
	_ = fs.Parse(args)
	if fs.NArg() == 0 {
		return fmt.Errorf("usage: skip H3")
	}
	return relay.Queue{Path: c.queue}.SetStatus(fs.Arg(0), relay.StatusSkipped)
}

func cmdSync(args []string) error {
	fs := flag.NewFlagSet("sync", flag.ExitOnError)
	c := commonFlags(fs)
	_ = fs.Parse(args)
	if c.summary == "" {
		return fmt.Errorf("--summary is required")
	}
	n, err := relay.Queue{Path: c.queue}.Sync(c.summary)
	if err == nil {
		fmt.Printf("%d cards updated\n", n)
	}
	return err
}

func cmdExport(args []string) error {
	fs := flag.NewFlagSet("export", flag.ExitOnError)
	c := commonFlags(fs)
	format := fs.String("format", "aka", "aka | prompt")
	_ = fs.Parse(args)
	if fs.NArg() == 0 {
		return fmt.Errorf("usage: export --format aka H3")
	}
	cards, err := relay.Queue{Path: c.queue}.Load()
	if err != nil {
		return err
	}
	for _, cd := range cards {
		if strings.EqualFold(cd.ID, fs.Arg(0)) {
			if *format == "prompt" {
				fmt.Print(cd.PromptText())
			} else {
				fmt.Print(relay.ExportAKA(cd))
			}
			return nil
		}
	}
	return fmt.Errorf("card %s not found", fs.Arg(0))
}

func cmdPropose(args []string) error {
	fs := flag.NewFlagSet("propose", flag.ExitOnError)
	c := commonFlags(fs)
	inner := fs.String("inner", "openai", "inner weak-model proposer: openai | cmd | mock")
	innerCmd := fs.String("inner-cmd", "", "JSON array command for --inner cmd")
	baseURL := fs.String("base-url", "", "OpenAI-compatible base URL of the intranet model")
	model := fs.String("model", "", "model name")
	apiKeyEnv := fs.String("api-key-env", "OPENAI_API_KEY", "env var holding the API key")
	allowNoKey := fs.Bool("allow-no-api-key", false, "allow keyless local endpoints")
	stream := fs.Bool("stream", true, "use SSE streaming")
	chunkTimeout := fs.Duration("chunk-timeout", 120*time.Second, "max silence between streamed chunks")
	respJSON := fs.Bool("response-format-json", true, "request response_format json_object")
	thinkingDialect := fs.String("thinking-dialect", "auto", "auto | thinking_obj | vllm_kwargs | reasoning_effort | none")
	disableThinking := fs.Bool("disable-thinking", false, "disable reasoning tokens on all turns")
	disableThinkingOnRepair := fs.Bool("disable-thinking-on-repair", true, "disable reasoning tokens on repair turns")
	maxReasoningChars := fs.Int("max-reasoning-chars", 0, "abort runaway reasoning streams when > 0")
	reasoningEffort := fs.String("reasoning-effort", "", "optional reasoning_effort (low|medium|high)")
	timeout := fs.Duration("timeout", 30*time.Minute, "overall timeout for one proposal")
	allowWhole := fs.Bool("allow-whole-file", false, "allow candidate_source whole-file rewrites")
	maxEdits := fs.Int("max-edits", 4, "max SEARCH/REPLACE edits per proposal")
	maxReplace := fs.Int("max-replace-bytes", 6000, "max total REPLACE bytes per proposal")
	retries := fs.Int("guard-retries", 1, "re-asks after a guardrail rejection")
	logPath := fs.String("log", "", "JSONL audit log of guard decisions")
	_ = fs.Parse(args)

	var in search.Proposer
	switch *inner {
	case "openai":
		in = &search.OpenAICompatProposer{
			BaseURL: *baseURL, Model: *model, APIKeyEnv: *apiKeyEnv, AllowNoAPIKey: *allowNoKey,
			Stream: *stream, ChunkTimeout: *chunkTimeout, ResponseFormatJSON: *respJSON,
			ThinkingDialect:         *thinkingDialect,
			DisableThinking:         *disableThinking,
			DisableThinkingOnRepair: *disableThinkingOnRepair,
			MaxReasoningChars:       *maxReasoningChars,
			ReasoningEffort:         *reasoningEffort,
		}
	case "cmd":
		var argv []string
		if err := json.Unmarshal([]byte(*innerCmd), &argv); err != nil || len(argv) == 0 {
			return fmt.Errorf("--inner-cmd must be a JSON array")
		}
		in = &search.CmdProposer{Cmd: argv, Timeout: *timeout}
	case "mock":
		in = &search.MockProposer{}
	default:
		return fmt.Errorf("unknown --inner %q", *inner)
	}
	var req search.ProposalRequest
	if err := json.NewDecoder(os.Stdin).Decode(&req); err != nil {
		return fmt.Errorf("read karsi-propose/v1 request from stdin: %w", err)
	}
	p := &relay.PlanProposer{
		Inner: in, Queue: relay.Queue{Path: c.queue}, GuardRetries: *retries, LogPath: *logPath,
		Guard: relay.GuardConfig{AllowWholeFile: *allowWhole, MaxEdits: *maxEdits, MaxReplaceBytes: *maxReplace},
	}
	ctx, cancel := context.WithTimeout(context.Background(), *timeout)
	defer cancel()
	resp, err := p.Propose(ctx, req)
	if err != nil {
		return err
	}
	return json.NewEncoder(os.Stdout).Encode(resp)
}

func firstOr(s, d string) string {
	if s == "" {
		return d
	}
	return s
}

func maxAtt(c relay.Card) int {
	if c.MaxAttempts > 0 {
		return c.MaxAttempts
	}
	return relay.DefaultMaxAttempts
}
