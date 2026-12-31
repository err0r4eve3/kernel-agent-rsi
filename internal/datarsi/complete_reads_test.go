package datarsi

import (
	"archive/tar"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestClipLeavesOutASecretThatTheLimitSplits(t *testing.T) {
	t.Parallel()
	key := "sk-" + "abcdefghijklmnopqrstuvwxyz012345"
	if got := clipUnredacted(strings.Repeat("x", 90)+" "+key+" tail", 100); strings.Contains(got, "sk-") || len(got) != 91 {
		t.Fatalf("a part of the secret is left: %q", got)
	}
	if got := clipUnredacted(key+strings.Repeat(" x", 90), 100); !strings.HasPrefix(got, key) || len(got) != 100 {
		t.Fatalf("a whole secret must stay for the redaction: %q", got)
	}
}

// The hints of the rewritten arm come from two tables. A table that cannot be read must stop the export.
func TestRewrittenArmFailsWhenItsHintsCannotBeRead(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	for _, table := range []string{"slow_fast_pairs", "experience_edges"} {
		db := openTestDB(t)
		opts := ExportArmOptions{CampaignID: "c", Arm: ArmRewritten, OutPath: filepath.Join(t.TempDir(), "d.jsonl")}
		if _, err := IngestTrajectories(ctx, db, []Trajectory{{CampaignID: "c", EpisodeID: "e", ChainID: "k", Verdict: "GAIN", SpeedupPct: 20}}, IngestOptions{}); err != nil {
			t.Fatal(err)
		}
		if _, err := ExportDatasetArm(ctx, db, opts); err != nil {
			t.Fatal(err)
		}
		if _, err := db.Raw().Exec(`ALTER TABLE ` + table + ` RENAME COLUMN sol_delta TO damaged`); err != nil {
			t.Fatal(err)
		}
		if _, err := ExportDatasetArm(ctx, db, opts); err == nil {
			t.Errorf("an unreadable %s gave a dataset without an error", table)
		}
	}
}

// A harvest without unparsed errors allows the local originals to be deleted, so each input that it leaves out must
// be on that list.
func TestHarvestNamesEveryInputThatItLeavesOut(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	at := func(name string) string { return filepath.Join(dir, name) }
	sparse := func(name string, size int64) {
		t.Helper()
		f, err := os.Create(at(name))
		if err == nil {
			err = errors.Join(f.Truncate(size), f.Close())
		}
		if err != nil {
			t.Fatal(err)
		}
	}
	sparse("huge.jsonl", 64<<20+1)
	sparse("huge.cu", 8<<20+1)

	f, err := os.Create(at("runs.tar"))
	if err != nil {
		t.Fatal(err)
	}
	tw := tar.NewWriter(f)
	for name, size := range map[string]int64{"camp/campaigns.db": 32<<20 + 1, "camp/kernel.cu": 8<<20 + 1, "camp/notes.bin": 32<<20 + 1} {
		if err := tw.WriteHeader(&tar.Header{Name: name, Mode: 0o644, Size: size, Typeflag: tar.TypeReg}); err != nil {
			t.Fatal(err)
		}
		if _, err := io.CopyN(tw, zeros{}, size); err != nil {
			t.Fatal(err)
		}
	}
	if err := errors.Join(tw.Close(), f.Close()); err != nil {
		t.Fatal(err)
	}

	// A ledger whose source table cannot be read must not give a run that looks complete.
	db, err := store.Open(at("campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "c", ConfigJSON: "{}", BaselineSHA256: "b"}); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Raw().Exec(`ALTER TABLE campaign_sources RENAME COLUMN content TO damaged`); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}

	c := newCorpusCollector(dir, at("dataset"))
	for pass := 1; pass <= 2; pass++ {
		if err := c.walkRoot(ctx, dir, pass); err != nil {
			t.Fatal(err)
		}
	}
	got := strings.Join(c.unparsed, "\n")
	for _, want := range []string{"huge.jsonl: read", "huge.cu: read", "runs.tar::camp/campaigns.db: read", "runs.tar::camp/kernel.cu: read", "campaigns.db: campaign c"} {
		if strings.Count(got, want) != 1 {
			t.Errorf("want %q once in:\n%s", want, got)
		}
	}
	if strings.Contains(got, "notes.bin") {
		t.Errorf("a file of no known kind was reported:\n%s", got)
	}
}

type zeros struct{}

func (zeros) Read(p []byte) (int, error) { clear(p); return len(p), nil }

// One very long line, such as a tool result with a large file, must not hide the lines after it.
func TestLogReadersPassAVeryLongLine(t *testing.T) {
	t.Parallel()
	long := `{"type":"user","text":"` + strings.Repeat("x", 9<<20) + `"}` + "\n"
	turn := `{"type":"assistant","message":{"usage":{"input_tokens":10,"output_tokens":5}}}` + "\n"
	log := filepath.Join(t.TempDir(), "out.jsonl")
	if err := os.WriteFile(log, []byte(turn+long+turn), 0o644); err != nil {
		t.Fatal(err)
	}
	if got, ok := ParseSessionLogUsage(log); !ok || got.APICalls != 2 || got.OutputTokens != 10 {
		t.Errorf("session usage = %+v, %v", got, ok)
	}
	c := newCorpusCollector(t.TempDir(), "")
	row := `{"campaign_id":"c","total_tokens":7}` + "\n"
	c.ingestTelemetryJSONL("gateway_audit.jsonl", []byte(row+long+row))
	if got := c.telemetry["cid:c"].totalTokens; got != 14 {
		t.Errorf("telemetry tokens = %d, want 14", got)
	}
}

func TestIngestAndBoardFailWhenFrictionsCannotBeRead(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	path := filepath.Join(t.TempDir(), "campaigns.db")
	db, err := store.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c"}); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Raw().Exec(`ALTER TABLE campaign_frictions RENAME COLUMN text TO damaged`); err != nil {
		t.Fatal(err)
	}
	if _, err := IngestCampaignLedger(ctx, db, "", IngestOptions{CampaignID: "c"}); err == nil {
		t.Error("the ingest passed without the frictions")
	}
	if _, err := loadBoardsFromDB(ctx, path); err == nil {
		t.Error("the board showed no friction instead of an error")
	}
}

// Keys that get one public name must not replace each other.
func TestPublicMapKeepsEveryEntry(t *testing.T) {
	t.Parallel()
	in := map[string]any{"/opt/a/probe.cu": "1", "/opt/b/probe.cu": "2", "/opt/b/other.cu": "3", "see /opt/x/y": "4", "see /opt/x/z": "5"}
	first := fmt.Sprint(sanitizePublicMap("", in))
	for range 50 {
		got := sanitizePublicMap("", in)
		if len(got) != len(in) || fmt.Sprint(got) != first {
			t.Fatalf("got %v, first %v", got, first)
		}
		for k := range got {
			if strings.Contains(k, "/opt/") {
				t.Fatalf("a local path is left in %q", k)
			}
		}
	}
}

// Python writes NaN and Infinity as bare words. A replay script of tool calls is not a record.
func TestHarvestReadsRecordsWithNonFiniteNumbers(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	for name, text := range map[string]string{
		"cert.jsonl":     `{"op": "a", "ratio": Infinity}` + "\n" + `{"op": "b", "ratio": [NaN, 1]}` + "\n",
		"abba_x.json":    `{"speedup": 1.2, "worst": -Infinity}`,
		"calls-1.jsonl":  `["LIST", {}]` + "\n" + `["kb_get", {"id": "x"}]` + "\n",
		"rows.jsonl":     `[1, 2]` + "\n",
		"cut.json":       `{"op": "a", "rat`,
		"monitor-1.json": "monitor version: 2\n{}\n",
		"summary.json":   `{"rows": [1.5]}`,
		"list.json":      `[{"p50": 1.5}]`,
		"profile.json":   `{"p50": 1.5}`,
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	c := newCorpusCollector(dir, filepath.Join(dir, "dataset"))
	if err := c.walkRoot(context.Background(), dir, 2); err != nil {
		t.Fatal(err)
	}
	origins := map[string]bool{}
	for _, rb := range c.runs {
		for _, src := range rb.run.ProvenanceSources {
			origins[filepath.Base(src)] = true
		}
	}
	if !origins["cert.jsonl"] || !origins["abba_x.json"] {
		t.Errorf("records with non-finite numbers were left out, got %v", origins)
	}
	got := strings.Join(c.unparsed, "\n")
	if len(c.unparsed) != 2 || !strings.Contains(got, "rows.jsonl:1") || !strings.Contains(got, "cut.json: invalid json") {
		t.Errorf("want only rows.jsonl and cut.json, got:\n%s", got)
	}
	if c.unknownJSON["."] != 3 || len(c.unknownJSON) != 1 {
		t.Errorf("want the three files with no known layout, got %v", c.unknownJSON)
	}
}

func TestHarvestKeepsMacaSources(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "kernel.maca"), []byte("__global__ void k() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	c := newCorpusCollector(dir, filepath.Join(dir, "dataset"))
	if err := c.walkRoot(context.Background(), dir, 1); err != nil {
		t.Fatal(err)
	}
	if len(c.blobs) != 1 {
		t.Errorf("got %d stored sources, want kernel.maca", len(c.blobs))
	}
	if !isRootLikeParent("parent_kernel.maca") {
		t.Error("a baseline named by its .maca file is not seen as a root")
	}
}
