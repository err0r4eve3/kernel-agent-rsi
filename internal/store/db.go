package store

import (
	"context"
	"crypto/sha256"
	"database/sql"
	_ "embed"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	_ "modernc.org/sqlite"
)

//go:embed schema.sql
var schemaSQL string

// SchemaVersion tracks the embedded SQLite schema revision via PRAGMA user_version.
const SchemaVersion = 16

// DB wraps a single-writer pure-Go SQLite connection (WAL + STRICT + FK + FTS5).
// Heavy immutable blobs (sources, binaries, paired.json, raw profiles) stay on disk
// and are integrity-pinned via sealed_manifests SHA-256 records.
type DB struct {
	sql  *sql.DB
	path string
}

// buildSQLiteDSN embeds PRAGMAs in the DSN for file-backed databases so they
// survive connection reconnects. In-memory databases keep ":memory:" verbatim.
func buildSQLiteDSN(path string) string {
	if path == ":memory:" {
		return path
	}
	sep := "?"
	if strings.Contains(path, "?") {
		sep = "&"
	}
	return path + sep + "_pragma=journal_mode(WAL)&_pragma=synchronous(NORMAL)&_pragma=foreign_keys(ON)&_pragma=busy_timeout(10000)"
}

// Open initializes (or migrates/opens) the SQLite database at path.
// Pass ":memory:" for an isolated in-memory test database.
func Open(path string) (*DB, error) {
	if path == "" {
		return nil, errors.New("store path must not be empty")
	}
	if path != ":memory:" {
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			return nil, fmt.Errorf("create store dir: %w", err)
		}
	}
	sqlDB, err := sql.Open("sqlite", buildSQLiteDSN(path))
	if err != nil {
		return nil, fmt.Errorf("open sqlite %q: %w", path, err)
	}
	// Single connection keeps BEGIN IMMEDIATE transactions and WAL writes serialized
	// in-process with zero SQLITE_BUSY thrashing under concurrent goroutines.
	sqlDB.SetMaxOpenConns(1)
	sqlDB.SetMaxIdleConns(1)

	if path == ":memory:" {
		pragmas := []string{
			"PRAGMA journal_mode=WAL;",
			"PRAGMA synchronous=NORMAL;",
			"PRAGMA foreign_keys=ON;",
			"PRAGMA busy_timeout=10000;",
		}
		for _, p := range pragmas {
			if _, err := sqlDB.Exec(p); err != nil {
				_ = sqlDB.Close()
				return nil, fmt.Errorf("apply pragma %q: %w", p, err)
			}
		}
	}
	var userVer int
	if err := sqlDB.QueryRow("PRAGMA user_version;").Scan(&userVer); err != nil {
		_ = sqlDB.Close()
		return nil, fmt.Errorf("query user_version: %w", err)
	}
	if userVer > SchemaVersion {
		_ = sqlDB.Close()
		return nil, fmt.Errorf("store schema user_version %d is newer than supported SchemaVersion %d; refusing to downgrade", userVer, SchemaVersion)
	}
	if _, err := sqlDB.Exec(schemaSQL); err != nil {
		_ = sqlDB.Close()
		return nil, fmt.Errorf("apply schema: %w", err)
	}
	if err := migrateToV4(sqlDB); err != nil {
		_ = sqlDB.Close()
		return nil, fmt.Errorf("migrate v4: %w", err)
	}
	if err := migrateToV7(sqlDB); err != nil {
		_ = sqlDB.Close()
		return nil, fmt.Errorf("migrate v7: %w", err)
	}
	if err := migrateToV9(sqlDB); err != nil {
		_ = sqlDB.Close()
		return nil, fmt.Errorf("migrate v9: %w", err)
	}
	if err := migrateToV10(sqlDB); err != nil {
		_ = sqlDB.Close()
		return nil, fmt.Errorf("migrate v10: %w", err)
	}
	if err := migrateToV12(sqlDB); err != nil {
		_ = sqlDB.Close()
		return nil, fmt.Errorf("migrate v12: %w", err)
	}
	if err := migrateToV14(sqlDB); err != nil {
		_ = sqlDB.Close()
		return nil, fmt.Errorf("migrate v14: %w", err)
	}
	if err := migrateToV15(sqlDB); err != nil {
		_ = sqlDB.Close()
		return nil, fmt.Errorf("migrate v15: %w", err)
	}
	if err := migrateToV16(sqlDB); err != nil {
		_ = sqlDB.Close()
		return nil, fmt.Errorf("migrate v16: %w", err)
	}
	if _, err := sqlDB.Exec(fmt.Sprintf("PRAGMA user_version = %d;", SchemaVersion)); err != nil {
		_ = sqlDB.Close()
		return nil, fmt.Errorf("set user_version: %w", err)
	}
	return &DB{sql: sqlDB, path: path}, nil
}

// OpenReadOnly opens an existing SQLite ledger in strict query-only mode without running
// DDL migrations or touching user_version, preserving sealed artifact hashes and mtimes.
func OpenReadOnly(path string) (*DB, error) {
	if path == "" || path == ":memory:" {
		return nil, errors.New("read-only store path must point to an existing file")
	}
	info, err := os.Stat(path)
	if err != nil {
		return nil, fmt.Errorf("stat sqlite %q: %w", path, err)
	}
	if info.IsDir() {
		return nil, fmt.Errorf("sqlite path %q is a directory", path)
	}
	abs, err := filepath.Abs(path)
	if err != nil {
		return nil, err
	}
	dsn := "file:" + filepath.ToSlash(abs) + "?mode=ro&_pragma=query_only(ON)&_pragma=busy_timeout(10000)"
	sqlDB, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("open read-only sqlite %q: %w", path, err)
	}
	sqlDB.SetMaxOpenConns(1)
	sqlDB.SetMaxIdleConns(1)
	var probe int
	if err := sqlDB.QueryRow("SELECT 1 FROM sqlite_master LIMIT 1;").Scan(&probe); err != nil && !errors.Is(err, sql.ErrNoRows) {
		_ = sqlDB.Close()
		immDSN := dsn + "&immutable=1"
		sqlDB, err = sql.Open("sqlite", immDSN)
		if err != nil {
			return nil, fmt.Errorf("open immutable sqlite %q: %w", path, err)
		}
		sqlDB.SetMaxOpenConns(1)
		sqlDB.SetMaxIdleConns(1)
	}
	return &DB{sql: sqlDB, path: abs}, nil
}

// migrateToV4 idempotently adds v4 anti-poisoning and Q1/Q2 columns to existing v2/v3
// slow_fast_pairs tables without losing historical rows.
func migrateToV4(sqlDB *sql.DB) error {
	cols, err := tableColumns(context.Background(), sqlDB, "slow_fast_pairs")
	if err != nil || len(cols) == 0 {
		return err
	}
	additions := []struct {
		name string
		ddl  string
	}{
		{"wave_width", "INTEGER NOT NULL DEFAULT 0"},
		{"lib_eff_pct", "REAL NOT NULL DEFAULT 0.0"},
		{"roofline_rho", "REAL NOT NULL DEFAULT 0.0"},
		{"monotone_all_shapes", "INTEGER NOT NULL DEFAULT 1 CHECK (monotone_all_shapes IN (0, 1))"},
		{"q1_feasibility", "REAL NOT NULL DEFAULT 0.5"},
		{"q2_latency_gain", "REAL NOT NULL DEFAULT 0.5"},
		{"consecutive_fails", "INTEGER NOT NULL DEFAULT 0"},
		{"active", "INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1))"},
	}
	for _, a := range additions {
		if cols[a.name] {
			continue
		}
		if _, err := sqlDB.Exec("ALTER TABLE slow_fast_pairs ADD COLUMN " + a.name + " " + a.ddl + ";"); err != nil {
			return fmt.Errorf("add column %s: %w", a.name, err)
		}
	}
	return nil
}

// migrateToV7 idempotently adds zero_gpu_t0 and quota_exempt to existing campaign_submissions tables.
func migrateToV7(sqlDB *sql.DB) error {
	cols, err := tableColumns(context.Background(), sqlDB, "campaign_submissions")
	if err != nil || len(cols) == 0 {
		return err
	}
	if !cols["zero_gpu_t0"] {
		if _, err := sqlDB.Exec(`ALTER TABLE campaign_submissions ADD COLUMN zero_gpu_t0 INTEGER NOT NULL DEFAULT 0 CHECK (zero_gpu_t0 IN (0, 1));`); err != nil {
			return fmt.Errorf("add column zero_gpu_t0: %w", err)
		}
	}
	if !cols["quota_exempt"] {
		if _, err := sqlDB.Exec(`ALTER TABLE campaign_submissions ADD COLUMN quota_exempt INTEGER NOT NULL DEFAULT 0 CHECK (quota_exempt IN (0, 1));`); err != nil {
			return fmt.Errorf("add column quota_exempt: %w", err)
		}
	}
	return nil
}

// migrateToV10 idempotently adds evidence_refs_json to existing campaign_submissions tables.
func migrateToV10(sqlDB *sql.DB) error {
	cols, err := tableColumns(context.Background(), sqlDB, "campaign_submissions")
	if err != nil {
		return err
	}
	if len(cols) > 0 && !cols["evidence_refs_json"] {
		if _, err := sqlDB.Exec(`ALTER TABLE campaign_submissions ADD COLUMN evidence_refs_json TEXT NOT NULL DEFAULT '[]';`); err != nil {
			return fmt.Errorf("add column evidence_refs_json: %w", err)
		}
	}
	return nil
}

// migrateToV9 idempotently adds symptom-first contract columns to existing v8 campaign_frictions tables.
func migrateToV9(sqlDB *sql.DB) error {
	cols, err := tableColumns(context.Background(), sqlDB, "campaign_frictions")
	if err != nil || len(cols) == 0 {
		return err
	}
	for _, c := range []string{"raw_kind", "pattern_key", "what_i_tried", "workaround"} {
		if !cols[c] {
			if _, err := sqlDB.Exec(`ALTER TABLE campaign_frictions ADD COLUMN ` + c + ` TEXT NOT NULL DEFAULT '';`); err != nil {
				return fmt.Errorf("add column %s: %w", c, err)
			}
		}
	}
	return nil
}

// migrateToV14 adds the mechanism family to slow_fast_pairs. Older rows take it from the trajectory that
// holds the same edit; rows without one keep an empty family and are still found by their bottleneck tag.
// One transaction holds the check and both writes: a second process that opens the ledger at the same time
// waits, and an interrupted migration leaves no empty column that looks finished.
func migrateToV14(sqlDB *sql.DB) error {
	ctx := context.Background()
	cols, err := tableColumns(ctx, sqlDB, "slow_fast_pairs")
	if err != nil || len(cols) == 0 || cols["family"] {
		return err
	}
	return (&DB{sql: sqlDB}).WithTx(ctx, func(conn *sql.Conn) error {
		cols, err := tableColumns(ctx, conn, "slow_fast_pairs")
		if err != nil || cols["family"] {
			return err
		}
		if _, err := conn.ExecContext(ctx, `ALTER TABLE slow_fast_pairs ADD COLUMN family TEXT NOT NULL DEFAULT '';`); err != nil {
			return fmt.Errorf("add column family: %w", err)
		}
		if _, err := conn.ExecContext(ctx, `
			UPDATE slow_fast_pairs SET family = COALESCE((
				SELECT t.family FROM datarsi_trajectories t
				WHERE t.campaign_id = slow_fast_pairs.campaign_id AND t.diff_hunk = slow_fast_pairs.diff_hunk
				  AND t.after_slice = slow_fast_pairs.after_slice AND t.family <> ''
				LIMIT 1), '')
			WHERE diff_hunk <> '' OR after_slice <> '';`); err != nil {
			return fmt.Errorf("fill family: %w", err)
		}
		return nil
	})
}

// migrateToV15 adds the raw measurement and its gate evidence to datarsi_trajectories. Older rows keep an
// empty raw_json: their first regrade stores the values that they have at that time.
func migrateToV15(sqlDB *sql.DB) error {
	return (&DB{sql: sqlDB}).WithTx(context.Background(), func(conn *sql.Conn) error {
		cols, err := tableColumns(context.Background(), conn, "datarsi_trajectories")
		if err != nil || len(cols) == 0 {
			return err
		}
		for _, c := range []struct{ name, ddl string }{
			{"evidence_json", "TEXT NOT NULL DEFAULT '{}'"},
			{"raw_json", "TEXT NOT NULL DEFAULT ''"},
		} {
			if cols[c.name] {
				continue
			}
			if _, err := conn.ExecContext(context.Background(), `ALTER TABLE datarsi_trajectories ADD COLUMN `+c.name+` `+c.ddl); err != nil {
				return fmt.Errorf("add column %s: %w", c.name, err)
			}
		}
		return nil
	})
}

// migrateToV16 adds gpu_lock_wait_ms to campaign_submissions so GPU lock contention is tracked
// separately from net execution GPU time and campaign wall-clock budgets.
func migrateToV16(sqlDB *sql.DB) error {
	return (&DB{sql: sqlDB}).WithTx(context.Background(), func(conn *sql.Conn) error {
		cols, err := tableColumns(context.Background(), conn, "campaign_submissions")
		if err != nil || len(cols) == 0 || cols["gpu_lock_wait_ms"] {
			return err
		}
		if _, err := conn.ExecContext(context.Background(), `ALTER TABLE campaign_submissions ADD COLUMN gpu_lock_wait_ms INTEGER NOT NULL DEFAULT 0`); err != nil {
			return fmt.Errorf("add column gpu_lock_wait_ms: %w", err)
		}
		return nil
	})
}

// Path returns the filesystem path (or ":memory:") of this database.
func (d *DB) Path() string { return d.path }

// Raw exposes the underlying *sql.DB for diagnostics or specialized queries.
func (d *DB) Raw() *sql.DB { return d.sql }

// Close releases the underlying SQLite connection.
func (d *DB) Close() error {
	if d == nil || d.sql == nil {
		return nil
	}
	return d.sql.Close()
}

// WithTx executes fn inside a BEGIN IMMEDIATE write transaction.
// Using raw SQL control avoids database/sql's default DEFERRED BEGIN, ensuring
// write-lock acquisition happens upfront without deadlocking mid-transaction.
func (d *DB) WithTx(ctx context.Context, fn func(*sql.Conn) error) error {
	conn, err := d.sql.Conn(ctx)
	if err != nil {
		return err
	}
	defer conn.Close()

	if _, err := conn.ExecContext(ctx, "BEGIN IMMEDIATE;"); err != nil {
		return err
	}
	if err := fn(conn); err != nil {
		_, _ = conn.ExecContext(context.Background(), "ROLLBACK;")
		return err
	}
	if _, err := conn.ExecContext(ctx, "COMMIT;"); err != nil {
		_, _ = conn.ExecContext(context.Background(), "ROLLBACK;")
		return err
	}
	return nil
}

func nowUTC() string { return time.Now().UTC().Format(time.RFC3339Nano) }

func boolToInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

// Campaign mirrors a row in campaigns.
type Campaign struct {
	ID             string
	Name           string
	ProtocolID     *int64
	ChampionNodeID *string
	State          string
	CloseReason    *string
	BarrenRounds   int
	MetadataJSON   string
	CreatedAt      string
	ClosedAt       *string
}

// CreateCampaign inserts a new active campaign row.
func (d *DB) CreateCampaign(ctx context.Context, c Campaign) error {
	if c.ID == "" {
		return errors.New("campaign id is required")
	}
	if c.Name == "" {
		c.Name = c.ID
	}
	if c.State == "" {
		c.State = "active"
	}
	if c.MetadataJSON == "" {
		c.MetadataJSON = "{}"
	}
	if c.CreatedAt == "" {
		c.CreatedAt = nowUTC()
	}
	return d.WithTx(ctx, func(conn *sql.Conn) error {
		_, err := conn.ExecContext(ctx, `
			INSERT INTO campaigns (id, name, protocol_id, champion_node_id, state, close_reason, barren_rounds, metadata_json, created_at, closed_at)
			VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			c.ID, c.Name, c.ProtocolID, c.ChampionNodeID, c.State, c.CloseReason, c.BarrenRounds, c.MetadataJSON, c.CreatedAt, c.ClosedAt,
		)
		return err
	})
}

// DeleteUnstartedCampaign removes a freshly reserved campaign row (and any partial setup rows)
// when StartLedger fails before returning a usable ledger.
func (d *DB) DeleteUnstartedCampaign(ctx context.Context, id string) error {
	if id == "" {
		return nil
	}
	return d.WithTx(ctx, func(conn *sql.Conn) error {
		for _, q := range []string{
			`DELETE FROM sealed_manifests WHERE campaign_id = ?`,
			`DELETE FROM campaign_sources WHERE campaign_id = ?`,
			`DELETE FROM campaign_contracts WHERE campaign_id = ?`,
			`DELETE FROM campaigns WHERE id = ?`,
		} {
			if _, err := conn.ExecContext(ctx, q, id); err != nil {
				return err
			}
		}
		return nil
	})
}

// EnsureCampaign inserts the campaign if it does not already exist.
func (d *DB) EnsureCampaign(ctx context.Context, id, name string) error {
	if id == "" {
		return errors.New("campaign id is required")
	}
	if name == "" {
		name = id
	}
	return d.WithTx(ctx, func(conn *sql.Conn) error {
		_, err := conn.ExecContext(ctx, `
			INSERT INTO campaigns (id, name, state, metadata_json, created_at)
			VALUES (?, ?, 'active', '{}', ?)
			ON CONFLICT(id) DO NOTHING`,
			id, name, nowUTC(),
		)
		return err
	})
}

// SearchNodeRecord persists one node of the MaxKernel/FunSearch/PyGlove search graph.
type SearchNodeRecord struct {
	CampaignID       string
	NodeID           string
	ParentID         string
	IslandID         int
	ClusterSig       string
	Family           string
	Strategy         string
	DNAJSON          string
	CodeHash         string
	CodeLen          int
	Depth            int
	SpeedupPct       float64
	Valid            bool
	Regressed        bool
	Visits           int
	TotalValue       float64
	CaseSpeedupsJSON string
	PhaseTimingJSON  string
	Seq              int
	CreatedAt        string
}

// UpsertSearchNode inserts or updates a search node inside a campaign.
func (d *DB) UpsertSearchNode(ctx context.Context, n SearchNodeRecord) error {
	if n.CampaignID == "" || n.NodeID == "" {
		return errors.New("campaign_id and node_id are required")
	}
	if n.DNAJSON == "" {
		n.DNAJSON = "{}"
	}
	if n.CaseSpeedupsJSON == "" {
		n.CaseSpeedupsJSON = "{}"
	}
	if n.PhaseTimingJSON == "" {
		n.PhaseTimingJSON = "{}"
	}
	if n.Visits <= 0 {
		n.Visits = 1
	}
	if n.CreatedAt == "" {
		n.CreatedAt = nowUTC()
	}
	return d.WithTx(ctx, func(conn *sql.Conn) error {
		_, err := conn.ExecContext(ctx, `
			INSERT INTO search_nodes (
				campaign_id, node_id, parent_id, island_id, cluster_sig, family, strategy,
				dna_json, code_hash, code_len, depth, speedup_pct, valid, regressed,
				visits, total_value, case_speedups_json, phase_timing_json, seq, created_at
			) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
			ON CONFLICT(campaign_id, node_id) DO UPDATE SET
				parent_id = excluded.parent_id,
				island_id = excluded.island_id,
				cluster_sig = excluded.cluster_sig,
				family = excluded.family,
				strategy = excluded.strategy,
				dna_json = excluded.dna_json,
				code_hash = excluded.code_hash,
				code_len = excluded.code_len,
				depth = excluded.depth,
				speedup_pct = excluded.speedup_pct,
				valid = excluded.valid,
				regressed = excluded.regressed,
				visits = excluded.visits,
				total_value = excluded.total_value,
				case_speedups_json = excluded.case_speedups_json,
				phase_timing_json = excluded.phase_timing_json,
				seq = excluded.seq`,
			n.CampaignID, n.NodeID, n.ParentID, n.IslandID, n.ClusterSig, n.Family, n.Strategy,
			n.DNAJSON, n.CodeHash, n.CodeLen, n.Depth, n.SpeedupPct, boolToInt(n.Valid), boolToInt(n.Regressed),
			n.Visits, n.TotalValue, n.CaseSpeedupsJSON, n.PhaseTimingJSON, n.Seq, n.CreatedAt,
		)
		return err
	})
}

func scanSearchNode(row interface{ Scan(dest ...any) error }) (SearchNodeRecord, error) {
	var n SearchNodeRecord
	var validInt, regressedInt int
	err := row.Scan(
		&n.CampaignID, &n.NodeID, &n.ParentID, &n.IslandID, &n.ClusterSig, &n.Family, &n.Strategy,
		&n.DNAJSON, &n.CodeHash, &n.CodeLen, &n.Depth, &n.SpeedupPct, &validInt, &regressedInt,
		&n.Visits, &n.TotalValue, &n.CaseSpeedupsJSON, &n.PhaseTimingJSON, &n.Seq, &n.CreatedAt,
	)
	n.Valid = validInt != 0
	n.Regressed = regressedInt != 0
	return n, err
}

const searchNodeCols = `
	campaign_id, node_id, parent_id, island_id, cluster_sig, family, strategy,
	dna_json, code_hash, code_len, depth, speedup_pct, valid, regressed,
	visits, total_value, case_speedups_json, phase_timing_json, seq, created_at`

// ListSearchNodes returns all nodes for campaignID ordered by (seq, created_at).
func (d *DB) ListSearchNodes(ctx context.Context, campaignID string) ([]SearchNodeRecord, error) {
	rows, err := d.sql.QueryContext(ctx,
		`SELECT `+searchNodeCols+` FROM search_nodes WHERE campaign_id = ? ORDER BY seq ASC, created_at ASC`,
		campaignID,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []SearchNodeRecord
	for rows.Next() {
		n, err := scanSearchNode(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, n)
	}
	return out, rows.Err()
}

// FireflyRecord persists one entry of OSS Vizier's FireflyPool.
type FireflyRecord struct {
	StudyID      string  `json:"StudyID"`
	FlyID        int     `json:"FlyID"`
	Perturbation float64 `json:"Perturbation"`
	Generation   int     `json:"Generation"`
	Objective    float64 `json:"Objective"`
	Feasible     bool    `json:"Feasible"`
	DNAJSON      string  `json:"DNAJSON"`
	UpdatedAt    string  `json:"UpdatedAt"`
}

// SaveFireflyPool atomically replaces the entire persisted pool for studyID.
func (d *DB) SaveFireflyPool(ctx context.Context, studyID string, pool []FireflyRecord) error {
	if studyID == "" {
		return errors.New("study_id is required")
	}
	ts := nowUTC()
	return d.WithTx(ctx, func(conn *sql.Conn) error {
		if _, err := conn.ExecContext(ctx, `DELETE FROM firefly_pool WHERE study_id = ?`, studyID); err != nil {
			return err
		}
		for _, f := range pool {
			upd := f.UpdatedAt
			if upd == "" {
				upd = ts
			}
			dna := f.DNAJSON
			if dna == "" {
				dna = "{}"
			}
			if _, err := conn.ExecContext(ctx, `
				INSERT INTO firefly_pool (study_id, fly_id, perturbation, generation, objective, feasible, dna_json, updated_at)
				VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
				studyID, f.FlyID, f.Perturbation, f.Generation, f.Objective, boolToInt(f.Feasible), dna, upd,
			); err != nil {
				return err
			}
		}
		return nil
	})
}

// LoadFireflyPool returns all persisted fireflies for studyID ordered by fly_id.
func (d *DB) LoadFireflyPool(ctx context.Context, studyID string) ([]FireflyRecord, error) {
	rows, err := d.sql.QueryContext(ctx, `
		SELECT study_id, fly_id, perturbation, generation, objective, feasible, dna_json, updated_at
		FROM firefly_pool WHERE study_id = ? ORDER BY fly_id ASC`,
		studyID,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []FireflyRecord
	for rows.Next() {
		var f FireflyRecord
		var feas int
		if err := rows.Scan(&f.StudyID, &f.FlyID, &f.Perturbation, &f.Generation, &f.Objective, &feas, &f.DNAJSON, &f.UpdatedAt); err != nil {
			return nil, err
		}
		f.Feasible = feas != 0
		out = append(out, f)
	}
	return out, rows.Err()
}

// SealedEntry records the SHA-256 digest of a protected script/artifact on disk.
type SealedEntry struct {
	RelPath  string
	SHA256   string
	SealedAt string
}

func fileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// RecordSealedManifest pins SHA-256 digests for relPaths located beneath rootDir.
func (d *DB) RecordSealedManifest(ctx context.Context, campaignID, rootDir string, relPaths []string) ([]SealedEntry, error) {
	if campaignID == "" {
		return nil, errors.New("campaign_id is required")
	}
	ts := nowUTC()
	entries := make([]SealedEntry, 0, len(relPaths))
	absRoot, err := filepath.Abs(rootDir)
	if err != nil {
		return nil, err
	}
	for _, rel := range relPaths {
		clean := filepath.Clean(rel)
		if filepath.IsAbs(clean) || strings.HasPrefix(clean, "..") {
			return nil, fmt.Errorf("sealed path escapes root: %q", rel)
		}
		full := filepath.Join(absRoot, clean)
		sum, err := fileSHA256(full)
		if err != nil {
			return nil, fmt.Errorf("hash sealed file %q: %w", clean, err)
		}
		entries = append(entries, SealedEntry{
			RelPath:  filepath.ToSlash(clean),
			SHA256:   sum,
			SealedAt: ts,
		})
	}
	err = d.WithTx(ctx, func(conn *sql.Conn) error {
		for _, e := range entries {
			if _, err := conn.ExecContext(ctx, `
				INSERT INTO sealed_manifests (campaign_id, rel_path, sha256, sealed_at)
				VALUES (?, ?, ?, ?)
				ON CONFLICT(campaign_id, rel_path) DO UPDATE SET
					sha256 = excluded.sha256,
					sealed_at = excluded.sealed_at`,
				campaignID, e.RelPath, e.SHA256, e.SealedAt,
			); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return entries, nil
}

// VerifySealedManifests checks every pinned file beneath rootDir against its recorded SHA-256.
// It returns a non-empty slice of mismatch descriptions and a non-nil error on any tampering or missing file.
func (d *DB) VerifySealedManifests(ctx context.Context, campaignID, rootDir string) ([]string, error) {
	rows, err := d.sql.QueryContext(ctx, `
		SELECT rel_path, sha256 FROM sealed_manifests WHERE campaign_id = ? ORDER BY rel_path ASC`,
		campaignID,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	absRoot, err := filepath.Abs(rootDir)
	if err != nil {
		return nil, err
	}
	var mismatches []string
	count := 0
	for rows.Next() {
		count++
		var rel, want string
		if err := rows.Scan(&rel, &want); err != nil {
			return nil, err
		}
		full := filepath.Join(absRoot, filepath.FromSlash(rel))
		got, err := fileSHA256(full)
		if err != nil {
			mismatches = append(mismatches, fmt.Sprintf("%s: unreadable (%v)", rel, err))
			continue
		}
		if got != want {
			mismatches = append(mismatches, fmt.Sprintf("%s: sha256 mismatch (want %s, got %s)", rel, want, got))
		}
	}
	if err := rows.Err(); err != nil {
		return mismatches, err
	}
	if count == 0 {
		mismatches = append(mismatches, "sealed_manifests: empty (0 pinned files)")
		return mismatches, fmt.Errorf("sealed manifest verification failed: 0 pinned files for campaign %q", campaignID)
	}
	if len(mismatches) > 0 {
		return mismatches, fmt.Errorf("sealed manifest verification failed: %d file(s) tampered or missing", len(mismatches))
	}
	return nil, nil
}

// ExperienceEntry mirrors Harness2's evidence-backed experience library record.
type ExperienceEntry struct {
	ID               string  `json:"ID"`
	TaskID           string  `json:"TaskID"`
	HarnessVersionID string  `json:"HarnessVersionID"`
	Title            string  `json:"Title"`
	Summary          string  `json:"Summary"`
	Why              string  `json:"Why"`
	EditsJSON        string  `json:"EditsJSON"`
	TrajectoryIDs    string  `json:"TrajectoryIDs"`
	Tags             string  `json:"Tags"`
	CreatedAt        string  `json:"CreatedAt"`
	Score            float64 `json:"Score"` // populated on SearchExperience (lower bm25 is better match)
}

// PutExperience atomically upserts an experience entry and its FTS5 index row.
func (d *DB) PutExperience(ctx context.Context, e ExperienceEntry) error {
	return d.WithTx(ctx, func(conn *sql.Conn) error { return putExperience(ctx, conn, e) })
}

func putExperience(ctx context.Context, conn *sql.Conn, e ExperienceEntry) error {
	if e.ID == "" {
		return errors.New("experience entry id is required")
	}
	if e.EditsJSON == "" {
		e.EditsJSON = "[]"
	}
	if e.TrajectoryIDs == "" {
		e.TrajectoryIDs = "[]"
	}
	if e.CreatedAt == "" {
		e.CreatedAt = nowUTC()
	}
	if _, err := conn.ExecContext(ctx, `
			INSERT INTO experience_entries (
				id, task_id, harness_version_id, title, summary, why, edits_json, trajectory_ids_json, tags, created_at
			) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
			ON CONFLICT(id) DO UPDATE SET
				task_id = excluded.task_id,
				harness_version_id = excluded.harness_version_id,
				title = excluded.title,
				summary = excluded.summary,
				why = excluded.why,
				edits_json = excluded.edits_json,
				trajectory_ids_json = excluded.trajectory_ids_json,
				tags = excluded.tags`,
		e.ID, e.TaskID, e.HarnessVersionID, e.Title, e.Summary, e.Why, e.EditsJSON, e.TrajectoryIDs, e.Tags, e.CreatedAt,
	); err != nil {
		return err
	}
	if _, err := conn.ExecContext(ctx, `DELETE FROM experience_fts WHERE entry_id = ?`, e.ID); err != nil {
		return err
	}
	_, err := conn.ExecContext(ctx, `
			INSERT INTO experience_fts (entry_id, title, summary, why, tags)
			VALUES (?, ?, ?, ?, ?)`,
		e.ID, e.Title, e.Summary, e.Why, e.Tags,
	)
	return err
}

func sanitizeFTS5Query(q string) string {
	fields := strings.Fields(q)
	if len(fields) == 0 {
		return ""
	}
	quoted := make([]string, 0, len(fields))
	for i, f := range fields {
		upper := strings.ToUpper(f)
		if (upper == "OR" || upper == "AND" || upper == "NOT") && i > 0 && i < len(fields)-1 {
			quoted = append(quoted, upper)
			continue
		}
		f = strings.Trim(f, `"`)
		f = strings.ReplaceAll(f, `"`, `""`)
		if f == "" {
			continue
		}
		quoted = append(quoted, `"`+f+`"`)
	}
	return strings.Join(quoted, " ")
}

// SearchExperience queries experience_fts using SQLite FTS5 BM25 ranking.
func (d *DB) SearchExperience(ctx context.Context, query string, limit int) ([]ExperienceEntry, error) {
	safeQ := sanitizeFTS5Query(query)
	if safeQ == "" {
		return nil, nil
	}
	if limit <= 0 {
		limit = 10
	}
	rows, err := d.sql.QueryContext(ctx, `
		SELECT e.id, e.task_id, e.harness_version_id, e.title, e.summary, e.why,
		       e.edits_json, e.trajectory_ids_json, e.tags, e.created_at,
		       bm25(experience_fts) AS rank
		FROM experience_fts
		JOIN experience_entries e ON e.id = experience_fts.entry_id
		WHERE experience_fts MATCH ?
		ORDER BY rank ASC
		LIMIT ?`,
		safeQ, limit,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []ExperienceEntry
	for rows.Next() {
		var e ExperienceEntry
		if err := rows.Scan(
			&e.ID, &e.TaskID, &e.HarnessVersionID, &e.Title, &e.Summary, &e.Why,
			&e.EditsJSON, &e.TrajectoryIDs, &e.Tags, &e.CreatedAt, &e.Score,
		); err != nil {
			return nil, err
		}
		out = append(out, e)
	}
	return out, rows.Err()
}
