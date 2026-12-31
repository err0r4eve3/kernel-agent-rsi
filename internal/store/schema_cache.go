package store

import (
	"context"
	"database/sql"
	"fmt"
	"path/filepath"
	"sync"
)

var (
	knownCurrentDBs    sync.Map // *sql.DB -> struct{}
	ensuredSchemaPaths sync.Map // absPath -> struct{}
	v17ColsOnce        sync.Once
	v17TableCols       map[string]map[string]bool
)

var allSubmissionColsPresent = submissionColPresence{
	zeroGPUT0:          true,
	quotaExempt:        true,
	evidenceRefs:       true,
	constituentParents: true,
	prunedSource:       true,
	injectedContext:    true,
	settledAt:          true,
	exemptReason:       true,
	gpuLockWait:        true,
}

func markCurrentDB(sqlDB *sql.DB) {
	if sqlDB != nil {
		knownCurrentDBs.Store(sqlDB, struct{}{})
	}
}

func unmarkCurrentDB(sqlDB *sql.DB) {
	if sqlDB != nil {
		knownCurrentDBs.Delete(sqlDB)
	}
}

func isCurrentDB(q any) bool {
	sqlDB, ok := q.(*sql.DB)
	if !ok || sqlDB == nil {
		return false
	}
	_, exists := knownCurrentDBs.Load(sqlDB)
	return exists
}

func currentSubmissionCols(ctx context.Context, q interface {
	QueryContext(ctx context.Context, query string, args ...any) (*sql.Rows, error)
}) submissionColPresence {
	if isCurrentDB(q) {
		return allSubmissionColsPresent
	}
	return queryTableHasCols(ctx, q)
}

func loadV17TableCols() map[string]map[string]bool {
	v17ColsOnce.Do(func() {
		memDB, err := sql.Open("sqlite", ":memory:")
		if err != nil {
			return
		}
		defer memDB.Close()
		if _, err := memDB.Exec(schemaSQL); err != nil {
			return
		}
		tRows, err := memDB.Query(`SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'`)
		if err != nil {
			return
		}
		var names []string
		for tRows.Next() {
			var n string
			if tRows.Scan(&n) == nil && n != "" {
				names = append(names, n)
			}
		}
		_ = tRows.Close()
		m := make(map[string]map[string]bool, len(names))
		for _, tbl := range names {
			if cols, cerr := queryTableColumnsRaw(context.Background(), memDB, tbl); cerr == nil && len(cols) > 0 {
				m[tbl] = cols
			}
		}
		v17TableCols = m
	})
	return v17TableCols
}

func cachedTableColumns(ctx context.Context, q interface {
	QueryContext(ctx context.Context, query string, args ...any) (*sql.Rows, error)
}, table string) (map[string]bool, error) {
	if isCurrentDB(q) {
		if cols := loadV17TableCols()[table]; len(cols) > 0 {
			return cols, nil
		}
	}
	return queryTableColumnsRaw(ctx, q, table)
}

func queryTableColumnsRaw(ctx context.Context, q interface {
	QueryContext(ctx context.Context, query string, args ...any) (*sql.Rows, error)
}, table string) (map[string]bool, error) {
	rows, err := q.QueryContext(ctx, `PRAGMA table_info(`+table+`);`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	cols := make(map[string]bool)
	for rows.Next() {
		var cid, notnull, pk int
		var name, ctype string
		var dflt sql.NullString
		if err := rows.Scan(&cid, &name, &ctype, &notnull, &dflt, &pk); err != nil {
			return nil, err
		}
		cols[name] = true
	}
	return cols, rows.Err()
}

func hasSchedulerJobsTable(ctx context.Context, q rowQuerier) bool {
	if isCurrentDB(q) {
		return true
	}
	var hasSched int
	return q.QueryRowContext(ctx, `SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'scheduler_jobs'`).Scan(&hasSched) == nil && hasSched > 0
}

// ensureSchemaAtOpen skips full DDL re-execution, PRAGMA table_info migrations, and
// PRAGMA user_version WAL writes when opening a file-backed database already at SchemaVersion.
func ensureSchemaAtOpen(sqlDB *sql.DB, path string, userVer int) error {
	if path != ":memory:" && userVer == SchemaVersion {
		abs, err := filepath.Abs(path)
		if err == nil {
			if _, ok := ensuredSchemaPaths.Load(abs); ok {
				markCurrentDB(sqlDB)
				return nil
			}
			var coreCnt, idxCnt int
			qErr := sqlDB.QueryRow(`
				SELECT
					SUM(CASE WHEN type = 'table' AND name IN ('campaigns', 'campaign_submissions', 'attribution_settlements') THEN 1 ELSE 0 END),
					SUM(CASE WHEN type = 'index' AND name = 'idx_campaign_submissions_sha' THEN 1 ELSE 0 END)
				FROM sqlite_master`).Scan(&coreCnt, &idxCnt)
			if qErr == nil && coreCnt == 3 {
				if idxCnt == 0 {
					if _, ierr := sqlDB.Exec(`CREATE INDEX IF NOT EXISTS idx_campaign_submissions_sha ON campaign_submissions(campaign_id, source_sha256, purpose);`); ierr != nil {
						return fmt.Errorf("ensure submission sha index: %w", ierr)
					}
				}
				ensuredSchemaPaths.Store(abs, struct{}{})
				markCurrentDB(sqlDB)
				return nil
			}
		}
	}
	if err := applyFullSchemaAndMigrations(sqlDB); err != nil {
		return err
	}
	if path != ":memory:" {
		if abs, err := filepath.Abs(path); err == nil {
			ensuredSchemaPaths.Store(abs, struct{}{})
		}
	}
	markCurrentDB(sqlDB)
	return nil
}

func applyFullSchemaAndMigrations(sqlDB *sql.DB) error {
	if _, err := sqlDB.Exec(schemaSQL); err != nil {
		return fmt.Errorf("apply schema: %w", err)
	}
	steps := []struct {
		name string
		fn   func(*sql.DB) error
	}{
		{"v4", migrateToV4},
		{"v7", migrateToV7},
		{"v9", migrateToV9},
		{"v10", migrateToV10},
		{"v12", migrateToV12},
		{"v14", migrateToV14},
		{"v15", migrateToV15},
		{"v16", migrateToV16},
	}
	for _, st := range steps {
		if err := st.fn(sqlDB); err != nil {
			return fmt.Errorf("migrate %s: %w", st.name, err)
		}
	}
	if _, err := sqlDB.Exec(fmt.Sprintf("PRAGMA user_version = %d;", SchemaVersion)); err != nil {
		return fmt.Errorf("set user_version: %w", err)
	}
	return nil
}
