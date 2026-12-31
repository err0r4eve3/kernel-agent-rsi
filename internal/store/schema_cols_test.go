package store

import (
	"context"
	"path/filepath"
	"testing"
)

func TestParseSchemaTableColsMatchesSQLitePragma(t *testing.T) {
	ctx := context.Background()
	db, err := Open(filepath.Join(t.TempDir(), "cols.db"))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer db.Close()

	parsed := parseSchemaTableCols(schemaSQL)
	if len(parsed) < 20 {
		t.Fatalf("expected >=20 parsed tables from schema.sql, got %d", len(parsed))
	}
	for tbl, wantCols := range parsed {
		gotCols, err := queryTableColumnsRaw(ctx, db.Raw(), tbl)
		if err != nil {
			t.Fatalf("PRAGMA table_info(%s): %v", tbl, err)
		}
		if len(gotCols) != len(wantCols) {
			t.Fatalf("table %s column count mismatch: parsed=%v vs pragma=%v", tbl, wantCols, gotCols)
		}
		for c := range gotCols {
			if !wantCols[c] {
				t.Fatalf("table %s missing column %q in parseSchemaTableCols", tbl, c)
			}
		}
	}
}
