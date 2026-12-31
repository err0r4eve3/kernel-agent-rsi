package store

import (
	"context"
	"database/sql"
	"path/filepath"
	"testing"
	"time"
)

// A connection that goes back to the pool inside a transaction keeps the write lock, so every later write fails.
func TestWithTxLeavesNoOpenTransaction(t *testing.T) {
	t.Parallel()
	insert := func(c *sql.Conn) error {
		_, err := c.ExecContext(context.Background(), "CREATE TABLE IF NOT EXISTS tx_leak (x INTEGER)")
		return err
	}
	t.Run("canceled", func(t *testing.T) {
		t.Parallel()
		db, err := Open(filepath.Join(t.TempDir(), "a.db"))
		if err != nil {
			t.Fatal(err)
		}
		defer db.Close()
		failed := 0
		for i := range 3000 {
			ctx, cancel := context.WithTimeout(context.Background(), time.Duration(i%60)*time.Microsecond)
			if db.WithTx(ctx, insert) != nil {
				failed++
			}
			cancel()
			if err := db.WithTx(context.Background(), insert); err != nil {
				t.Fatalf("round %d, after a canceled transaction: %v", i, err)
			}
		}
		if failed == 0 {
			t.Fatal("no transaction was canceled")
		}
	})
	t.Run("panic", func(t *testing.T) {
		t.Parallel()
		db, err := Open(filepath.Join(t.TempDir(), "b.db"))
		if err != nil {
			t.Fatal(err)
		}
		defer db.Close()
		func() {
			defer func() { _ = recover() }()
			_ = db.WithTx(context.Background(), func(*sql.Conn) error { panic("callback") })
		}()
		if err := db.WithTx(context.Background(), insert); err != nil {
			t.Fatalf("after a panic: %v", err)
		}
	})
}
