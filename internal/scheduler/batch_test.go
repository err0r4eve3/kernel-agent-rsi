package scheduler

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
)

func TestSubmitCompileAsync(t *testing.T) {
	sched := New(probe.NewRegistry(), nil)

	started := make(chan struct{})
	release := make(chan struct{})
	var ran atomic.Bool
	ch := sched.SubmitCompileAsync(context.Background(), func(_ context.Context) error {
		close(started)
		<-release
		ran.Store(true)
		return nil
	})

	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("SubmitCompileAsync callback did not start asynchronously")
	}
	select {
	case err := <-ch:
		t.Fatalf("SubmitCompileAsync resolved before callback finished: %v", err)
	default:
	}
	close(release)
	select {
	case err, ok := <-ch:
		if !ok {
			t.Fatal("SubmitCompileAsync channel closed without sending result")
		}
		if err != nil {
			t.Fatalf("SubmitCompileAsync err: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for SubmitCompileAsync result")
	}
	if !ran.Load() {
		t.Fatal("SubmitCompileAsync callback never executed")
	}

	wantErr := errors.New("compile boom")
	errCh := sched.SubmitCompileAsync(context.Background(), func(_ context.Context) error {
		return wantErr
	})
	select {
	case err, ok := <-errCh:
		if !ok {
			t.Fatal("SubmitCompileAsync error channel closed without sending error")
		}
		if !errors.Is(err, wantErr) {
			t.Fatalf("expected error %v, got %v", wantErr, err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for SubmitCompileAsync error")
	}
}
