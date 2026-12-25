package scheduler

import (
	"context"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
)

func TestSubmitCompileAsync(t *testing.T) {
	sched := New(probe.NewRegistry(), nil)
	ch := sched.SubmitCompileAsync(context.Background(), func(_ context.Context) error {
		time.Sleep(10 * time.Millisecond)
		return nil
	})
	if err := <-ch; err != nil {
		t.Fatalf("SubmitCompileAsync err: %v", err)
	}
}
