package store

import (
	"context"
	"testing"
)

func TestRSIEventsReplayToPresentCounters(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db, err := Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	add := func(scope, content string) PlaybookDelta {
		return PlaybookDelta{Action: "add", Scope: scope, Section: "lesson", Content: content}
	}
	must(db.ApplyPlaybookDeltas(ctx, []PlaybookDelta{add("c1", "a"), add("c1", "b"), add("c1", "b"), add("global", "[unknown-arch] x"), add("global", "[sm_89] x")}))
	bullets, err := db.ListActivePlaybookBullets(ctx, "c1", 10)
	must(err)
	for _, b := range bullets {
		if b.Content == "a" {
			must(db.ApplyPlaybookDeltas(ctx, []PlaybookDelta{{Action: "bump_harmful", ID: b.ID}, {Action: "bump_harmful", ID: b.ID}}))
		}
	}
	if n, err := db.PrunePlaybook(ctx, "c1", 24, 2); err != nil || n != 1 {
		t.Fatalf("pruned=%d err=%v", n, err)
	}
	rep, err := db.MigrateUnknownArch(ctx, "sm_89") // merges two bullets and deletes one
	must(err)
	if rep.PlaybookMergedDupes != 1 {
		t.Fatalf("migration did not merge: %+v", rep)
	}
	must(db.SaveHarnessVersion(ctx, HarnessVersion{ID: "hv-1", SurfaceHash: "h", Adopted: true}))
	must(db.AppendRSIEvents(ctx, RSIEvent{Layer: RSILayerGate, Kind: "pass", SubjectID: "dream-1"}))

	evs, err := db.ListRSIEvents(ctx)
	must(err)
	sum := map[[3]string]float64{}
	kinds := map[string]int{}
	for _, ev := range evs {
		k := ev.Kind
		switch k {
		case "add", "retire", "revive", "remove":
			k = "active"
		}
		sum[[3]string{ev.Layer, k, ev.Scope}] += ev.Delta
		kinds[ev.Layer+"/"+ev.Kind]++
	}
	for _, k := range []string{"experience/retire", "experience/remove", "harness/adopt", "gate/pass"} {
		if kinds[k] != 1 {
			t.Fatalf("want one %s event, got %v", k, kinds)
		}
	}
	levels, err := db.ListRSILevels(ctx)
	must(err)
	if len(levels) != 7 {
		t.Fatalf("levels: %+v", levels)
	}
	for _, lv := range levels {
		if got := sum[[3]string{lv.Layer, lv.Kind, lv.Scope}]; got != lv.Value {
			t.Errorf("%s/%s %q: events sum to %v, table has %v", lv.Layer, lv.Kind, lv.Scope, got, lv.Value)
		}
	}
}
