package bench

import "testing"

func TestCalibrateProxy(t *testing.T) {
	if _, err := CalibrateProxy([]ProxyAnchor{{Name: "a", TrueDeltaPct: 5, ProxyDeltaPct: 4}}); err == nil {
		t.Fatalf("expected error with <3 anchors")
	}

	good, err := CalibrateProxy([]ProxyAnchor{
		{Name: "a1", TrueDeltaPct: -10, ProxyDeltaPct: -8},
		{Name: "a2", TrueDeltaPct: 3, ProxyDeltaPct: 2},
		{Name: "a3", TrueDeltaPct: 12, ProxyDeltaPct: 15},
		{Name: "a4", TrueDeltaPct: 25, ProxyDeltaPct: 22},
	})
	if err != nil || good.Verdict != "PASS" || good.SpearmanRho < 0.99 || good.SignFlips != 0 {
		t.Fatalf("expected PASS, got %+v err=%v", good, err)
	}

	bad, err := CalibrateProxy([]ProxyAnchor{
		{Name: "a1", TrueDeltaPct: 15, ProxyDeltaPct: -10},
		{Name: "a2", TrueDeltaPct: 5, ProxyDeltaPct: 2},
		{Name: "a3", TrueDeltaPct: -8, ProxyDeltaPct: 12},
	})
	if err != nil || bad.Verdict != "REJECT_PROXY" || bad.SignFlips == 0 {
		t.Fatalf("expected REJECT_PROXY with sign flips, got %+v err=%v", bad, err)
	}
}
