package store

import "testing"

func TestArchMentionsAllow(t *testing.T) {
	t.Parallel()
	for _, c := range []struct {
		mentioned []string
		target    string
		allow     bool
	}{
		{[]string{"wave32"}, "sm_89", true},
		{[]string{"warp32"}, "gfx1100", true},
		{[]string{"wave64"}, "sm_89", false},
		{[]string{"wave64"}, "xcore1500", true},
		{[]string{"rdna3", "wave64"}, "gfx1100", true},
		{[]string{"foo", "rdna3"}, "gfx1100", false},
		{[]string{"gfx11-generic"}, "gfx1100", true},
		{[]string{"gfx11-generic"}, "gfx1201", false},
	} {
		if got := archMentionsAllow(c.mentioned, c.target); got != c.allow {
			t.Errorf("%v for %s: %v, want %v", c.mentioned, c.target, got, c.allow)
		}
	}
}
