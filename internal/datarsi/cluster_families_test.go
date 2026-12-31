package datarsi

import "testing"

func TestClusterFamiliesNamesWhatWasTried(t *testing.T) {
	t.Parallel()
	trajs := []Trajectory{{EpisodeID: "1", Family: "fma"}, {EpisodeID: "2", Family: "estrin"}, {EpisodeID: "3", Family: "estrin"},
		{EpisodeID: "4"}, {EpisodeID: "5", Family: "other"}, {EpisodeID: "6", Family: "a"}, {EpisodeID: "7", Family: "b"}, {EpisodeID: "8", Family: "c"}}
	for _, tc := range []struct {
		ids  []string
		want string
	}{
		{[]string{"1", "2", "3", "4"}, "; tried: estrin, fma"},
		{[]string{"1", "2", "3", "6", "7", "8"}, "; tried: estrin, a, b, c and 1 more"},
		{[]string{"4"}, ""},
	} {
		if got := clusterFamilies(FailureCluster{EpisodeIDs: tc.ids}, trajs); got != tc.want {
			t.Errorf("%v: got %q, want %q", tc.ids, got, tc.want)
		}
	}
}
