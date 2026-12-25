package search

import (
	"strconv"
	"strings"
)

func (r *optimizeRun) initEpisodePrefix() {
	r.episodePrefix = "opt-"
	if r.cfg.MemoryStore == nil {
		return
	}
	eps, err := r.cfg.MemoryStore.ListEpisodes()
	if err != nil {
		return
	}
	for _, ep := range eps {
		if strings.HasPrefix(ep.ID, "opt-") {
			r.episodePrefix = "opt-" + strconv.FormatInt(r.runStart.UnixMilli(), 36) + "-"
			return
		}
	}
}
