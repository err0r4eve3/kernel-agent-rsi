package kb

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// LoadRatchetFilter loads ratchet_evicted.json and ratchet_pool.json from rsiDir, failing closed
// when an existing ratchet file cannot be read or contains malformed JSON.
func LoadRatchetFilter(rsiDir string) (evicted map[string]bool, multipliers map[string]float64, err error) {
	if strings.TrimSpace(rsiDir) == "" {
		return nil, nil, nil
	}
	type item struct {
		ID     string `json:"id"`
		Trials int    `json:"trials"`
		Passes int    `json:"passes"`
	}
	normID := func(id string) string {
		return strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(id), "kb:"))
	}
	evPath := store.RatchetEvictedPath(rsiDir)
	if b, rerr := os.ReadFile(evPath); rerr != nil {
		if !errors.Is(rerr, os.ErrNotExist) {
			return nil, nil, fmt.Errorf("read %s: %w", evPath, rerr)
		}
	} else {
		var ev []item
		if uerr := json.Unmarshal(b, &ev); uerr != nil {
			return nil, nil, fmt.Errorf("corrupt %s: %w", evPath, uerr)
		}
		if len(ev) > 0 {
			evicted = make(map[string]bool, len(ev))
			for _, it := range ev {
				if cid := normID(it.ID); cid != "" {
					evicted[cid] = true
				}
			}
		}
	}
	poolPath := store.RatchetPoolPath(rsiDir)
	if b, rerr := os.ReadFile(poolPath); rerr != nil {
		if !errors.Is(rerr, os.ErrNotExist) {
			return nil, nil, fmt.Errorf("read %s: %w", poolPath, rerr)
		}
	} else {
		var pool []item
		if uerr := json.Unmarshal(b, &pool); uerr != nil {
			return nil, nil, fmt.Errorf("corrupt %s: %w", poolPath, uerr)
		}
		if len(pool) > 0 {
			multipliers = make(map[string]float64, len(pool))
			for _, it := range pool {
				cid := normID(it.ID)
				if cid == "" || it.Trials <= 0 {
					continue
				}
				// Empirical contribution in [-1, 1]: 2*(passes/trials) - 1.
				contrib := 2.0*(float64(it.Passes)/float64(it.Trials)) - 1.0
				if it.Trials >= 3 && contrib <= -0.5 {
					if evicted == nil {
						evicted = make(map[string]bool)
					}
					evicted[cid] = true
					continue
				}
				mult := 1.0 + 0.25*contrib
				if mult < 0.40 {
					mult = 0.40
				} else if mult > 1.30 {
					mult = 1.30
				}
				multipliers[cid] = mult
			}
		}
	}
	return evicted, multipliers, nil
}

// RatchetOnlyOptions returns SearchOptions containing global ratchet exclusions and multipliers,
// failing closed when an existing ratchet file is unreadable or corrupt.
func RatchetOnlyOptions(rsiDir string) (SearchOptions, error) {
	evicted, mults, err := LoadRatchetFilter(rsiDir)
	if err != nil {
		return SearchOptions{}, err
	}
	return SearchOptions{ExcludeCardIDs: evicted, RatchetMultipliers: mults, GuardState: nil}, nil
}

// TaskName returns the operator that a baseline file implements: its file name, or its directory when
// the file has a generic name.
func TaskName(controlPath string) string { return verify.CanonicalTaskName(controlPath) }

var taskWord = regexp.MustCompile(`[a-z0-9]+`)

// UsableTaskName reports whether task can tell the cards about it from the others: it is long enough, and it
// is no generic file name such as "baseline", which occurs in cards about any operator.
func UsableTaskName(task string) bool {
	return len(strings.Join(taskWord.FindAllString(strings.ToLower(task), -1), "")) >= 3 && !verify.IsGenericTaskName(task)
}

// AboutTask returns a check for cards that hold hints for the operator task: they name it, or campaigns
// on it taught them. Hyphens, underscores, and spaces are the same. Without a usable name no card matches.
func AboutTask(task string) func(Card) bool {
	if !UsableTaskName(task) {
		return func(Card) bool { return false }
	}
	name := strings.Join(taskWord.FindAllString(strings.ToLower(task), -1), `[-_\s]+`)
	named := regexp.MustCompile(`(^|[^a-z0-9_])` + name + `($|[^a-z0-9_])`)
	return func(c Card) bool {
		text := slices.Concat([]string{c.ID, c.Title, c.Summary, c.WhenNarrow, c.WhenBroad, c.Content}, c.Tags, c.DerivedFrom)
		return named.MatchString(strings.ToLower(strings.Join(text, "\n\x00\n")))
	}
}

// cardRefKey maps a source reference to the index of the card it names; ok is false when it names no KB card
// (hardware profiles, docs, papers). Only paths inside a kb/ tree and bare card IDs count.
func (s *Store) cardRefKey(ref string) (int, bool) {
	ref = strings.ToLower(strings.TrimSpace(filepath.ToSlash(ref)))
	if ref == "" {
		return 0, false
	}
	if idx, ok := s.byID[ref]; ok {
		return idx, true
	}
	if !strings.HasPrefix(ref, "kb/") && !strings.Contains(ref, "/kb/") {
		return 0, false
	}
	rel := ref[strings.LastIndex(ref, "kb/")+len("kb/"):]
	for i, c := range s.Cards {
		if c.rel == rel {
			return i, true
		}
	}
	return 0, false
}

// HeldOut returns a check for the cards kb_holdout_same_task hides: the cards about task (AboutTask) and,
// transitively, every card written from one of them (SourceRefs). A card rewritten from a held-out card
// carries the same answer under a different name.
func (s *Store) HeldOut(task string) func(Card) bool {
	direct := AboutTask(task)
	if s == nil || !UsableTaskName(task) {
		return direct
	}
	held := make([]bool, len(s.Cards))
	for i, c := range s.Cards {
		held[i] = direct(c)
	}
	for changed := true; changed; {
		changed = false
		for i, c := range s.Cards {
			if held[i] {
				continue
			}
			for _, ref := range c.SourceRefs {
				if j, ok := s.cardRefKey(ref); ok && held[j] {
					held[i], changed = true, true
					break
				}
			}
		}
	}
	return func(c Card) bool {
		if idx, ok := s.byID[strings.ToLower(strings.TrimSpace(c.ID))]; ok && s.Cards[idx].Path == c.Path {
			return held[idx]
		}
		return direct(c)
	}
}

// SameTaskCards returns the IDs of the cards about the operator task, including cards written from them.
// A score reached with their help says less about the search.
func (s *Store) SameTaskCards(task string) []string {
	if s == nil {
		return nil
	}
	about := s.HeldOut(task)
	var out []string
	for _, c := range s.Cards {
		if about(c) {
			out = append(out, c.ID)
		}
	}
	return out
}

// writtenForOtherChips reports whether card names chips and the chip of arch is not one of them. Its register,
// memory and bandwidth numbers are then wrong for arch, although a family tag such as "maca" also covers it.
func writtenForOtherChips(card Card, arch string) bool {
	if verify.ClassifyArch(arch).Chip == "" {
		return false
	}
	named := false
	for _, a := range card.Arch {
		if verify.SameArch(a, arch) {
			return false
		}
		named = named || verify.ClassifyArch(a).Chip != ""
	}
	return named
}

// cardsForChip returns the hits for cards that name the chip of arch: first the ones that match query, best
// first, then the others in ID order.
func (s *Store) cardsForChip(query, arch string, opts SearchOptions) []string {
	forChip := func(c Card) bool {
		return slices.ContainsFunc(c.Arch, func(a string) bool { return verify.SameArch(a, arch) })
	}
	opts.Limit = len(s.Cards)
	var ids, rest []string
	for _, h := range s.SearchWithOptions(query, opts) {
		if c, ok := s.Get(h.ID); ok && forChip(c) {
			ids = append(ids, h.ID)
		}
	}
	qset := make(map[string]bool)
	for _, t := range tokenize(query) {
		qset[t] = true
	}
	for _, c := range s.Cards {
		if forChip(c) && !slices.Contains(ids, c.ID) {
			if _, ok := cardPassesSearchPrefilters(c, opts.RequireWaveMode, strings.ToLower(query), qset, opts); ok {
				rest = append(rest, c.ID)
			}
		}
	}
	slices.Sort(rest)
	return append(ids, rest...)
}

// SelectLayeredEcosystemCards selects up to four orthogonal cards across hardware ceilings,
// language/compiler lowering, operator-library/PR levers, and bottleneck methodology while
// enforcing strict arch/wave isolation and ratchet exclusions. When a fixed card was written for another chip
// of the same vendor, the cards for this chip come first.
func (s *Store) SelectLayeredEcosystemCards(arch, controlPath, sourceText string, opts SearchOptions) []SearchHit {
	if s == nil || len(s.Cards) == 0 {
		return nil
	}
	backend := verify.InferBackendFromArch(arch)
	ext := strings.ToLower(filepath.Ext(controlPath))
	srcLow := strings.ToLower(sourceText)
	nameLow := strings.ToLower(filepath.Base(controlPath))
	if opts.RequireArch == "" {
		opts.RequireArch = arch
	}
	if opts.RequireWaveMode == "" && arch != "" {
		opts.RequireWaveMode = verify.WaveModeTag(arch)
	}
	var out []SearchHit
	seen := make(map[string]bool)
	heldOut := s.HeldOut(opts.HoldoutTask)
	otherChip := false // a fixed card was refused because it is about another chip
	pickID := func(id string) bool {
		if id == "" || seen[id] || opts.excludes(id) {
			return false
		}
		card, ok := s.Get(id)
		if !cardEligibleForEcosystemSlot(card, ok, heldOut, opts) {
			return false
		}
		// Skip stale/unreverified cards or persistently harmful cards in fixed ecosystem slots.
		if card.Status == "stale_pending_probe_reverify" || (card.Harmful >= 3 && card.Helpful == 0) {
			return false
		}
		if writtenForOtherChips(card, arch) {
			otherChip = true
			return false
		}
		seen[card.ID] = true
		out = append(out, SearchHit{
			ID: card.ID, Title: card.Title, Tags: card.Tags, Backend: card.Backend,
			Arch: card.Arch, PortableScope: card.PortableScope, WaveMode: card.WaveMode,
			CardType: card.CardType, Stage: card.Stage, CostVeto: card.CostVeto,
			Boundary: card.Boundary, RequiresSignals: card.RequiresSignals,
			BottleneckTags: card.BottleneckTags, Status: card.Status,
			WhenNarrow: card.WhenNarrow, WhenBroad: card.WhenBroad,
			Summary: card.Summary, FailureCategory: card.FailureCategory,
			Helpful: card.Helpful, Harmful: card.Harmful, Path: card.Path,
			Snippet: card.Summary,
		})
		return true
	}

	// Slot 1: Hardware single-source-of-truth cliff card.
	isNativeCpp := ext == ".cu" || ext == ".hip" || ext == ".maca" || ext == ".cpp" ||
		strings.Contains(srcLow, "__global__") || strings.Contains(srcLow, "__builtin_mxc_")
	if backend == "maca" {
		pickID("karsi::maca.c600.xcore1500.subsystem-cliffs")
	} else if backend == "rocm" && !isNativeCpp && (verify.SameArch("gfx1100", arch) || strings.Contains(strings.ToLower(arch), "rdna3")) {
		pickID("triton-rocm-rdna3-tuning")
	}
	// Slot 2: Language / lowering card.
	isTileLang := strings.Contains(srcLow, "tilelang") || strings.Contains(srcLow, "@t.prim_func") || strings.Contains(nameLow, "tilelang")
	switch {
	case backend == "maca" && isNativeCpp:
		if !pickID("karsi::maca.xcore.mxcc.doublebuf-spill-and-gvmcnt-trap") {
			pickID("karsi::maca.c600.tilelang-and-cpp-lowering")
		}
	case backend == "maca" && isTileLang:
		pickID("karsi::maca.c600.tilelang-and-cpp-lowering")
	case backend == "maca" && ext == ".py":
		if !pickID("karsi::maca.c600.tilelang-and-cpp-lowering") {
			pickID("karsi::generic.triton.high-leverage-structural-laws")
		}
	case ext == ".py":
		pickID("karsi::generic.triton.high-leverage-structural-laws")
	}
	// Slot 3: Operator-library / PR levers card (prefer MoE Resident-A when source/name targets MoE).
	if backend == "maca" {
		if strings.Contains(nameLow, "moe") || strings.Contains(nameLow, "grouped") || strings.Contains(srcLow, "moe") {
			if !pickID("karsi::maca.xcore.softfp8.moe-resident-a-and-tailsplit") {
				pickID("karsi::maca.c600.mcflashinfer-and-pr-levers")
			}
		} else {
			pickID("karsi::maca.c600.mcflashinfer-and-pr-levers")
		}
	}
	// Slot 4: Method / operator-specific BM25 hit filling remaining slot up to 4.
	stem := TaskName(controlPath)
	query := strings.ReplaceAll(strings.ReplaceAll(stem, "_", " "), "-", " ")
	if strings.Contains(srcLow, "sparse_indices") || strings.Contains(query, "dsa") || strings.Contains(query, "sparse") {
		query += " dsa sparse attention topk split kv"
	} else if strings.Contains(srcLow, "g_diff") || strings.Contains(query, "delta") {
		query += " chunk delta linear attention"
	} else if strings.Contains(srcLow, "mla") || strings.Contains(query, "mla") {
		query += " mla split kv"
	} else if strings.Contains(srcLow, "moe") || strings.Contains(query, "moe") || strings.Contains(query, "grouped") {
		query += " moe grouped gemm"
	}
	if strings.TrimSpace(query) == "" {
		query = arch + " optimization"
	}
	if otherChip {
		fixed := out
		out = nil
		for _, id := range s.cardsForChip(query, arch, opts) {
			if len(out)+len(fixed) >= 4 {
				break
			}
			pickID(id)
		}
		out = append(out, fixed...)
		if len(out) >= 4 {
			return out
		}
	}
	sopts := opts
	sopts.Limit = 4
	if otherChip {
		sopts.Limit = len(s.Cards)
	}
	for _, h := range s.SearchWithOptions(query, sopts) {
		if c, ok := s.Get(h.ID); seen[h.ID] || otherChip && ok && writtenForOtherChips(c, arch) {
			continue
		}
		seen[h.ID] = true
		out = append(out, h)
		if len(out) >= 4 {
			break
		}
	}
	return out
}

func cardMatchesStrictScope(card Card, opts SearchOptions) bool {
	if opts.RequireArch == "" {
		return true
	}
	if len(card.Arch) == 0 {
		cb := strings.ToLower(strings.TrimSpace(card.Backend))
		for _, eb := range opts.ExcludeBackends {
			if strings.EqualFold(strings.TrimSpace(eb), cb) {
				return false
			}
		}
		return card.PortableScope == "generic" || card.PortableScope == "dsl_portable" || cb == "generic" || cb == "triton"
	}
	for _, a := range card.Arch {
		al := strings.ToLower(strings.TrimSpace(a))
		if al == "generic" || al == "any" || verify.SameArch(al, opts.RequireArch) || verify.ArchFamilyCovers(al, opts.RequireArch) {
			return true
		}
	}
	return false
}
