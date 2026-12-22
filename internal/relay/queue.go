package relay

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// Queue is the file-backed hypothesis queue (single JSON file, flock-guarded, atomic rename).
// Each `propose` call is a fresh process, so all state lives in this file.
type Queue struct {
	Path string
}

type queueFile struct {
	Schema string `json:"schema"`
	NextID int    `json:"next_id"`
	Cards  []Card `json:"cards"`
}

const queueSchema = "karsi-relay-queue/v1"

// Update runs fn on the queue state under an exclusive lock and persists the result.
func (q Queue) Update(fn func(cards *[]Card, nextID *int) error) error {
	if q.Path == "" {
		return errors.New("queue path is empty")
	}
	if err := os.MkdirAll(filepath.Dir(q.Path), 0o755); err != nil {
		return err
	}
	lf, err := os.OpenFile(q.Path+".lock", os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return err
	}
	defer lf.Close()
	if err := syscall.Flock(int(lf.Fd()), syscall.LOCK_EX); err != nil {
		return err
	}
	defer syscall.Flock(int(lf.Fd()), syscall.LOCK_UN) //nolint:errcheck

	st, err := q.read()
	if err != nil {
		return err
	}
	if err := fn(&st.Cards, &st.NextID); err != nil {
		return err
	}
	return q.write(st)
}

// Load returns a snapshot of all cards (no lock needed: writes are atomic renames).
func (q Queue) Load() ([]Card, error) {
	st, err := q.read()
	if err != nil {
		return nil, err
	}
	return st.Cards, nil
}

func (q Queue) read() (queueFile, error) {
	st := queueFile{Schema: queueSchema, NextID: 1}
	raw, err := os.ReadFile(q.Path)
	if errors.Is(err, os.ErrNotExist) {
		return st, nil
	}
	if err != nil {
		return st, err
	}
	if err := json.Unmarshal(raw, &st); err != nil {
		return st, fmt.Errorf("parse queue %s: %w", q.Path, err)
	}
	if st.NextID < 1 {
		st.NextID = 1
	}
	return st, nil
}

func (q Queue) write(st queueFile) error {
	st.Schema = queueSchema
	raw, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return err
	}
	tmp := q.Path + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, q.Path)
}

// Enqueue appends parsed cards as pending with fresh sequential IDs (H1, H2, ...).
func (q Queue) Enqueue(cards []Card, origin string) ([]Card, error) {
	var added []Card
	now := time.Now().UTC().Format(time.RFC3339)
	err := q.Update(func(all *[]Card, next *int) error {
		for _, c := range cards {
			c.ID = "H" + strconv.Itoa(*next)
			*next++
			c.Status = StatusPending
			c.Attempts = 0
			c.Result = nil
			c.Origin = origin
			c.CreatedAt = now
			*all = append(*all, c)
			added = append(added, c)
		}
		return nil
	})
	return added, err
}

// Reserve picks the card the next proposal should implement and counts one attempt against it.
// The active card is reused until its budget is spent; then the next pending card is activated.
// repair=true reuses the active card without spending an attempt. Returns nil when none is left.
func (q Queue) Reserve(repair bool) (*Card, error) {
	var picked *Card
	err := q.Update(func(all *[]Card, _ *int) error {
		idx := -1
		for i := range *all {
			if (*all)[i].Status == StatusActive {
				idx = i
				break
			}
		}
		if idx < 0 && repair {
			// The card may have just spent its last attempt; repairs still belong to it.
			for i := len(*all) - 1; i >= 0; i-- {
				if (*all)[i].Status == StatusTried {
					idx = i
					break
				}
			}
		}
		if idx < 0 && !repair {
			for i := range *all {
				if (*all)[i].Status == StatusPending {
					idx = i
					(*all)[i].Status = StatusActive
					break
				}
			}
		}
		if idx < 0 {
			return nil
		}
		c := &(*all)[idx]
		snapshot := *c
		if !repair {
			c.Attempts++
			if c.Attempts >= c.maxAttempts() {
				c.Status = StatusTried
			}
		} else if snapshot.Attempts > 0 {
			snapshot.Attempts-- // the prompt shows the attempt being repaired
		}
		picked = &snapshot
		return nil
	})
	return picked, err
}

// Release refunds the attempt Reserve counted when the model call itself failed, so an
// outage cannot use up a card that was never tried. Cards closed meanwhile are left alone.
func (q Queue) Release(id string) error {
	return q.Update(func(all *[]Card, _ *int) error {
		for i := range *all {
			c := &(*all)[i]
			if c.ID != id || c.Attempts <= 0 || (c.Status != StatusActive && c.Status != StatusTried) {
				continue
			}
			c.Attempts--
			c.Status = StatusActive
			if c.Attempts == 0 {
				c.Status = StatusPending
			}
		}
		return nil
	})
}

// SetStatus changes one card's status (e.g. skip). Returns an error for unknown IDs.
func (q Queue) SetStatus(id, status string) error {
	return q.Update(func(all *[]Card, _ *int) error {
		for i := range *all {
			if strings.EqualFold((*all)[i].ID, id) {
				(*all)[i].Status = status
				return nil
			}
		}
		return fmt.Errorf("card %s not found", id)
	})
}

// FamilyTag is the prefix written into candidate families so results can be joined back.
func FamilyTag(cardID, family string) string {
	if family == "" {
		family = "plan"
	}
	return cardID + "/" + family
}

// CardIDFromFamily extracts "H3" from "H3/split_kv" (or "H3/a+H5/b" -> "H3").
func CardIDFromFamily(family string) string {
	i := strings.Index(family, "/")
	if i <= 1 || family[0] != 'H' {
		return ""
	}
	if _, err := strconv.Atoi(family[1:i]); err != nil {
		return ""
	}
	return family[:i]
}

func sortStrings(xs []string) { sort.Strings(xs) }
