package main

import (
	"fmt"
	"strings"
)

// headerFlags collects repeatable "Name: value" HTTP header flags.
type headerFlags struct {
	m map[string]string
}

func (h *headerFlags) String() string {
	if h == nil || len(h.m) == 0 {
		return ""
	}
	keys := make([]string, 0, len(h.m))
	for k := range h.m {
		keys = append(keys, k)
	}
	return strings.Join(keys, ",") // header values are never printed
}

func (h *headerFlags) Set(v string) error {
	parts := strings.SplitN(v, ":", 2)
	if len(parts) != 2 || strings.TrimSpace(parts[0]) == "" {
		return fmt.Errorf("invalid header %q (want 'Name: value')", v)
	}
	if h.m == nil {
		h.m = map[string]string{}
	}
	h.m[strings.TrimSpace(parts[0])] = strings.TrimSpace(parts[1])
	return nil
}
