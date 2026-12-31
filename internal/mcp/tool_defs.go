package mcp

import (
	"slices"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

// toolDefs returns the tools/list entries from the unified L2 internal/tools registries.
// Every tool that callTool accepts is listed from a single schema definition.
func (s *Server) toolDefs() []map[string]any {
	defs := append(s.campaignRegistry().MCPTools(), s.sharedToolRegistry().MCPTools()...)
	for _, d := range defs {
		if d["annotations"] == nil {
			d["annotations"] = tools.ReadOnlyToolAnnotations()
		}
	}
	return slices.DeleteFunc(defs, func(d map[string]any) bool { return !s.offers(d["name"].(string)) })
}
