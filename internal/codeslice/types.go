package codeslice

// Default budget and traversal limits aligned with kernel-agent-rsi brief defaults.
const (
	DefaultSliceMaxBytes = 3600
	DefaultSliceDepth    = 1
	MaxSliceDepth        = 3
	DefaultMaxAnchors    = 3
)

// LineRange identifies a 1-based inclusive line span within a repository-relative file.
type LineRange struct {
	File      string `json:"file"`
	StartLine int    `json:"start_line"`
	EndLine   int    `json:"end_line"`
}

// Symbol represents an extracted code definition and its resolved call-graph edges.
type Symbol struct {
	ID         string   `json:"id"`
	Name       string   `json:"name"`
	Kind       string   `json:"kind"` // kernel | device_fn | func | class | macro | embedded_src
	File       string   `json:"file"`
	StartLine  int      `json:"start_line"`
	EndLine    int      `json:"end_line"`
	Signature  string   `json:"signature"`
	Decorators []string `json:"decorators,omitempty"`
	Protected  bool     `json:"protected,omitempty"`
	Editable   bool     `json:"editable"`
	Calls      []string `json:"calls,omitempty"`
	CalledBy   []string `json:"called_by,omitempty"`
}

// SymbolSummary is a compact metadata-only view of a Symbol without source code.
type SymbolSummary struct {
	ID            string `json:"id"`
	Name          string `json:"name"`
	Kind          string `json:"kind"`
	File          string `json:"file"`
	StartLine     int    `json:"start_line"`
	EndLine       int    `json:"end_line"`
	Signature     string `json:"signature"`
	Protected     bool   `json:"protected,omitempty"`
	CallsCount    int    `json:"calls_count"`
	CalledByCount int    `json:"called_by_count"`
}

// Summary converts a Symbol into its compact SymbolSummary representation.
func (s Symbol) Summary() SymbolSummary {
	return SymbolSummary{
		ID:            s.ID,
		Name:          s.Name,
		Kind:          s.Kind,
		File:          s.File,
		StartLine:     s.StartLine,
		EndLine:       s.EndLine,
		Signature:     s.Signature,
		Protected:     s.Protected,
		CallsCount:    len(s.Calls),
		CalledByCount: len(s.CalledBy),
	}
}

// IncludeEdge captures a local #include or Python import relationship between files.
type IncludeEdge struct {
	FromFile     string `json:"from_file"`
	Target       string `json:"target"`
	ResolvedFile string `json:"resolved_file,omitempty"`
	Line         int    `json:"line"`
}

// FileOutline summarizes one indexed file.
type FileOutline struct {
	File     string          `json:"file"`
	Lines    int             `json:"lines"`
	Includes []string        `json:"includes,omitempty"`
	Symbols  []SymbolSummary `json:"symbols"`
}

// OutlineReport is the structured and rendered result of Graph.Outline.
type OutlineReport struct {
	Root            string        `json:"root"`
	FileCount       int           `json:"file_count"`
	SymbolCount     int           `json:"symbol_count"`
	TotalLines      int           `json:"total_lines"`
	Files           []FileOutline `json:"files"`
	ProtectedRanges []LineRange   `json:"protected_ranges,omitempty"`
	Markdown        string        `json:"markdown"`
}

// SliceOptions controls targeted symbol slicing and blast-radius expansion.
type SliceOptions struct {
	Symbol         string `json:"symbol,omitempty"`
	Query          string `json:"query,omitempty"`
	Depth          int    `json:"depth,omitempty"`
	ExcludeCallers bool   `json:"exclude_callers,omitempty"`
	ExcludeCallees bool   `json:"exclude_callees,omitempty"`
	MaxBytes       int    `json:"max_bytes,omitempty"`
	MaxAnchors     int    `json:"max_anchors,omitempty"`
}

// CodeSnippet holds an extracted (possibly budget-truncated) source slice for one symbol.
type CodeSnippet struct {
	SymbolID  string `json:"symbol_id"`
	Name      string `json:"name"`
	Kind      string `json:"kind"`
	File      string `json:"file"`
	StartLine int    `json:"start_line"`
	EndLine   int    `json:"end_line"`
	Role      string `json:"role"` // anchor | callee | caller
	Protected bool   `json:"protected,omitempty"`
	Truncated bool   `json:"truncated,omitempty"`
	Code      string `json:"code"`
}

// SliceReport is the structured and strictly byte-capped output of Graph.Slice.
type SliceReport struct {
	Root        string          `json:"root"`
	Matched     []SymbolSummary `json:"matched"`
	CallPaths   []string        `json:"call_paths,omitempty"`
	BlastRadius []SymbolSummary `json:"blast_radius,omitempty"`
	Callees     []SymbolSummary `json:"callees,omitempty"`
	Snippets    []CodeSnippet   `json:"snippets,omitempty"`
	Markdown    string          `json:"markdown"`
	Bytes       int             `json:"bytes"`
	MaxBytes    int             `json:"max_bytes"`
	Truncated   bool            `json:"truncated"`
}

// Graph stores the deterministic symbol table, include edges, and call graph.
type Graph struct {
	Root     string        `json:"root"`
	Files    []string      `json:"files"`
	Symbols  []Symbol      `json:"symbols"`
	Includes []IncludeEdge `json:"includes,omitempty"`

	byID            map[string]int
	byName          map[string][]int
	fileLines       map[string][]string
	fileSources     map[string]string
	protectedRanges []LineRange
	editableRanges  map[string][]LineRange
	includesByFile  map[string][]IncludeEdge
}
