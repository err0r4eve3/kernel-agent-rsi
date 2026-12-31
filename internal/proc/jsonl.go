package proc

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
)

const maxJSONLLine = 32 * 1024 * 1024

// WriteJSON puts v at path as one indented JSON document. The write is that of WriteFileAtomic.
func WriteJSON(path string, v any, perm os.FileMode) error {
	return writeJSON(path, v, perm, false)
}

// WriteJSONDurable is WriteJSON for data that must survive a power loss.
func WriteJSONDurable(path string, v any, perm os.FileMode) error {
	return writeJSON(path, v, perm, true)
}

// WriteCompactJSON is WriteJSON without the indents, for a large document that no person reads.
func WriteCompactJSON(path string, v any, perm os.FileMode) error {
	b, err := json.Marshal(v)
	if err != nil {
		return fmt.Errorf("encode %s: %w", path, err)
	}
	return WriteFileAtomic(path, b, perm)
}

func writeJSON(path string, v any, perm os.FileMode, sync bool) error {
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false) // the documents hold source code and comparisons
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		return fmt.Errorf("encode %s: %w", path, err)
	}
	return writeFileAtomic(path, b.Bytes(), perm, sync)
}

// WriteJSONL replaces the file at path with one JSON line per row and returns the SHA-256 of its content.
func WriteJSONL[T any](path string, rows []T) (string, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	for _, r := range rows {
		if err := enc.Encode(r); err != nil {
			return "", err
		}
	}
	if err := WriteFileAtomic(path, buf.Bytes(), 0o644); err != nil {
		return "", err
	}
	sum := sha256.Sum256(buf.Bytes())
	return hex.EncodeToString(sum[:]), nil
}

// ReadJSONL reads the rows that WriteJSONL wrote. It skips blank lines and names the line that does not decode.
func ReadJSONL[T any](path string) ([]T, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []T
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), maxJSONLLine)
	for n := 1; sc.Scan(); n++ {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		var item T
		if err := json.Unmarshal(line, &item); err != nil {
			return nil, fmt.Errorf("decode %s:%d: %w", path, n, err)
		}
		out = append(out, item)
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("scan %s: %w", path, err)
	}
	return out, nil
}
