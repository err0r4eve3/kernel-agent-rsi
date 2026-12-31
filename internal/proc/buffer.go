package proc

import "io"

// DefaultMaxOutputBytes bounds each captured stream of one child.
const DefaultMaxOutputBytes = 64 << 20

// tailBuffer keeps the last max bytes written to it. It never fails a write, because a
// failed write would stop the pipe copy and block the child.
type tailBuffer struct {
	max       int
	data      []byte
	truncated bool
}

func (b *tailBuffer) Write(p []byte) (int, error) {
	b.data = append(b.data, p...)
	if len(b.data) > 2*b.max {
		b.trim()
	}
	return len(p), nil
}

func (b *tailBuffer) trim() {
	if over := len(b.data) - b.max; over > 0 {
		b.data = b.data[:copy(b.data, b.data[over:])]
		b.truncated = true
	}
}

func (b *tailBuffer) result() ([]byte, bool) {
	b.trim()
	return b.data, b.truncated
}

// NewTail returns a writer that keeps the last max bytes, and a function that gives them. Call the function
// only when nothing writes any more, for example after Wait.
func NewTail(max int) (w io.Writer, tail func() []byte) {
	b := &tailBuffer{max: max}
	return b, func() []byte {
		out, _ := b.result()
		return out
	}
}
