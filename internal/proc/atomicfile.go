package proc

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"os"
	"path/filepath"
)

// WriteFileAtomic puts data at path in one step and creates the directory first. A reader never sees half a
// file, and writers in parallel processes never share a temporary file.
func WriteFileAtomic(path string, data []byte, perm os.FileMode) error {
	return writeFileAtomic(path, data, perm, false)
}

// WriteFileDurable is WriteFileAtomic for data that must survive a power loss; it waits for the disk.
func WriteFileDurable(path string, data []byte, perm os.FileMode) error {
	return writeFileAtomic(path, data, perm, true)
}

// AppendLine adds one line to the log at path and creates the directory first. O_APPEND keeps the lines of parallel
// writers apart. A last line that a crash cut off gets its own end, so it cannot swallow the new line.
func AppendLine(path string, line []byte, perm os.FileMode) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_RDWR, perm)
	if err != nil {
		return err
	}
	buf := make([]byte, 0, len(line)+2)
	if st, serr := f.Stat(); serr == nil && st.Size() > 0 {
		var last [1]byte
		if _, rerr := f.ReadAt(last[:], st.Size()-1); rerr == nil && last[0] != '\n' {
			buf = append(buf, '\n')
		}
	}
	_, err = f.Write(append(append(buf, line...), '\n'))
	return errors.Join(err, f.Close())
}

func writeFileAtomic(path string, data []byte, perm os.FileMode, sync bool) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, "."+filepath.Base(path)+".tmp-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name()) // a no-op after the rename
	_, err = tmp.Write(data)
	if err == nil && sync {
		err = tmp.Sync()
	}
	if err = errors.Join(err, tmp.Chmod(perm), tmp.Close()); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}

// SHA256File hashes a file in small pieces, because reference data can be larger than the free memory.
func SHA256File(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
