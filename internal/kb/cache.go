package kb

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
)

// nonCardDocs are Markdown files that sit next to cards but describe the KB itself.
var nonCardDocs = map[string]bool{"notice": true, "readme": true, "license": true, "changelog": true, "contributing": true}

func relKey(root, p string) string {
	r, err := filepath.Rel(root, p)
	if err != nil {
		r = filepath.Base(p)
	}
	return strings.ToLower(filepath.ToSlash(r))
}

// IsCardFile reports whether a directory entry is a KB card file. The loader and `lint kb` both use it,
// so the cards an agent can retrieve are exactly the cards CI lints.
func IsCardFile(d fs.DirEntry) bool {
	if d == nil || d.IsDir() || d.Type()&fs.ModeSymlink != 0 {
		return false
	}
	name := strings.ToLower(d.Name())
	if strings.HasPrefix(name, ".") || name == "index.json" {
		return false
	}
	ext := filepath.Ext(name)
	switch ext {
	case ".json":
		return true
	case ".md":
		return !nonCardDocs[strings.TrimSuffix(name, ext)]
	}
	return false
}

// isDir reports whether path exists and is a directory.
func isDir(path string) bool {
	if strings.TrimSpace(path) == "" {
		return false
	}
	info, err := os.Stat(path)
	return err == nil && info.IsDir()
}

const maxCachedKBStores = 8

type cachedKBEntry struct {
	key   string
	store *Store
}

var (
	kbCacheMu      sync.Mutex
	kbCacheEntries []cachedKBEntry
)

func fingerprintKBDirs(dirs []string) (string, error) {
	h := sha256.New()
	for _, dir := range dirs {
		if strings.TrimSpace(dir) == "" {
			continue
		}
		absDir := dir
		if resolved, err := filepath.Abs(dir); err == nil {
			absDir = resolved
		}
		_, _ = h.Write([]byte("D:" + absDir + "\n"))
		err := filepath.WalkDir(dir, func(p string, d os.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if !IsCardFile(d) {
				return nil
			}
			info, ierr := d.Info()
			if ierr != nil {
				return ierr
			}
			_, _ = h.Write([]byte(relKey(dir, p)))
			_, _ = h.Write([]byte{'|'})
			_, _ = h.Write([]byte(strconv.FormatInt(info.Size(), 10)))
			_, _ = h.Write([]byte{'|'})
			_, _ = h.Write([]byte(strconv.FormatInt(info.ModTime().UnixNano(), 10)))
			_, _ = h.Write([]byte{'\n'})
			return nil
		})
		if err != nil {
			return "", fmt.Errorf("load kb dir %q: %w", dir, err)
		}
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func lookupCachedKB(key string) (*Store, bool) {
	kbCacheMu.Lock()
	defer kbCacheMu.Unlock()
	for i, e := range kbCacheEntries {
		if e.key != key {
			continue
		}
		if i < len(kbCacheEntries)-1 {
			copy(kbCacheEntries[i:], kbCacheEntries[i+1:])
			kbCacheEntries[len(kbCacheEntries)-1] = e
		}
		return e.store, true
	}
	return nil, false
}

func storeCachedKB(key string, st *Store) {
	if key == "" || st == nil {
		return
	}
	kbCacheMu.Lock()
	defer kbCacheMu.Unlock()
	for i, e := range kbCacheEntries {
		if e.key == key {
			kbCacheEntries[i].store = st
			return
		}
	}
	if len(kbCacheEntries) >= maxCachedKBStores {
		copy(kbCacheEntries, kbCacheEntries[1:])
		kbCacheEntries[len(kbCacheEntries)-1] = cachedKBEntry{key: key, store: st}
		return
	}
	kbCacheEntries = append(kbCacheEntries, cachedKBEntry{key: key, store: st})
}
