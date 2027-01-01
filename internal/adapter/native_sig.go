package adapter

import (
	"crypto/sha256"
	"debug/elf"
	"debug/macho"
	"encoding/binary"
	"encoding/hex"
	"hash"
	"os"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

// NativeArtifactSignature computes a deterministic SHA-256 signature of a
// compiled native artifact that ignores non-semantic metadata such as ELF
// .note.gnu.build-id, .symtab/.strtab (which embed STT_FILE source filenames),
// .comment, .debug_*, and Mach-O DWARF / LC_UUID / code signatures.
// Non-ELF/non-Mach-O artifacts (e.g. PTX text or scripts) fall back to SHA256File.
func NativeArtifactSignature(path string) (string, error) {
	if _, err := os.Stat(path); err != nil {
		return "", err
	}
	if sig, ok := elfArtifactSignature(path); ok {
		return sig, nil
	}
	if sig, ok := machoArtifactSignature(path); ok {
		return sig, nil
	}
	return proc.SHA256File(path)
}

func isDeviceCodeSection(name string) bool {
	if strings.Contains(strings.ToLower(name), "debug") {
		return false
	}
	for _, prefix := range []string{".nv", "__nv", ".hip", ".maca", ".clang.offload", ".AMDGPU"} {
		if strings.HasPrefix(name, prefix) {
			return true
		}
	}
	return false
}

func writeHashU32(h hash.Hash, v uint32) {
	var buf [4]byte
	binary.LittleEndian.PutUint32(buf[:], v)
	_, _ = h.Write(buf[:])
}

func writeHashU64(h hash.Hash, v uint64) {
	var buf [8]byte
	binary.LittleEndian.PutUint64(buf[:], v)
	_, _ = h.Write(buf[:])
}

func writeHashString(h hash.Hash, s string) {
	writeHashU64(h, uint64(len(s)))
	_, _ = h.Write([]byte(s))
}

func elfArtifactSignature(path string) (string, bool) {
	ef, err := elf.Open(path)
	if err != nil {
		return "", false
	}
	defer ef.Close()

	h := sha256.New()
	_, _ = h.Write([]byte("elf\x00"))
	writeHashU32(h, uint32(ef.Class))
	writeHashU32(h, uint32(ef.Data))
	writeHashU32(h, uint32(ef.Machine))
	writeHashU32(h, uint32(ef.Type))

	included := 0
	for _, s := range ef.Sections {
		if s.Type == elf.SHT_NULL || s.Type == elf.SHT_NOTE {
			continue
		}
		if (s.Flags&elf.SHF_ALLOC) == 0 && !isDeviceCodeSection(s.Name) {
			continue
		}
		included++
		writeHashString(h, s.Name)
		writeHashU32(h, uint32(s.Type))
		writeHashU64(h, uint64(s.Flags))
		writeHashU64(h, s.Size)
		if s.Type != elf.SHT_NOBITS {
			data, derr := s.Data()
			if derr != nil {
				return "", false
			}
			writeHashU64(h, uint64(len(data)))
			_, _ = h.Write(data)
		}
	}
	if included == 0 {
		return "", false
	}
	return hex.EncodeToString(h.Sum(nil)), true
}

func isMachOZerofill(flags uint32) bool {
	switch flags & 0xff {
	case 0x1, 0xb, 0xc: // S_ZEROFILL, S_GB_ZEROFILL, S_THREAD_LOCAL_ZEROFILL
		return true
	default:
		return false
	}
}

func machoArtifactSignature(path string) (string, bool) {
	mf, err := macho.Open(path)
	if err != nil {
		return "", false
	}
	defer mf.Close()

	h := sha256.New()
	_, _ = h.Write([]byte("macho\x00"))
	writeHashU32(h, uint32(mf.Cpu))
	writeHashU32(h, mf.SubCpu)
	writeHashU32(h, uint32(mf.Type))

	included := 0
	for _, s := range mf.Sections {
		if s.Seg == "__DWARF" {
			continue
		}
		included++
		writeHashString(h, s.Seg)
		writeHashString(h, s.Name)
		writeHashU32(h, s.Flags)
		writeHashU64(h, s.Size)
		if !isMachOZerofill(s.Flags) && s.Offset != 0 {
			data, derr := s.Data()
			if derr != nil {
				return "", false
			}
			writeHashU64(h, uint64(len(data)))
			_, _ = h.Write(data)
		}
	}
	if included == 0 {
		return "", false
	}
	return hex.EncodeToString(h.Sum(nil)), true
}
