#!/bin/sh
# package_release.sh - Build a self-contained offline release tarball for coding agents
# containing both binaries (kernel-agent-rsi, karsi-verify), kb/, docs/, templates/, skills/, examples/, install.sh,
# CODEX-START.md, MANIFEST.json, and SHA256SUMS. Pure POSIX sh, zero Python.

set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)

VERSION=""
TARGET=""
BIN_DIR=""
VERIFY_BIN=""
OUT_DIR="$REPO_ROOT/dist"
VERIFY=0

usage() {
  cat <<'EOF'
Usage: ./scripts/package_release.sh [options]

Options:
  --version <ver>     Release version (default: git describe --tags or dev-<sha>)
  --target <os-arch>  Target slug (default: detected <os>-<arch>)
  --bin-dir <dir>     Directory holding Go binaries (default: <repo>/bin)
  --verify-bin <path> Path to karsi-verify binary (default: <repo>/target/release/karsi-verify)
  --out-dir <dir>     Output directory for tarball (default: <repo>/dist)
  --verify            End-to-end offline install, KB discovery, and MCP smoke test
  -h, --help          Show this help
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)
      VERSION="$2"
      shift 2
      ;;
    --target)
      TARGET="$2"
      shift 2
      ;;
    --bin-dir)
      BIN_DIR="$2"
      shift 2
      ;;
    --verify-bin)
      VERIFY_BIN="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --verify)
      VERIFY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

detect_target() {
  os=$(uname -s | tr '[:upper:]' '[:lower:]')
  arch=$(uname -m)
  case "$arch" in
    x86_64|amd64) arch="amd64" ;;
    aarch64|arm64) arch="arm64" ;;
  esac
  printf '%s-%s' "$os" "$arch"
}

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1"
  else
    shasum -a 256 "$1"
  fi
}

sha256_check() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c "$1"
  else
    shasum -a 256 -c "$1"
  fi
}

if [ -z "$VERSION" ]; then
  if v=$(git -C "$REPO_ROOT" describe --tags --exact-match 2>/dev/null); then
    VERSION="$v"
  else
    sha=$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo "local")
    VERSION="dev-$sha"
  fi
fi
if [ -z "$TARGET" ]; then
  TARGET=$(detect_target)
fi
if [ -z "$BIN_DIR" ]; then
  BIN_DIR="$REPO_ROOT/bin"
fi
if [ -z "$VERIFY_BIN" ]; then
  VERIFY_BIN="$REPO_ROOT/target/release/karsi-verify"
fi

if [ ! -f "$BIN_DIR/kernel-agent-rsi" ]; then
  echo "error: missing Go binary $BIN_DIR/kernel-agent-rsi (run make build first)" >&2
  exit 1
fi
if [ ! -f "$VERIFY_BIN" ]; then
  echo "error: missing Rust binary $VERIFY_BIN (run cargo build --release --bin karsi-verify)" >&2
  exit 1
fi

BUNDLE_NAME="kernel-agent-rsi-${VERSION}-${TARGET}"
TARBALL="${BUNDLE_NAME}.tar.gz"
WORK=$(mktemp -d "${TMPDIR:-/tmp}/karsi-pack-XXXXXX")
trap 'rm -rf "$WORK"' EXIT INT TERM
STAGE="$WORK/$BUNDLE_NAME"
mkdir -p "$STAGE/bin"

cp "$BIN_DIR/kernel-agent-rsi" "$STAGE/bin/kernel-agent-rsi"
chmod +x "$STAGE/bin/kernel-agent-rsi"
cp "$VERIFY_BIN" "$STAGE/bin/karsi-verify"
chmod +x "$STAGE/bin/karsi-verify"

for d in kb hardware docs templates skills examples; do
  cp -R "$REPO_ROOT/$d" "$STAGE/$d"
done
if [ -d "$REPO_ROOT/.karsi/memory" ]; then
  mkdir -p "$STAGE/.karsi"
  cp -R "$REPO_ROOT/.karsi/memory" "$STAGE/.karsi/memory"
  rm -rf "$STAGE/.karsi/memory/cache" "$STAGE/.karsi/memory/staging"
  find "$STAGE/.karsi/memory" -type f \( -name '*.lock' -o -name '*.sqlite*' -o -name '*.tmp' \) -delete
fi
find "$STAGE" -name '.DS_Store' -delete
find "$STAGE" -type d -name '__pycache__' -prune -exec rm -rf {} +
find "$STAGE" -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete

cp "$REPO_ROOT/scripts/install_codex_bundle.sh" "$STAGE/install.sh"
chmod +x "$STAGE/install.sh"
cp "$REPO_ROOT/docs/codex-bundle.md" "$STAGE/CODEX-START.md"
for f in README.md README.zh-CN.md LICENSE; do
  if [ -f "$REPO_ROOT/$f" ]; then
    cp "$REPO_ROOT/$f" "$STAGE/$f"
  fi
done

GIT_COMMIT=$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo "unknown")
BUILT_AT=$(date -u +"%Y-%m-%dT%H:%M:%SZ")

KB_COUNT=0
KB_JSON=""
for f in $(find "$STAGE/kb" -type f ! -name '.*' \( -name '*.md' -o -name '*.json' \) ! -name 'index.json' ! -iname 'notice.md' ! -iname 'readme.md' ! -iname 'license.md' ! -iname 'changelog.md' ! -iname 'contributing.md' | LC_ALL=C sort); do
  [ -f "$f" ] || continue
  rel=${f#"$STAGE/kb/"}
  KB_COUNT=$((KB_COUNT + 1))
  if [ -n "$KB_JSON" ]; then
    KB_JSON="${KB_JSON}, "
  fi
  KB_JSON="${KB_JSON}\"${rel}\""
done

HW_COUNT=0
for f in "$STAGE"/hardware/profiles/*.json; do
  [ -f "$f" ] || continue
  HW_COUNT=$((HW_COUNT + 1))
done

INCLUDED_DIRS='"bin", "kb", "hardware"'
if [ -d "$STAGE/.karsi/memory" ]; then
  INCLUDED_DIRS="${INCLUDED_DIRS}, \".karsi/memory\""
fi
INCLUDED_DIRS="${INCLUDED_DIRS}, \"docs\", \"templates\", \"skills\", \"examples\""

cat > "$STAGE/MANIFEST.json" <<EOF
{
  "name": "kernel-agent-rsi",
  "version": "$VERSION",
  "target": "$TARGET",
  "git_commit": "$GIT_COMMIT",
  "built_at": "$BUILT_AT",
  "binaries": ["kernel-agent-rsi", "karsi-verify"],
  "kb_cards_count": $KB_COUNT,
  "kb_cards": [$KB_JSON],
  "hardware_profiles_count": $HW_COUNT,
  "included_dirs": [$INCLUDED_DIRS]
}
EOF

(
  cd "$STAGE"
  find . -type f ! -name 'SHA256SUMS' | sed 's|^\./||' | LC_ALL=C sort | while IFS= read -r rel; do
    sha256_file "$rel"
  done > SHA256SUMS
)

mkdir -p "$OUT_DIR"
OUT_DIR=$(CDPATH= cd -- "$OUT_DIR" && pwd)
(
  cd "$WORK"
  COPYFILE_DISABLE=1 tar -czf "$OUT_DIR/$TARBALL" "$BUNDLE_NAME"
)
(
  cd "$OUT_DIR"
  sha256_file "$TARBALL" > "${TARBALL}.sha256"
)

echo "packed: $OUT_DIR/$TARBALL (kb_cards=$KB_COUNT)"
echo "sha256: $OUT_DIR/${TARBALL}.sha256"

if [ "$VERIFY" -eq 1 ]; then
  echo "verifying offline bundle end-to-end..."
  VERIFY_DIR="$WORK/verify"
  VERIFY_HOME="$WORK/verify/fakehome"
  mkdir -p "$VERIFY_DIR/unpack" "$VERIFY_HOME" "$VERIFY_DIR/codex" "$VERIFY_DIR/agy" "$VERIFY_DIR/empty-cwd"
  (
    cd "$OUT_DIR"
    sha256_check "${TARBALL}.sha256" >/dev/null
  )
  tar -xzf "$OUT_DIR/$TARBALL" -C "$VERIFY_DIR/unpack"
  pyc_leaks=$(find "$VERIFY_DIR/unpack" -name '*.pyc' -o -name '*.pyo' -o -name '__pycache__' || true)
  if [ -n "$pyc_leaks" ]; then
    echo "error: release tarball contains Python bytecode cache artifacts: $pyc_leaks" >&2
    exit 1
  fi
  (
    cd "$VERIFY_DIR/unpack/$BUNDLE_NAME"
    if HOME="$VERIFY_HOME" CODEX_HOME="$VERIFY_DIR/codex" ./install.sh --client codex >/dev/null 2>&1; then
      echo "error: install.sh registered an MCP server without an evaluation adapter" >&2
      exit 1
    fi
    # Configs kept in a dotfiles repository must stay symlinks, and quoted
    # TOML table headers emitted by Codex (`["mcp_servers"."kernel-agent-rsi"]`)
    # must be replaced rather than duplicated.
    cat > "$VERIFY_DIR/dotfile.toml" <<'EOF_TOML'
model = "kept"

["mcp_servers"."kernel-agent-rsi"]
command = "/stale/bin/kernel-agent-rsi"

["mcp_servers"."kernel-agent-rsi"."env"]
KARSI_HOME = "/stale/home"

[mcp_servers.kept_other]
command = "other-mcp"
EOF_TOML
    ln -s "$VERIFY_DIR/dotfile.toml" "$VERIFY_DIR/codex/config.toml"
    printf '{"mcpServers":{"kept":{"command":"kept-mcp"}}}\n' > "$VERIFY_DIR/dotfile-agy.json"
    ln -s "$VERIFY_DIR/dotfile-agy.json" "$VERIFY_DIR/agy/mcp_config.json"
    HOME="$VERIFY_HOME" CODEX_HOME="$VERIFY_DIR/codex" ./install.sh \
      --client codex --client antigravity --client other \
      --agy-config-dir "$VERIFY_DIR/agy" \
      --adapter-spec examples/c_cpu_adapter/adapter-spec.json >/dev/null
  )
  KB_BIN="$VERIFY_HOME/.local/bin/kernel-agent-rsi"
  test -x "$KB_BIN"
  test -f "$VERIFY_HOME/.agents/skills/kernel-agent-rsi/SKILL.md"
  test -d "$VERIFY_HOME/.agents/skills/kernel-agent-rsi/references/kb"
  test -d "$VERIFY_HOME/.agents/skills/kernel-agent-rsi/references/hardware"
  [ -L "$VERIFY_DIR/codex/config.toml" ] || { echo "install.sh replaced the linked config.toml" >&2; exit 1; }
  [ -L "$VERIFY_DIR/agy/mcp_config.json" ] || { echo "install.sh replaced the linked mcp_config.json" >&2; exit 1; }
  grep -qF 'model = "kept"' "$VERIFY_DIR/dotfile.toml"
  grep -qF '[mcp_servers.kept_other]' "$VERIFY_DIR/dotfile.toml"
  if grep -qF '["mcp_servers"."kernel-agent-rsi"]' "$VERIFY_DIR/dotfile.toml"; then
    echo "install.sh left duplicate quoted mcp_servers.kernel-agent-rsi table" >&2
    exit 1
  fi
  grep -qF '[mcp_servers.kernel-agent-rsi]' "$VERIFY_DIR/dotfile.toml"
  grep -q '^env_vars = .*"CUDA_VISIBLE_DEVICES"' "$VERIFY_DIR/dotfile.toml"
  grep -q 'args = .*"--adapter-spec", ".*/c_cpu_adapter/adapter-spec.json"' "$VERIFY_DIR/codex/config.toml"
  grep -qF '"kept-mcp"' "$VERIFY_DIR/dotfile-agy.json"
  grep -qF '"kernel-agent-rsi"' "$VERIFY_DIR/dotfile-agy.json"
  grep -q '"--adapter-spec"' "$VERIFY_HOME/.local/share/kernel-agent-rsi/mcp.json"

  # Also verify direct source-checkout install mode.
  HOME="$VERIFY_HOME" "$REPO_ROOT/scripts/install_codex_bundle.sh" \
    --prefix "$VERIFY_DIR/src-prefix" \
    --bin-dir "$VERIFY_DIR/src-bin" \
    --codex-home "$VERIFY_DIR/src-codex" \
    --skills-dir "$VERIFY_DIR/src-skills" \
    --client codex \
    --adapter-later >/dev/null
  test -x "$VERIFY_DIR/src-bin/kernel-agent-rsi"
  test -x "$VERIFY_DIR/src-bin/karsi-verify"

  (
    cd "$VERIFY_DIR/empty-cwd"
    HOME="$VERIFY_HOME" env -u KARSI_KB_DIR -u KARSI_HARDWARE_DIR -u KARSI_VERIFY_BIN "$KB_BIN" selftest >/dev/null
    list_out=$(HOME="$VERIFY_HOME" env -u KARSI_KB_DIR -u KARSI_HARDWARE_DIR -u KARSI_VERIFY_BIN "$KB_BIN" kb list)
    card_count=$(printf '%s\n' "$list_out" | grep -c '"id":' || true)
    if [ "$card_count" -ne "$KB_COUNT" ]; then
      echo "error: expected exact $KB_COUNT KB cards, got $card_count" >&2
      exit 1
    fi
    hw_out=$(HOME="$VERIFY_HOME" env -u KARSI_KB_DIR -u KARSI_HARDWARE_DIR -u KARSI_VERIFY_BIN "$KB_BIN" hw list --memory-root "$VERIFY_DIR/empty-cwd/.mem")
    hw_count=$(printf '%s\n' "$hw_out" | grep -c '"id":' || true)
    if [ "$hw_count" -lt "$HW_COUNT" ]; then
      echo "error: expected at least $HW_COUNT hardware profiles, got $hw_count" >&2
      exit 1
    fi
    search_out=$(HOME="$VERIFY_HOME" env -u KARSI_KB_DIR -u KARSI_HARDWARE_DIR -u KARSI_VERIFY_BIN "$KB_BIN" kb search --query "maca warp64 split-kv")
    if ! printf '%s\n' "$search_out" | grep -q '"id":'; then
      echo "error: kb search returned no hits in empty cwd: $search_out" >&2
      exit 1
    fi
    mcp_in='{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"verify","version":"1.0"}}}
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"kb_search","arguments":{"query":"FlashMLA"}}}'
    mcp_out=$(printf '%s\n' "$mcp_in" | HOME="$VERIFY_HOME" env -u KARSI_KB_DIR -u KARSI_HARDWARE_DIR -u KARSI_VERIFY_BIN "$KB_BIN" mcp)
    if ! printf '%s\n' "$mcp_out" | grep -qF 'flash-mla-split-kv-lse'; then
      echo "error: MCP kb_search did not return expected KB card: $mcp_out" >&2
      exit 1
    fi
    if [ -d "$VERIFY_DIR/unpack/$BUNDLE_NAME/.karsi/memory" ]; then
      HOME="$VERIFY_HOME" env -u KARSI_KB_DIR -u KARSI_HARDWARE_DIR -u KARSI_VERIFY_BIN "$KB_BIN" memory verify --root "$VERIFY_DIR/unpack/$BUNDLE_NAME/.karsi/memory" >/dev/null
    fi
  )
  echo "verify ok: tarball checksum, install.sh (bundle + source + antigravity), skill refs, config.toml, mcp_config.json, selftest, kb ($KB_COUNT cards), hw ($HW_COUNT profiles), MCP kb_search passed"
fi
