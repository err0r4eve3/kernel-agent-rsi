#!/bin/sh
# install_codex_bundle.sh - Install a kernel-agent-rsi offline release bundle for Codex CLI.
# Pure POSIX sh, zero Python. Safe to re-run idempotently.

set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

PREFIX="${HOME}/.local/share/kernel-agent-rsi"
BIN_DIR="${HOME}/.local/bin"
CODEX_HOME_DIR="${CODEX_HOME:-${HOME}/.codex}"
SKILLS_DIR="${HOME}/.agents/skills"
PROJECT_DIR=""
IN_PLACE=0
INSTALL_MCP=1
INSTALL_SKILL=1
SKIP_VERIFY=0
PREFIX_SET=0

usage() {
  cat <<'EOF'
Usage: ./install.sh [options]

Install kernel-agent-rsi binaries, knowledge base (kb/), docs, templates,
examples, Codex Skill, and Codex MCP configuration from an unpacked bundle.

Options:
  --prefix <dir>       Install root (default: $HOME/.local/share/kernel-agent-rsi)
  --bin-dir <dir>      Directory for CLI symlinks (default: $HOME/.local/bin)
  --codex-home <dir>   Codex config directory (default: ${CODEX_HOME:-$HOME/.codex})
  --skills-dir <dir>   Global skills directory (default: $HOME/.agents/skills)
  --project-dir <dir>  Also install the skill into <dir>/.agents/skills/kernel-agent-rsi
  --in-place           Use the unpacked directory directly without copying
  --no-mcp             Skip Codex MCP server registration
  --no-skill           Skip Codex skill installation
  --skip-verify        Skip post-install selftest and KB auto-discovery check
  -h, --help           Show this help
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --prefix)
      PREFIX="$2"
      PREFIX_SET=1
      shift 2
      ;;
    --bin-dir)
      BIN_DIR="$2"
      shift 2
      ;;
    --codex-home)
      CODEX_HOME_DIR="$2"
      shift 2
      ;;
    --skills-dir)
      SKILLS_DIR="$2"
      shift 2
      ;;
    --project-dir)
      PROJECT_DIR="$2"
      shift 2
      ;;
    --in-place)
      IN_PLACE=1
      shift
      ;;
    --no-mcp)
      INSTALL_MCP=0
      shift
      ;;
    --no-skill)
      INSTALL_SKILL=0
      shift
      ;;
    --skip-verify)
      SKIP_VERIFY=1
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

for req in "$SCRIPT_DIR/bin/kernel-agent-rsi" "$SCRIPT_DIR/bin/karsi-verify" "$SCRIPT_DIR/kb"; do
  if [ ! -e "$req" ]; then
    echo "error: incomplete bundle; missing $req" >&2
    exit 1
  fi
done

if [ "$IN_PLACE" -eq 1 ]; then
  if [ "$PREFIX_SET" -eq 1 ]; then
    echo "note: --in-place ignores --prefix; using $SCRIPT_DIR"
  fi
  INSTALL_ROOT="$SCRIPT_DIR"
else
  INSTALL_ROOT="$PREFIX"
  mkdir -p "$INSTALL_ROOT"
  for item in bin kb docs templates examples skills; do
    if [ -d "$SCRIPT_DIR/$item" ]; then
      rm -rf "${INSTALL_ROOT:?}/$item"
      cp -R "$SCRIPT_DIR/$item" "$INSTALL_ROOT/$item"
    fi
  done
  for f in CODEX-START.md MANIFEST.json SHA256SUMS README.md README.zh-CN.md LICENSE; do
    if [ -f "$SCRIPT_DIR/$f" ]; then
      cp "$SCRIPT_DIR/$f" "$INSTALL_ROOT/$f"
    fi
  done
  chmod +x "$INSTALL_ROOT"/bin/* 2>/dev/null || true
fi

INSTALL_ROOT=$(CDPATH= cd -- "$INSTALL_ROOT" && pwd)

mkdir -p "$BIN_DIR"
BIN_DIR=$(CDPATH= cd -- "$BIN_DIR" && pwd)

for bin_name in kernel-agent-rsi karsi-verify karsi-ctl karsi-relay karsi-rsi; do
  src="$INSTALL_ROOT/bin/$bin_name"
  if [ -f "$src" ]; then
    chmod +x "$src"
    if ! ln -sf "$src" "$BIN_DIR/$bin_name" 2>/dev/null; then
      cp -f "$src" "$BIN_DIR/$bin_name"
      chmod +x "$BIN_DIR/$bin_name"
    fi
  fi
done

install_skill_to() {
  target_parent="$1"
  skill_src="$INSTALL_ROOT/skills/kernel-agent-rsi"
  if [ ! -d "$skill_src" ]; then
    echo "warning: skills/kernel-agent-rsi not found in bundle; skipping skill install" >&2
    return 0
  fi
  dest="$target_parent/kernel-agent-rsi"
  mkdir -p "$target_parent"
  rm -rf "$dest"
  cp -R "$skill_src" "$dest"
  mkdir -p "$dest/references"
  for ref in kb docs templates examples CODEX-START.md; do
    if [ -e "$INSTALL_ROOT/$ref" ]; then
      if ! ln -sf "$INSTALL_ROOT/$ref" "$dest/references/$ref" 2>/dev/null; then
        cp -R "$INSTALL_ROOT/$ref" "$dest/references/$ref"
      fi
    fi
  done
  echo "skill installed: $dest"
}

if [ "$INSTALL_SKILL" -eq 1 ]; then
  install_skill_to "$SKILLS_DIR"
  if [ -n "$PROJECT_DIR" ]; then
    if [ ! -d "$PROJECT_DIR" ]; then
      echo "error: --project-dir does not exist: $PROJECT_DIR" >&2
      exit 1
    fi
    PROJECT_ABS=$(CDPATH= cd -- "$PROJECT_DIR" && pwd)
    install_skill_to "$PROJECT_ABS/.agents/skills"
  fi
fi

toml_escape() {
  printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'
}

write_mcp_toml_fallback() {
  cfg_dir="$1"
  cfg_file="$cfg_dir/config.toml"
  mkdir -p "$cfg_dir"
  tmp_cfg=$(mktemp "${TMPDIR:-/tmp}/karsi-codex-cfg-XXXXXX")
  if [ -f "$cfg_file" ]; then
    cp "$cfg_file" "$cfg_file.bak.karsi"
    awk '
      /^\[mcp_servers\.kernel-agent-rsi(\.env)?\][[:space:]]*$/ { skip = 1; next }
      /^\[/ { skip = 0 }
      !skip { print }
    ' "$cfg_file" > "$tmp_cfg"
  fi
  esc_cmd=$(toml_escape "$INSTALL_ROOT/bin/kernel-agent-rsi")
  esc_home=$(toml_escape "$INSTALL_ROOT")
  esc_kb=$(toml_escape "$INSTALL_ROOT/kb")
  esc_verify=$(toml_escape "$INSTALL_ROOT/bin/karsi-verify")
  if [ -s "$tmp_cfg" ]; then
    printf '\n' >> "$tmp_cfg"
  fi
  cat >> "$tmp_cfg" <<EOF
[mcp_servers.kernel-agent-rsi]
command = "$esc_cmd"
args = ["mcp", "--kb-dir", "$esc_kb"]

[mcp_servers.kernel-agent-rsi.env]
KARSI_HOME = "$esc_home"
KARSI_KB_DIR = "$esc_kb"
KARSI_VERIFY_BIN = "$esc_verify"
EOF
  mv "$tmp_cfg" "$cfg_file"
  echo "mcp configured via TOML: $cfg_file"
}

if [ "$INSTALL_MCP" -eq 1 ]; then
  if command -v codex >/dev/null 2>&1; then
    CODEX_HOME="$CODEX_HOME_DIR" codex mcp remove kernel-agent-rsi >/dev/null 2>&1 || true
    if CODEX_HOME="$CODEX_HOME_DIR" codex mcp add kernel-agent-rsi \
      --env "KARSI_HOME=$INSTALL_ROOT" \
      --env "KARSI_KB_DIR=$INSTALL_ROOT/kb" \
      --env "KARSI_VERIFY_BIN=$INSTALL_ROOT/bin/karsi-verify" \
      -- "$INSTALL_ROOT/bin/kernel-agent-rsi" mcp --kb-dir "$INSTALL_ROOT/kb" >/dev/null 2>&1; then
      echo "mcp registered via codex CLI: kernel-agent-rsi (CODEX_HOME=$CODEX_HOME_DIR)"
    else
      write_mcp_toml_fallback "$CODEX_HOME_DIR"
    fi
  else
    write_mcp_toml_fallback "$CODEX_HOME_DIR"
  fi
fi

if [ "$SKIP_VERIFY" -eq 0 ]; then
  verify_tmp=$(mktemp -d "${TMPDIR:-/tmp}/karsi-verify-install-XXXXXX")
  trap 'rm -rf "$verify_tmp"' EXIT INT TERM
  (
    cd "$verify_tmp"
    env -u KARSI_KB_DIR -u KARSI_VERIFY_BIN "$BIN_DIR/kernel-agent-rsi" selftest >/dev/null
    kb_out=$(env -u KARSI_KB_DIR -u KARSI_VERIFY_BIN "$BIN_DIR/kernel-agent-rsi" kb list)
    for card in maca-toolchain-and-arch-tuning flash-mla-split-kv-lse; do
      if ! printf '%s\n' "$kb_out" | grep -qF "$card"; then
        echo "error: post-install KB auto-discovery check missing card: $card" >&2
        exit 1
      fi
    done
  )
  rm -rf "$verify_tmp"
  trap - EXIT INT TERM
  echo "verify ok: selftest + offline KB auto-discovery passed"
fi

echo ""
echo "kernel-agent-rsi installed:"
echo "  root:       $INSTALL_ROOT"
echo "  bin dir:    $BIN_DIR"
echo "  kb dir:     $INSTALL_ROOT/kb"
echo "  codex home: $CODEX_HOME_DIR"
if [ -f "$INSTALL_ROOT/CODEX-START.md" ]; then
  echo "  quickstart: $INSTALL_ROOT/CODEX-START.md"
fi
case ":${PATH:-}:" in
  *":$BIN_DIR:"*) ;;
  *)
    echo ""
    echo "note: add $BIN_DIR to PATH:"
    echo "  export PATH=\"$BIN_DIR:\$PATH\""
    ;;
esac
