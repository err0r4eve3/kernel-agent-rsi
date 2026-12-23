#!/bin/sh
# install_codex_bundle.sh - Install a kernel-agent-rsi offline release bundle for coding agents (Codex, Claude Code and others).
# Pure POSIX sh, zero Python. Safe to re-run idempotently.

set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

PREFIX="${HOME}/.local/share/kernel-agent-rsi"
BIN_DIR="${HOME}/.local/bin"
CODEX_HOME_DIR="${CODEX_HOME:-${HOME}/.codex}"
CLAUDE_HOME_DIR="${CLAUDE_CONFIG_DIR:-${HOME}/.claude}"
SKILLS_DIR="${HOME}/.agents/skills"
PROJECT_DIR=""
IN_PLACE=0
INSTALL_MCP=1
CLIENTS=""
ADAPTER_SPEC=""
ADAPTER_LATER=0
INSTALL_SKILL=1
SKIP_VERIFY=0
PREFIX_SET=0

usage() {
  cat <<'EOF'
Usage: ./install.sh [options]

Install kernel-agent-rsi binaries, knowledge base (kb/), docs, templates,
examples, the agent skill, and the MCP server from an unpacked bundle.

Name the evaluation adapter, because without one no kernel can be measured:
  --adapter-spec <file>  Adapter spec that compiles, checks and times your kernels
  --adapter-later        Install without one; the agent then passes adapter_spec to campaign_start

Options:
  --client <name>      codex, claude or other; repeat it for several
                       (default: codex, and claude when its command exists)
  --prefix <dir>       Install root (default: $HOME/.local/share/kernel-agent-rsi)
  --bin-dir <dir>      Directory for CLI symlinks (default: $HOME/.local/bin)
  --codex-home <dir>   Codex config directory (default: ${CODEX_HOME:-$HOME/.codex})
  --skills-dir <dir>   Skills directory of Codex and others (default: $HOME/.agents/skills);
                       Claude Code uses ${CLAUDE_CONFIG_DIR:-$HOME/.claude}/skills
  --project-dir <dir>  Also install the skill into this project (.agents/skills, .claude/skills)
  --in-place           Use the unpacked directory directly without copying
  --no-mcp             Skip MCP server registration
  --no-skill           Skip skill installation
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
    --client)
      case "$2" in
        codex|claude|other) CLIENTS="$CLIENTS $2" ;;
        *) echo "error: --client must be codex, claude or other, not $2" >&2; exit 2 ;;
      esac
      shift 2
      ;;
    --adapter-spec)
      ADAPTER_SPEC="$2"
      shift 2
      ;;
    --adapter-later)
      ADAPTER_LATER=1
      shift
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

if [ -z "$CLIENTS" ]; then
  CLIENTS="codex"
  if command -v claude >/dev/null 2>&1; then
    CLIENTS="codex claude"
  fi
fi
case " $CLIENTS " in
  *" claude "*)
    if [ "$INSTALL_MCP" -eq 1 ] && ! command -v claude >/dev/null 2>&1; then
      echo "error: --client claude needs the claude command on PATH" >&2
      exit 1
    fi
    ;;
esac
if [ -n "$ADAPTER_SPEC" ]; then
  if [ ! -f "$ADAPTER_SPEC" ]; then
    echo "error: adapter spec not found: $ADAPTER_SPEC" >&2
    exit 1
  fi
  ADAPTER_SPEC=$(CDPATH= cd -- "$(dirname -- "$ADAPTER_SPEC")" && pwd)/$(basename -- "$ADAPTER_SPEC")
elif [ "$INSTALL_MCP" -eq 1 ] && [ "$ADAPTER_LATER" -eq 0 ]; then
  echo "error: name the evaluation adapter with --adapter-spec <file>, or pass --adapter-later" >&2
  echo "       examples: $SCRIPT_DIR/examples/{cuda,maca,c_cpu,flashinfer_trace}_adapter" >&2
  exit 2
fi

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
  for client in $CLIENTS; do
    case "$client" in
      claude) install_skill_to "$CLAUDE_HOME_DIR/skills" ;;
      *) install_skill_to "$SKILLS_DIR" ;;
    esac
  done
  if [ -n "$PROJECT_DIR" ]; then
    if [ ! -d "$PROJECT_DIR" ]; then
      echo "error: --project-dir does not exist: $PROJECT_DIR" >&2
      exit 1
    fi
    PROJECT_ABS=$(CDPATH= cd -- "$PROJECT_DIR" && pwd)
    for client in $CLIENTS; do
      case "$client" in
        claude) install_skill_to "$PROJECT_ABS/.claude/skills" ;;
        *) install_skill_to "$PROJECT_ABS/.agents/skills" ;;
      esac
    done
  fi
fi

toml_escape() {
  printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'
}

SERVER_BIN="$INSTALL_ROOT/bin/kernel-agent-rsi"

# Every client starts the same server: "$SERVER_BIN" "$@" with the three variables below.
set -- mcp --kb-dir "$INSTALL_ROOT/kb"
if [ -n "$ADAPTER_SPEC" ]; then
  set -- "$@" --adapter-spec "$ADAPTER_SPEC"
fi

quoted_args() {
  sep=""
  for arg in "$@"; do
    printf '%s"%s"' "$sep" "$(toml_escape "$arg")"
    sep=", "
  done
}

write_codex_toml() {
  cfg_dir="$1"
  shift
  cfg_file="$cfg_dir/config.toml"
  mkdir -p "$cfg_dir"
  tmp_cfg=$(mktemp "${TMPDIR:-/tmp}/karsi-codex-cfg-XXXXXX")
  if [ -f "$cfg_file" ]; then
    cp "$cfg_file" "$cfg_file.bak.karsi"
    awk '
      /^\[mcp_servers\.kernel-agent-rsi(\.[^]]*)?\][[:space:]]*$/ { skip = 1; next }
      /^\[/ { skip = 0 }
      !skip { print }
    ' "$cfg_file" > "$tmp_cfg"
  fi
  if [ -s "$tmp_cfg" ]; then
    printf '\n' >> "$tmp_cfg"
  fi
  cat >> "$tmp_cfg" <<EOF
[mcp_servers.kernel-agent-rsi]
command = "$(toml_escape "$SERVER_BIN")"
args = [$(quoted_args "$@")]
tool_timeout_sec = 120
# Codex passes only HOME, PATH and the like to a server. Name here what else your toolchain needs.
env_vars = ["CUDA_VISIBLE_DEVICES", "CUDA_HOME", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION", "ROCM_PATH", "MACA_VISIBLE_DEVICES", "MACA_HOME", "MACA_PATH", "LD_LIBRARY_PATH", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX", "KARSI_CAMPAIGN_ROOT", "KARSI_GPU_LOCK_DIR", "KARSI_ENV_PASSTHROUGH"]

[mcp_servers.kernel-agent-rsi.env]
KARSI_HOME = "$(toml_escape "$INSTALL_ROOT")"
KARSI_KB_DIR = "$(toml_escape "$INSTALL_ROOT/kb")"
KARSI_VERIFY_BIN = "$(toml_escape "$INSTALL_ROOT/bin/karsi-verify")"
EOF
  if [ -e "$cfg_file" ] || [ -L "$cfg_file" ]; then
    cat "$tmp_cfg" > "$cfg_file" && rm -f "$tmp_cfg" # keeps a symlink and the file mode
  else
    mv "$tmp_cfg" "$cfg_file"
  fi
  echo "codex: MCP server written to $cfg_file"
}

if [ "$INSTALL_MCP" -eq 1 ]; then
  # For clients without a command of their own: the common mcpServers format.
  cat > "$INSTALL_ROOT/mcp.json" <<EOF
{
  "mcpServers": {
    "kernel-agent-rsi": {
      "command": "$(toml_escape "$SERVER_BIN")",
      "args": [$(quoted_args "$@")],
      "env": {
        "KARSI_HOME": "$(toml_escape "$INSTALL_ROOT")",
        "KARSI_KB_DIR": "$(toml_escape "$INSTALL_ROOT/kb")",
        "KARSI_VERIFY_BIN": "$(toml_escape "$INSTALL_ROOT/bin/karsi-verify")"
      }
    }
  }
}
EOF
  for client in $CLIENTS; do
    case "$client" in
      codex)
        write_codex_toml "$CODEX_HOME_DIR" "$@"
        ;;
      claude)
        claude mcp remove --scope user kernel-agent-rsi >/dev/null 2>&1 || true
        claude mcp add --scope user kernel-agent-rsi \
          -e "KARSI_HOME=$INSTALL_ROOT" -e "KARSI_KB_DIR=$INSTALL_ROOT/kb" -e "KARSI_VERIFY_BIN=$INSTALL_ROOT/bin/karsi-verify" \
          -- "$SERVER_BIN" "$@" >/dev/null
        echo "claude: MCP server registered for this user"
        ;;
      other)
        echo "other clients: add the server from $INSTALL_ROOT/mcp.json to the client's MCP settings"
        ;;
    esac
  done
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
echo "  clients:   $CLIENTS"
if [ -n "$ADAPTER_SPEC" ]; then
  echo "  adapter:    $ADAPTER_SPEC"
else
  echo "  adapter:    none yet; pass adapter_spec to campaign_start"
fi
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
