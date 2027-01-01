#!/bin/sh
# install_codex_bundle.sh - Install a kernel-agent-rsi offline release bundle for coding agents (Codex, Claude Code and others).
# Pure POSIX sh, zero Python. Safe to re-run idempotently.

set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

PREFIX="${HOME}/.local/share/kernel-agent-rsi"
BIN_DIR="${HOME}/.local/bin"
CODEX_HOME_DIR="${CODEX_HOME:-${HOME}/.codex}"
CLAUDE_HOME_DIR="${CLAUDE_CONFIG_DIR:-${HOME}/.claude}"
AGY_CONFIG_DIR="${AGY_CONFIG_DIR:-${HOME}/.gemini/config}"
GEMINI_HOME_DIR="${GEMINI_CONFIG_DIR:-${HOME}/.gemini}"
SKILLS_DIR="${HOME}/.agents/skills"
PROJECT_DIR=""
EXTRA_MCP_CONFIGS=""
IN_PLACE=0
INSTALL_MCP=1
CLIENTS=""
ADAPTER_SPEC=""
ADAPTER_LATER=0
INSTALL_SKILL=1
SKIP_VERIFY=0
PREFIX_SET=0
REQUIRE_PROFILER=0

usage() {
  cat <<'EOF'
Usage: ./install.sh [options]
   or: ./scripts/install_codex_bundle.sh [options]   (after `make build` in a source checkout)

Install kernel-agent-rsi binaries, knowledge base (kb/), hardware profiles (hardware/),
docs, templates, examples, the agent skill, and the MCP server from an unpacked bundle
or a built source repository.

Name the evaluation adapter, because without one no kernel can be measured:
  --adapter-spec <file>  Adapter spec that compiles, checks and times your kernels
  --adapter-later        Install without one; the agent then passes adapter_spec to campaign_start

Options:
  --client <name>      codex, claude, antigravity, gemini or other; repeat for several
                       (default: codex, plus claude when on PATH and antigravity when ~/.gemini/antigravity exists)
  --mcp-config <file>  Also upsert kernel-agent-rsi into this mcpServers JSON file (e.g. ~/.cursor/mcp.json)
  --prefix <dir>       Install root (default: $HOME/.local/share/kernel-agent-rsi)
  --bin-dir <dir>      Directory for CLI symlinks (default: $HOME/.local/bin)
  --codex-home <dir>   Codex config directory (default: ${CODEX_HOME:-$HOME/.codex})
  --agy-config-dir <d> Antigravity config directory (default: ${AGY_CONFIG_DIR:-$HOME/.gemini/config})
  --gemini-home <dir>  Gemini CLI config directory (default: ${GEMINI_CONFIG_DIR:-$HOME/.gemini})
  --skills-dir <dir>   Skills directory of Codex, Antigravity and others (default: $HOME/.agents/skills);
                       Claude Code uses ${CLAUDE_CONFIG_DIR:-$HOME/.claude}/skills
  --project-dir <dir>  Also install the skill into this project (.agents/skills, .claude/skills)
  --in-place           Use the unpacked/repo directory directly without copying
  --no-mcp             Skip MCP server registration
  --no-skill           Skip skill installation
  --require-profiler   Fail if no hardware PMU profiler (ncu, mcProfiler, rocprofv3) is found
  --skip-verify        Skip post-install selftest and KB/hardware auto-discovery check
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
    --agy-config-dir)
      AGY_CONFIG_DIR="$2"
      shift 2
      ;;
    --gemini-home)
      GEMINI_HOME_DIR="$2"
      shift 2
      ;;
    --mcp-config)
      EXTRA_MCP_CONFIGS="${EXTRA_MCP_CONFIGS}
$2"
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
        codex|claude|antigravity|gemini|other) CLIENTS="$CLIENTS $2" ;;
        *) echo "error: --client must be codex, claude, antigravity, gemini or other, not $2" >&2; exit 2 ;;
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
    --require-profiler)
      REQUIRE_PROFILER=1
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
    CLIENTS="$CLIENTS claude"
  fi
  if [ -d "${HOME}/.gemini/antigravity" ] || [ -f "$AGY_CONFIG_DIR/mcp_config.json" ]; then
    CLIENTS="$CLIENTS antigravity"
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

BUNDLE_ROOT="$SCRIPT_DIR"
VERIFY_BIN_SRC="$BUNDLE_ROOT/bin/karsi-verify"
if [ ! -f "$BUNDLE_ROOT/bin/kernel-agent-rsi" ] && [ -f "$SCRIPT_DIR/../bin/kernel-agent-rsi" ] && [ -d "$SCRIPT_DIR/../kb" ]; then
  BUNDLE_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
  if [ -f "$BUNDLE_ROOT/target/release/karsi-verify" ]; then
    VERIFY_BIN_SRC="$BUNDLE_ROOT/target/release/karsi-verify"
  else
    VERIFY_BIN_SRC="$BUNDLE_ROOT/bin/karsi-verify"
  fi
fi

if [ -n "$ADAPTER_SPEC" ]; then
  if [ ! -f "$ADAPTER_SPEC" ]; then
    echo "error: adapter spec not found: $ADAPTER_SPEC" >&2
    exit 1
  fi
  ADAPTER_SPEC=$(CDPATH= cd -- "$(dirname -- "$ADAPTER_SPEC")" && pwd)/$(basename -- "$ADAPTER_SPEC")
elif [ "$INSTALL_MCP" -eq 1 ] && [ "$ADAPTER_LATER" -eq 0 ]; then
  echo "error: name the evaluation adapter with --adapter-spec <file>, or pass --adapter-later" >&2
  echo "       examples: $BUNDLE_ROOT/examples/{cuda,maca,c_cpu,flashinfer_trace}_adapter" >&2
  exit 2
fi

for req in "$BUNDLE_ROOT/bin/kernel-agent-rsi" "$VERIFY_BIN_SRC" "$BUNDLE_ROOT/kb"; do
  if [ ! -e "$req" ]; then
    echo "error: incomplete bundle or unbuilt checkout; missing $req (run 'make build' first if installing from source)" >&2
    exit 1
  fi
done

BUNDLE_ROOT_REAL=$(CDPATH= cd -- "$BUNDLE_ROOT" && pwd -P)

resolve_path_real() {
  target="$1"
  suffix=""
  cur="$target"
  while [ ! -e "$cur" ]; do
    parent=$(dirname -- "$cur")
    base=$(basename -- "$cur")
    if [ "$parent" = "$cur" ]; then
      break
    fi
    if [ -n "$suffix" ]; then
      suffix="$base/$suffix"
    else
      suffix="$base"
    fi
    cur="$parent"
  done
  if [ -d "$cur" ]; then
    cur_real=$(CDPATH= cd -- "$cur" && pwd -P)
  else
    cur_real="$cur"
  fi
  if [ -n "$suffix" ]; then
    printf '%s/%s' "${cur_real%/}" "$suffix"
  else
    printf '%s' "$cur_real"
  fi
}

if [ "$IN_PLACE" -eq 1 ]; then
  if [ "$PREFIX_SET" -eq 1 ]; then
    echo "note: --in-place ignores --prefix; using $BUNDLE_ROOT"
  fi
  INSTALL_ROOT="$BUNDLE_ROOT"
  if [ "$VERIFY_BIN_SRC" != "$INSTALL_ROOT/bin/karsi-verify" ]; then
    if ! ln -sf "$VERIFY_BIN_SRC" "$INSTALL_ROOT/bin/karsi-verify" 2>/dev/null; then
      cp -f "$VERIFY_BIN_SRC" "$INSTALL_ROOT/bin/karsi-verify"
      chmod +x "$INSTALL_ROOT/bin/karsi-verify"
    fi
  fi
else
  INSTALL_ROOT="$PREFIX"
  INSTALL_ROOT_REAL=$(resolve_path_real "$INSTALL_ROOT")
  if [ "$INSTALL_ROOT_REAL" = "$BUNDLE_ROOT_REAL" ]; then
    echo "error: --prefix ($INSTALL_ROOT) resolves to bundle source ($BUNDLE_ROOT_REAL); pass --in-place or choose a separate prefix" >&2
    exit 2
  fi
  case "$BUNDLE_ROOT_REAL/" in
    "$INSTALL_ROOT_REAL/"*)
      echo "error: --prefix ($INSTALL_ROOT) contains bundle source ($BUNDLE_ROOT_REAL); choose a separate prefix" >&2
      exit 2
      ;;
  esac
  if [ -d "$INSTALL_ROOT" ] && [ ! -f "$INSTALL_ROOT/.karsi-installed" ] && [ ! -f "$INSTALL_ROOT/MANIFEST.json" ] && [ ! -f "$INSTALL_ROOT/bin/kernel-agent-rsi" ]; then
    for item in bin kb hardware docs templates examples skills; do
      if [ -e "$INSTALL_ROOT/$item" ]; then
        echo "error: --prefix ($INSTALL_ROOT) already contains '$item' not managed by kernel-agent-rsi; choose an empty or dedicated prefix" >&2
        exit 2
      fi
    done
  fi
  mkdir -p "$INSTALL_ROOT"
  for item in bin kb hardware docs templates examples skills; do
    if [ -d "$BUNDLE_ROOT/$item" ]; then
      rm -rf "${INSTALL_ROOT:?}/$item"
      cp -R "$BUNDLE_ROOT/$item" "$INSTALL_ROOT/$item"
    fi
  done
  if [ ! -f "$INSTALL_ROOT/bin/karsi-verify" ] || [ "$VERIFY_BIN_SRC" != "$BUNDLE_ROOT/bin/karsi-verify" ]; then
    cp -f "$VERIFY_BIN_SRC" "$INSTALL_ROOT/bin/karsi-verify"
  fi
  for f in CODEX-START.md MANIFEST.json SHA256SUMS README.md README.zh-CN.md LICENSE; do
    if [ -f "$BUNDLE_ROOT/$f" ]; then
      cp "$BUNDLE_ROOT/$f" "$INSTALL_ROOT/$f"
    fi
  done
  if [ ! -f "$INSTALL_ROOT/CODEX-START.md" ] && [ -f "$BUNDLE_ROOT/docs/codex-bundle.md" ]; then
    cp "$BUNDLE_ROOT/docs/codex-bundle.md" "$INSTALL_ROOT/CODEX-START.md"
  fi
  : > "$INSTALL_ROOT/.karsi-installed"
  chmod +x "$INSTALL_ROOT"/bin/*
fi

INSTALL_ROOT=$(CDPATH= cd -- "$INSTALL_ROOT" && pwd)

if [ -n "$ADAPTER_SPEC" ] && [ "$IN_PLACE" -eq 0 ]; then
  adapter_dir_real=$(CDPATH= cd -- "$(dirname -- "$ADAPTER_SPEC")" && pwd -P)
  ADAPTER_SPEC_REAL="$adapter_dir_real/$(basename -- "$ADAPTER_SPEC")"
  case "$ADAPTER_SPEC_REAL" in
    "$BUNDLE_ROOT_REAL"/*)
      rel_adapter=${ADAPTER_SPEC_REAL#"$BUNDLE_ROOT_REAL"/}
      if [ -f "$INSTALL_ROOT/$rel_adapter" ]; then
        ADAPTER_SPEC="$INSTALL_ROOT/$rel_adapter"
      fi
      ;;
  esac
fi

# recall reads the past attempts of other machines from .karsi/dataset of the install root. Keep one copy: link it.
# KARSI_DATASET_DIR can hold several paths; the first one with a dataset counts.
DATASET_SRC=""
OLD_IFS=$IFS
IFS=:
for dir in ${KARSI_DATASET_DIR:-$BUNDLE_ROOT/.karsi/dataset}; do
  if [ -z "$DATASET_SRC" ] && [ -f "$dir/public/steps.jsonl" ]; then
    DATASET_SRC=$dir
  fi
done
IFS=$OLD_IFS
if [ ! -e "$INSTALL_ROOT/.karsi/dataset" ] && [ -n "$DATASET_SRC" ]; then
  mkdir -p "$INSTALL_ROOT/.karsi"
  ln -sfn "$(CDPATH= cd -- "$DATASET_SRC" && pwd)" "$INSTALL_ROOT/.karsi/dataset"
fi

mkdir -p "$BIN_DIR"
BIN_DIR=$(CDPATH= cd -- "$BIN_DIR" && pwd)

for bin_name in kernel-agent-rsi karsi-verify; do
  src="$INSTALL_ROOT/bin/$bin_name"
  if [ -f "$src" ]; then
    chmod +x "$src"
    if ! ln -sf "$src" "$BIN_DIR/$bin_name" 2>/dev/null; then
      cp -f "$src" "$BIN_DIR/$bin_name"
      chmod +x "$BIN_DIR/$bin_name"
    fi
  fi
done

# Auto-discover vendor profilers installed outside PATH (e.g. /opt/linux-perf-kit/mcProfiler*,
# /opt/maca/tools/mcProfiler, /usr/local/cuda/bin/ncu, /opt/rocm/bin/rocprofv3) and symlink them into BIN_DIR.
PROFILER_PMU_FOUND=""
PROFILER_TRACER_FOUND=""
PERF_KIT_DIRS=""
for pkd in /opt/linux-perf-kit/mcProfiler* /opt/linux-perf-kit; do
  if [ -d "$pkd" ]; then
    PERF_KIT_DIRS="${PERF_KIT_DIRS} ${pkd}"
  fi
done
VENDOR_PROF_DIRS="${PERF_KIT_DIRS} ${MACA_PATH:-/opt/maca}/tools/mcProfiler ${MACA_PATH:-/opt/maca}/tools/mcProfiler/bin ${MACA_PATH:-/opt/maca}/tools/mcTracer ${MACA_PATH:-/opt/maca}/tools/mcTracer/bin ${MACA_PATH:-/opt/maca}/bin ${CUDA_HOME:-/usr/local/cuda}/bin ${ROCM_PATH:-/opt/rocm}/bin"
for ptool in ncu mcProfiler rocprofv3 nsys mcTracer rocprof; do
  found_p=""
  if command -v "$ptool" >/dev/null 2>&1; then
    found_p=$(command -v "$ptool")
  else
    for vdir in $VENDOR_PROF_DIRS; do
      if [ -x "$vdir/$ptool" ] && [ ! -d "$vdir/$ptool" ]; then
        found_p="$vdir/$ptool"
        if [ ! -e "$BIN_DIR/$ptool" ]; then
          if ln -sf "$found_p" "$BIN_DIR/$ptool"; then
            echo "profiler linked: $BIN_DIR/$ptool -> $found_p"
          fi
        fi
        break
      fi
    done
  fi
  if [ -n "$found_p" ]; then
    case "$ptool" in
      ncu|mcProfiler|rocprofv3) PROFILER_PMU_FOUND="${PROFILER_PMU_FOUND} ${ptool}" ;;
      *) PROFILER_TRACER_FOUND="${PROFILER_TRACER_FOUND} ${ptool}" ;;
    esac
  fi
done
if [ "$REQUIRE_PROFILER" -eq 1 ] && [ -z "$PROFILER_PMU_FOUND" ]; then
  echo "error: --require-profiler set, but no hardware PMU profiler (ncu, mcProfiler, rocprofv3) was found on PATH or vendor SDK roots" >&2
  exit 1
fi

install_skill_to() {
  target_parent="$1"
  skills_root="$INSTALL_ROOT/skills"
  if [ ! -d "$skills_root" ]; then
    echo "warning: skills/ not found in bundle; skipping skill install" >&2
    return 0
  fi
  installed_any=0
  for skill_src in "$skills_root"/*; do
    [ -d "$skill_src" ] || continue
    [ -f "$skill_src/SKILL.md" ] || continue
    skill_name=$(basename -- "$skill_src")
    dest="$target_parent/$skill_name"
    mkdir -p "$target_parent"
    skill_src_real=$(CDPATH= cd -- "$skill_src" && pwd -P)
    target_parent_real=$(CDPATH= cd -- "$target_parent" && pwd -P)
    dest_real="$target_parent_real/$skill_name"
    if [ -d "$dest" ]; then
      dest_existing_real=$(CDPATH= cd -- "$dest" && pwd -P)
    else
      dest_existing_real="$dest_real"
    fi
    if [ "$dest_real" = "$skill_src_real" ] || [ "$dest_existing_real" = "$skill_src_real" ]; then
      echo "skill already in place: $dest"
      installed_any=1
      continue
    fi
    case "$skill_src_real/" in
      "$dest_real/"*|"$dest_existing_real/"*)
        echo "error: skill destination ($dest) contains bundle skill source ($skill_src_real)" >&2
        exit 2
        ;;
    esac
    rm -rf "$dest"
    cp -R "$skill_src" "$dest"
    mkdir -p "$dest/references"
    for ref in kb hardware docs templates examples CODEX-START.md; do
      if [ -e "$INSTALL_ROOT/$ref" ]; then
        if ! ln -sf "$INSTALL_ROOT/$ref" "$dest/references/$ref" 2>/dev/null; then
          cp -R "$INSTALL_ROOT/$ref" "$dest/references/$ref"
        fi
      fi
    done
    echo "skill installed: $dest"
    installed_any=1
  done
  if [ "$installed_any" -eq 0 ]; then
    echo "warning: no SKILL.md directories found under $skills_root; skipping skill install" >&2
  fi
}

if [ "$INSTALL_SKILL" -eq 1 ]; then
  installed_default_skill=0
  for client in $CLIENTS; do
    case "$client" in
      claude) install_skill_to "$CLAUDE_HOME_DIR/skills" ;;
      *)
        if [ "$installed_default_skill" -eq 0 ]; then
          install_skill_to "$SKILLS_DIR"
          installed_default_skill=1
        fi
        ;;
    esac
  done
  if [ -n "$PROJECT_DIR" ]; then
    if [ ! -d "$PROJECT_DIR" ]; then
      echo "error: --project-dir does not exist: $PROJECT_DIR" >&2
      exit 1
    fi
    PROJECT_ABS=$(CDPATH= cd -- "$PROJECT_DIR" && pwd)
    installed_proj_skill=0
    for client in $CLIENTS; do
      case "$client" in
        claude) install_skill_to "$PROJECT_ABS/.claude/skills" ;;
        *)
          if [ "$installed_proj_skill" -eq 0 ]; then
            install_skill_to "$PROJECT_ABS/.agents/skills"
            installed_proj_skill=1
          fi
          ;;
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
      /^[[:space:]]*\[/ {
        hdr = $0
        sub(/#.*$/, "", hdr)
        gsub(/[[:space:]"\047]/, "", hdr)
        if (hdr ~ /^\[mcp_servers\.kernel-agent-rsi(\.[^\]]*)?\]$/) {
          skip = 1
          next
        }
        skip = 0
      }
      !skip { print }
    ' "$cfg_file" > "$tmp_cfg"
  fi
  if [ -s "$tmp_cfg" ]; then
    printf '\n' >> "$tmp_cfg"
  fi
  cat >> "$tmp_cfg" <<EOF
# Prefix-cache tip: set top-level model_auto_compact_token_limit = 160000 (with model_context_window >= 200000)
# so 6-8 submission campaigns never suffer a mid-run compaction KV-cache cliff.
# Security tip: set top-level [shell_environment_policy] exclude = ["*KEY*", "*TOKEN*", "*PASSWORD*", "*SECRET*"]
# so agent shell commands never inherit API credentials.
[mcp_servers.kernel-agent-rsi]
command = "$(toml_escape "$SERVER_BIN")"
args = [$(quoted_args "$@")]
tool_timeout_sec = 120
# Codex passes only HOME, PATH and the like to a server. Name here what else your toolchain needs.
env_vars = ["CUDA_VISIBLE_DEVICES", "CUDA_HOME", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION", "ROCM_PATH", "MACA_VISIBLE_DEVICES", "MACA_HOME", "MACA_PATH", "MCPROFILER_HOME", "LD_LIBRARY_PATH", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX", "KARSI_ROOT", "KARSI_CAMPAIGN_ROOT", "KARSI_HARDWARE_DIR", "KARSI_DATASET_DIR", "KARSI_GPU_LOCK_DIR", "KARSI_ENV_PASSTHROUGH"]

[mcp_servers.kernel-agent-rsi.env]
KARSI_HOME = "$(toml_escape "$INSTALL_ROOT")"
KARSI_KB_DIR = "$(toml_escape "$INSTALL_ROOT/kb")"
KARSI_HARDWARE_DIR = "$(toml_escape "$INSTALL_ROOT/hardware/profiles")"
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
        "KARSI_HARDWARE_DIR": "$(toml_escape "$INSTALL_ROOT/hardware/profiles")",
        "KARSI_VERIFY_BIN": "$(toml_escape "$INSTALL_ROOT/bin/karsi-verify")"
      }
    }
  }
}
EOF
  write_json_mcp_cfg() {
    label="$1"
    target_cfg="$2"
    shift 2
    KARSI_MCP_COMMAND="$SERVER_BIN" KARSI_HOME="$INSTALL_ROOT" KARSI_KB_DIR="$INSTALL_ROOT/kb" \
      KARSI_HARDWARE_DIR="$INSTALL_ROOT/hardware/profiles" KARSI_VERIFY_BIN="$INSTALL_ROOT/bin/karsi-verify" \
      "$SERVER_BIN" "$@" --write-config "$target_cfg" >/dev/null
    echo "$label: MCP server written to $target_cfg"
  }
  for client in $CLIENTS; do
    case "$client" in
      codex)
        write_codex_toml "$CODEX_HOME_DIR" "$@"
        ;;
      claude)
        # best-effort: a first installation has no server to remove
        claude mcp remove --scope user kernel-agent-rsi >/dev/null 2>&1 || true
        claude mcp add --scope user kernel-agent-rsi \
          -e "KARSI_HOME=$INSTALL_ROOT" -e "KARSI_KB_DIR=$INSTALL_ROOT/kb" \
          -e "KARSI_HARDWARE_DIR=$INSTALL_ROOT/hardware/profiles" -e "KARSI_VERIFY_BIN=$INSTALL_ROOT/bin/karsi-verify" \
          -- "$SERVER_BIN" "$@" >/dev/null
        echo "claude: MCP server registered for this user"
        ;;
      antigravity)
        write_json_mcp_cfg "antigravity" "$AGY_CONFIG_DIR/mcp_config.json" "$@"
        ;;
      gemini)
        write_json_mcp_cfg "gemini" "$GEMINI_HOME_DIR/settings.json" "$@"
        ;;
      other)
        echo "other clients: add the server from $INSTALL_ROOT/mcp.json (or pass --mcp-config <file>)"
        ;;
    esac
  done
  if [ -n "$EXTRA_MCP_CONFIGS" ]; then
    printf '%s\n' "$EXTRA_MCP_CONFIGS" | while IFS= read -r cfg_path; do
      [ -n "$cfg_path" ] || continue
      write_json_mcp_cfg "mcp-config" "$cfg_path" "$@"
    done
  fi
fi

if [ "$SKIP_VERIFY" -eq 0 ]; then
  verify_tmp=$(mktemp -d "${TMPDIR:-/tmp}/karsi-verify-install-XXXXXX")
  trap 'rm -rf "$verify_tmp"' EXIT INT TERM
  (
    cd "$verify_tmp"
    env -u KARSI_KB_DIR -u KARSI_HARDWARE_DIR -u KARSI_VERIFY_BIN "$BIN_DIR/kernel-agent-rsi" selftest >/dev/null
    kb_out=$(env -u KARSI_KB_DIR -u KARSI_HARDWARE_DIR -u KARSI_VERIFY_BIN "$BIN_DIR/kernel-agent-rsi" kb list)
    for card in maca-toolchain-and-arch-tuning flash-mla-split-kv-lse; do
      if ! printf '%s\n' "$kb_out" | grep -qF "$card"; then
        echo "error: post-install KB auto-discovery check missing card: $card" >&2
        exit 1
      fi
    done
    if [ -d "$INSTALL_ROOT/hardware/profiles" ]; then
      hw_out=$(env -u KARSI_KB_DIR -u KARSI_HARDWARE_DIR -u KARSI_VERIFY_BIN "$BIN_DIR/kernel-agent-rsi" hw list --memory-root "$verify_tmp/.mem")
      if ! printf '%s\n' "$hw_out" | grep -qF '"id":'; then
        echo "error: post-install hardware profile auto-discovery check returned no profiles" >&2
        exit 1
      fi
    fi
  )
  rm -rf "$verify_tmp"
  trap - EXIT INT TERM
  echo "verify ok: selftest + offline KB & hardware auto-discovery passed"
fi

echo ""
echo "kernel-agent-rsi installed:"
echo "  root:       $INSTALL_ROOT"
echo "  bin dir:    $BIN_DIR"
echo "  kb dir:     $INSTALL_ROOT/kb"
if [ -f "$INSTALL_ROOT/.karsi/dataset/public/steps.jsonl" ]; then
  echo "  dataset:    $INSTALL_ROOT/.karsi/dataset (recall finds past attempts of other machines)"
else
  echo "  dataset:    none; for past attempts of other machines run:"
  echo "              git clone --depth 1 https://github.com/err0r4eve3/karsi-dataset \"$INSTALL_ROOT/.karsi/dataset\""
fi
echo "  clients:   $CLIENTS"
if [ -n "$ADAPTER_SPEC" ]; then
  echo "  adapter:    $ADAPTER_SPEC"
else
  echo "  adapter:    none yet; pass adapter_spec to campaign_start"
fi
if [ -n "$PROFILER_PMU_FOUND" ]; then
  echo "  profiler:   hardware_pmu ($PROFILER_PMU_FOUND)"
elif [ -n "$PROFILER_TRACER_FOUND" ]; then
  echo "  profiler:   timeline_tracer ($PROFILER_TRACER_FOUND) + static compiler fallback"
else
  echo "  profiler:   compiler_static fallback (install ncu/mcProfiler/rocprofv3 for live PMU counters)"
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
