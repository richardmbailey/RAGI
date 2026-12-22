#!/usr/bin/env bash
# Sourced by the macOS launcher from the application directory.

ragi_setup_paths() {
    local directory
    for directory in /opt/homebrew/bin /usr/local/bin "$HOME/.local/bin" \
        /Applications/{ChatGPT,Codex}.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS \
        /Applications/{ChatGPT,Codex}.app/Contents/Resources \
        /Applications/Ollama.app/Contents/Resources; do
        if [[ -d "$directory" && ":${PATH}:" != *":$directory:"* ]]; then
            PATH="$PATH:$directory"
        fi
    done
    export PATH
}

ragi_setup_confirm() {
    local answer
    [[ -t 0 ]] || { echo "Open Start-RAGI.command in Terminal to approve setup."; return 1; }
    printf '%s [y/N] ' "$1"
    IFS= read -r answer || return 1
    case "$answer" in [yY]|[yY][eE][sS]) return 0 ;; *) return 1 ;; esac
}

ragi_setup_runtime() {
    [[ -x .venv/bin/python && -x .venv/bin/super-rag-ragi ]] &&
        .venv/bin/python -c '
import os
import sys

if sys.version_info[:2] != (3, 13) or not callable(getattr(os, "waitid", None)):
    sys.exit(1)
if not all(hasattr(os, name) for name in ("P_PID", "WEXITED", "WNOHANG", "WNOWAIT")):
    sys.exit(1)
from super_rag.ragi.cli import require_web_dependencies
require_web_dependencies()
' >/dev/null 2>&1
}

ragi_setup_can_sync() {
    local entry
    [[ ! -L .venv ]] || return 1
    [[ ! -e .venv || -f .venv/pyvenv.cfg ]] && return 0
    [[ -d .venv && -r .venv && -x .venv ]] || return 1
    # uv can initialise an empty directory left by an interrupted installation.
    for entry in .venv/* .venv/.[!.]* .venv/..?*; do
        [[ ! -e "$entry" && ! -L "$entry" ]] || return 1
    done
}

ragi_setup_plan_runtime() {
    if ! ragi_setup_can_sync; then
        echo "The existing .venv cannot be used safely. Use a fresh RAGI application folder." >&2
        return 1
    fi
    if [[ -f .venv/pyvenv.cfg ]]; then
        echo "  The existing .venv failed the application or PDF worker checks. uv may replace it."
    fi
    echo "  Install Python 3.13 and the locked RAGI packages in this folder's .venv. uv may download Python."
}

ragi_setup_sync_runtime() {
    if ! command -v uv >/dev/null || ! ragi_setup_can_sync ||
        ! UV_PROJECT_ENVIRONMENT="$PWD/.venv" uv sync --python 3.13 --frozen --extra web ||
        ! ragi_setup_runtime; then
        echo "RAGI needs Python 3.13 with PDF worker support and its locked dependencies. Reopen Start-RAGI.command to retry." >&2
        return 1
    fi
}

ragi_setup_provider() {
    local library="$1" directory settings
    settings="$library/state/reasoning-model.json"
    for directory in "$library" "$library/state"; do
        if [[ -e "$directory" && ! -x "$directory" ]]; then
            echo unreadable
            return
        fi
    done
    if [[ ! -e "$settings" && ! -L "$settings" ]]; then
        echo codex-cli
    elif [[ "$needs_runtime" == true ]]; then
        echo deferred
    elif [[ ! -f "$settings" || -L "$settings" ]]; then
        echo unreadable
    else
        .venv/bin/python -c '
import sys
from pathlib import Path
from super_rag.ragi.reasoning_settings import load_selection

selection = load_selection(Path(sys.argv[1]))
print(selection.provider if selection is not None else "unreadable")
' "$library" 2>/dev/null || echo unreadable
    fi
}

ragi_setup_poppler() {
    local tool
    for tool in pdfinfo pdftotext pdfimages pdfdetach pdftoppm; do
        command -v "$tool" >/dev/null || return 1
    done
}

ragi_setup_model_state() {
    local tags
    if ! tags="$(curl --noproxy '*' -fsS --max-time 2 http://127.0.0.1:11434/api/tags 2>/dev/null)"; then
        echo offline
    elif [[ "$needs_runtime" == true || ! -x .venv/bin/python ]]; then
        echo unchecked
    else
        # Only a valid model inventory can authorise a pull. Never replace a conflicting tag.
        printf '%s' "$tags" | .venv/bin/python -c '
import json, sys
tag, expected = sys.argv[1:]
try:
    models = json.load(sys.stdin)["models"]
    if not isinstance(models, list):
        raise ValueError()
    matches = []
    for entry in models:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            raise ValueError()
        if tag in (entry["name"], entry.get("model")):
            matches.append(entry.get("digest"))
    if not matches:
        print("missing")
    elif len(matches) == 1 and matches[0] in (expected, "sha256:" + expected):
        print("ready")
    else:
        print("mismatch")
except (ValueError, KeyError, TypeError):
    print("invalid")
' "$model" "$digest" || echo invalid
    fi
}

ragi_setup_homebrew() {
    local installer
    command -v brew >/dev/null && return 0
    installer="$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)" || return 1
    [[ -n "$installer" ]] || return 1
    /bin/bash -c "$installer" || return 1
    ragi_setup_paths
    command -v brew >/dev/null
}

ragi_setup_start_ollama() {
    local attempt pid
    OLLAMA_HOST=127.0.0.1:11434 nohup ollama serve </dev/null >/dev/null 2>&1 &
    pid=$!
    for attempt in {1..10}; do
        [[ "$(ragi_setup_model_state)" != offline ]] && return 0
        kill -0 "$pid" 2>/dev/null || break
        sleep 1
    done
    [[ "$(ragi_setup_model_state)" != offline ]]
}

ragi_setup_codex_status() {
    .venv/bin/python -c '
from super_rag.semantic.codex_cli import codex_login_failure
print(codex_login_failure("codex") or "signed_in")
' 2>/dev/null
}

ragi_setup() {
    local model="qwen3-embedding:4b-q8_0"
    local digest="357d756ba8e5a3f26040d5e61c78f889c9f81f75b1d8b087855daa4432a5d9d3"
    local state package provider needs_runtime=false plan=false allow_pull=false
    local autostart="${RAGI_OLLAMA_AUTOSTART:-on}"
    local start_permission="$HOME/Library/Application Support/RAGI/allow-ollama-start"
    local -a packages=()
    # run.sh would otherwise restart a service that the user declined to start here.
    export RAGI_OLLAMA_AUTOSTART=off
    ragi_setup_paths
    echo "Checking what this Mac needs to run RAGI."
    if ! ragi_setup_runtime; then
        needs_runtime=true
        plan=true
        ragi_setup_plan_runtime || return 1
        command -v uv >/dev/null || packages+=(uv)
    fi
    provider="$(ragi_setup_provider "$1")"
    case "$provider" in
        codex-cli) command -v codex >/dev/null || packages+=(codex) ;;
        ollama) echo "Your saved reasoning model uses Ollama on this Mac." ;;
        openai-compatible) echo "Your saved model uses a Chat Completions server. If it needs a key, enter it again in Status & Settings." ;;
        deferred) echo "RAGI will use the saved reasoning settings after Python setup. Reopen the launcher if that writer needs setup." ;;
        *) echo "RAGI could not read the saved reasoning settings. Review the choice in Status & Settings." >&2 ;;
    esac
    command -v ollama >/dev/null || packages+=(ollama)
    ragi_setup_poppler || packages+=(poppler)
    command -v tesseract >/dev/null || packages+=(tesseract)
    if (( ${#packages[@]} )); then
        plan=true
        if ! command -v brew >/dev/null; then
            echo "  Install Homebrew using its official installer. It may request a Mac administrator password and Apple's command-line tools."
        fi
        echo "  Install these tools and their dependencies using Homebrew: ${packages[*]}."
        echo "  Codex supports the everyday writer, Ollama runs local models, and Poppler and Tesseract read new PDFs."
    fi
    state="$(ragi_setup_model_state)"
    if [[ "$state" == offline && "$autostart" == off ]]; then
        state=stopped
    fi
    if [[ "$state" == offline && -d "$start_permission" && ! -L "$start_permission" ]] &&
        command -v ollama >/dev/null; then
        echo "Starting the local Ollama service using your saved permission."
        if ragi_setup_start_ollama; then
            state="$(ragi_setup_model_state)"
        else
            state=start-failed
            echo "Ollama did not start. Run ollama serve in Terminal to see the error." >&2
        fi
    fi
    if [[ "$state" == offline ]]; then
        echo "  Start Ollama locally and remember permission to restart it when you open RAGI."
    fi
    case "$state" in
        offline|unchecked|missing)
            echo "  Download $model (about 4.28 GB) if it is missing."
            plan=true
            allow_pull=true ;;
    esac
    if "$plan" && ragi_setup_confirm "Carry out the setup steps listed above?"; then
        if (( ${#packages[@]} )); then
            if ragi_setup_homebrew; then
                for package in "${packages[@]}"; do
                    if [[ "$package" == codex ]]; then
                        HOMEBREW_NO_INSTALL_CLEANUP=1 brew install --cask codex || echo "Homebrew could not install Codex." >&2
                    else
                        HOMEBREW_NO_INSTALL_CLEANUP=1 brew install "$package" || echo "Homebrew could not install $package." >&2
                    fi
                done
                hash -r
            else
                echo "Homebrew is unavailable. Reopen Start-RAGI.command to retry." >&2
            fi
        fi
        if "$needs_runtime"; then
            ragi_setup_sync_runtime || return 1
            needs_runtime=false
        fi
        if [[ "$state" == offline ]] && command -v ollama >/dev/null; then
            if ragi_setup_start_ollama; then
                (umask 077; mkdir -p "$start_permission") || echo "Could not save permission to restart Ollama." >&2
            else
                echo "Ollama did not start. Run ollama serve in Terminal to see the error." >&2
            fi
        fi
        state="$(ragi_setup_model_state)"
        if "$allow_pull" && [[ "$state" == missing ]] && command -v ollama >/dev/null; then
            OLLAMA_HOST=127.0.0.1:11434 ollama pull "$model" || echo "The model download did not finish. Reopen Start-RAGI.command to retry." >&2
            state="$(ragi_setup_model_state)"
        fi
    fi
    if "$needs_runtime"; then
        echo "RAGI needs its local Python 3.13 installation to open. Reopen Start-RAGI.command to finish setup." >&2
        return 1
    fi
    case "$state" in
        ready) echo "Ollama has the pinned embedding model. RAGI will check runtime compatibility." ;;
        mismatch) echo "The installed $model has a different or missing digest. RAGI requires sha256:$digest. Setup left the installed model in place." >&2 ;;
        invalid) echo "Ollama returned an unreadable model inventory. Check the service before enabling semantic search." >&2 ;;
        *) echo "Semantic search is unavailable until the local Ollama service and pinned embedding model are ready." >&2 ;;
    esac
    if ! ragi_setup_poppler || ! command -v tesseract >/dev/null; then
        echo "PDF import tools are incomplete. You can still open the saved topics." >&2
    fi
    if [[ "$provider" == codex-cli ]] && command -v codex >/dev/null; then
        state="$(ragi_setup_codex_status)" || state=codex_sign_in_unknown
        if [[ "$state" == signed_in ]]; then
            echo "Codex is signed in. RAGI will check whether this CLI version is compatible."
        elif [[ "$state" == codex_sign_in_required ]]; then
            echo "The default writer uses your Codex account. Codex receives your question, any active guidance, titles and all permitted extracted text when it fits."
            echo "For larger Topics, RAGI searches locally by meaning and keywords and sends the selected texts for writing and review."
            echo "Codex also receives any Topic guidance you apply to that question."
            if ragi_setup_confirm "Open Codex sign-in now?"; then
                codex login || echo "Codex sign-in did not finish." >&2
                state="$(ragi_setup_codex_status)" || state=codex_sign_in_unknown
            fi
            if [[ "$state" == codex_sign_in_required ]]; then
                echo "You can sign in later with codex login or choose another provider in Status & Settings." >&2
            fi
        fi
        if [[ "$state" != signed_in && "$state" != codex_sign_in_required ]]; then
            echo "RAGI could not confirm Codex sign-in. Run codex login status in Terminal and recheck sign-in in RAGI." >&2
        fi
    elif [[ "$provider" == codex-cli ]]; then
        echo "Codex CLI is unavailable. Choose another provider in Status & Settings or install the CLI for Codex." >&2
    fi
    echo "Open Status & Settings in RAGI to check provider and PDF tool compatibility."
    return 0
}

# Print the default extractor on stdout; diagnostics go to Terminal.
ragi_pdf_extractor() {
    .venv/bin/python - "$1" <<'PY'
import sys
from pathlib import Path

from super_rag.ingestion.pdf_tool_compatibility import PdfToolCompatibility
from super_rag.ingestion.preparation import DEFAULT_MARKER_POLICY, check_marker_installation

try:
    status = PdfToolCompatibility(Path(sys.argv[1])).check(full=False)
except (OSError, RuntimeError, ValueError) as error:
    print(f"RAGI could not check the PDF tools: {error}", file=sys.stderr)
else:
    if status["state"] == "unavailable":
        print("PDF tools need attention. See Status & Settings → PDF tools.", file=sys.stderr)
        for message in status["messages"]:
            print(message, file=sys.stderr)

extractor = "original"
if DEFAULT_MARKER_POLICY.exists() or DEFAULT_MARKER_POLICY.is_symlink():
    try:
        check_marker_installation()
        extractor = "marker"
    except (KeyError, OSError, TypeError, ValueError) as error:
        print(f"Using the text and scan reader for PDF imports. Marker setup needs attention: {error}.", file=sys.stderr)
print(extractor)
PY
}
