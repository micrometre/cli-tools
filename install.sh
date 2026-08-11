#!/usr/bin/env bash
# install.sh — install cli-agent to ~/.local/bin/
#
# Usage:
#   bash install.sh           install (default name: cli-agent)
#   bash install.sh --name ai install as a custom name
#   bash install.sh --uninstall

set -euo pipefail

# ─── Config ────────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE="${SCRIPT_DIR}/cli.sh"
INSTALL_DIR="${HOME}/.local/bin"
CMD_NAME="cli-agent"

# ─── Colour helpers ────────────────────────────────────────────────────────────
GRN='\033[0;32m'
YLW='\033[1;33m'
RED='\033[0;31m'
CYN='\033[0;36m'
BLD='\033[1m'
RST='\033[0m'

# ─── Argument parsing ──────────────────────────────────────────────────────────
UNINSTALL=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --name)
            shift
            CMD_NAME="${1:?--name requires a value}"
            ;;
        --uninstall)
            UNINSTALL=true
            ;;
        -h|--help)
            echo "Usage: bash install.sh [--name <cmd>] [--uninstall]"
            echo ""
            echo "  --name <cmd>   install as a custom command name (default: cli-agent)"
            echo "  --uninstall    remove the installed command"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${RST}" >&2
            exit 1
            ;;
    esac
    shift
done

DEST="${INSTALL_DIR}/${CMD_NAME}"

# ─── Uninstall ─────────────────────────────────────────────────────────────────
if [[ "$UNINSTALL" == true ]]; then
    if [[ -f "$DEST" ]]; then
        rm "$DEST"
        echo -e "${GRN}✅ Removed ${DEST}${RST}"
    else
        echo -e "${YLW}⚠️   ${DEST} not found — nothing to remove.${RST}"
    fi
    exit 0
fi

# ─── Preflight checks ──────────────────────────────────────────────────────────
if [[ ! -f "$SOURCE" ]]; then
    echo -e "${RED}❌  cli.sh not found at: ${SOURCE}${RST}" >&2
    echo    "    Run this script from inside the cli-tools repo directory." >&2
    exit 1
fi

if ! command -v llama-cli &>/dev/null; then
    echo -e "${YLW}⚠️   llama-cli not found in PATH.${RST}"
    echo    "    Install llama.cpp first: https://github.com/ggerganov/llama.cpp"
    echo    "    Or run: bash scripts/install-llama-global.sh"
    echo    "    (continuing install anyway)"
    echo ""
fi

# ─── Create ~/.local/bin if it doesn't exist ───────────────────────────────────
if [[ ! -d "$INSTALL_DIR" ]]; then
    mkdir -p "$INSTALL_DIR"
    echo -e "${CYN}📁 Created ${INSTALL_DIR}${RST}"
fi

# ─── Install ───────────────────────────────────────────────────────────────────
cp "$SOURCE" "$DEST"
chmod +x "$DEST"

echo -e "${GRN}${BLD}✅ Installed: ${DEST}${RST}"

# ─── PATH check ────────────────────────────────────────────────────────────────
if [[ ":${PATH}:" != *":${INSTALL_DIR}:"* ]]; then
    echo ""
    echo -e "${YLW}⚠️   ${INSTALL_DIR} is not in your PATH.${RST}"
    echo    "    Add this line to your ~/.bashrc (or ~/.zshrc):"
    echo ""
    echo -e "    ${BLD}export PATH=\"\$HOME/.local/bin:\$PATH\"${RST}"
    echo ""
    echo    "    Then reload your shell:"
    echo -e "    ${BLD}source ~/.bashrc${RST}"
else
    echo ""
    echo -e "    You can now run: ${BLD}${CMD_NAME} --chat \"hello\"${RST}"
fi
