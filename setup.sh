#!/usr/bin/env bash
# =============================================================================
# CLI Agent — Setup Script
# Configures the full OpenVINO-accelerated backend for cli-agent.
#
# Steps performed:
#   1. Install the OpenVINO llama-server binary (via install-llama-global.sh)
#   2. Create a Python 3.12 virtual environment
#   3. Rebuild llama-cpp-python from source with GGML_OPENVINO=ON
#   4. Install remaining Python dependencies
#   5. Install cli-agent globally with pipx
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── colours ──────────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; NC='\033[0m'
info()    { echo -e "${CYAN}ℹ  $*${NC}"; }
success() { echo -e "${GREEN}✅ $*${NC}"; }
warn()    { echo -e "${YELLOW}⚠️  $*${NC}"; }
error()   { echo -e "${RED}❌ $*${NC}"; exit 1; }
banner()  { echo -e "\n${BOLD}${CYAN}══ $* ══${NC}\n"; }

# =============================================================================
# 1. OpenVINO llama-server binary
# =============================================================================
banner "Step 1 — OpenVINO llama-server binary"

INSTALL_SCRIPT="${SCRIPT_DIR}/scripts/install-llama-global.sh"

if command -v llama-server &>/dev/null; then
    # Verify it actually has OpenVINO device support
    if llama-server --list-devices 2>&1 | grep -qi "openvino"; then
        success "llama-server already installed with OpenVINO support"
        llama-server --list-devices 2>&1 | grep -i "openvino" | sed 's/^/   /'
    else
        warn "llama-server found but OpenVINO device not detected — reinstalling"
        bash "${INSTALL_SCRIPT}"
    fi
else
    info "llama-server not found — running installer"
    if [[ ! -f "${INSTALL_SCRIPT}" ]]; then
        error "Installer not found at ${INSTALL_SCRIPT}"
    fi
    bash "${INSTALL_SCRIPT}"
fi

# Confirm
llama-server --list-devices 2>&1 | grep -qi "openvino" \
    || error "llama-server does not expose an OpenVINO device after installation"
success "llama-server OpenVINO binary confirmed"

# =============================================================================
# 2. Python virtual environment
# =============================================================================
banner "Step 2 — Python 3.12 virtual environment"

VENV_DIR="${SCRIPT_DIR}/.venv"

if [[ -d "${VENV_DIR}" ]]; then
    success "Virtual environment already exists at .venv/"
else
    info "Creating virtual environment with python3.12..."
    python3.12 -m venv "${VENV_DIR}"
    success "Virtual environment created"
fi

PIP="${VENV_DIR}/bin/pip"
PYTHON="${VENV_DIR}/bin/python3"

info "Upgrading pip and setuptools..."
"${PIP}" install --upgrade pip setuptools --quiet
success "pip and setuptools up to date"

# =============================================================================
# 3. Rebuild llama-cpp-python with OpenVINO support
# =============================================================================
banner "Step 3 — llama-cpp-python (OpenVINO build)"

# Resolve paths
OPENVINO_CMAKE_DIR="/usr/lib/cmake/openvino2026.2.1"
TBB_CMAKE_DIR="/opt/intel/openvino_2026.2.1/runtime/3rdparty/tbb/lib/cmake/TBB"

[[ -f "${OPENVINO_CMAKE_DIR}/OpenVINOConfig.cmake" ]] \
    || error "OpenVINO CMake config not found at ${OPENVINO_CMAKE_DIR}"

[[ -f "${TBB_CMAKE_DIR}/TBBConfig.cmake" ]] \
    || error "TBB CMake config not found at ${TBB_CMAKE_DIR}"

# Check whether the installed wheel already has OpenVINO linked in
LIBLLAMA_PATH=$(find "${VENV_DIR}" -name "libllama.so" 2>/dev/null | head -1)
NEEDS_BUILD=true

if [[ -n "${LIBLLAMA_PATH}" ]]; then
    if ldd "${LIBLLAMA_PATH}" 2>/dev/null | grep -qi "libggml-openvino"; then
        success "llama-cpp-python already built with OpenVINO — skipping rebuild"
        NEEDS_BUILD=false
    else
        warn "Existing llama-cpp-python wheel lacks OpenVINO — rebuilding from source"
    fi
else
    info "llama-cpp-python not installed yet — building from source"
fi

if [[ "${NEEDS_BUILD}" == true ]]; then
    # Determine version to build (match whatever is already installed or use latest)
    LCPP_VERSION=$(
        "${PIP}" show llama-cpp-python 2>/dev/null | awk '/^Version:/{print $2}'
    )
    if [[ -z "${LCPP_VERSION}" ]]; then
        LCPP_VERSION="0.3.34"
        info "No existing version found — will build llama-cpp-python ${LCPP_VERSION}"
    else
        info "Rebuilding llama-cpp-python ${LCPP_VERSION} with OpenVINO support"
    fi

    # Download source tarball (cache-friendly)
    SRC_CACHE="${SCRIPT_DIR}/.llama_cpp_src"
    mkdir -p "${SRC_CACHE}"
    SRC_TAR="${SRC_CACHE}/llama_cpp_python-${LCPP_VERSION}.tar.gz"

    if [[ ! -f "${SRC_TAR}" ]]; then
        info "Downloading source tarball..."
        "${PIP}" download \
            --no-deps \
            --no-binary :all: \
            -d "${SRC_CACHE}" \
            "llama-cpp-python==${LCPP_VERSION}" \
            --quiet
    else
        info "Using cached source tarball"
    fi

    info "Compiling llama-cpp-python with GGML_OPENVINO=ON (this takes a few minutes)..."
    CMAKE_ARGS="-DGGML_OPENVINO=ON \
      -DOpenVINO_DIR=${OPENVINO_CMAKE_DIR} \
      -DTBB_DIR=${TBB_CMAKE_DIR} \
      -DCMAKE_PREFIX_PATH=/usr/local:/opt/intel/openvino_2026.2.1/runtime/3rdparty/tbb" \
    FORCE_CMAKE=1 \
    "${PIP}" install \
        --no-binary llama-cpp-python \
        --force-reinstall \
        "${SRC_TAR}"

    # Verify
    LIBLLAMA_PATH=$(find "${VENV_DIR}" -name "libllama.so" 2>/dev/null | head -1)
    if ldd "${LIBLLAMA_PATH}" 2>/dev/null | grep -qi "libggml-openvino"; then
        success "llama-cpp-python rebuilt successfully with OpenVINO"
    else
        warn "libggml-openvino not found in ldd output — the Python bindings may not use OpenVINO"
        warn "The CLI uses llama-server directly, so this is non-critical"
    fi
fi

# =============================================================================
# 4. Remaining Python dependencies
# =============================================================================
banner "Step 4 — Python dependencies"

info "Installing huggingface-hub..."
"${PIP}" install "huggingface-hub>=0.20.0" --quiet
success "huggingface-hub installed"

# =============================================================================
# 5. Install cli-agent globally with pipx
# =============================================================================
banner "Step 5 — Global installation (pipx)"

if ! command -v pipx &>/dev/null; then
    warn "pipx not found — installing via pip"
    pip install --user pipx --quiet
    export PATH="${HOME}/.local/bin:${PATH}"
fi

info "Installing cli-agent globally with pipx..."
# Inject huggingface-hub since pipx creates an isolated env
pipx install "${SCRIPT_DIR}" --force \
    && pipx inject cli-agent huggingface-hub --quiet \
    || warn "pipx install failed — you can still run: .venv/bin/python -m cli_agent.cli"

# Verify
if command -v cli-agent &>/dev/null; then
    success "cli-agent installed globally: $(which cli-agent)"
else
    warn "cli-agent not on PATH — add \$(pipx ensurepath) output to your shell profile"
    pipx ensurepath 2>/dev/null || true
fi

# =============================================================================
# Summary
# =============================================================================
echo ""
echo -e "${BOLD}${GREEN}🎉 Setup complete!${NC}"
echo ""
echo -e "  ${BOLD}Run interactively:${NC}"
echo "    cli-agent"
echo ""
echo -e "  ${BOLD}Summarise a file:${NC}"
echo "    cli-agent --summarise README.md"
echo ""
echo -e "  ${BOLD}Override OpenVINO device:${NC}"
echo "    GGML_OPENVINO_DEVICE=CPU cli-agent    # CPU"
echo "    GGML_OPENVINO_DEVICE=GPU cli-agent    # Intel iGPU (default)"
echo "    GGML_OPENVINO_DEVICE=NPU cli-agent    # Intel NPU"
echo ""
echo -e "  ${BOLD}Verify GPU device:${NC}"
echo "    llama-server --list-devices"
echo ""