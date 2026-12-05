#!/usr/bin/env bash
# setup.sh — Bootstrap the mri_suite development environment
#
# Usage:
#   ./setup.sh              # install core + dev extras
#   ./setup.sh --accel      # also install numba + joblib (faster NODDI)
#   ./setup.sh --notebook   # also install JupyterLab
#   ./setup.sh --help
#
# What this script does:
#   1. Installs uv if not present
#   2. Creates .venv/ (Python 3.12) and installs the exact versions in uv.lock
#   3. Installs the pre-commit git hooks
#   4. Registers a Jupyter kernel named "mri_suite"
#   5. Prints activation instructions

set -euo pipefail

# ── Colours ───────────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; RESET='\033[0m'

info()    { echo -e "${CYAN}[info]${RESET}  $*"; }
success() { echo -e "${GREEN}[ok]${RESET}    $*"; }
warn()    { echo -e "${YELLOW}[warn]${RESET}  $*"; }
error()   { echo -e "${RED}[error]${RESET} $*" >&2; exit 1; }
step()    { echo -e "\n${BOLD}──── $* ────${RESET}"; }

# ── Args ──────────────────────────────────────────────────────────────────────
EXTRAS="dev"
for arg in "$@"; do
    case "$arg" in
        --accel)    EXTRAS="${EXTRAS},accel" ;;
        --notebook) EXTRAS="${EXTRAS},notebook" ;;
        --help|-h)
            echo "Usage: ./setup.sh [--accel] [--notebook]"
            echo "  --accel     Numba + joblib (faster NODDI / parallel loops)"
            echo "  --notebook  JupyterLab"
            exit 0 ;;
        *) warn "Unknown argument: $arg (ignored)" ;;
    esac
done

# ── Resolve project root ───────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
info "Project root: $SCRIPT_DIR"

# ── 1. Check for uv ───────────────────────────────────────────────────────────
step "Checking for uv"
if ! command -v uv &>/dev/null; then
    warn "uv not found — installing via official installer …"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
UV_VERSION=$(uv --version 2>&1)
success "uv found: $UV_VERSION"

# ── 2–3. Create .venv and install exactly what uv.lock pins ─────────────────
step "Syncing environment from uv.lock (extras: ${EXTRAS})"
EXTRA_FLAGS=()
IFS=',' read -ra _extras <<< "$EXTRAS"
for e in "${_extras[@]}"; do EXTRA_FLAGS+=(--extra "$e"); done
# --locked: fail instead of silently re-resolving if pyproject and uv.lock disagree
uv sync --locked --python 3.12 "${EXTRA_FLAGS[@]}"
success "Environment ready ($(.venv/bin/python -c 'import mri_suite; print("mri_suite", mri_suite.__version__)'))"

# ── 3b. Git hooks ─────────────────────────────────────────────────────────────
if [[ -d .git ]]; then
    .venv/bin/pre-commit install >/dev/null && success "pre-commit hooks installed"
fi

# ── 4. Register Jupyter kernel ────────────────────────────────────────────────
step "Registering Jupyter kernel"
.venv/bin/python -m ipykernel install \
    --user \
    --name mri_suite \
    --display-name "Python (mri_suite)"
success "Kernel 'mri_suite' registered"

# ── 5. Done ───────────────────────────────────────────────────────────────────
echo ""
echo -e "${BOLD}${GREEN}✓ Setup complete!${RESET}"
echo ""
echo -e "  Activate the environment:"
echo -e "    ${CYAN}source .venv/bin/activate${RESET}"
echo ""
echo -e "  Launch JupyterLab:"
echo -e "    ${CYAN}.venv/bin/jupyter lab${RESET}"
echo ""
echo -e "  Run tests:"
echo -e "    ${CYAN}.venv/bin/pytest${RESET}"
