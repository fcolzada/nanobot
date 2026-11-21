#!/usr/bin/env bash
set -euo pipefail

# Build nanobot from source on Linux.
# Creates a virtual environment, installs the package in editable mode,
# and verifies the installation.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if ! command -v python3 >/dev/null 2>&1; then
  echo "error: python3 is required but was not found" >&2
  exit 1
fi

VENV_DIR=".venv"

echo "Creating virtual environment in $VENV_DIR..."
python3 -m venv "$VENV_DIR"

# shellcheck disable=SC1090
source "$VENV_DIR/bin/activate"

echo "Installing nanobot in editable mode..."
python -m pip install -e .

echo "Verifying installation..."
python -m nanobot --version

echo "Build complete. Activate the venv with:"
echo "  source $VENV_DIR/bin/activate"
