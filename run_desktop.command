#!/bin/zsh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"

cd "$ROOT"

if [ ! -d ".venv" ]; then
  echo "Missing .venv. Create it first:"
  echo "  python3 -m venv .venv"
  echo "  source .venv/bin/activate"
  echo "  pip install -r requirements.txt"
  read -r "?Press Enter to close..."
  exit 1
fi

if ! command -v npm >/dev/null 2>&1; then
  echo "npm is required to run the Electron desktop shell."
  read -r "?Press Enter to close..."
  exit 1
fi

cd "$ROOT/electron"

if [ ! -d "node_modules" ]; then
  echo "Installing Electron dependencies..."
  npm install
fi

npm start
