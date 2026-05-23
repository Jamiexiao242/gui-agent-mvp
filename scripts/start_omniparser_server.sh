#!/usr/bin/env bash
set -euo pipefail

REPO_PATH="${GUI_AGENT_OMNIPARSER_REPO_PATH:-/Users/pro/gui-agent-mvp/vendor/OmniParser}"
WEIGHTS_ROOT="${GUI_AGENT_OMNIPARSER_WEIGHTS_ROOT:-$REPO_PATH/weights}"
HOST="${GUI_AGENT_OMNIPARSER_HOST:-127.0.0.1}"
PORT="${GUI_AGENT_OMNIPARSER_PORT:-8000}"
DEVICE="${GUI_AGENT_OMNIPARSER_DEVICE:-cpu}"
BOX_THRESHOLD="${GUI_AGENT_OMNIPARSER_BOX_THRESHOLD:-0.05}"

cd "$REPO_PATH/omnitool/omniparserserver"

python -m omniparserserver \
  --som_model_path "$WEIGHTS_ROOT/icon_detect/model.pt" \
  --caption_model_name florence2 \
  --caption_model_path "$WEIGHTS_ROOT/icon_caption_florence" \
  --device "$DEVICE" \
  --BOX_TRESHOLD "$BOX_THRESHOLD" \
  --host "$HOST" \
  --port "$PORT"
