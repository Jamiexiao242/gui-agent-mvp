# OmniParser on macOS

This project now supports the official OmniParser repo in two ways:

1. `omniparser_local`
2. `omniparser` over the official FastAPI server

## Official repo facts

- Repo: `microsoft/OmniParser`
- Direct local entry: `util/omniparser.py`
- Official server entry: `omnitool/omniparserserver/omniparserserver.py`
- Official server route: `POST /parse/`
- Official request shape: `{"base64_image": "..."}`
- Official response shape: `{"som_image_base64": "...", "parsed_content_list": [...]}`

## macOS deployment notes

Based on the official repo and dependency list:

- `uiautomation` is Windows-only and not usable on macOS.
- `opencv-python` and `opencv-python-headless` are both listed upstream; avoid keeping conflicting wheel sets in the same env.
- `paddlepaddle` on Apple Silicon can be fragile; CPU-only is the safer baseline.
- PyTorch on Apple Silicon should be installed first so MPS can be used when available.

## Suggested setup

```bash
cd /Users/pro/gui-agent-mvp
python3 -m venv .venv
source .venv/bin/activate

cd vendor
git clone https://github.com/microsoft/OmniParser.git

pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r OmniParser/requirements.txt
```

If `uiautomation` fails on macOS, remove it from the install set and continue.

Download the official weights:

```bash
cd /Users/pro/gui-agent-mvp/vendor/OmniParser
for f in icon_detect/{train_args.yaml,model.pt,model.yaml} icon_caption/{config.json,generation_config.json,model.safetensors}; do
  huggingface-cli download microsoft/OmniParser-v2.0 "$f" --local-dir weights
done
mv weights/icon_caption weights/icon_caption_florence
```

## Start the official server

```bash
cd /Users/pro/gui-agent-mvp
bash scripts/start_omniparser_server.sh
```

Then point the GUI agent at it:

```bash
export GUI_AGENT_PERCEPTION_BACKEND="omniparser"
export GUI_AGENT_OMNIPARSER_ENDPOINT="http://127.0.0.1:8000/parse/"
```

## Direct local import mode

If you want to avoid the extra server process:

```bash
export GUI_AGENT_PERCEPTION_BACKEND="omniparser_local"
export GUI_AGENT_OMNIPARSER_REPO_PATH="/Users/pro/gui-agent-mvp/vendor/OmniParser"
export GUI_AGENT_OMNIPARSER_WEIGHTS_ROOT="/Users/pro/gui-agent-mvp/vendor/OmniParser/weights"
export GUI_AGENT_OMNIPARSER_DEVICE="cpu"
```

This uses the official `util/omniparser.py` class directly inside the runtime.

## Open-app path in this repo

For tasks like `Open Chrome` or `Open Perplexity`:

- OmniParser labels and OCR are normalized into this repo's `UIElement` schema.
- The planner gets explicit `open_app_target` hints.
- The scripted planner will click a visible icon first.
- If no app icon is confidently visible, the fallback path is Spotlight with `cmd+space`.
- The recommended launcher for this repo is now `python main.py`, not a CLI with args.
