# GUI Agent MVP

A macOS-first GUI agent that lets language models operate normal desktop apps when there is no official API or CLI.

The system uses an OmniParser-style perception model to detect clickable screen targets, draw numbered bounding boxes, and normalize the UI into structured elements. A multimodal planning model reads the screenshot and structured snapshot, reasons about the user's goal, and calls local tools for mouse clicks, keyboard input, scrolling, app launch, and macOS Accessibility focus control.

## Why

Many useful apps only expose a graphical interface. This project explores how to combine text LLMs, multimodal LLMs, UI parsing, and OS automation so an agent can complete real computer tasks by simulating human keyboard and mouse behavior.

Example tasks:

- Open Chrome and navigate to a website
- Compose a Gmail draft with recipient, subject, and body
- Search YouTube and interact with results
- Control apps such as Spotify through the visible UI

## Architecture

```text
User task
  -> Thinking model
  -> Screen perception with numbered UI boxes
  -> Planner / action model
  -> macOS executor
  -> Completion check and final response
```

Core pieces:

- **Screen perception**: OmniParser-style detection, OCR, numbered bounding boxes, synthetic input-field hints, and screenshot artifacts.
- **Thinking model**: generates task-level content such as email subject/body before the agent starts typing into UI fields.
- **Planner / action model**: chooses the next action from the current screen, structured UI elements, working memory, and task draft.
- **macOS executor**: launches apps, captures screenshots, clicks, types, scrolls, handles hotkeys, exits fullscreen, and uses Accessibility APIs to focus text inputs.
- **Working memory**: tracks current app/site, navigation state, compose state, drafted content, and recently completed setup to avoid repeating steps.
- **Electron desktop shell**: floating status panel with live run state, action trace, screenshots, and final user-facing replies.

## Features

- OpenAI-compatible model adapter with screenshot input support
- Local OmniParser integration or HTTP OmniParser server integration
- Numbered visual grounding for clickable targets
- macOS app launch via `open -a`
- Keyboard, mouse, scroll, and hotkey execution
- Accessibility fallback for text-field focus
- Gmail/Mail compose skill with recipient, subject, and body state tracking
- High-risk action confirmation for send/submit/delete style actions
- JSONL run logs and screenshot artifacts for debugging
- Unit tests for planner normalization, targeting, runtime memory, perception normalization, and executor behavior

## Quick Start

```bash
cd /Users/pro/gui-agent-mvp
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install Electron dependencies:

```bash
cd electron
npm install
```

Set your model key:

```bash
export OPENAI_API_KEY="your-key"
```

Run the desktop app:

```bash
cd /Users/pro/gui-agent-mvp/electron
npm start
```

Or double-click:

```text
/Users/pro/gui-agent-mvp/run_desktop.command
```

## Configuration

Defaults live in [`app_config.json`](app_config.json).

Useful environment variables:

```bash
export OPENAI_API_KEY="your-key"
export GUI_AGENT_MODEL="gpt-5.4-mini"
export GUI_AGENT_VISION_MODEL="gpt-5.4-nano"
export GUI_AGENT_PERCEPTION_BACKEND="omniparser_local"
```

For local OmniParser, place the external repo and weights at:

```text
vendor/OmniParser
vendor/OmniParser/weights
```

`vendor/` and model weights are intentionally ignored by git.

## Testing

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q
```

## Current Limits

- Multi-monitor coordinate mapping is still a known risk, especially with mixed Retina and external displays.
- Minimalist text fields can be hard for pure vision models; the executor uses Accessibility fallback where possible.
- Browser and app UIs change often, so run logs and screenshots are part of the debugging workflow.

## License Boundary

This repo treats OmniParser and model weights as external local dependencies. If you integrate third-party perception components or model weights into a product, review their licenses separately.
