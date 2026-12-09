#!/usr/bin/env bash
# Sets up everything the real parts need on an Apple Silicon Mac (USE_TRIBE / USE_LLM in tribe_loop.py).
#
#   bash setup_mac.sh
#
# What it does (each step is skipped if it is already done, so running it again is safe):
#   1. installs uv (Python and packages; it also runs WhisperX) and ffmpeg (audio) with Homebrew;
#   2. creates a Python 3.12 venv at ~/.venvs/tribe-evo (set VENV=... to put it elsewhere);
#   3. installs requirements-tribe.txt into it;
#   4. registers it as the Jupyter kernel "Python (tribe-evo)" for the notebook.
# Needs Homebrew (https://brew.sh) and git (`xcode-select --install`).
set -euo pipefail

VENV="${VENV:-$HOME/.venvs/tribe-evo}"
HERE="$(cd "$(dirname "$0")" && pwd)"

if ! command -v brew >/dev/null 2>&1; then
    echo "Homebrew is needed first: see https://brew.sh" >&2
    exit 1
fi
if ! command -v git >/dev/null 2>&1; then
    echo "git is needed first: run  xcode-select --install" >&2
    exit 1
fi

echo "1/4  uv and ffmpeg"
command -v uv >/dev/null 2>&1 || brew install uv
command -v ffmpeg >/dev/null 2>&1 || brew install ffmpeg

echo "2/4  Python 3.12 venv at $VENV"
if [ ! -x "$VENV/bin/python" ]; then
    # --seed adds pip to the venv: TRIBE's text pipeline calls pip at run time.
    uv venv --python 3.12 --seed "$VENV"
fi

echo "3/4  packages (torch, TRIBE v2, transformers, ...: a few GB the first time)"
uv pip install --python "$VENV/bin/python" -r "$HERE/requirements-tribe.txt"

echo "4/4  Jupyter kernel"
"$VENV/bin/python" -m ipykernel install --user --name tribe-evo --display-name "Python (tribe-evo)" >/dev/null

cat <<EOF

Done. Next:
  1. On huggingface.co, request access to meta-llama/Llama-3.2-3B (TRIBE v2 uses it), then log in:
         "$VENV/bin/hf" auth login
  2. Start the app from this folder and open http://127.0.0.1:5001
         MallocLargeCache=0 "$VENV/bin/flask" --app app run --port 5001
The first run downloads about 22 GB of models and needs internet (text-to-speech runs on every new text).
EOF
