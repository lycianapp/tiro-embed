#!/bin/zsh
set -eu
cd "$(dirname "$0")"
electron=../app/desktop/node_modules/electron/dist/Electron.app/Contents/MacOS/Electron
if [[ -x "$electron" && -x ../app/backend/.venv/bin/python ]]; then
  exec "$electron" "$PWD/presentation/desktop.cjs"
fi
open "$PWD/output/Tiro-Embed.html"
