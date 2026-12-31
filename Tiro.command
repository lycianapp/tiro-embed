#!/bin/zsh
set -eu
cd "$(dirname "$0")"
# Open the local development settings. Selecting a model activates it immediately.
open "$PWD/output/Tiro-Dev.html"
