#!/bin/zsh
set -eu
cd "$(dirname "$0")"
exec ../app/backend/.venv/bin/python -B presentation.py serve
