#!/bin/zsh
set -eu
cd "$(dirname "$0")"
# Opens only the local development settings. Activation always needs confirmation.
open "$PWD/output/Tiro-Dev.html"
