#!/bin/bash
# seq2formula: start the local server and open the dashboard.
# Usage: ./run.sh [py|rust]  (default: rust if built, else py)
cd "$(dirname "$0")" || exit 1
mode="${1:-}"
if [ "$mode" = "py" ] || { [ -z "$mode" ] && [ ! -x target/release/seq2formula-server ]; }; then
  exec python3 app.py
fi
exec target/release/seq2formula-server
