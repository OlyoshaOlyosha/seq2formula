#!/bin/bash
# seq2formula: start the local server and open the dashboard.
# Usage: ./run.sh [--no-browser] [--port N]
cd "$(dirname "$0")" || exit 1
[ -x target/release/seq2formula-server ] || cargo build --release -p server || exit 1
exec target/release/seq2formula-server "$@"
