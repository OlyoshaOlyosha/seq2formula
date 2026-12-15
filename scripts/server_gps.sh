#!/usr/bin/env bash
# Measure the server's generation throughput end to end: run a unique custom
# sequence at max speed for a fixed time, stop it, and read the generations
# and time the server itself recorded for the run.
# Usage: scripts/server_gps.sh [port] [seconds]
set -u
port="${1:-8070}"
secs="${2:-10}"
root="$(cd "$(dirname "$0")/.." && pwd)"
"$root/target/release/seq2formula-server.exe" --no-browser --port "$port" > /dev/null 2>&1 &
pid=$!
sleep 3
curl -s -X POST "http://127.0.0.1:$port/api/speed" -H "Content-Type: application/json" -d '{"gps": 1000000}' > /dev/null
# A unique sequence per call, so the run is always stored as a near miss.
uniq="$(date +%s%N | cut -c1-6)"
curl -s -X POST "http://127.0.0.1:$port/api/run" -H "Content-Type: application/json" \
  -d "{\"terms\":[1,4,9,16.$uniq,25.$uniq,36.5,49.5,64.5,81.5,100.5],\"seed\":5}" > /dev/null
sleep "$secs"
curl -s -X POST "http://127.0.0.1:$port/api/control" -H "Content-Type: application/json" -d '{"action":"stop"}' > /dev/null
sleep 2
entry=$(curl -s "http://127.0.0.1:$port/api/history" | head -c 600)
gens=$(echo "$entry" | grep -o '"generations":[0-9]*' | head -1 | cut -d: -f2)
kill "$pid" 2>/dev/null
echo "server gps: ${gens:-0} generations in ${secs}s wall (~$(( ${gens:-0} / secs )) gens/s)"
