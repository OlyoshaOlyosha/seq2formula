"""Compare the Rust server against the Python one, endpoint by endpoint.

Starts both servers on free ports, fetches every REST endpoint, runs one
fixed-seed search on each and compares the WebSocket event structure.

Values are compared by *shape* only (keys and JSON types), because the two
engines use different random streams on purpose - a value mismatch is not
a server bug. Usage: `python scripts/server_parity.py` from the project
root (after `cargo build -p server`).
"""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = ROOT / "target" / "debug" / "seq2formula-server.exe"

GET_ENDPOINTS = [
    "/api/puzzles",
    "/api/stats",
    "/api/history",
    "/api/hall",
    "/api/curiosities",
    "/api/curves",
    "/api/curve_curiosities",
    "/api/drawings",
    "/api/settings",
    "/api/status",
]

PAGES = ["/", "/neuro", "/static/app.js", "/static/style.css"]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_up(url: str, timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(url, timeout=1)
            return
        except (urllib.error.URLError, ConnectionError):
            time.sleep(0.2)
    raise RuntimeError(f"{url} did not come up")


def get(url: str):
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


def post(url: str, body: dict):
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


def shape(value):
    """Key sets and JSON types, with values erased."""
    if isinstance(value, dict):
        return {k: shape(v) for k, v in sorted(value.items())}
    if isinstance(value, list):
        # sample every element: lists mix records and scalars
        return [shape(v) for v in value[:50]]
    if value is None:
        return "null"
    return type(value).__name__


def diff(path: str, a, b, out: list[str], depth: int = 0) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append(f"{path}.{k}: only in rust ({b[k]!r})")
            elif k not in b:
                out.append(f"{path}.{k}: only in python ({a[k]!r})")
            else:
                diff(f"{path}.{k}", a[k], b[k], out, depth + 1)
    elif isinstance(a, list) and isinstance(b, list):
        # compare the first element shape only: later entries repeat it
        if a and b:
            diff(f"{path}[0]", a[0], b[0], out, depth + 1)
    elif a != b and "null" not in (a, b):
        out.append(f"{path}: python={a!r} rust={b!r}")


async def collect_ws(ws, limit: int) -> list[dict]:
    await ws.recv()  # the snapshot
    events = []
    while len(events) < limit:
        raw = await asyncio.wait_for(ws.recv(), timeout=120)
        msg = json.loads(raw)
        if msg.get("type") in ("gen", "status", "solved", "finished"):
            events.append(msg)
            if msg.get("type") in ("solved", "finished"):
                break
    return events


async def ws_both(py_url: str, rs_url: str, run: dict, limit: int):
    """Connect both sockets first, then start the runs, so no event is missed."""
    async with websockets.connect(py_url) as pws, websockets.connect(rs_url) as rws:
        post(py_url.replace("ws://", "http://").replace("/ws", "/api/run"), run)
        post(rs_url.replace("ws://", "http://").replace("/ws", "/api/run"), run)
        return await asyncio.gather(collect_ws(pws, limit), collect_ws(rws, limit))


def shallow_shape(value):
    """Top-level keys with their JSON type - nested contents vary with the
    random trajectory and are covered by the engine parity tests."""
    if isinstance(value, dict):
        return {k: type(v).__name__ for k, v in sorted(value.items())}
    return type(value).__name__


def main() -> int:
    failures: list[str] = []
    py_port, rs_port = free_port(), free_port()
    py = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--port", str(py_port),
         "--host", "127.0.0.1", "--log-level", "warning"],
        cwd=ROOT,
    )
    rs = subprocess.Popen([str(RUST_BIN), "--no-browser", "--port", str(rs_port)],
                          cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    py_url, rs_url = f"http://127.0.0.1:{py_port}", f"http://127.0.0.1:{rs_port}"
    try:
        wait_up(py_url + "/api/status")
        wait_up(rs_url + "/api/status")
        for ep in GET_ENDPOINTS:
            ps, pj = get(py_url + ep)
            rss, rj = get(rs_url + ep)
            out: list[str] = []
            if ps != rss:
                out.append(f"status python={ps} rust={rss}")
            diff(ep, shape(pj), shape(rj), out)
            print(f"{'FAIL' if out else 'ok  '} {ep} ({len(out)} diff)")
            for line in out[:8]:
                print("     ", line)
            failures += out
        for page in PAGES:
            ps = urllib.request.urlopen(py_url + page).status
            rss = urllib.request.urlopen(rs_url + page).status
            if ps != rss:
                failures.append(f"{page}: python={ps} rust={rss}")
            print(f"{'FAIL' if ps != rss else 'ok  '} {page} ({ps}/{rss})")
        run = {"terms": [1, 2, 4, 8, 16], "seed": 1, "speed": 240,
               "population": 50, "max_generations": 10}
        pe, re = asyncio.run(ws_both(f"ws://127.0.0.1:{py_port}/ws",
                                     f"ws://127.0.0.1:{rs_port}/ws", run, 6))
        out = []
        ptypes = [e.get("type") for e in pe]
        rtypes = [e.get("type") for e in re]
        if not ptypes or not rtypes or (
            ptypes[0] != rtypes[0] and {ptypes[0], rtypes[0]} != {"gen", "status"}
        ):
            out.append(f"first event python={ptypes} rust={rtypes}")
        elif ptypes[-1] != rtypes[-1] and {ptypes[-1], rtypes[-1]} != {"solved", "finished"}:
            out.append(f"last event python={ptypes} rust={rtypes}")
        for tag in ("gen", "solved", "finished"):
            p = next((e for e in pe if e.get("type") == tag), None)
            r = next((e for e in re if e.get("type") == tag), None)
            if (p is None) != (r is None):
                continue  # which terminal event fires depends on the trajectory
            if p is not None and r is not None:
                diff(f"ws.{tag}", shallow_shape(p), shallow_shape(r), out)
        print(f"{'FAIL' if out else 'ok  '} /ws events ({len(out)} diff)")
        for line in out[:8]:
            print("     ", line)
        failures += out
        ps, pj = post(py_url + "/api/run", run)
        rss, rj = post(rs_url + "/api/run", run)
        out = []
        if ps != rss:
            out.append(f"run status python={ps} rust={rss}")
        diff("run", shape(pj), shape(rj), out)
        print(f"{'FAIL' if out else 'ok  '} POST /api/run ({len(out)} diff)")
        for line in out[:8]:
            print("     ", line)
        failures += out
        # storage round-trip: Rust writes, Python reads and deletes, Rust sees it gone
        name = "parity-roundtrip"
        drawing = {"name": name, "strokes": [[[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]]}
        out = []
        code, _ = post(rs_url + "/api/drawings", drawing)
        if code != 200:
            out.append(f"rust save drawing status={code}")
        _, pj = get(py_url + "/api/drawings")
        found = next((d for d in pj.get("drawings", []) if d.get("name") == name), None)
        if found is None:
            out.append("python does not see the drawing Rust saved")
        else:
            req = urllib.request.Request(
                f"{py_url}/api/drawings/{found['id']}", method="DELETE")
            urllib.request.urlopen(req, timeout=10)
            _, rj = get(rs_url + "/api/drawings")
            if any(d.get("name") == name for d in rj.get("drawings", [])):
                out.append("rust still sees the drawing Python deleted")
        print(f"{'FAIL' if out else 'ok  '} storage round-trip ({len(out)} diff)")
        for line in out[:8]:
            print("     ", line)
        failures += out
    finally:
        py.terminate()
        rs.terminate()
        for proc in (py, rs):
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
    print(f"\n{len(failures)} difference(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
