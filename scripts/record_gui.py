"""One-button match recorder: python3 scripts/record_gui.py, then open http://127.0.0.1:8800

Start runs `vision/state_extractor.py live data/dataset_store/human_matches/phone_match_NN 600` (the next free NN).
It stops by itself ~5 s after the match ends; Stop ends it early and keeps what was recorded.
"""
import html, os, signal, subprocess, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STORE = ROOT / "data/dataset_store/human_matches"
run = {"proc": None, "dir": None, "t0": 0.0, "log": None}


def lines(p):
    return sum(1 for _ in open(p)) if p.exists() else 0


def start():
    n = 1
    while (STORE / f"phone_match_{n:02d}").exists():
        n += 1
    d = STORE / f"phone_match_{n:02d}"
    log = open(STORE / f"phone_match_{n:02d}.log", "w")
    env = {**os.environ, "PYTHONPATH": ""}
    run.update(proc=subprocess.Popen([sys.executable, "vision/state_extractor.py", "live", str(d), "600"], cwd=ROOT,
                                     stdout=log, stderr=subprocess.STDOUT, env=env), dir=d, t0=time.time(), log=log.name)


def page():
    p, d = run["proc"], run["dir"]
    busy = p is not None and p.poll() is None
    if d is None:
        info = "No recording yet."
    else:
        states, taps = lines(d / "states.jsonl"), lines(d / "taps.jsonl")
        info = f"<b>{d.name}</b>: {'RECORDING' if busy else 'finished'}, {time.time() - run['t0']:.0f} s, states {states}, taps {taps}"
        if not busy:
            out = Path(run["log"]).read_text().strip().splitlines()[-4:]
            ok = taps > 0 and states > 0
            info += f"<p style='color:{'green' if ok else 'red'}'>{'Saved, taps logged.' if ok else 'Check this one: no taps or no states.'}</p>"
            info += "<pre>" + html.escape("\n".join(out)) + "</pre>"
    btn = "<button name=a value=stop>Stop</button>" if busy else "<button name=a value=start>Start recording</button>"
    return (f"<!doctype html><meta name=viewport content='width=device-width'>"
            f"{'<meta http-equiv=refresh content=2>' if busy else ''}<title>Recorder</title>"
            f"<body style='font:18px sans-serif;margin:2em'><h3>Match recorder</h3><p>{info}</p>"
            f"<form method=post>{btn}</form><p style='color:#666'>Laptop on the charger. Training Camp only.</p>")


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("Host") not in {"127.0.0.1:8800", "localhost:8800"}:
            return self.send_error(403)
        b =page().encode()
        self.send_response(200), self.send_header("Content-Type", "text/html; charset=utf-8"), self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        # Only this page may press the buttons: other sites (or DNS rebinding) must not start a phone recording
        ok = {"127.0.0.1:8800", "localhost:8800"}
        if self.headers.get("Host") not in ok or self.headers.get("Origin", "").removeprefix("http://") not in ok:
            return self.send_error(403)
        a =self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
        busy = run["proc"] is not None and run["proc"].poll() is None
        if a == "a=start" and not busy:
            start()
        elif a == "a=stop" and busy:
            run["proc"].send_signal(signal.SIGINT)
            run["proc"].wait(30)
        self.send_response(303), self.send_header("Location", "/"), self.end_headers()

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    print("open http://127.0.0.1:8800")
    ThreadingHTTPServer(("127.0.0.1", 8800), H).serve_forever()
