"""Restart the vision, policy, executor, and dashboard processes."""

from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys
import threading
import time

from contracts.validators import StateContract


class ProcessWatchdog:
    """Keep the four runtime processes up and reuse the last valid state frame."""

    STATE_EXTRACTOR = "state_extractor"
    POLICY_SERVER = "policy_server"
    ADB_EXECUTOR = "adb_executor"
    DASHBOARD = "dashboard"
    NAMES = (STATE_EXTRACTOR, POLICY_SERVER, ADB_EXECUTOR, DASHBOARD)

    # Crash detection stays well under the 2 second restart bound.
    poll_s = 0.05
    frame_timeout_s = 0.150

    def __init__(self, commands=None, contract: StateContract | None = None) -> None:
        self.contract = contract if contract is not None else StateContract()
        raw = self.default_commands() if commands is None else commands
        if set(raw) != set(self.NAMES):
            raise ValueError(f"commands must name {self.NAMES}")
        self.commands = {name: list(raw[name]) for name in self.NAMES}
        self._env = os.environ.copy()
        self._env["PYTHONUNBUFFERED"] = "1"
        self._procs: dict[str, subprocess.Popen] = {}
        self._bufs: dict[int, bytearray] = {}
        self._last_valid: dict | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    @classmethod
    def default_commands(cls) -> dict[str, list[str]]:
        exe = sys.executable
        return {
            cls.STATE_EXTRACTOR: [exe, "-m", "vision.state_extractor"],
            cls.POLICY_SERVER: [exe, "-m", "serve.policy_server"],
            cls.ADB_EXECUTOR: [exe, "-m", "vision.adb_executor"],
            cls.DASHBOARD: [exe, "-m", "ui.dashboard"],
        }

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            for name in self.NAMES:
                self._ensure_locked(name)
            self._thread = threading.Thread(target=self._loop, name="watchdog", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2)
        with self._lock:
            if thread is not None and thread.is_alive():
                return
            procs = list(self._procs.values())
            self._procs.clear()
            if self._thread is thread:
                self._thread = None
        for proc in procs:
            self._end(proc)

    def handle_signal(self, signum, frame) -> None:
        self.stop()

    def child_pids(self) -> dict[str, int | None]:
        with self._lock:
            pids = {}
            for name in self.NAMES:
                proc = self._procs.get(name)
                if proc is None or proc.poll() is not None:
                    pids[name] = None
                else:
                    pids[name] = proc.pid
            return pids

    def latest_frame(self) -> dict:
        with self._lock:
            proc = self._procs.get(self.STATE_EXTRACTOR)
            stream = None if proc is None else proc.stdout
        if stream is None:
            return self._fallback()
        return self.read_frame(stream)

    def read_frame(self, stream) -> dict:
        """Read one JSON state line. After frame_timeout_s, return the last valid frame."""
        deadline = time.perf_counter() + self.frame_timeout_s
        fd = stream.fileno()
        while True:
            with self._lock:
                line = self._pop_line(fd)
            if line is not None:
                return self._accept_line(line)
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return self._fallback()
            try:
                readable, _, _ = select.select([fd], [], [], remaining)
            except (ValueError, OSError):
                return self._fallback()
            if not readable:
                return self._fallback()
            try:
                chunk = os.read(fd, 65536)
            except BlockingIOError:
                continue
            except OSError:
                return self._fallback()
            if not chunk:
                return self._fallback()
            with self._lock:
                self._bufs.setdefault(fd, bytearray()).extend(chunk)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._reconcile()
            if self._stop.wait(self.poll_s):
                return

    def _reconcile(self) -> None:
        with self._lock:
            if self._stop.is_set():
                return
            for name in self.NAMES:
                self._ensure_locked(name)

    def _ensure_locked(self, name: str) -> None:
        proc = self._procs.get(name)
        if proc is not None and proc.poll() is None:
            return
        if proc is not None:
            self._close_stdout_locked(proc)
            proc.wait()
        self._procs[name] = self._popen(name)

    def _popen(self, name: str) -> subprocess.Popen:
        stdout = subprocess.PIPE if name == self.STATE_EXTRACTOR else subprocess.DEVNULL
        # Own session so stop can signal the child without signaling the watchdog.
        return subprocess.Popen(
            self.commands[name],
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            env=self._env,
        )

    def _close_stdout_locked(self, proc: subprocess.Popen) -> None:
        stdout = proc.stdout
        if stdout is None or stdout.closed:
            return
        self._bufs.pop(stdout.fileno(), None)
        stdout.close()

    def _end(self, proc: subprocess.Popen) -> None:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=1)
        else:
            proc.wait()
        self._close_stdout(proc)

    def _close_stdout(self, proc: subprocess.Popen) -> None:
        stdout = proc.stdout
        if stdout is None or stdout.closed:
            return
        fd = stdout.fileno()
        with self._lock:
            self._bufs.pop(fd, None)
        stdout.close()

    def _pop_line(self, fd: int) -> bytes | None:
        buf = self._bufs.get(fd)
        if not buf:
            return None
        idx = buf.find(b"\n")
        if idx < 0:
            return None
        line = bytes(buf[:idx])
        del buf[: idx + 1]
        return line

    def _accept_line(self, line: bytes) -> dict:
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError("state frame is not JSON") from exc
        frame = self.contract.validate_message(message)
        self._last_valid = frame
        return frame

    def _fallback(self) -> dict:
        if self._last_valid is None:
            raise TimeoutError("no valid state frame within 150 ms")
        return self._last_valid
