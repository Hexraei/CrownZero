"""Observable checks for schema validation, the mock publisher, and the watchdog."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import signal
import sys
import time
from pathlib import Path

# pytest 9 does not put the repository root on sys.path.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pytest
import websockets

from contracts.validators import MockStatePublisher, StateContract
from serve.watchdogs import ProcessWatchdog


@pytest.fixture(scope="module")
def contract():
    return StateContract()


def _validate(contract, arrays):
    return contract.validate_arrays(
        arrays[contract.spatial_key],
        arrays[contract.global_key],
        arrays[contract.card_key],
        arrays[contract.tile_key],
    )


def valid_arrays(contract):
    return {
        contract.spatial_key: np.zeros(contract.spatial_shape, dtype=contract.spatial_dtype),
        contract.global_key: np.zeros(contract.global_shape, dtype=contract.global_dtype),
        contract.card_key: np.ones(contract.card_mask_shape, dtype=np.uint8),
        contract.tile_key: np.ones(contract.tile_shape, dtype=contract.tile_dtype),
    }


def _same_frame(left, right, contract):
    for key in (contract.spatial_key, contract.global_key, contract.card_key, contract.tile_key):
        assert np.array_equal(left[key], right[key])
    assert left[contract.timestamp_wire_key] == right[contract.timestamp_wire_key]
    assert left[contract.source_wire_key] == right[contract.source_wire_key]


def _sleep_cmd(seconds):
    return [sys.executable, "-c", f"import time; time.sleep({seconds})"]


def _await_frame(wd):
    deadline = time.perf_counter() + 2
    while time.perf_counter() < deadline:
        try:
            return wd.latest_frame()
        except TimeoutError:
            continue
    raise AssertionError("state_extractor produced no frame")


def test_schema_shapes(contract):
    assert contract.spatial_shape == (14, 16, 12)
    assert contract.spatial_dtype == np.float32
    assert contract.global_shape == (20,)
    assert contract.global_dtype == np.float32
    assert contract.card_mask_shape == (5,)
    assert contract.tile_shape == (8, 12)
    assert contract.tile_dtype == np.uint8
    assert contract.decision_hz == 2


def test_accepts_valid_frame(contract):
    arrays = valid_arrays(contract)
    frame = _validate(contract, arrays)
    assert frame[contract.spatial_key].shape == (14, 16, 12)
    assert frame[contract.global_key].shape == (20,)
    assert frame[contract.card_key].shape == (5,)
    assert frame[contract.tile_key].shape == (8, 12)
    assert np.array_equal(frame[contract.spatial_key], arrays[contract.spatial_key])
    assert np.isfinite(frame[contract.spatial_key]).all()
    assert np.isfinite(frame[contract.global_key]).all()
    arrays[contract.card_key] = np.ones(contract.card_mask_shape, dtype=np.float64)
    float_mask = _validate(contract, arrays)
    assert float_mask[contract.card_key].shape == (5,)


@pytest.mark.parametrize("field", ["spatial", "global", "card", "tile"])
def test_rejects_bad_shape(contract, field):
    arrays = valid_arrays(contract)
    key = getattr(contract, f"{field}_key")
    current = arrays[key]
    bad_shape = (current.shape[0] + 1,) + tuple(current.shape[1:])
    arrays[key] = np.zeros(bad_shape, dtype=current.dtype)
    with pytest.raises(ValueError):
        _validate(contract, arrays)


@pytest.mark.parametrize("field", ["spatial", "global", "card", "tile"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_rejects_nan_and_inf(contract, field, bad):
    arrays = valid_arrays(contract)
    key = getattr(contract, f"{field}_key")
    bad_arr = np.zeros(arrays[key].shape, dtype=np.float32)
    bad_arr.reshape(-1)[-1] = bad
    arrays[key] = bad_arr
    with pytest.raises(ValueError):
        _validate(contract, arrays)


@pytest.mark.parametrize(
    "field,dtype",
    [("spatial", np.float64), ("global", np.float64), ("tile", np.float64)],
)
def test_rejects_wrong_dtype(contract, field, dtype):
    arrays = valid_arrays(contract)
    key = getattr(contract, f"{field}_key")
    arrays[key] = np.zeros(arrays[key].shape, dtype=dtype)
    with pytest.raises(ValueError):
        _validate(contract, arrays)


def test_rejects_non_numeric_card_mask(contract):
    arrays = valid_arrays(contract)
    arrays[contract.card_key] = np.array(list("abcde"))
    with pytest.raises(ValueError):
        _validate(contract, arrays)


@pytest.mark.parametrize("mutate", ["spatial", "tile", "card", "global"])
def test_rejects_bad_wire_shape(contract, mutate):
    msg = MockStatePublisher(contract, seed=3).build_message(2)
    if mutate == "spatial":
        msg[contract.spatial_wire_key] = msg[contract.spatial_wire_key][:-8]
    elif mutate == "tile":
        msg[contract.tile_wire_key] = msg[contract.tile_wire_key][:-4]
    elif mutate == "card":
        msg[contract.card_wire_key] = msg[contract.card_wire_key][:-1]
    else:
        msg[contract.global_wire_key] = msg[contract.global_wire_key][:-1]
    with pytest.raises(ValueError):
        contract.validate_message(msg)


def test_rejects_nonfinite_wire_values(contract):
    msg = MockStatePublisher(contract, seed=1).build_message(0)
    spatial = np.zeros(contract.spatial_shape, dtype=contract.spatial_dtype)
    spatial.reshape(-1)[-1] = np.inf
    msg[contract.spatial_wire_key] = base64.b64encode(np.ascontiguousarray(spatial).tobytes()).decode("ascii")
    with pytest.raises(ValueError):
        contract.validate_message(msg)

    msg = MockStatePublisher(contract, seed=1).build_message(0)
    msg[contract.global_wire_key] = list(msg[contract.global_wire_key])
    msg[contract.global_wire_key][0] = float("nan")
    with pytest.raises(ValueError):
        contract.validate_message(msg)

    msg = MockStatePublisher(contract, seed=1).build_message(0)
    msg[contract.card_wire_key] = list(msg[contract.card_wire_key])
    msg[contract.card_wire_key][0] = float("inf")
    with pytest.raises(ValueError):
        contract.validate_message(msg)


async def _recv_two(url):
    async with websockets.connect(url) as ws:
        first = await asyncio.wait_for(ws.recv(), timeout=2)
        started = time.perf_counter()
        second = await asyncio.wait_for(ws.recv(), timeout=2)
        return first, second, time.perf_counter() - started


def test_mock_publisher_serves_deterministic_frames_at_2hz(contract):
    pub = MockStatePublisher(contract, seed=7)
    assert pub.url == "ws://127.0.0.1:8765"
    assert contract.decision_hz == 2
    first = pub.build_message(0)
    second = pub.build_message(1)
    assert first == MockStatePublisher(contract, seed=7).build_message(0)
    assert first[contract.spatial_wire_key] != second[contract.spatial_wire_key]
    assert second[contract.timestamp_wire_key] - first[contract.timestamp_wire_key] == 500
    frame = contract.validate_message(first)
    assert frame[contract.spatial_key].shape == (14, 16, 12)
    assert frame[contract.global_key].shape == (20,)
    assert frame[contract.card_key].shape == (5,)
    assert frame[contract.tile_key].shape == (8, 12)
    assert frame[contract.source_wire_key] == "local_sim"
    assert np.isfinite(frame[contract.spatial_key]).all()
    assert np.isfinite(frame[contract.global_key]).all()

    pub.start()
    try:
        raw_first, raw_second, gap = asyncio.run(_recv_two(pub.url))
        assert json.loads(raw_first) == first
        assert json.loads(raw_second) == second
        assert 0.4 <= gap < 0.9
    finally:
        pub.stop()
        pub.stop()


def test_child_restarts_within_2s():
    commands = {name: _sleep_cmd(0.1) for name in ProcessWatchdog.NAMES}
    with ProcessWatchdog(commands) as wd:
        initial = wd.child_pids()
        assert all(initial.values())
        assert len(set(initial.values())) == 4
        seen = {name: set() for name in ProcessWatchdog.NAMES}
        deadline = time.perf_counter() + 2
        while time.perf_counter() < deadline:
            for name, pid in wd.child_pids().items():
                if pid is not None:
                    seen[name].add(pid)
            if all(len(pids) >= 2 for pids in seen.values()):
                break
            time.sleep(0.02)
        assert all(len(pids) >= 2 for pids in seen.values()), seen


def test_timeout_falls_back_to_last_valid_frame(contract):
    good = MockStatePublisher(contract, seed=0).build_message(0)
    bad = dict(good)
    bad[contract.global_wire_key] = list(good[contract.global_wire_key])
    bad[contract.global_wire_key][0] = float("nan")
    script = (
        "import sys, time\n"
        "sys.stdout.write(sys.argv[1] + '\\n' + sys.argv[2] + '\\n')\n"
        "sys.stdout.flush()\n"
        "time.sleep(30)\n"
    )
    commands = {name: _sleep_cmd(30) for name in ProcessWatchdog.NAMES}
    commands[ProcessWatchdog.STATE_EXTRACTOR] = [
        sys.executable,
        "-c",
        script,
        json.dumps(good),
        json.dumps(bad),
    ]
    wd = ProcessWatchdog(commands, contract)
    wd.start()
    try:
        expected = contract.validate_message(good)
        frame = _await_frame(wd)
        _same_frame(frame, expected, contract)
        with pytest.raises(ValueError):
            wd.latest_frame()
        started = time.perf_counter()
        fallback = wd.latest_frame()
        elapsed = time.perf_counter() - started
        assert elapsed >= 0.145
        assert elapsed < 0.45
        _same_frame(fallback, expected, contract)
    finally:
        wd.stop()
        wd.stop()


def test_timeout_without_a_frame_raises():
    wd = ProcessWatchdog({name: _sleep_cmd(30) for name in ProcessWatchdog.NAMES})
    wd.start()
    try:
        started = time.perf_counter()
        with pytest.raises(TimeoutError):
            wd.latest_frame()
        elapsed = time.perf_counter() - started
        assert elapsed >= 0.145
        assert elapsed < 0.45
    finally:
        wd.stop()
        wd.stop()


def test_stop_and_signal_are_idempotent():
    wd = ProcessWatchdog({name: _sleep_cmd(30) for name in ProcessWatchdog.NAMES})
    first = {}
    try:
        wd.start()
        wd.start()
        first = wd.child_pids()
        assert all(first.values())
        assert len(set(first.values())) == 4
        wd.handle_signal(signal.SIGTERM, None)
        wd.handle_signal(signal.SIGINT, None)
        assert all(pid is None for pid in wd.child_pids().values())
        wd.stop()
        wd.start()
        second = wd.child_pids()
        assert all(second.values())
        assert len(set(second.values())) == 4
    finally:
        wd.stop()
        wd.stop()
    for pid in first.values():
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
