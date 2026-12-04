import asyncio
import copy
import json
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import validators as v  # noqa: E402
from contracts.validators import ContractError  # noqa: E402


def valid_grid():
    g = np.zeros((14, 16, 12), dtype=np.float32)
    g[13, 8:, :] = 1.0
    return g


def valid_gvec():
    return v.mock_state_frame(0).global_vector.copy()


@pytest.fixture
def msg():
    return v.mock_state_message(3)


# --- schema-derived constants -------------------------------------------------

def test_shapes_come_from_schema():
    assert v.SPATIAL_SHAPE == (14, 16, 12)
    assert v.GLOBAL_SHAPE == (20,)
    assert v.CARD_MASK_SHAPE == (5,)
    assert v.TILE_MASK_SHAPE == (8, 12)


# --- exact shapes -------------------------------------------------------------

@pytest.mark.parametrize("shape", [(14, 16, 11), (12, 16, 14), (16, 12, 14), (1, 14, 16, 12), (14 * 16 * 12,)])
def test_spatial_grid_rejects_wrong_shape(shape):
    with pytest.raises(ContractError, match="shape"):
        v.validate_spatial_grid(np.zeros(shape, dtype=np.float32))


@pytest.mark.parametrize("n", [0, 19, 21, 40])
def test_global_vector_rejects_wrong_shape(n):
    with pytest.raises(ContractError, match="shape"):
        v.validate_global_vector(np.zeros(n, dtype=np.float32))


def test_global_vector_rejects_2d():
    with pytest.raises(ContractError, match="shape"):
        v.validate_global_vector(valid_gvec()[None])


@pytest.mark.parametrize("mask", [[1, 1, 1, 1], [1, 1, 1, 1, 1, 1], [[1, 1, 1, 1, 1]]])
def test_card_mask_rejects_wrong_shape(mask):
    with pytest.raises(ContractError, match="shape"):
        v.validate_legal_card_mask(mask)


@pytest.mark.parametrize("shape", [(12, 8), (8, 11), (96,), (1, 8, 12)])
def test_tile_mask_rejects_wrong_shape(shape):
    with pytest.raises(ContractError, match="shape"):
        v.validate_legal_tile_mask(np.zeros(shape, dtype=np.uint8))


def test_valid_tensors_pass():
    assert v.validate_spatial_grid(valid_grid()).dtype == np.float32
    assert v.validate_global_vector(valid_gvec()).shape == (20,)
    assert v.validate_legal_card_mask([1, 0, 1, 0, 1]).tolist() == [1, 0, 1, 0, 1]
    assert v.validate_legal_tile_mask(np.ones((8, 12))).dtype == np.uint8


def test_ragged_input_rejected():
    with pytest.raises(ContractError):
        v.validate_legal_card_mask([1, [0, 1], 1, 0, 1])


# --- NaN / Inf ----------------------------------------------------------------

@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_spatial_grid_rejects_non_finite(bad):
    g = valid_grid()
    g[5, 3, 4] = bad
    with pytest.raises(ContractError, match="non-finite"):
        v.validate_spatial_grid(g)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("idx", [0, 7, 19])
def test_global_vector_rejects_non_finite(bad, idx):
    g = valid_gvec()
    g[idx] = bad
    with pytest.raises(ContractError, match="non-finite"):
        v.validate_global_vector(g)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_masks_reject_non_finite(bad):
    with pytest.raises(ContractError, match="non-finite"):
        v.validate_legal_card_mask(np.array([1, bad, 0, 0, 0]))
    t = np.ones((8, 12))
    t[0, 0] = bad
    with pytest.raises(ContractError, match="non-finite"):
        v.validate_legal_tile_mask(t)


def test_nan_in_b64_grid_rejected(msg):
    g = valid_grid()
    g[0, 0, 0] = np.nan
    msg["spatial_grid_b64"] = v.encode_array_b64(g, "float32")
    with pytest.raises(ContractError, match="non-finite"):
        v.validate_state_message(msg)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nan_in_json_global_vector_rejected(msg, bad):
    msg["global_vector"][0] = bad
    raw = json.dumps(msg)  # Python emits NaN/Infinity tokens; must still be rejected
    with pytest.raises(ContractError, match="non-finite"):
        v.validate_state_message(raw)


# --- value / dtype checks -----------------------------------------------------

def test_spatial_grid_range_and_mask_channel():
    g = valid_grid()
    g[0, 0, 0] = 1.5
    with pytest.raises(ContractError, match=r"\[0.0, 1.0\]"):
        v.validate_spatial_grid(g)
    g = valid_grid()
    g[13, 0, 0] = 0.5
    with pytest.raises(ContractError, match="0 or 1"):
        v.validate_spatial_grid(g)


def test_non_numeric_dtypes_rejected():
    with pytest.raises(ContractError, match="dtype"):
        v.validate_legal_card_mask(np.array(["1", "1", "0", "0", "0"]))
    with pytest.raises(ContractError, match="dtype"):
        v.validate_legal_tile_mask(np.ones((8, 12), dtype=bool))


@pytest.mark.parametrize(
    "idx,val,match",
    [
        (0, 1.2, "elixir"),
        (2, 0.5, "flags"),
        (4, 8, "hand_card_ids"),
        (4, 1.5, "integers"),
        (8, 0.9, "cost_norm"),
        (12, -1, "next_card_id"),
        (15, -0.1, "tower_hp"),
    ],
)
def test_global_vector_field_rules(idx, val, match):
    g = valid_gvec()
    g[idx] = val
    with pytest.raises(ContractError, match=match):
        v.validate_global_vector(g)


def test_global_vector_rejects_duplicate_hand_card():
    g = valid_gvec()
    g[5] = g[4]
    g[9] = g[8]
    with pytest.raises(ContractError, match="duplicate"):
        v.validate_global_vector(g)


def test_empty_hand_slot_allowed_with_zero_cost():
    g = valid_gvec()
    g[4], g[8] = -1, 0.0
    v.validate_global_vector(g)


def test_card_mask_binary_and_wait_legal():
    with pytest.raises(ContractError, match="0 or 1"):
        v.validate_legal_card_mask([1, 2, 0, 0, 0])
    with pytest.raises(ContractError, match="wait_noop"):
        v.validate_legal_card_mask([0, 1, 1, 1, 1])


def test_tile_mask_binary():
    t = np.ones((8, 12))
    t[3, 3] = 0.5
    with pytest.raises(ContractError, match="0 or 1"):
        v.validate_legal_tile_mask(t)


def test_card_mask_follows_elixir_rule():
    g = valid_gvec()
    g[0] = 0.4  # 4 elixir
    g[4:8] = [0, 2, 3, 7]  # knight 3, giant 5, musketeer 4, arrows 3
    g[8:12] = [0.3, 0.5, 0.4, 0.3]
    assert v.expected_card_mask(g).tolist() == [1, 1, 0, 1, 1]
    v.check_card_mask_consistency(np.array([1, 1, 0, 1, 1], dtype=np.uint8), g)
    with pytest.raises(ContractError, match="inconsistent"):
        v.check_card_mask_consistency(np.array([1, 1, 1, 1, 1], dtype=np.uint8), g)


# --- message contract ---------------------------------------------------------

def test_state_message_roundtrip(msg):
    frame = v.validate_state_message(msg)
    assert frame.spatial_grid.shape == (14, 16, 12) and frame.spatial_grid.dtype == np.float32
    assert frame.global_vector.shape == (20,)
    assert frame.legal_card_mask.shape == (5,)
    assert frame.legal_tile_mask.shape == (8, 12)
    assert v.validate_state_message(json.dumps(msg)).timestamp_ms == msg["timestamp_ms"]


@pytest.mark.parametrize("key", sorted(v.STATE_MESSAGE_KEYS))
def test_state_message_missing_key(msg, key):
    del msg[key]
    with pytest.raises(ContractError, match="missing"):
        v.validate_state_message(msg)


def test_state_message_extra_key(msg):
    msg["debug"] = 1
    with pytest.raises(ContractError, match="extra"):
        v.validate_state_message(msg)


@pytest.mark.parametrize(
    "key,val",
    [
        ("schema_version", "0.9.0"),
        ("source", "emulator"),
        ("timestamp_ms", -1),
        ("timestamp_ms", 1.5),
        ("timestamp_ms", True),
        ("spatial_grid_b64", "!!notbase64!!"),
        ("spatial_grid_b64", 123),
        ("legal_card_mask", [1, 1, 1, 1, 1, 1]),
    ],
)
def test_state_message_bad_fields(msg, key, val):
    msg[key] = val
    with pytest.raises(ContractError):
        v.validate_state_message(msg)


def test_state_message_truncated_tensors(msg):
    bad = copy.deepcopy(msg)
    bad["spatial_grid_b64"] = v.encode_array_b64(np.zeros((14, 16, 11)), "float32")
    with pytest.raises(ContractError, match="bytes"):
        v.validate_state_message(bad)
    bad = copy.deepcopy(msg)
    bad["legal_tile_mask_b64"] = v.encode_array_b64(np.ones((8, 11)), "uint8")
    with pytest.raises(ContractError, match="bytes"):
        v.validate_state_message(bad)


def test_invalid_json_rejected():
    with pytest.raises(ContractError, match="JSON"):
        v.validate_state_message("{not json")


def test_action_message_valid_and_invalid():
    good = copy.deepcopy(v.SCHEMA["runtime_message_contract"]["policy_to_executor_and_ui"])
    good["heatmap_8x12"] = np.full((8, 12), 1 / 96).tolist()
    v.validate_action_message(good)
    for key, val in [
        ("action_card_slot", 5),
        ("action_zone_xy", [8, 0]),
        ("heatmap_8x12", [[0.0]]),
        ("win_prob", float("nan")),
        ("est_enemy_elixir", 11.0),
        ("top3_plays", [{"card": "hog_rider", "zone": [0, 0], "prob": 0.5}]),
    ]:
        bad = copy.deepcopy(good)
        bad[key] = val
        with pytest.raises(ContractError):
            v.validate_action_message(bad)


# --- deterministic mock generator --------------------------------------------

def test_mock_frames_are_valid_and_deterministic():
    for i in range(400):
        m = v.mock_state_message(i, seed=1)
        v.validate_state_message(m)
        assert m == v.mock_state_message(i, seed=1)
    assert v.mock_state_message(5, seed=1) != v.mock_state_message(5, seed=2)


def test_mock_timestamps_follow_2hz():
    ts = [v.mock_state_message(i)["timestamp_ms"] for i in range(5)]
    assert ts == [0, 500, 1000, 1500, 2000]


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_mock_publisher_websocket_2hz():
    websockets = pytest.importorskip("websockets")
    from websockets.asyncio.client import connect

    port = _free_port()

    async def scenario():
        server = asyncio.create_task(v.run_mock_publisher(port=port, hz=2, seed=0, max_frames=None))
        try:
            for _ in range(50):
                try:
                    ws = await connect(f"ws://127.0.0.1:{port}")
                    break
                except OSError:
                    await asyncio.sleep(0.05)
            async with ws:
                got = []
                t0 = time.monotonic()
                for _ in range(3):
                    got.append((time.monotonic(), v.validate_state_message(await asyncio.wait_for(ws.recv(), 2))))
            gaps = [b[0] - a[0] for a, b in zip(got, got[1:])]
            assert all(0.35 < g < 0.65 for g in gaps), gaps
            idx = [f.timestamp_ms // 500 for _, f in got]
            assert idx == list(range(idx[0], idx[0] + 3))
            assert time.monotonic() - t0 < 2.0
        finally:
            server.cancel()
            with pytest.raises(asyncio.CancelledError):
                await server

    asyncio.run(scenario())


# --- 150 ms frame fallback (serve/watchdogs.py) ------------------------------

def test_frame_fallback_timeout_and_invalid():
    from serve.watchdogs import FrameFallback

    fb = FrameFallback(timeout_s=0.150)
    good = v.mock_state_message(1)

    async def fast():
        return good

    async def slow():
        await asyncio.sleep(1.0)
        return v.mock_state_message(2)

    async def broken():
        raise ConnectionError("socket dropped")

    async def scenario():
        r = await fb.next_frame(slow)
        assert r.stale and r.frame is None and r.reason == "timeout"
        r = await fb.next_frame(fast)
        assert not r.stale and r.frame.timestamp_ms == 500
        t0 = time.monotonic()
        r = await fb.next_frame(slow)
        assert time.monotonic() - t0 < 0.3
        assert r.stale and r.reason == "timeout" and r.frame.timestamp_ms == 500
        r = fb.offer({**good, "legal_card_mask": [0, 0, 0, 0, 0]})
        assert r.stale and r.reason.startswith("invalid") and r.frame.timestamp_ms == 500
        r = await fb.next_frame(broken)
        assert r.stale and r.reason.startswith("source_error") and r.frame.timestamp_ms == 500
        r = fb.offer(v.mock_state_message(0))
        assert r.stale and "backwards" in r.reason

    asyncio.run(scenario())


def test_supervisor_restarts_crashed_child_within_2s(tmp_path):
    from serve.watchdogs import Supervisor

    py = sys.executable
    sup = Supervisor(
        {
            "crasher": [py, "-c", "import time; time.sleep(0.2); raise SystemExit(1)"],
            "steady": [py, "-c", "import time; time.sleep(30)"],
        },
        log_dir=tmp_path,
    )
    sup.start()
    try:
        first_pid = sup.status()["crasher"]["pid"]
        steady_pid = sup.status()["steady"]["pid"]
        sup.children["crasher"].proc.wait(timeout=5)
        died = time.monotonic()
        while sup.status()["crasher"]["restarts"] == 0:
            sup.check_once()
            assert time.monotonic() - died < 2.0, "child not restarted within 2 s"
            time.sleep(0.05)
        st = sup.status()
        assert st["crasher"]["pid"] != first_pid
        assert st["steady"]["pid"] == steady_pid and st["steady"]["restarts"] == 0
    finally:
        sup.shutdown(grace_s=1.0)
    assert (tmp_path / "crasher.log").exists()


class ChildProcs:
    @staticmethod
    def alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    @staticmethod
    def matching(token: str) -> set[int]:
        needle = token.encode()
        found = set()
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                cmd = (entry / "cmdline").read_bytes()
            except OSError:
                continue
            if needle in cmd:
                found.add(int(entry.name))
        return found

    @staticmethod
    def wait_matching(token: str, timeout: float = 2.0) -> set[int]:
        deadline = time.monotonic() + timeout
        found: set[int] = set()
        while time.monotonic() < deadline:
            found = ChildProcs.matching(token)
            if found:
                return found
            time.sleep(0.02)
        return found


def test_supervisor_start_is_idempotent(tmp_path):
    from serve.watchdogs import Supervisor

    py = sys.executable
    tokens = {name: f"crd-{name}-{uuid.uuid4().hex}" for name in ("alpha", "beta")}
    children = {
        name: [py, "-c", f"import time; time.sleep(60)  # {token}"]
        for name, token in tokens.items()
    }
    sup = Supervisor(children, log_dir=tmp_path)
    sup.start()
    try:
        first = {}
        for name, token in tokens.items():
            pids = ChildProcs.wait_matching(token)
            assert pids == {sup.status()[name]["pid"]}
            first[name] = pids
        sup.start()
        for name, token in tokens.items():
            assert ChildProcs.matching(token) == first[name]
            assert ChildProcs.alive(next(iter(first[name])))
    finally:
        sup.shutdown(grace_s=1.0)
    for token in tokens.values():
        assert ChildProcs.matching(token) == set()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_supervisor_signal_leaves_no_live_children(tmp_path, sig):
    root = Path(__file__).resolve().parent.parent
    names = ("alpha", "beta")
    tokens = {name: f"crd-{name}-{uuid.uuid4().hex}" for name in names}
    pid_paths = {name: tmp_path / f"{name}.pid" for name in names}
    cfg = {}
    for name in names:
        cfg[name] = [
            sys.executable,
            "-c",
            "import os, pathlib, time; "
            f"pathlib.Path({str(pid_paths[name])!r}).write_text(str(os.getpid())); "
            f"time.sleep(120)  # {tokens[name]}",
        ]
    config_path = tmp_path / "children.json"
    config_path.write_text(json.dumps(cfg))
    out_path = tmp_path / "supervisor.out"
    proc = None
    child_pids: list[int] = []
    try:
        with out_path.open("w") as out:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "serve.watchdogs",
                    "--config",
                    str(config_path),
                    "--only",
                    *names,
                    "--log-dir",
                    str(tmp_path / "logs"),
                ],
                cwd=root,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            found = []
            for name in names:
                if not pid_paths[name].exists():
                    continue
                text = pid_paths[name].read_text().strip()
                if text.isdigit() and ChildProcs.alive(int(text)):
                    found.append(int(text))
            if len(found) == len(names) and proc.poll() is None:
                child_pids = found
                break
            time.sleep(0.05)
        else:
            pytest.fail(out_path.read_text()[-2000:])

        os.kill(proc.pid, sig)
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            pytest.fail(out_path.read_text()[-2000:])
        assert proc.returncode == 0, out_path.read_text()[-2000:]
        for token in tokens.values():
            assert ChildProcs.matching(token) == set()
        for pid in child_pids:
            assert not ChildProcs.alive(pid)
    finally:
        if proc is not None and proc.poll() is None:
            try:
                os.kill(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
        for token in tokens.values():
            for pid in ChildProcs.matching(token):
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
