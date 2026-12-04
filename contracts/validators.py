"""Check vision frames against the canonical state schema and publish mock frames."""

from __future__ import annotations

import asyncio
import base64
import json
import signal
import threading
from pathlib import Path

import numpy as np
import websockets
from pydantic import ConfigDict, ValidationError, create_model

_SCHEMA_PATH = Path(__file__).resolve().parent / "state_schema.json"

# Wire keys from runtime_message_contract.vision_to_policy. One map, used at load.
_WIRE_KIND = {
    "schema_version": "version",
    "timestamp_ms": "timestamp",
    "source": "source",
    "spatial_grid_b64": "spatial_b64",
    "global_vector": "global",
    "legal_card_mask": "card",
    "legal_tile_mask_b64": "tile_b64",
}

_PY_TYPE = {
    "version": str,
    "timestamp": int,
    "source": str,
    "spatial_b64": str,
    "global": list,
    "card": list,
    "tile_b64": str,
}


class StateContract:
    """Load contracts/state_schema.json and check one vision frame."""

    def __init__(self, schema_path: Path | str | None = None) -> None:
        path = Path(schema_path) if schema_path is not None else _SCHEMA_PATH
        schema = json.loads(path.read_text(encoding="utf-8"))
        obs = schema["observation_spec"]
        action = schema["action_spec"]
        vision = schema["runtime_message_contract"]["vision_to_policy"]

        missing = set(_WIRE_KIND) - set(vision)
        extra = set(vision) - set(_WIRE_KIND)
        if missing or extra:
            raise ValueError(
                f"vision_to_policy fields mismatch: missing {sorted(missing)} extra {sorted(extra)}"
            )

        spatial_dtype = np.dtype(obs["spatial_grid"]["dtype"])
        spatial_shape = tuple(int(dim) for dim in obs["spatial_grid"]["shape"])
        if self._array_spec(vision["spatial_grid_b64"]) != (spatial_dtype, spatial_shape):
            raise ValueError("spatial_grid spec mismatch")

        global_dtype = np.dtype(obs["global_vector"]["dtype"])
        global_shape = tuple(int(dim) for dim in obs["global_vector"]["shape"])

        choices = int(action["head_1_card_choice"]["choices"])
        if len(vision["legal_card_mask"]) != choices:
            raise ValueError("legal_card_mask length mismatch")

        tile_dtype, tile_shape = self._array_spec(vision["legal_tile_mask_b64"])
        tactical = tuple(int(dim) for dim in action["tactical_grid_shape"])
        if tile_shape != tactical:
            raise ValueError("legal_tile_mask shape mismatch")

        version = str(vision["schema_version"])
        if version != str(schema["version"]):
            raise ValueError("schema version mismatch")

        decision_hz = int(schema["decision_hz"])
        if decision_hz <= 0:
            raise ValueError("decision_hz must be positive")

        self.schema = schema
        self.decision_hz = decision_hz
        self.schema_version = version
        self.sources = tuple(part.strip() for part in str(vision["source"]).split("|"))
        self.spatial_shape = spatial_shape
        self.spatial_dtype = spatial_dtype
        self.global_shape = global_shape
        self.global_dtype = global_dtype
        self.card_mask_shape = (choices,)
        self.tile_shape = tactical
        self.tile_dtype = tile_dtype
        self._wire_kind = {key: _WIRE_KIND[key] for key in vision}

        for wire_key, kind in self._wire_kind.items():
            decoded = wire_key[:-4] if wire_key.endswith("_b64") else wire_key
            if kind == "spatial_b64":
                self.spatial_key = decoded
                self.spatial_wire_key = wire_key
            elif kind == "tile_b64":
                self.tile_key = decoded
                self.tile_wire_key = wire_key
            elif kind == "global":
                self.global_key = decoded
                self.global_wire_key = wire_key
            elif kind == "card":
                self.card_key = decoded
                self.card_wire_key = wire_key
            elif kind == "version":
                self.version_wire_key = wire_key
            elif kind == "timestamp":
                self.timestamp_wire_key = wire_key
            elif kind == "source":
                self.source_wire_key = wire_key

        field_defs = {key: (_PY_TYPE[kind], ...) for key, kind in self._wire_kind.items()}
        self._message_model = create_model(
            "VisionToPolicy",
            __config__=ConfigDict(extra="forbid"),
            **field_defs,
        )

    def validate_arrays(self, spatial_grid, global_vector, legal_card_mask, legal_tile_mask) -> dict:
        spatial_grid = self._exact(spatial_grid, self.spatial_shape, self.spatial_dtype, self.spatial_key)
        global_vector = self._exact(global_vector, self.global_shape, self.global_dtype, self.global_key)
        legal_card_mask = self._exact(legal_card_mask, self.card_mask_shape, None, self.card_key)
        legal_tile_mask = self._exact(legal_tile_mask, self.tile_shape, self.tile_dtype, self.tile_key)
        return {
            self.spatial_key: spatial_grid,
            self.global_key: global_vector,
            self.card_key: legal_card_mask,
            self.tile_key: legal_tile_mask,
        }

    def validate_message(self, message: dict) -> dict:
        try:
            self._message_model.model_validate(message)
        except ValidationError as exc:
            raise ValueError(str(exc)) from exc

        version = message[self.version_wire_key]
        if version != self.schema_version:
            raise ValueError(f"schema_version {version!r} != {self.schema_version!r}")
        source = message[self.source_wire_key]
        if source not in self.sources:
            raise ValueError(f"source {source!r} is not allowed")
        timestamp = message[self.timestamp_wire_key]
        if type(timestamp) is not int:
            raise ValueError("timestamp_ms must be an int")

        spatial = self._from_b64(
            message[self.spatial_wire_key], self.spatial_dtype, self.spatial_shape, self.spatial_key
        )
        tile = self._from_b64(message[self.tile_wire_key], self.tile_dtype, self.tile_shape, self.tile_key)
        try:
            global_vector = np.asarray(message[self.global_wire_key], dtype=self.global_dtype)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{self.global_key} is not numeric") from exc

        frame = self.validate_arrays(spatial, global_vector, message[self.card_wire_key], tile)
        frame[self.version_wire_key] = version
        frame[self.timestamp_wire_key] = timestamp
        frame[self.source_wire_key] = source
        return frame

    def encode_message(
        self,
        spatial_grid,
        global_vector,
        legal_card_mask,
        legal_tile_mask,
        timestamp_ms: int,
        source: str,
    ) -> dict:
        checked = self.validate_arrays(spatial_grid, global_vector, legal_card_mask, legal_tile_mask)
        if type(timestamp_ms) is not int:
            raise ValueError("timestamp_ms must be an int")
        if source not in self.sources:
            raise ValueError(f"source {source!r} is not allowed")
        payload = {}
        for key, kind in self._wire_kind.items():
            if kind == "version":
                payload[key] = self.schema_version
            elif kind == "timestamp":
                payload[key] = timestamp_ms
            elif kind == "source":
                payload[key] = source
            elif kind == "spatial_b64":
                payload[key] = self._b64(checked[self.spatial_key])
            elif kind == "tile_b64":
                payload[key] = self._b64(checked[self.tile_key])
            elif kind == "global":
                payload[key] = checked[self.global_key].tolist()
            elif kind == "card":
                payload[key] = checked[self.card_key].tolist()
        return payload

    @staticmethod
    def _array_spec(text: str) -> tuple[np.dtype, tuple[int, ...]]:
        dtype_name, rest = text.split("[", 1)
        if not rest.endswith("]"):
            raise ValueError(f"bad array spec {text!r}")
        shape = tuple(int(part) for part in rest[:-1].split(","))
        return np.dtype(dtype_name), shape

    @staticmethod
    def _b64(arr: np.ndarray) -> str:
        return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")

    def _from_b64(self, payload, dtype, shape, field):
        if not isinstance(payload, str):
            raise ValueError(f"{field} must be base64 text")
        try:
            raw = base64.b64decode(payload, validate=True)
        except Exception as exc:
            raise ValueError(f"{field} is not base64") from exc
        nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        if len(raw) != nbytes:
            raise ValueError(f"{field} has {len(raw)} bytes, expected {nbytes}")
        return np.frombuffer(raw, dtype=dtype).reshape(shape)

    def _exact(self, value, shape, dtype, field):
        arr = np.asarray(value)
        expected = tuple(shape)
        if arr.shape != expected:
            raise ValueError(f"{field} shape {arr.shape} != {expected}")
        if arr.dtype.kind == "f" and not np.isfinite(arr).all():
            raise ValueError(f"{field} contains NaN or Inf")
        if dtype is None:
            if arr.dtype.kind not in "biuf":
                raise ValueError(f"{field} dtype {arr.dtype} is not numeric")
        elif arr.dtype != dtype:
            raise ValueError(f"{field} dtype {arr.dtype} != {dtype}")
        return arr


class MockStatePublisher:
    """Serve deterministic vision frames at decision_hz on ws://127.0.0.1:8765."""

    def __init__(
        self,
        contract: StateContract | None = None,
        host: str = "127.0.0.1",
        port: int = 8765,
        seed: int = 0,
    ) -> None:
        self.contract = contract if contract is not None else StateContract()
        self.host = host
        self.port = port
        self.seed = seed
        self.period_s = 1.0 / self.contract.decision_hz
        self._ready = threading.Event()
        self._thread_stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._error: Exception | None = None

    @property
    def url(self) -> str:
        return f"ws://{self.host}:{self.port}"

    def build_message(self, step: int) -> dict:
        rng = np.random.default_rng(self.seed * 1_000_003 + int(step))
        contract = self.contract
        spatial = rng.random(contract.spatial_shape).astype(contract.spatial_dtype, copy=False)
        global_vector = rng.random(contract.global_shape).astype(contract.global_dtype, copy=False)
        card = np.ones(contract.card_mask_shape, dtype=np.uint8)
        tile = np.ones(contract.tile_shape, dtype=contract.tile_dtype)
        timestamp_ms = int(step) * int(round(1000 / contract.decision_hz))
        return contract.encode_message(spatial, global_vector, card, tile, timestamp_ms, "local_sim")

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._error = None
            self._ready.clear()
            self._thread_stop.clear()
            self._thread = threading.Thread(target=self._run, name="mock-state", daemon=True)
            self._thread.start()
        if not self._ready.wait(2):
            self.stop()
            raise RuntimeError("mock state publisher failed to bind")
        if self._error is not None:
            err = self._error
            self.stop()
            raise RuntimeError("mock state publisher failed") from err

    def stop(self) -> None:
        self._thread_stop.set()
        with self._lock:
            thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2)
        with self._lock:
            if self._thread is thread and (thread is None or not thread.is_alive()):
                self._thread = None

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            loop.run_until_complete(self._serve())
        except Exception as exc:
            self._error = exc
        finally:
            self._ready.set()
            loop.close()
            asyncio.set_event_loop(None)

    async def _serve(self) -> None:
        async with websockets.serve(self._handle, self.host, self.port):
            self._ready.set()
            while not self._thread_stop.is_set():
                await asyncio.sleep(0.05)

    async def _handle(self, websocket) -> None:
        step = 0
        try:
            while not self._thread_stop.is_set():
                await websocket.send(json.dumps(self.build_message(step)))
                step += 1
                await asyncio.sleep(self.period_s)
        except websockets.ConnectionClosed:
            return

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False


def main() -> None:
    publisher = MockStatePublisher()
    publisher.start()

    def _stop(signum, frame):
        publisher.stop()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    thread = publisher._thread
    try:
        while thread is not None and thread.is_alive() and not publisher._thread_stop.is_set():
            thread.join(timeout=0.2)
    finally:
        publisher.stop()


if __name__ == "__main__":
    main()
