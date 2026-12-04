"""Does stable_release/v4-frozen still match the live pipeline (schema 1.1.0)?

Read-only: nothing under stable_release/ is touched.
Run: python3 -m pytest tests/test_frozen_release_schema.py -q
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from contracts.frame_validators import Validators  # noqa: E402

FROZEN = REPO / "stable_release" / "v4-frozen"
LIVE_SCHEMA = REPO / "contracts" / "state_schema.json"
FIXTURES = REPO / "vision" / "fixtures"


def _sha(path: Path, normalize_eol: bool = False) -> str:
    data = path.read_bytes()
    if normalize_eol:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads((FROZEN / "manifest.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def frozen_model():
    from ml.league_model import build_model

    cfg = yaml.safe_load((FROZEN / "config.yaml").read_text(encoding="utf-8"))
    model = build_model(variant=cfg["variant"])
    blob = torch.load(FROZEN / "model.pt", map_location="cpu", weights_only=False)
    state = blob
    if isinstance(blob, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in blob and isinstance(blob[key], dict):
                state = blob[key]
                break
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


# ---------------------------------------------------------------- checksums

def test_model_checksum_matches_manifest(manifest):
    assert _sha(FROZEN / "model.pt") == manifest["checkpoint_sha256"]
    assert (FROZEN / "model.pt").stat().st_size == manifest["checkpoint_bytes"]


def test_config_checksum_matches_manifest(manifest):
    assert _sha(FROZEN / "config.yaml") == manifest["config_sha256"]


@pytest.mark.xfail(
    strict=True,
    reason="Known mismatch: manifest hash was taken on a CRLF copy, git stores LF. Content is the same (see the next test).",
)
def test_schema_checksum_matches_manifest(manifest):
    """Exact bytes. The manifest hash was taken on a CRLF copy; git stores LF, so this can fail on a clean checkout."""
    path = FROZEN / "state_schema.json"
    got = _sha(path)
    if got != manifest["schema_sha256"]:
        crlf = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest()
        pytest.fail(
            f"state_schema.json sha256 {got} != manifest {manifest['schema_sha256']}. "
            f"Same content with CRLF line endings hashes to {crlf} "
            f"({'matches the manifest: only line endings differ' if crlf == manifest['schema_sha256'] else 'does NOT match the manifest either: content differs'})."
        )


def test_schema_checksum_matches_manifest_ignoring_line_endings(manifest):
    path = FROZEN / "state_schema.json"
    crlf = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest()
    assert crlf == manifest["schema_sha256"]


# ---------------------------------------------------------------- model load

def test_strict_load_and_parameter_count(frozen_model, manifest):
    n = sum(p.numel() for p in frozen_model.parameters())
    assert n == manifest["parameter_count"] == 888521
    assert n <= manifest["parameter_cap"]


# ---------------------------------------------------------------- live pipeline input

def _live_messages() -> list[dict]:
    """Real code path: vision/state_extractor.Extractor -> message() on the committed phone fixtures."""
    from vision.state_extractor import Extractor, load, message

    ex = Extractor()
    msgs = []
    for i, p in enumerate(sorted(FIXTURES.glob("cards_*.png"))):
        s = ex(load(p))
        if s is not None:
            msgs.append(message(s, 1000 + 500 * i))
    return msgs


def test_live_pipeline_output_is_accepted_and_heads_are_valid(frozen_model):
    from serve.league_policy_server import PolicyEngine

    msgs = _live_messages()
    assert msgs, "state extractor produced no frames from vision/fixtures"
    eng = PolicyEngine(model=frozen_model)
    for m in msgs:
        assert m["schema_version"] == Validators.SCHEMA_VERSION  # stamped by the live pipeline
        out = eng.infer(m)  # validates input, runs model, validates output
        Validators.validate_action_message(out)
        assert 0 <= out["action_card_slot"] <= 4
        r, c = out["action_zone_xy"]
        assert 0 <= r < 8 and 0 <= c < 12
        assert 0.0 <= out["win_prob"] <= 1.0
        assert 0.0 <= out["est_enemy_elixir"] <= 10.0
        assert np.isfinite(np.asarray(out["heatmap_8x12"], dtype=float)).all()


@pytest.mark.xfail(
    strict=True,
    reason="Known mismatch: the live extractor emits -1 hand/next-card ids (its phone deck is not the schema deck) and all-zero unit channels; the frozen model never saw either in training.",
)
def test_live_pipeline_inputs_are_inside_the_training_distribution():
    """The frozen model only saw hand ids 0..7 and next-card id 0..7 (sim/league_env.py), and units in channels 0..11."""
    msgs = _live_messages()
    from contracts.frame_validators import Validators as V

    problems = []
    for i, m in enumerate(msgs):
        g = np.asarray(m["global_vector"], dtype=float)
        if (g[V.G_HAND_IDS] < 0).any():
            problems.append(f"frame {i}: hand card id -1 in slots {[int(x) for x in np.flatnonzero(g[V.G_HAND_IDS] < 0)]} (training never emits -1)")
        if g[V.G_NEXT_CARD] < 0:
            problems.append(f"frame {i}: next_card id -1 (training never emits -1)")
        sp = np.frombuffer(__import__('base64').b64decode(m["spatial_grid_b64"]), dtype=np.float32).reshape(14, 16, 12)
        if not sp[:12].any():
            problems.append(f"frame {i}: unit channels 0..11 all zero (extractor has no archetype classifier)")
    assert not problems, "live input differs from what the model was trained on:\n" + "\n".join(problems)


# ---------------------------------------------------------------- schema equality

def _flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(d, list) and d and all(isinstance(x, (dict, list)) for x in d):
        for i, v in enumerate(d):
            out.update(_flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = d
    return out


def schema_differences() -> list[str]:
    a = _flatten(json.loads((FROZEN / "state_schema.json").read_text(encoding="utf-8")))
    b = _flatten(json.loads(LIVE_SCHEMA.read_text(encoding="utf-8")))
    diffs = []
    for k in sorted(set(a) | set(b)):
        if a.get(k, "<absent>") != b.get(k, "<absent>"):
            diffs.append(f"{k}: frozen={a.get(k, '<absent>')!r} live={b.get(k, '<absent>')!r}")
    return diffs


@pytest.mark.xfail(
    strict=True,
    reason="Known mismatch: v4-frozen carries schema 1.0.0, live contracts/state_schema.json is 1.1.0. "
    "Shapes and heads are equal; version, wording, action_zone block and -1 sentinels differ. "
    "Remove this marker after a re-freeze (strict=True turns an unexpected pass into a failure so it cannot be forgotten).",
)
def test_frozen_schema_equals_live_schema():
    diffs = schema_differences()
    assert not diffs, f"{len(diffs)} schema field(s) differ between v4-frozen and live:\n" + "\n".join(diffs)


def test_model_visible_shapes_agree():
    """The part of the schema that fixes tensor shapes and head sizes must agree even while wording differs."""
    a = json.loads((FROZEN / "state_schema.json").read_text(encoding="utf-8"))
    b = json.loads(LIVE_SCHEMA.read_text(encoding="utf-8"))
    for path in (
        ("frame_stack",),
        ("observation_spec", "spatial_grid", "shape"),
        ("observation_spec", "stacked_spatial_input_shape"),
        ("observation_spec", "global_vector", "shape"),
        ("action_spec", "tactical_grid_shape"),
        ("action_spec", "head_1_card_choice", "choices"),
        ("action_spec", "head_2_spatial_zone", "choices"),
        ("deck_config", "cards"),
    ):
        x, y = a, b
        for p in path:
            x, y = x[p], y[p]
        assert x == y, f"{'.'.join(path)}: frozen={x} live={y}"
