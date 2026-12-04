"""Benchmark Clash Royale policies in the SAME simulator (sim/league_env.py) against the SAME bots.

Agents:   b_trained     ClashRoyaleNet + stable_release/v4-frozen/model.pt, run through serve.league_policy_server.PolicyEngine
          b_untrained   ClashRoyaleNet, random init (control: what an unlearned net scores)
          a_untrained   SpatialPolicyNet, random init (control; NO trained checkpoint for Stack A exists in the repo)
          random_bot    sim.league_opponents.RandomBot (random legal play)
          do_nothing    always waits
Opponents: passive, bridge_spam, heavy_beatdown, random, do_nothing
Fixed seeds: game i uses env seed ENV_SEED0+i and opponent-RNG seed OPP_SEED0+i for every row.
Outcome = crowns at end (info["win"]: 1 win, 0 loss, 0.5 draw), same rule the env uses for its win reward.

  python scripts/benchmark_stacks.py --games 100 --workers 2 --out audit/benchmarks/stack_comparison.json
  python scripts/benchmark_stacks.py --time-run        # 2 games, prints seconds per game
  python scripts/benchmark_stacks.py --latency-only    # merges latency into the json
"""
from __future__ import annotations

import argparse, json, math, multiprocessing as mp, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CKPT = ROOT / "stable_release" / "v4-frozen" / "model.pt"
ENV_SEED0, OPP_SEED0, INIT_SEED = 1000, 5000, 0
AGENTS = ["b_trained", "b_untrained", "a_untrained", "random_bot", "do_nothing", "b_trained_sampled", "b_trained_stateless"]
MAIN_AGENTS = AGENTS[:5]  # sensitivity variants (sampled actions / no GRU memory) are run separately
OPPONENTS = ["passive", "bridge_spam", "heavy_beatdown", "random", "do_nothing"]
WAIT = {"action_card_slot": 0, "action_zone_xy": [0, 0]}


def wilson(k: float, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


class _SpatialAsDict:
    """Output-only translation: SpatialPolicyNet returns a tuple, PolicyEngine wants the dict. Inputs are untouched."""
    def __init__(self):
        import torch
        from ml.model import SpatialPolicyNet, load_config, set_seed
        set_seed(INIT_SEED)
        self.net = SpatialPolicyNet(load_config()).eval()
    def __call__(self, s, g):
        c, z, w, e = self.net(s, g)
        return {"card_logits": c, "zone_logits": z, "win_logit": w, "enemy_elixir": e}
    def parameters(self): return self.net.parameters()
    def cpu(self): return self
    def eval(self): return self


def make_engine(agent: str):
    import torch
    from serve.league_policy_server import PolicyEngine
    if agent == "b_trained":
        return PolicyEngine(CKPT)
    if agent == "b_trained_sampled":  # same weights, actions sampled from the policy instead of argmax
        return PolicyEngine(CKPT, deterministic=False)
    if agent == "b_trained_stateless":  # same weights, GRU memory reset every step
        return PolicyEngine(CKPT, use_recurrent_state=False)
    if agent == "b_untrained":
        torch.manual_seed(INIT_SEED)
        return PolicyEngine(None)
    if agent == "a_untrained":
        import torch.nn as nn
        class W(nn.Module):
            def __init__(s):
                super().__init__(); s.inner = _SpatialAsDict().net
            def forward(s, sp, g):
                c, z, w, e = s.inner(sp, g)
                return {"card_logits": c, "zone_logits": z, "win_logit": w, "enemy_elixir": e}
        return PolicyEngine(None, model=W())
    raise ValueError(agent)


def make_opp(name: str, seed: int):
    from sim.league_opponents import BridgeSpamBot, HeavyBeatdownBot, PassiveBot, RandomBot
    return {"passive": PassiveBot, "bridge_spam": BridgeSpamBot, "heavy_beatdown": HeavyBeatdownBot,
            "random": lambda: RandomBot(seed=seed), "do_nothing": lambda: (lambda obs: dict(WAIT))}[name]()


def play_game(agent: str, opp: str, i: int, engine=None) -> dict:
    from contracts.frame_validators import StateFrame
    from sim.league_opponents import RandomBot
    from sim.league_env import ClashRoyaleEnv
    env = ClashRoyaleEnv(opponent=make_opp(opp, OPP_SEED0 + i), seed=ENV_SEED0 + i)
    obs, info = env.reset(seed=ENV_SEED0 + i)
    if engine is not None:
        engine.reset()
    bot = RandomBot(seed=OPP_SEED0 + 7919 + i) if agent == "random_bot" else None
    done, steps, ret, illegal = False, 0, 0.0, 0
    t0 = time.perf_counter()
    while not done:
        if agent == "do_nothing":
            act = dict(WAIT)
        elif bot is not None:
            act = bot.act(obs)
        else:
            f = StateFrame(timestamp_ms=steps * 500, source="local_sim", spatial_grid=obs["spatial_grid"],
                           global_vector=obs["global_vector"], legal_card_mask=obs["legal_card_mask"],
                           legal_tile_mask=obs["legal_tile_mask"])
            out = engine.infer_frame(f)
            act = {"action_card_slot": out["action_card_slot"], "action_zone_xy": out["action_zone_xy"]}
        obs, r, term, trunc, info = env.step(act)
        ret += r; steps += 1; illegal += int(info.get("illegal_action", False))
        done = term or trunc
    w = float(info["win"])
    return {"agent": agent, "opponent": opp, "game": i, "env_seed": ENV_SEED0 + i, "steps": steps,
            "outcome": "win" if w == 1.0 else "loss" if w == 0.0 else "draw",
            "ally_crowns": int(info["ally_crowns"]), "enemy_crowns": int(info["enemy_crowns"]),
            "return": round(ret, 4), "illegal_actions": illegal, "wall_s": round(time.perf_counter() - t0, 2)}


def run_task(task):
    import torch
    torch.set_num_threads(1)
    agent, opp, n, start = task
    engine = make_engine(agent) if agent in ("b_trained", "b_untrained", "a_untrained", "b_trained_sampled", "b_trained_stateless") else None
    rows = []
    for i in range(start, start + n):
        try:
            rows.append(play_game(agent, opp, i, engine))
        except Exception as e:  # record, never hide
            rows.append({"agent": agent, "opponent": opp, "game": i, "outcome": "error", "error": f"{type(e).__name__}: {e}"})
    return rows


def summarize(games: list[dict]) -> list[dict]:
    out = []
    for a in AGENTS:
        for o in OPPONENTS:
            g = [x for x in games if x["agent"] == a and x["opponent"] == o]
            if not g:
                continue
            w = sum(x["outcome"] == "win" for x in g); l = sum(x["outcome"] == "loss" for x in g)
            d = sum(x["outcome"] == "draw" for x in g); e = sum(x["outcome"] == "error" for x in g)
            n = len(g)
            lo, hi = wilson(w, n)
            slo, shi = wilson(w + 0.5 * d, n)  # draws counted as half a win
            out.append({"agent": a, "opponent": o, "n": n, "wins": w, "losses": l, "draws": d, "errors": e,
                        "win_rate": w / n, "win_ci95": [lo, hi], "score_rate_draw_half": (w + 0.5 * d) / n,
                        "score_ci95": [slo, shi]})
    return out


def latency(passes=500):
    import torch
    torch.set_num_threads(1)
    res = {}
    sp = torch.rand(1, 56, 16, 12); gv = torch.rand(1, 20)
    from ml.league_model import build_model
    from ml.model import SpatialPolicyNet, load_config, set_seed
    for name, model in (("ClashRoyaleNet (Stack B)", build_model()), ("SpatialPolicyNet (Stack A)", (set_seed(0), SpatialPolicyNet(load_config()))[1])):
        model.eval()
        n_par = sum(p.numel() for p in model.parameters())
        with torch.inference_mode():
            for _ in range(30): model(sp, gv)
            t = []
            for _ in range(passes):
                t0 = time.perf_counter(); model(sp, gv); t.append((time.perf_counter() - t0) * 1000)
        t = np.array(t)
        res[name] = {"params": n_par, "passes": passes, "threads": 1, "p50_ms": float(np.percentile(t, 50)),
                     "p95_ms": float(np.percentile(t, 95)), "max_ms": float(t.max()),
                     "note": "bare forward() on a random [1,56,16,12]+[1,20] input; raw network only, no masking/decoding"}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "audit/benchmarks/stack_comparison.json"))
    ap.add_argument("--time-run", action="store_true")
    ap.add_argument("--latency-only", action="store_true")
    ap.add_argument("--agents", nargs="*", default=MAIN_AGENTS)
    a = ap.parse_args()
    out = Path(a.out)
    prev = json.loads(out.read_text()) if out.exists() else {}
    if a.time_run:
        for ag in AGENTS:
            t = time.perf_counter(); r = run_task((ag, "bridge_spam", 1, 0)); print(ag, r[0].get("outcome"), r[0].get("steps"), f"{time.perf_counter()-t:.1f}s")
        return
    if a.latency_only:
        prev["latency"] = latency(); out.write_text(json.dumps(prev, indent=1)); print(json.dumps(prev["latency"], indent=1)); return
    # chunk tasks into blocks of 10 games so progress is saved often and workers stay balanced
    chunk = 10
    tasks = [(ag, op, min(chunk, a.games - s), s) for ag in a.agents for op in OPPONENTS for s in range(0, a.games, chunk)]
    games = prev.get("games", [])
    done_keys = {(g["agent"], g["opponent"], g["game"]) for g in games}
    tasks = [t for t in tasks if not all((t[0], t[1], i) in done_keys for i in range(t[3], t[3] + t[2]))]
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for k, rows in enumerate(pool.imap_unordered(run_task, tasks), 1):
            games.extend(rows)
            data = {**prev, "meta": {"games_per_row_target": a.games, "env_seed0": ENV_SEED0, "opp_seed0": OPP_SEED0,
                    "checkpoint": str(CKPT.relative_to(ROOT)), "simulator": "sim/league_env.py ClashRoyaleEnv"},
                    "games": games, "summary": summarize(games)}
            out.write_text(json.dumps(data, indent=1))
            print(f"[{k}/{len(tasks)}] {time.perf_counter()-t0:.0f}s elapsed", flush=True)


if __name__ == "__main__":
    main()
