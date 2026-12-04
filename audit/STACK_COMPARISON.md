# Stack comparison: SpatialPolicyNet (A) vs ClashRoyaleNet (B)

Status: complete. Raw per-game data: `audit/benchmarks/stack_comparison.json`. Script: `scripts/benchmark_stacks.py`.

## What exists in the repo

| | Stack A: SpatialPolicyNet | Stack B: ClashRoyaleNet |
|---|---|---|
| Code | `ml/model.py`, served by `serve/policy_server.py` (loads a TorchScript file) | `ml/league_model.py`, trained in `sim/league_env.py` (`ml/train_ppo_league.py`, `ml/train_bc.py`), served by `serve/league_policy_server.py` |
| Parameters (measured) | 3,822,567 | 888,521 |
| Trained checkpoint in the repo | **None.** `git log --all` shows only one weights file ever committed: `stable_release/v4-frozen/model.pt`. `runs/`, `export/` and `data/` hold no weights (`runs/` is git-ignored). Remote branches `slice1/spatial-policy-net` and `slice1/spatial-policy-net-dev` were fetched: no `.pt/.pth/.ts/.onnx` file in either. (The clone is shallow, so older history that was never fetched is not checked.) | `stable_release/v4-frozen/model.pt` (manifest: 888,521 params, sha256 d1bbcd73..., source `runs/ablation_suite/ablation_4_league_final/best.pt`, which is not in the repo) |
| Simulator | `sim/env_wrapper.py` (`royalesim` engine) | `sim/league_env.py` (own 2 Hz Python env) |
| Bots | `sim/scripted_opponents.py` | `sim/league_opponents.py` (same four bots, same code in both files) |

## Can they share a simulator?

Yes. Both nets take the same input: `spatial [1,56,16,12]` (4 frames x 14 channels) and `global [1,20]`, both from `contracts/state_schema.json`. Both output card logits [5], zone logits over 96 tiles, a win logit and an enemy-elixir estimate. Both sims emit the same observation dict. No input adapter is needed. The only difference is the output format (A returns a tuple, B a dict). A one-line wrapper that turns A's tuple into a dict is the only glue, and the benchmark uses it only for the untrained control below.

## The blocking problem

Stack A has no trained weights anywhere reachable. README says it "ships", but there is nothing to run. So a trained-A vs trained-B comparison is **not possible**. To make one, someone must train SpatialPolicyNet (no training script targets it except `ml/train_bc.py`, which imports from `ml/league_model.py`, so a new training loop or a model switch would be needed) or find the weights file the team may hold outside git.

What was done instead: Stack B (trained) is benchmarked against baselines. Untrained (random-weights) versions of both nets are included as controls, so we can see whether training moved B above what an unlearned net scores. The untrained A row says nothing about how good A could become.

## Method

- Simulator: `sim/league_env.py` (`ClashRoyaleEnv`), the env Stack B was trained in. Our player is side 0, the bot is side 1.
- Same 100 seeds for every row: game i uses env seed 1000+i and bot RNG seed 5000+i. **N = 100 games per row** (the target; the whole run took about 3 minutes, so 100 was easy to hit).
- Trained B is played through the shipped serving code (`serve.league_policy_server.PolicyEngine`): 4-frame stack, GRU memory carried between steps, legal-move masking, argmax (deterministic) actions. No adapter was needed.
- Opponents: Passive, BridgeSpam, HeavyBeatdown, Random (all in `sim/league_opponents.py`) and a Do-nothing bot that always waits.
- Win = more crowns at the end of the match (the env's own rule, `info["win"]`). Equal crowns at the end = draw (not counted as a win). 0 crashes, 0 illegal actions in all 3,500 games.
- Win rate comes with a Wilson 95% confidence interval (the range the true win rate plausibly lies in, given only 100 games). Two rows are called different only if their ranges do not overlap, and I also ran a two-proportion z-test (p < 0.05) for the pairs discussed.
- Control rows: B and A with random (untrained) weights, a random-play bot as the player, and a do-nothing player. Sensitivity rows: the same trained B weights with sampled instead of argmax actions, and with GRU memory reset every step.

## Win rate against each opponent (wins/losses/draws, then win % with [95% range]), N = 100 per cell

| Player | Passive | BridgeSpam | HeavyBeatdown | Random | Do-nothing |
|---|---|---|---|---|---|
| **B trained (frozen v4)** | 10W/87L/3D: 10% [6-17] | 13W/85L/2D: 13% [8-21] | 16W/84L/0D: 16% [10-24] | 34W/65L/1D: 34% [25-44] | 82W/0L/18D: 82% [73-88] |
| B untrained (control) | 14W/84L/2D: 14% [9-22] | 18W/82L/0D: 18% [12-27] | 9W/91L/0D: 9% [5-16] | 43W/57L/0D: 43% [34-53] | 99W/0L/1D: 99% [95-100] |
| A untrained (control; NOT a trained Stack A) | 2W/98L/0D: 2% [1-7] | 11W/89L/0D: 11% [6-19] | 6W/94L/0D: 6% [3-12] | 15W/85L/0D: 15% [9-23] | 76W/0L/24D: 76% [67-83] |
| Random-play bot | 6W/93L/1D: 6% [3-12] | 33W/67L/0D: 33% [25-43] | 11W/89L/0D: 11% [6-19] | 46W/54L/0D: 46% [37-56] | 100W/0L/0D: 100% [96-100] |
| Do-nothing | 0W/100L/0D: 0% [0-4] | 0W/100L/0D: 0% [0-4] | 0W/100L/0D: 0% [0-4] | 0W/100L/0D: 0% [0-4] | 0W/0L/100D: 0% [0-4] |
| B trained, sampled actions | 15W/81L/4D: 15% [9-23] | 28W/71L/1D: 28% [20-37] | 28W/72L/0D: 28% [20-37] | 51W/49L/0D: 51% [41-61] | 100W/0L/0D: 100% [96-100] |
| B trained, no GRU memory | 8W/86L/6D: 8% [4-15] | 11W/87L/2D: 11% [6-19] | 16W/84L/0D: 16% [10-24] | 33W/66L/1D: 33% [25-43] | 80W/0L/20D: 80% [71-87] |

## Speed (CPU, 1 thread, 500 forward passes after 30 warm-up, machine idle)

| Model | Parameters | p50 | p95 | max |
|---|---|---|---|---|
| ClashRoyaleNet (Stack B) | 888,521 | 1.10 ms | 1.67 ms | 2.49 ms |
| SpatialPolicyNet (Stack A) | 3,822,567 | 1.41 ms | 2.30 ms | 4.65 ms |

Both are far under the contract's 15 ms budget. This times the bare network on random input, not the full serving path (masking, per-slot zone decoding). Speed does not separate the stacks in any way that matters.

## Verdict

1. **Stack A vs Stack B cannot be compared on playing strength.** Stack A has no trained weights in the repo, so there is nothing to play. Nothing here says A is better or worse than B once trained.
2. **Trained Stack B is not shown to beat anything it should beat.** Against Passive, BridgeSpam, HeavyBeatdown and Random it wins 10%, 13%, 16% and 34% of games.
   - Its ranges overlap the random-play bot on Passive (6-17 vs 3-12), HeavyBeatdown (10-24 vs 6-19) and Random (25-44 vs 37-56). Against BridgeSpam the random bot is better (33% vs 13%, p = 0.0008).
   - Its ranges overlap B with random weights on all four real bots (z-tests p = 0.13 to 0.38). So **there is no evidence in this data that training taught B anything useful**, and the earlier "Final 33% vs scripted 25%" claim is not supported: the same model wins 10-16% against the three scripted bots here.
   - Against Do-nothing it wins 82% and draws 18%, while the random-play bot wins 100% and untrained B 99%. Trained B is significantly worse than both (p < 0.001) because it often fails to finish a defenceless opponent.
   - Sampling actions instead of argmax gives higher numbers (e.g. 28% vs BridgeSpam) but still sits at or below the random-play bot, so I do not claim learning from it. Dropping GRU memory changes nothing measurable.
3. **Untrained A scored lower than untrained B** on Passive, Random and Do-nothing (p < 0.01). That reflects random-weight luck of one seed each, not the quality of either design, and should not be used to rank the stacks.

## Limitations

- No trained Stack A: the main question is unanswered. The simulator and bots are Stack B's own, so any later A-vs-B test inside it favours B's home ground; `sim/env_wrapper.py` (royalesim engine) was not used and B was not tested on it.
- One checkpoint of B (v4-frozen) and one seed of random initialisation per control, so the controls are single draws.
- 100 games per cell gives ranges of roughly +/-9 points near 50%; differences smaller than about 15 points between two cells will not be visible. The same 100 seeds are used in every row, so rows are paired by seed, but the z-tests above treat them as independent (conservative-to-neutral).
- Games end at 480 steps maximum; draws are shown separately and are not counted as wins. Scoring draws as half a win is in the JSON (`score_rate_draw_half`) and does not change the conclusions.
- The bots are simple scripts, not strong players; none of this says how either stack does against a human or on real Clash Royale.
- Latency is bare-network, single thread, on a 2-CPU machine, not the 4-thread laptop numbers in the README.
- The b_trained_* sensitivity rows were run after seeing the main result, so they are exploratory.

## Tests

`pytest -q sim tests`: 170 passed, 1 skipped on an idle machine. An earlier run with the benchmark running at the same time failed `tests/test_ml_pipeline.py::test_cpu_p95_latency_under_15ms` (17.1 ms) because of CPU contention; it passes when the machine is idle.

## What it would take to pick a stack on evidence

1. Obtain or train a Stack A checkpoint (about 3.8M parameters) and export it as the TorchScript file `serve/policy_server.py` expects.
2. Re-run `python scripts/benchmark_stacks.py` with an `a_trained` agent added (the input shapes already match, and the output wrapper exists for the untrained control).
3. Before either ships, find out why trained B does not beat random play (the repo's own `audit/BENCHMARK_REPORT.md` shows the same: ablation 4 at 0.0 win rate with 2 episodes).
