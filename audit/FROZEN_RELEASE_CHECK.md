# Frozen release check: stable_release/v4-frozen vs current schema

Status: final. Test file: tests/test_frozen_release_schema.py (6 pass, 3 strict xfail).

## Verdict: DOES NOT MATCH

The frozen model loads and runs, and tensor shapes and heads are identical. But the frozen schema is 1.0.0 and the live one is 1.1.0, the schema checksum in the manifest does not match the committed file, and the live extractor feeds the model inputs it never saw in training.

## Schema files and versions in the repo (branch based on main 917d4d0)

| File | version |
|---|---|
| contracts/state_schema.json (live; read by contracts/validators.py, contracts/frame_validators.py, vision/state_extractor.py, serve/*) | 1.1.0 |
| stable_release/v4-frozen/state_schema.json (copy made at freeze time) | 1.0.0 |

No other state_schema file exists. Remote branch fix/extractor-schema-1.1.0 (tip 37162af "Update the schema copy to v1.1.0") carries a
contracts/state_schema.json that is byte-identical in content to main's (empty diff), so it adds no third version.
The runtime message schema_version string comes from contracts/state_schema.json, so live messages are stamped 1.1.0.

## Field-by-field diff (frozen 1.0.0 -> current 1.1.0)

| # | Field | 1.0.0 | 1.1.0 | Changes what the model receives? |
|---|---|---|---|---|
| 1 | version | 1.0.0 | 1.1.0 | No by itself. Messages stamped 1.0.0 would be rejected by the live validator, so it is a gate, not model input. |
| 2 | deck_config.universal_archetypes | 6 names | adds "spell" | No. Metadata only. |
| 3 | spatial_grid shape | [14,16,12] | [14,16,12] | No change. |
| 4 | spatial_grid channels 0..12 | same names | same names | No change in layout. |
| 5 | channel 13 text | valid_troop_placement_mask | same, plus "1 only in grid rows 8..15" | Clarified. Training env (sim/league_env.py) also sets rows 4..7 to 1 once an enemy princess tower falls; the live extractor never does (code comment says not modelled). See note A. |
| 6 | spell_channel | absent | "none: all 14 channels in use" | No. Documentation. |
| 7 | stacked_spatial_input_shape | [56,16,12] | [56,16,12] | No change. |
| 8 | global_vector shape | [20] | [20] | No change. |
| 9 | gv[0] elixir | elixir_norm 0..1 | elixir / 10 | Clarification only (matches env). |
| 10 | gv[1] match time | match_time_norm | elapsed seconds / 180, capped 1.0 | Clarification. Live extractor follows it. |
| 11 | gv[4..7] hand ids | int 0..7 or -1 | same, "-1 for an empty slot" | Clarified. Live extractor also writes -1 for unreadable or not-in-deck cards. See note B. |
| 12 | gv[8..11] costs | cost/10 | adds "0.0 for an empty slot" | Clarification. |
| 13 | gv[12] next card | int 0..7 | adds "-1 when unreadable or not in the deck" | NEW value the model never saw in training (env always writes 0..7). |
| 14 | gv[13..18] towers | "ally_left_right_king_hp" / "enemy_left_right_king_hp" | explicit order: ally left, right, king; enemy left, right, king | Same slots, same order. Wording only. |
| 15 | gv[19] since last play | elapsed_since_last_play_norm | seconds since last play / 10, capped 1.0 | Clarification (env uses ticks_since_play / PLAY_NORM_TICKS). |
| 16 | action_spec.action_zone | absent | new block: message field action_zone_xy, order [row, col], rows 0..7, cols 0..11, troop rows 4..7, spell rows 0..7, 8x12 -> 16x12 mapping | No change to model output heads. It pins the meaning of the output (row, col). |
| 17 | head_1_card_choice | 5 choices | 5 choices + message_field action_card_slot | No change. |
| 18 | head_2 mask_rule | valid_troop_placement_mask | legal_tile_mask (troops rows 4..7 only, spells anywhere) | Same rule, renamed field. |
| 19 | legality_mask_rule | cost > elixir | adds "or slot is empty; slot 0 always legal" | Serving-side mask, not model input. |
| 20 | runtime messages schema_version | 1.0.0 | 1.1.0 | Gate only. |
| 21 | policy_to_executor_and_ui | no note | adds "_action_zone_xy: holds [row, col], not [x, y]" | No change. |

Heads (card 5, zone 96, win, enemy elixir) and tensor shapes are identical. Counting only structure, 1.0.0 and 1.1.0 agree.

Notes
- A: channel 13 live vs training differ (enemy pocket unlock). Small, only matters after a princess tower falls.
- B: see the live-pipeline findings below.

## Manifest and model checks (recomputed)

| Item | Manifest | Recomputed | Result |
|---|---|---|---|
| model.pt sha256 | d1bbcd73...5343 | same | OK (3,574,249 bytes) |
| config.yaml sha256 | d132b5ec...e2f09 | same | OK |
| state_schema.json sha256 | fca130fb...d8e | a86fe11e...b4d8e on the committed (LF) file | MISMATCH. The manifest hash equals the file with CRLF line endings, so the content is the same and only line endings differ (hash taken on Windows, git stores LF). |
| strict load of model.pt into ml.league_model.build_model(variant "final") | | load_state_dict(strict=True) succeeds | OK |
| parameter count | 888521 | 888521 | OK |

Other manifest facts: git_sha 56b0ff4 exists in this clone but is not on any branch, git_branch feat/integrate-slice1-verified, git_dirty true. The freeze came from uncommitted code, so the exact source cannot be reproduced from git.

## Live pipeline test (real code path)

Frames from vision/fixtures go through vision/state_extractor.Extractor, then message(), then serve/league_policy_server.PolicyEngine (validators, frame stack, model, output validation). All 6 frames are accepted and give valid heads (card slot 0..4, zone row 0..7 and col 0..11, win_prob 0..1, enemy elixir 0..10). So nothing crashes.

But the inputs are outside what the model was trained on (strict xfail test):
- The extractor reads the phone deck (goblin_barrel, baby_dragon, mini_pekka, dart_goblin, tesla, the_log, knight, valkyrie). The schema deck is knight, archers, giant, musketeer, valkyrie, minions, fireball, arrows. Most real cards get id -1 (frames show 1 to 4 hand slots at -1; next card -1 in 4 of 6 frames). Training (sim/league_env.py) only ever wrote ids 0..7.
- Unit channels 0..11 are always zero (code comment: no archetype classifier yet). Training had units there.
- Because ids are -1, legal_card_mask is [1,0,0,0,0] in every frame, so the policy can only wait.
- Channel 13 never unlocks the enemy pocket after a tower falls (training did).

Also: the extractor and the training sim both follow the 1.1.0 layout (global_vector slots, tower order, normalisation), so layout drift is not the problem. The problem is content.

## What a re-freeze would need (not done here)
1. Decide the deck. Either the extractor learns the 8 schema cards, or the schema and model are retrained for the phone deck. Right now they disagree.
2. Add the missing unit-archetype reader in the extractor, or retrain without those channels.
3. Make channel 13 consistent between sim and extractor.
4. Commit all code first (the v4 freeze was git_dirty), then run scripts/freeze_release.py so schema_version becomes 1.1.0 and the hashes are computed on the committed bytes. Normalise line endings (add .gitattributes eol=lf for the release folder) so the manifest hash is reproducible.
5. Remove the three xfail markers in tests/test_frozen_release_schema.py; strict mode will fail loudly if they are left in after the fix.

