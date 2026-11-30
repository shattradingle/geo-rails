# SPEC_V6 — Rainbolt 60% → 80%+: Micro-Lock Rate, Off-Road Triangulation & 50-Shot Blind Eval

Target: move from `0/3 CONFIRMED` (~60% overall, ~42% micro) to reliable geometric locks on street-viewable scenes (`p9`, `user_pic1`), off-road 2–3 ray triangulation (`p6`), zero wasted duplicate walks, expanded meta traits, and a 50-image blind global benchmark.

## Non-Goals
- No loosening `_detective_gate.py` `CONFIRMED` bar (`>=25` inliers, `LOCK` + `>=12`, `>=4` pose landmarks `<=50 m`, or `nominatim` + `>=12` inliers / verified street).
- No breaking existing `test_match.py` abstention semantics (`weak` `10` inliers / `0.01` margin and `flat` `30` inliers / `0.01` margin stay `ABSTAIN`).
- Keep non-test files `<= 350` lines and functions `<= 80` lines; no paid external APIs.

## Workstreams

### 1. Geometric Night / Domain-Shift Match Promotion (`match.py`, `_detective_tools_visual.py`, `_detective_prompt.py`)
- **Problem:** `match.py:42` returns `ABSTAIN` whenever `top1_inliers < 20 and top1_sim < 0.55`. Night/tilted queries (`p9_v7`: `15` LightGlue homography inliers, `dinov2_sim=0.365`) get flagged `ABSTAIN` (`ok=False`) even when geometry beats #2 clearly and `_detective_gate.py:117` already treats `>= 12` inliers on a Nominatim street hit as confirming.
- **Change:**
  - `geo_rails/match.py` (`classify_match_decision`): keep `< 12` inliers (`top1_sim < 0.55`) and flat margins (`margin < 0.04 and top1_inliers < 35`) as `ABSTAIN`. Promote `top1_inliers >= 12` with clear separation (`margin >= 0.04`) to `"PLAUSIBLE"` even when `top1_sim < 0.55` (domain-shift / night-vs-day geometry pass).
  - `geo_rails/_detective_tools_visual.py` (`run_match`): when `winner.inliers >= 12` (or `decision != "ABSTAIN"`) and `cand.id` matches a Nominatim hit on the board, include `"confirm_ready": True` + a `next_hint` pointing directly to `finish` (`proposed_tier: "CONFIRMED"`) instead of looping `street_walk`.

### 2. Deduplicate `street_walk` Calls & Smart Bearing Hints (`_detective_tools_base.py`, `_street_walk.py`)
- **Problem:** `p9_v8` called the exact same `street_walk(51.519776, -0.072619, bearing=90, steps=3, step_m=30)` twice (steps 3 & 5) because `street_walk` has no history cache like `run_street`.
- **Change:**
  - `geo_rails/_detective_tools_base.py`: add `WalkCacheEntry` and `walk_history: list[WalkCacheEntry]` on `ToolContext`.
  - `geo_rails/_street_walk.py`: before fetching, check `walk_history` for an entry within `<= 15 m` of `(lat, lon)`, `<= 10°` bearing delta, and matching `(steps, step_m, pitch, fov)`. On hit, return cached `view_paths` with `reused_cache=True` and a `next_hint` suggesting the opposite `(bearing + 180) % 360` or orthogonal `(bearing + 90) % 360` street axis (or `match` if unmatched).

### 3. 2–3 Landmark Bearing Triangulation for Off-Road Vistas (`pose.py`, `_detective_tools_geo.py`, `_detective_prompt.py`)
- **Problem:** Off-road vistas (`p6`: spoil heap + factory hall + TV mast; `user_pic1_v3` step 3) rarely yield 4 distinct surveyable landmarks (`ValueError: pose needs >= 4 landmarks`).
- **Change:**
  - `geo_rails/pose.py`: add `triangulate_bearings(rays, img_w, img_h, hfov_deg=60.0) -> dict`: given `2–3` landmarks with `(name, px, py, lat, lon)` (or explicit `bearing_deg` from camera or landmark-to-camera reverse rays using pixel horizontal offsets `px` to lock relative azimuth differences), solve camera `(lat, lon, heading_deg, error_radius_m)` in local ENU via weighted least-squares line intersection; reject near-collinear rays (`crossing_deg < 12°`).
  - `geo_rails/_detective_tools_geo.py` & `_detective_prompt.py`: wire `triangulate` action (or 2–3 landmark branch), upsert candidate onto `Board` with `error_radius_m` when solved (`RING` support + `sat_grid` target — never grants `CONFIRMED`, preserving `>= 4` landmark resection rule in `_detective_gate.py`).

### 4. Long-Tail Rainbolt Meta Vocabulary (`cues_auto.py`, `meta_lookup.py`, `geo_rails/data/furniture_meta.json`, `geo_rails/data/plonkit_meta.json`)
- **Problem:** `cues_auto.py` scores 7 traits over `15` countries; misses quick visual cues on guardrails, road-line dash/colour combos, pole cutouts/bases, and regional soil/roof colour.
- **Change:**
  - Extend `PROMPT_TEMPLATES` in `geo_rails/cues_auto.py` cleanly with `guardrails` (`W-beam`, `box-beam`, `wire-rope`) and `camera_era` / `surface` soft traits (`weight = 0.5`, soft reweighting only — never hard exclusions on soft traits), while preserving existing `furniture_meta.json` `15`-country schema checks (`test_meta.py`, `test_cues_auto.py`).
  - Expand `meta_lookup.py` synonyms/mappings so `cues_auto.recommended_meta_args` hits `plonkit_meta.json` `guardrails` & `utility_poles` directly.

### 5. 50-Shot Blind Global Benchmark Runner (`scripts/eval_blind.py`, `/data/evals/blind_50/manifest.jsonl`)
- **Problem:** Only tested on `3` local shots (`p9`, `p6`, `user_pic1`), so recall/precision across continents, rural roads, and night scenes is unmeasured.
- **Change:**
  - Create `/data/evals/blind_50/manifest.jsonl` (`50` curated CC0/Panoramax/local blind pins stratified across: UK/EU urban `10`, Euro/Baltic rural `10`, Americas `10`, Asia/Oceania `10`, night + off-road `10`, with verified `(gt_lat, gt_lon, tags)`).
  - Create `scripts/eval_blind.py` supporting `--dry-run` (deterministic offline manifest + scorer checks) and `--live --limit N --model ...` outputting:
    - median distance error (m / km), `< 100 m` %, `< 1 km` %, `< 25 km` %, `CONFIRMED` rate, false-`CONFIRMED` precision (`CONFIRMED` > `250 m` from GT), mean steps, mean `$` cost, and per-tag breakdown.

## Verification & Exit Criteria
1. Unit tests (`tests/test_detective_v6_fixes.py`):
   - `classify_match_decision` promotes `>= 12` inliers + `margin >= 0.04` even at `dinov2_sim=0.36`, while keeping `10` inliers / `0.01` margin and `30` inliers / `0.01` margin at `ABSTAIN`.
   - `run_match` sets `confirm_ready=True` when Nominatim candidate reaches `>= 12` inliers.
   - `street_walk` hits cache on duplicate `(lat, lon, bearing, steps, step_m)` and returns rotated axis `next_hint`.
   - `triangulate_bearings` recovers camera `(lat, lon)` within `<= 25 m` on synthetic 2–3 ray geometry and rejects collinear rays (`< 12°`).
   - `cues_auto` + `eval_blind.py --dry-run` schema/metric math passes offline.
2. `ruff check geo_rails tests scripts` == `0` errors.
3. `~/.venvs/zero/bin/pytest -q` == `100%` pass (existing `542` + new v6 tests).
4. `deslop-scan .` == `0` Floor, touched non-test files `<= 350` lines.
5. Live targets on v6 (`p9`, `p6`, `user_pic1` + 50-shot blind run):
   - `p9` reaches **`CONFIRMED`** (`>= 12` inliers + Nominatim visual lock).
   - `blind_50`: `< 25 km` **>= 75%**, `< 1 km` **>= 45%**, `< 100 m` / `CONFIRMED` false-positive rate **< 5%**.
