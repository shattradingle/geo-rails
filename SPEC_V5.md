# SPEC_V5 — Rainbolt v5 Lock-Rate, Zoom, Night Match & Clean No-Text Gate

Status: FROZEN TEST CONTRACT (2026-11-30)

## Evidence Baseline (`v6`)
- `p9_v6` (Princelet St, night/tilted): `RING` (15 steps, `$0.009846`), `match` peaked at `9` inliers (`ABSTAIN`).
- `p6_v6` (Kivioli ash hill, Estonia, rural off-road + TikTok lyrics): `RING` (14 steps, `$0.009844`), `0` matches, `8/14` steps spent on `crop`, `ocr_empty=False` because lyrics bypassed `no_text_gate`.
- `user_pic1_v3` (Vauxhall, London): `RING` (15 steps, `$0.010667`), `match` peaked at `6` inliers (`ABSTAIN`), `52` `0.0`-conf OCR noise tokens bypassed `no_text_gate`, hit `max_steps=15` without `finish`.

## Non-Goals
- No paid APIs, browser scraping, or new model downloads.
- Do not lower `_detective_gate.py` proof thresholds (`>=25` inliers, `LOCK` + `>=12`, `>=4` pose landmarks `<=50 m`, or `nominatim` + visual).
- Keep all non-test modules `<= 350` lines and functions `<= 80` lines.

## Deliverables & Contracts

### 1. Real Rectilinear Zoom on `ggpht` Fallback (`_street_render.py`, `street_api.py`)
- Add `zoom_center(image: Image.Image, fov: float, base_fov: float = 90.0) -> Image.Image` in `geo_rails/_street_render.py`:
  - Validates `10.0 <= fov <= 150.0` and `10.0 <= base_fov <= 150.0`.
  - If `fov >= base_fov - 5.0`, returns `image` unchanged.
  - Otherwise computes center-crop ratio `scale = math.tan(math.radians(fov / 2.0)) / math.tan(math.radians(base_fov / 2.0))`, crops the centered `(w * scale, h * scale)` box, and resizes back to `image.size` via `Image.Resampling.LANCZOS`.
- Apply `zoom_center(image, fov)` inside `geo_rails/street_api.py`:
  - In `_ggpht_views(...)` before `_save_ok(...)`.
  - In `_gsv_image(...)` on the `ggpht_url` fallback branch.

### 2. Collision-Free `street` & `street_walk` View Filenames (`_street_walk.py`, `_detective_tools_visual.py`)
- `_street_walk.py`:
  - Extend `StreetWalkArgs` & `parse_street_walk` with optional `pitch` (`[-45, 45]`, default `0.0`) and `fov` (`[20, 120]`, default `90.0`); pass lens args to `street_api.fetch_street_views` only when `(pitch, fov) != (0.0, 90.0)`.
  - Run each stop inside an isolated staging dir `stage = root / f"_w{walk_idx:02d}_s{step}"` and move files created directly inside `stage` up into `root / f"w{walk_idx:02d}_s{step}_{src.name}"` (leaving externally-created/mocked paths untouched so `test_v3_visual.py` remains green).
  - Keep `ctx.out_dir / "street_walk_sheet.png"` artifact path intact.
- `_detective_tools_visual.py`:
  - In `run_street`, stage `fetch_street_views` in `stage = out_dir / f"_s{seq:02d}"` and move files created directly in `stage` up into `out_dir / f"s{seq:02d}_{src.name}"` (preserving `gsv_<panoid>_*` or unique `ggpht` tiles across multi-candidate `street` calls without breaking mocked tests).

### 3. Night Contrast Boost & Two-Query Stage-2 Escalation (`match_lg.py`, `_detective_tools_visual.py`)
- `geo_rails/match_lg.py`:
  - Add `_DARK_LUMA = 80.0` and `_clahe_rgb(rgb: np.ndarray) -> np.ndarray` (LAB L-channel CLAHE `clipLimit=2.5, tileGridSize=(8, 8)`).
  - In `run_worker`, when the query image is dark (`float(target_rgb.mean()) < _DARK_LUMA`) and initial `matched.inliers < 20`, extract a cached CLAHE target feature tensor and re-match against each candidate (using CLAHE candidate as well if dark), returning the better `(matches, inliers)` result (keeping RANSAC `findHomography` `RANSAC_PX = 5.0` unchanged).
- `geo_rails/_detective_tools_visual.py`:
  - Lower `ESCALATION_MIN` from `5` to `3`.
  - In `_escalate`, rank `masked_query` against `zoomed` views, AND when `_best_crop` returns a distinct crop, also rank `crop` against `zoomed` (or original `images` if `zoomed` empty), keeping the highest `_rank_key` outcome.

### 4. Clean `ocr_empty` Intake & Loop Discipline (`_detective_intake.py`, `_detective_prompt.py`)
- `geo_rails/_detective_intake.py`:
  - Filter `_ocr_worker` tokens with `MIN_OCR_CONF = 0.40` and `MIN_ALNUM_CHARS = 2`; put filtered-out count in `"ignored_count"`.
  - Detect pure lyric / music-player overlays (e.g., repeated-word runs like `"Na Na Na Na Na"` or parenthesized track subtitles like `"(Caught Slippin)"`) via `_is_overlay_line(text)` when no geographic clue is extracted by `ocr_clues.extract_clues`; move them into `"overlay_lines"` so `"lines"` and `"empty"` (`ocr_empty`) reflect usable physical text only.
- `geo_rails/_detective_prompt.py`:
  - Surface `overlay_lines` concisely if present (marked untrusted/non-location noise).
  - Tighten `SYSTEM_PROMPT`: max 2 crops before querying geo/spatial tools; reserve final turn for `finish` instead of hitting step cap.

## Verification Contract
1. Unit + regression tests in `tests/test_detective_v5_fixes.py` covering:
   - `zoom_center` ratios, no-op at `fov >= 85`, and `_ggpht_views` integration.
   - `street_walk` and `street` multi-call non-overwriting filenames + `pitch`/`fov` forwarding on `street_walk`.
   - `match_lg.run_worker` CLAHE dark-frame helper + fallback picking higher inliers (mocked extractor/matcher + real LAB CLAHE image transform check).
   - `_escalate` testing both `masked_query` and `_best_crop`, picking winner, and firing at `inliers == 3`.
   - `_ocr_worker` / `run_turn0_intake` rejecting `< 0.40` confidence tokens, `< 2` alnum junk, and music-lyric overlay clusters while keeping real street/shop signs (`PRINCELETSTREETEL`, `Poppin Desserts`).
2. `ruff check geo_rails tests` == 0 errors.
3. `~/.venvs/zero/bin/pytest -q` == 100% passing (all existing 527 + new v5 tests).
4. `deslop-scan .` == 0 Floor, all touched non-test files `<= 350` lines.
5. Re-run live detective evals (`p9_v7`, `p6_v7`, `user_pic1_v4`) on `openrouter/z-ai/glm-5.3-flash` (`max_steps=15`) and compare against `v6`.
