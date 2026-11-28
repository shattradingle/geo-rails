# `geo_rails` v2 — Code Review, Git-Dig Audit & Upgrade Spec

> Reviewed directly against `/tmp/geo-rails` on 2026-11-28.
> Target: close the remaining ~20–25% gap (75% -> 90%+ Rainbolt / OSINT-grade) within this box's real hardware budget (**12 CPU cores, 15 GiB RAM / ~4.2 GiB free, CPU-only `aidet` PyTorch, no GPU VRAM reliance**).

---

## 1. Codebase Review (Real Bugs & Debt Found)

1. **Factually wrong UK meta (`geo_rails/data/furniture_meta.json:11`):**
   - `United Kingdom.plates` is `["long_white_front_rear"]`. UK rear plates are **yellow** (`white_front_yellow_rear`). That actively mis-excludes UK vs Ireland/France/Germany.
   - Coverage is only ~15 countries, zero sub-regional data (calling codes, plate prefixes, area codes, UK borough/US state meta), and `meta.py` requires manual `--cues` instead of extracting OCR/visual cues automatically.
2. **Pre-rank refinement bug (`geo_rails/loop.py:46-57, 100`):**
   - `refined = refine_points(reply.pins) if refine else []` expands `reply.pins[:3]` **before** scoring candidates. That wastes 24 Street View captures on arbitrary Overpass ordering instead of refining the top-3 visual matches after Pass 1.
3. **Disconnected stages (`geo_rails/loop.py`):**
   - `run_loop` only runs `cluster -> sweep -> match`. It skips `crops.py` (person masking), `meta.py`, `satellite.py`, `reverse.py`, `video.py`, and does zero OCR even though `rapidocr_onnxruntime` + `tesseract` are already installed in `~/.venvs/zero`.
4. **20x slow + 500 MB RAM Street View path (`geo_rails/streetview.py:42-48, 117-125`):**
   - Launches headless Chromium (`swiftshader`) for Maps WebGL and even uses Playwright to screenshot a raw JPEG URL (`geo0.ggpht.com/cbk`).
   - Throws away exact `panoid`, snapped road coords, street name, capture date, FOV, and coverage pre-filtering.
5. **Broken score calibration + no abstention (`geo_rails/match.py:22-25`):**
   - `INLIER_SATURATION = 40.0` was tuned for weak SIFT; `LightGlue` produces 200–600 inliers on true matches, so noisy 40-inlier distractors saturate to `1.0`.
   - Vanilla `facebook/dinov2-small` CLS scores unrelated streets around `0.65–0.75`, compressing margin.
   - Zero abstention gate: `rank_candidates` always returns a `#1` pin even when `inliers < 15` and margin is flat.
6. **Orphaned & uncommitted code in repo (`git status`):**
   - `geo_rails/geoclip.py` + `_geoclip_{assets,torch,types}.py` (**713 lines**, untested, unused outside `embed.py` registry).
   - `geo_rails/street_api.py` (**361 lines — exceeds 350L cap**, untested, zero callers).
   - `scripts/gh_prior_art.py` untracked scratch; whole v1 repo still uncommitted (`user.name`/`user.email` unset).

---

## 2. Git-Dig Findings (Verified Repos, Licenses & Live Probes)

### Adopt / Port
| Source | License | Stars / Pulls | What we steal | Live status on this box |
|---|---|---|---|---|
| **[Oldcircle/geo-sleuth](https://github.com/Oldcircle/geo-sleuth)** | MIT | 7,787★ (2026-11-25) | Direct-HTTP `gsv.py` (`SingleImageSearch` + `streetviewpixels-pa` + `photometa` coverage), `board.py` (evidence/exclusion ledger), `sun.py` (NOAA solar/shadow/dish math), `pose.py` (≥4-point LM camera resection), `terrain.py` (AWS Terrarium DEM skyline solver), `sat_scan.py` (CLIP aerial grid search), `osm.py` geometry cmds, `data/` + `regions/` packs | **All 5 endpoints HTTP 200 verified live** (`SingleImageSearch`, `ggpht cbk`, `photometa/ac/v1`, AWS Terrarium DEM, `mt1.google.com` sat) |
| **[gmberton/MegaLoc](https://github.com/gmberton/MegaLoc)** | MIT | 333★ / 93k HF pulls | Universal VPR descriptor (DINOv2 + Sinkhorn Optimal Transport) replacing vanilla `dinov2-small` CLS | Clean PyTorch + HF weights (`gberton/MegaLoc`), runs in `aidet` venv |
| **[VicenteVivan/geo-clip](https://github.com/VicenteVivan/geo-clip)** | MIT | 422★ (2026-11-17) | Continuous global `(lat, lon)` prior (100k GPS gallery + RFF encoder) — fixes `StreetCLIP`'s closed-city-list blind spot | Already half-written in orphaned `geo_rails/geoclip.py`; audit, test & wire |
| **[verlab/accelerated_features](https://github.com/verlab/accelerated_features) (`XFeat`)** | Apache-2.0 | 1,770★ | Tiny (~2.6 MB) fast local matcher for CPU Stage-1 screening on 50–100 captures before `LightGlue` on top-10 | Lightweight PyTorch, ideal for CPU-only `aidet` |
| **Local `rapidocr_onnxruntime`** | Apache-2.0 | Installed | Multi-script OCR on signs/plates/shopfronts during intake | **Already installed in `~/.venvs/zero`** |

### Rejected / Deferred (Why)
- `sparkyniner/Netryx-Astra-V2-Geolocation-Tool` (1,118★, no license): wraps `MegaLoc`/`MixVPR`/`MASt3R`; `MASt3R` exceeds our 4.2 GiB free RAM budget on CPU. Pull `MegaLoc` (MIT) directly instead.
- `Skyy93/Sample4Geo` (172★, no license): needs aligned panoramas/polar warps; `sat_scan.py` + `osm.py` gives much higher ROI on phone photos.
- `facebookresearch/OrienterNet` (584★): heavy rasterized-OSM + GPU inference pipeline; direct-HTTP GSV + `MegaLoc` + `LightGlue` beats it on CPU.
- `imageomics/bioclip-2` (249k HF pulls): defer to P3 optional rural flora species narrowing.

---

## 3. Concrete Upgrade Spec (`geo_rails` v2)

### Phase A — Cleanup, Bug Fixes & Direct-HTTP GSV (Highest ROI, ~0 MB new weights)
1. **Audit/split or replace orphaned files + commit v1 baseline:**
   - Inspect `geo_rails/street_api.py` (361L): either refactor to ≤300L and wire as primary GSV backend with tests, or replace cleanly with `gsv_http.py`.
   - Archive/delete `scripts/gh_prior_art.py` to `_archive/` if unused. Commit clean baseline under `shattradingle`.
2. **Direct-HTTP Street View backend (`geo_rails/gsv_http.py`, wired into `streetview.py` + `sweep.py`):**
   - Pre-check Street View coverage via `photometa/ac/v1` tile before burning requests on uncovered alleys/parks.
   - Resolve exact `panoid`, snapped `(lat, lon)`, street label, and capture date via `SingleImageSearch` RPC (`HTTP 200` verified).
   - Fetch exact `(yaw, pitch, fov)` JPEG via `streetviewpixels-pa.googleapis.com/v1/thumbnail` (fallback `geo0.ggpht.com/cbk`).
   - Keep Playwright only as fallback when HTTP fails or Mapillary JS viewer is required.
   - **Target:** 10-pin 4-heading sweep (40 views) drops from ~155s + 500 MB RAM to **<8s + <40 MB RAM**.
3. **Fix `loop.py` orchestration & 2-pass refinement:**
   - Pass 0 (optional `--auto-mask`): run `crops.py` if YOLO detects person area >15% of frame; run `intake` (EXIF + `rapidocr_onnxruntime` + optional Yandex reverse) first.
   - Pass 1: sweep OSM cluster pins (deduped by snapped `panoid`!) -> rank with `match.py`.
   - Pass 2 (`--refine`): expand `±25 m` along road bearing around the **post-rank top-3 visual winners** (fixing `loop.py:100`), re-rank.
4. **Fix `data/furniture_meta.json` & add lookup tables (`geo_rails/data/` + `geo_rails/intake.py`):**
   - Fix UK plates (`white_front_yellow_rear`), add `calling_codes.json`, `driving_side.json`, and top-30 country plate/road-line/bollard profiles (ported cleanly from MIT `geo-sleuth/data/`).
   - Add `geo_rails/intake.py`: single command (`pin intake <img>`) running EXIF strip/read (`exiftool`/Pillow), `rapidocr_onnxruntime` text extraction, script/phone/plate-prefix lookup, and optional Yandex reverse search.

### Phase B — Evidence Board & Match Calibration (Stops False Pins)
1. **Candidate & Exclusion Board (`geo_rails/board.py`):**
   - Port `geo-sleuth`'s core discipline into JSON state (`board.json` per case):
     - Candidates are discrete hypotheses (never averaged to a midpoint).
     - `exclude` requires a cited artifact path + explicit coverage note (`covers`).
     - Priority queue sorts next scan target by `probability_share / scan_cost`.
     - Outputs final **confidence tier** (`CONFIRMED` / `STRONG` / `PLAUSIBLE` / `ABSTAIN`) + estimated error radius (meters) + side-by-side proof image (`evidence.py`).
2. **Upgrade visual ranking (`geo_rails/match.py`, `geo_rails/embed_vpr.py`, `geo_rails/match_xfeat.py`):**
   - Replace `dinov2-small` CLS with **`MegaLoc`** (`gberton/MegaLoc`, MIT) in `aidet` (keep `dinov2-small` fallback).
   - Fix `INLIER_SATURATION`: switch from linear `/40.0` to log/soft saturation tuned for `LightGlue` (`log1p(inliers) / log1p(250)`), so 450 inliers clearly beats 40 noisy inliers.
   - Add two-tier geometry for large sweeps (>25 candidates): `XFeat` (Apache-2.0, CPU-fast) screens all -> `LightGlue` verifies top-10.
   - Add **explicit abstention gate**: if `top1_inliers < 20` AND `vpr_sim < 0.55` (or top-1/top-2 margin `< 0.04` with `< 35` inliers), mark `ABSTAIN` instead of faking a pin.
3. **Wire & test `GeoCLIP` continuous global prior (`geo_rails/geoclip.py`):**
   - Audit existing 713 lines of untracked `_geoclip_*.py`/`geoclip.py`, add unit + smoke tests, and fuse its top-K coordinate hotspots with `StreetCLIP` + `furniture_meta` hard exclusions in `meta.py` (solves rural/non-listed towns).

### Phase C — Physics, Geometry & Non-Road Solvers (The Final 20% Rainbolt Gap)
1. **Solar / Shadow / Dish Geometry (`geo_rails/sun.py` — ~300L, zero ML weights):**
   - NOAA/Meeus solar azimuth + elevation (±0.01°).
   - Commands: `pin sun pos`, `pin sun compass` (sun/shadow pixel -> allowed camera heading ranges), `pin sun locate` (shadow ratio + time -> latitude/longitude band), `pin sun dish` (satellite dish azimuth -> hemisphere/latitude).
   - Automatically narrows `sweep.py` headings from 4 (`0,90,180,270`) to the 1–2 headings consistent with shadow direction (2–4x faster sweeps + fewer false matches).
2. **Multi-Landmark Camera Resection (`geo_rails/pose.py` — ~300L, pure `numpy`):**
   - Given ≥4 identified landmark `(pixel_x, pixel_y) <-> (lat, lon, elev_m)` pairs, solve `(cam_lat, cam_lon, height_m, heading, pitch, roll, hfov)` via Levenberg-Marquardt + leave-one-out check + Monte Carlo error radius.
   - Directly solves high-rise/window/skyline shots (like Canary Wharf / One Canada Square Floor 37) to <15 m + exact floor height.
3. **DEM Horizon / Ridgeline Solver (`geo_rails/terrain.py` — ≤350L + helper):**
   - Fetch + tile-cache AWS Terrarium DEM (`elevation-tiles-prod/terrarium/{z}/{x}/{y}.png`, HTTP 200 verified).
   - Vectorized `numpy` ray-casting from candidate viewpoints -> synthetic multi-layer ridgeline -> correlation score against extracted photo horizon.
   - Solves mountain/hill/rural shots with zero Street View coverage.
4. **Aerial Grid Scanner (`geo_rails/sat_scan.py` + Google Sat in `satellite.py`):**
   - Add Google Satellite (`mt1.google.com/vt/lyrs=s`, HTTP 200 verified) alongside Esri in `satellite.py`.
   - Split a search bbox into overlapping tiles and rank cells zero-shot with `StreetCLIP`/`SigLIP2` for distinct aerial shapes (pier, stadium, roundabout, solar farm, river bend, blue roof) so we inspect only top-5 cells.

### Phase D — Automated Street-Furniture Cue Extractor (Closing Manual `--cues`)
- Zero-shot visual cue tagger (`geo_rails/cues_auto.py`) using already-cached `StreetCLIP` (or `google/siglip2-base-patch16-224` if needed) on crops of road surface, poles, bollards, and signs -> outputs confidence-weighted cues into `meta.py` (only high-confidence cues trigger hard exclusions; medium-confidence cues apply soft log-odds weights).

---

## 4. Verification Gates (Must Pass Before Calling Any Phase Done)

| Phase | Gate | Pass Criterion |
|---|---|---|
| **A** | Live 10-pin 4-heading sweep via `gsv_http.py` | 40 views fetched in **<10s**, 0 Chromium processes, `panoid` dedupe works, Pin #1 still ranked #1 |
| **A** | `loop.py --refine` unit + live test | `refine_points` called strictly on **post-rank** top-3, not raw OSM order |
| **A** | `intake.py` on Canary Wharf (`live1`) + Mariah photo | Extracts `SEVERAL KETTLES` automatically via `rapidocr_onnxruntime` with zero manual crop |
| **B** | `MegaLoc` + calibrated `LightGlue` on night/crop stress gate + blank/unrelated distractor set | True pin #1 with wider margin than `dinov2-small`; unrelated target returns `ABSTAIN` (0 false positives) |
| **B** | `geoclip.py` blind rural UK + non-listed city test | Top-5 hotspot within 100 km without needing city in hardcoded list |
| **C** | `pose.py` on Canary Wharf (`HSBC`, `Barclays`, `O2`, `Citigroup`) | Solves One Canada Square within **<30 m** horizontal and **±15 m** height (~Floor 37) |
| **C** | `sun.py` + `terrain.py` offline synthetic + 1 real mountain/shadow photo | Unit regressions pass (`solar noon`, `across-north`, synthetic ridge recovery within 1° heading) |
| **All** | `ruff check` + `~/.venvs/zero/bin/pytest -q` + size cap check | 0 lint errors, all files ≤350L, all functions ≤80L, peak RSS <2.5 GiB |
