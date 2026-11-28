# geo_rails — Visual Map-Pinning Spec (25% -> 70% Rainbolt)

## Goal
Pin real-world locations from no-text photos and TikTok/IG clips autonomously on this box: narrow the region, query OpenStreetMap for matching physical layouts (trees, roads, bridges, junctions, furniture), pull Street View / Mapillary frames invisibly, and rank the exact spot by automated visual matching.

## Pipeline Architecture

```
input (photo / video)
  │
  ├─► 1. video.py / crops.py ──► pick sharpest low-occlusion frames + mask person + 2x lift
  │
  ├─► 2. meta.py + embed.py  ──► furniture hard-exclusions + hierarchical StreetCLIP (country -> city)
  │                              (+ audio/account side-channels if video/handle given)
  │
  ├─► 3. overpass.py         ──► OSM `around:50` spatial cluster query (road + trees + water/junction)
  │                              -> top K=20 candidate (lat, lon, bearing) pins
  │
  └─► 4. streetview.py + match.py ──► headless xvfb 4-heading capture -> DINOv2 + geometric keypoint score
                                      -> step ±25m on top 3 pins -> ranked pin + side-by-side proof
```

## Components to Build

### 1. Automated Visual Matcher + Multi-Heading Sweep (`match.py`, `streetview.py`)
- **Problem today:** `pin verify` dumps 1 heading per pin and requires manual visual inspection.
- **Upgrade:**
  - `streetview.py`: support `headings=[0, 90, 180, 270]` (or `bearing ± 30°` when road/sun angle is known) and `step_road(lat, lon, bearing, meters=25)` for refining the top 3 pins.
  - `match.py`: two-stage automated scorer against the masked target crop:
    1. **Coarse scene similarity:** `DINOv2` (via `aidet` venv) cosine similarity on masked background patches (robust to lighting/season shifts).
    2. **Geometric verification:** OpenCV SIFT/AKAZE + RANSAC homography inlier count (or LightGlue if added later) to confirm actual structural alignment (railings, rooflines, pole spacing, tree silhouettes).
- **Gate:** On a blind test of 10 London borough pins (1 real + 9 distractors) against a cropped target photo, `match.py` ranks the true pin **#1** automatically.

### 2. Real OSM Spatial Cluster Queries (`overpass.py`)
- **Problem today:** `overpass.py` tests raw tag counts in a bbox; it doesn't join co-occurring features by proximity.
- **Upgrade:**
  - Build `query_cluster(bbox, anchor_tag, nearby_tags, radius_m=50)` using Overpass `around:` filters on `overpass.openstreetmap.fr` (primary) and `maps.mail.ru` (fallback).
  - Example: find `highway=residential` ways within 40m of `natural=tree_row|wood` AND within 60m of `waterway=*|bridge=yes`, returning deduplicated `(lat, lon, road_bearing)` pins sorted by cluster tightness.
- **Gate:** Narrow a 4 km² borough bbox to `<=20` candidate pins across 3 distinct layouts (parkside road, bridge/canal road, T-junction with trees).

### 3. Regional Street-Furniture Rulebook (`data/furniture_meta.json`, `meta.py`)
- **Problem today:** `StreetCLIP` alone drops to ~14% on dark/partial frames and has no hard country/borough rules.
- **Upgrade:**
  - Structured JSON lookup of verifiable GeoGuessr-style cues: utility pole shapes, bollard styles, road line colours, driving side, licence plate proportions, kerb/pavement types, porch/railing styles, and London borough lamp/bin signatures.
  - Hard-exclusion filter: any confirmed cue eliminates incompatible regions before `StreetCLIP` + `Overpass` run.
- **Gate:** On 10 blind daytime no-text street frames, furniture rules + hierarchical `StreetCLIP` hit the right country/city on **>=8/10**.

### 4. Multi-Frame Video Picker (`video.py`)
- **Problem today:** Single TikTok screenshots are blurry, occluded by the person, and strip audio.
- **Upgrade:**
  - `ffmpeg` 1fps frame extraction -> score each frame by `(sharpness × background_area_ratio)` -> keep top 3 clearest background frames + run `profile_audio.py` on `Original Sound` automatically.
- **Gate:** On 3 test clips, auto-selected frames beat a random mid-clip frame on background visibility and person-mask cleanliness.

## Build Order (Highest Impact First)
1. **Phase 1:** `match.py` + 4-heading Street View sweep (closes the visual-verification loop immediately).
2. **Phase 2:** Overpass `around:` cluster queries + road bearing extraction (turns layout descriptions into <20 real pins).
3. **Phase 3:** `furniture_meta.json` + hierarchical `StreetCLIP` narrowing (cuts false regions before querying maps).
4. **Phase 4:** `video.py` multi-frame selector (makes TikTok/IG video inputs much stronger than screenshots).

## Hard Rails
- All browser runs invisible under `xvfb-run-safe`; zero focus theft.
- Zero CAPTCHA solving/bypassing (Lens stays manual/signed-in browser only).
- Free/local stack only: `overpass.openstreetmap.fr` / `maps.mail.ru`, local `aidet` (`torch`/`transformers`), headless Playwright.
- Honest abstention: if a dark/indoor frame has no visual match above threshold, output `unpinnable (weakest anchor: ...)` instead of guessing.
