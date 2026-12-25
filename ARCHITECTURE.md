# Architecture

`geo-rails` splits **proposal** (a vision model reading visual clues) from **verification** (geometric and street-view matching). A model cannot self-grant a `CONFIRMED` pin.

## Module map (`geo_rails/`)

### Loop and proof gate
- `detective.py`: multi-turn search loop (`investigate`), parallel 2-3 action batching, mid-run role escalation, and `proof.png` output.
- `_detective_intake.py`: initial pass running OCR, cue probes, PLONK, GeoCLIP, StreetCLIP priors, person masking, and optional SerpAPI Google Lens in parallel.
- `_detective_gate.py`: proof gate (`enforce_proof_gate`). Grants `CONFIRMED` only when a candidate passes both geometric proof (LightGlue/XFeat `LOCK` with `>=12` inliers, `>=25` inliers with `vpr_sim >= 0.65`, or `>=4`-landmark pose resection `<=50m` error) and the uncalibrated `BayesianLedger` discipline (`>=2` independent positive lineages across `geometry`, `text`, `map`, `physics`, or `reference`; rival control; and zero blockers such as `same_image_copy_ref` or `competing_visual_lock`).
- `_spot_snap.py`: post-loop close-in street-view VPR + geometry snapper. Probes a 5-point `110m` cross + optional `+/-45m` micro-step around unconfirmed candidates; rejects `ABSTAIN` texture matches and far warps.
- `board.py`: thread-safe (`RLock`) hypothesis board tracking candidates, exclusions, evidence, and coordinate updates.

### LLM transport and prompts
- `_detective_llm.py` / `_detective_llm_io.py`: role-based provider routing, JSON extraction with one-shot repair, rate-limit cooldown tracking, token/cost ledger, and mid-run `switch_role`.
- `_detective_prompt.py`: OSINT checklist, compact board/result formatting, untrusted-data framing for OCR/Lens output, and physics gate reminders.

### Local ML worker (`_aidet_worker.py` / `_aidet_client.py`)
- Unix-socket daemon running PyTorch models (`plonk`, `geoclip`, `streetclip`, `vpr`, `xfeat`, `lightglue`) in an isolated venv with a 2-model LRU cache, RSS cap, and 5-minute idle exit.
- Cuts cold StreetCLIP hierarchical inference from >45s down to ~2.4s warm while keeping the main runtime light.

### Geo and OSINT tools
- `_detective_tools_lookup.py`: `crop` (keeps `crops/` and `ref_crops/` separate to block self-matching), `ocr`, `nominatim`, `web_search` (Bing + Wikipedia fallback), `meta_lookup`, `reverse` (SerpAPI Lens + cache dedupe + direct engines + Chromium fallback), `plonk`, `geoclip`.
- `_detective_tools_visual.py` / `street_api.py` / `mapillary.py` / `global_street.py` / `_street_walk.py`: HTTP street imagery across 14 sources (Google Street View, Mapillary Graph API v4 auto-tiled, Panoramax, KartaView, Apple Look Around, Streetside, Yandex, Baidu, Naver, Kakao, Mapy, Geograph, Wikimedia Commons, Já), road-bearing walks, foreground person masking (`_match_mask.py`), and DINOv2/MegaLoc + LightGlue/XFeat matching (`match.py`, `match_lg.py`, `match_xfeat.py`).
- `_detective_tools_geo.py` / `_detective_tools_spatial.py` / `_detective_tools_v3.py`: `overpass_ring`, `overpass_intersect`, `osm_corridor.py` (road bearing/bend/side scan + segment crossing), `sat_grid`, `sat_scan`, `wayback.py` (Esri Wayback historical satellite timelines + change detection), `skyline.py` + `_skyline_fit.py` (roll-aware DEM horizon matching + corridor scan + overlay proof), `shadow_finder.py` (global shadow-ratio Earth bands), `celestial.py` (lunar position/phase + twilight + day-length latitude), `pose.py`, `ray_intersect.py` (2–12 vertical-alignment rays + 80%/95% error ellipses), `photogrammetry.py` (pinhole sizing, pier-spacing resection, WGS84/GCJ-02/BD-09 datums), and `camera_calib.py` (Manhattan-world VP focal/roll/pitch calibration).
- `forensics.py` / `indoor_clues.py`: zero-network EXIF/GPS/35mm-FOV, embedded-thumbnail crop detection, filename & C2PA markers, QR/EMV/SEPA/Swiss-QR/UPI/GS1/Wi-Fi decoders, offline 50+ country fixed-standards intersection, and COPY vs SAME_SCENE vs PARTIAL classification.
- `evidence_bayes.py` / `geo_ranker.py` / `trajectory.py`: uncalibrated heuristic evidence aggregation (`calibrated=False`) with status-capped likelihood ratios, independent-lineage decay & rival-control gating; distance-aware cross-source reranking + geodesic DBSCAN; and Viterbi kinematic multi-frame trajectory solving.
- `doctor.py` / `export.py` / `mcp_server.py` / `_cli_v3.py`: readiness checks, GeoJSON/KML/offline HTML report exporters, pure-stdlib stdio MCP server (15 tools), and standard Agent Skill (`skills/geo-rails/SKILL.md`).
- `meta.py` / `data/furniture_meta.json`: 26-country street-furniture exclusion rules and hierarchical StreetCLIP country -> city scoring.

### Legacy pipelines (kept for backward compatibility)
- `detective.py` (`geo-rails investigate`) is the canonical agentic geolocation loop + proof gate.
- `solver.py` (`geo-rails solve`) is the legacy v2 fixed-stage pipeline (kept with intact imports and tests).
- `loop.py` (`geo-rails loop`) is the legacy v1 OSM-cluster -> Street View sweep -> rank loop (kept with intact imports and tests).

## Hard rules in code
- **No self-matching:** fetched street/satellite imagery and `ref_crops/` are rejected as `match` queries.
- **Single gate:** neither the LLM nor `_spot_snap.py` can directly set `CONFIRMED`; everything goes through `_detective_gate.enforce_proof_gate`.
- **Offline tests:** `tests/conftest.py` disables worker spawns, isolates cooldown paths, and sets `GEO_AUTO_REVERSE=0` so unit tests never hit paid APIs.
