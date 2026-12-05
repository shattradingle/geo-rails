# Architecture

`geo-rails` splits **proposal** (a vision model reading visual clues) from **verification** (geometric and street-view matching). A model cannot self-grant a `CONFIRMED` pin.

## Module map (`geo_rails/`)

### Loop and proof gate
- `detective.py`: multi-turn search loop (`investigate`), parallel 2-3 action batching, mid-run role escalation, and `proof.png` output.
- `_detective_intake.py`: initial pass running OCR, cue probes, PLONK, GeoCLIP, StreetCLIP priors, person masking, and optional SerpAPI Google Lens in parallel.
- `_detective_gate.py`: proof gate (`enforce_proof_gate`). Grants `CONFIRMED` only on LightGlue/XFeat geometric `LOCK` (`>=25` inliers, or `LOCK` with `>=12` inliers), `>=4`-landmark pose resection (`<=50m` error), or an exact Nominatim match paired with a verified street-view match.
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
- `_detective_tools_visual.py` / `street_api.py` / `_street_walk.py`: HTTP street imagery (Google Street View, Panoramax, KartaView), road-bearing walks, foreground person masking (`_match_mask.py`), and DINOv2/MegaLoc + LightGlue/XFeat matching (`match.py`, `match_lg.py`, `match_xfeat.py`).
- `_detective_tools_geo.py` / `_detective_tools_spatial.py`: `overpass_ring`, `overpass_intersect` (co-located OSM feature queries), `sat_grid` (4x4 aerial scouting), `sat_scan`, `skyline` (DEM horizon matching), `sun` (solar azimuth/shadow checks), `pose`, and `triangulate`.
- `meta.py` / `data/furniture_meta.json`: 26-country street-furniture exclusion rules and hierarchical StreetCLIP country -> city scoring.

## Hard rules in code
- **No self-matching:** fetched street/satellite imagery and `ref_crops/` are rejected as `match` queries.
- **Single gate:** neither the LLM nor `_spot_snap.py` can directly set `CONFIRMED`; everything goes through `_detective_gate.enforce_proof_gate`.
- **Offline tests:** `tests/conftest.py` disables worker spawns, isolates cooldown paths, and sets `GEO_AUTO_REVERSE=0` so unit tests never hit paid APIs.
