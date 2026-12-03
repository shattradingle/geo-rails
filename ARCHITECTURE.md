# Architecture

`geo-rails` separates **proposal** (vision-language reasoning over visual clues) from **verification** (deterministic geometric and visual matching). No model can self-grant a `CONFIRMED` pin.

## Pipeline Overview

```mermaid
flowchart LR
    A["Raw Photo / Video"] --> B["Turn-0 Intake (parallel)"]
    B --> B1["OCR + Overlay Filter"]
    B --> B2["PLONK + GeoCLIP Priors"]
    B --> B3["26-Country StreetCLIP"]
    B --> B4["Conditional Google Lens (KG/Exact)"]
    B1 & B2 & B3 & B4 --> C["Evidence Board"]
    C --> D["Bounded Detective Loop (20+ Tools)"]
    D -->|"Unconfirmed at step N"| D2["Role Escalation (vision -> vision-high)"]
    D2 --> D
    D --> E["Post-Loop Close-In VPR Spot-Snap"]
    E --> F["Deterministic Proof Gate"]
    F --> G["CONFIRMED / RING / ABSTAIN + proof.png"]
```

## Module Map (`geo_rails/`)

### Orchestration & Verification
- `detective.py` — bounded multi-turn loop (`investigate`), parallel 2–3 action batching, mid-run role escalation, and artifact rendering.
- `_detective_intake.py` — deterministic Turn-0 intake running OCR, visual cue probes, PLONK, GeoCLIP, StreetCLIP hierarchical priors, person masking, and conditional SerpAPI Google Lens in parallel.
- `_detective_gate.py` — deterministic proof gate (`enforce_proof_gate`). Grants `CONFIRMED` only on real LightGlue/XFeat geometric `LOCK` (`>=25` inliers, or `LOCK` with `>=12` inliers), `>=4`-landmark pose resection (`<=50m` error), or exact Nominatim match + verified street visual match.
- `_spot_snap.py` — post-loop close-in street-view VPR + geometry snapper. Probes a bounded 5-point `110m` cross + optional `+/-45m` micro-step around non-confirmed investigated candidates; rejects `ABSTAIN` texture matches and far warps.
- `board.py` — thread-safe (`RLock`) hypothesis board tracking candidates, exclusions, evidence, and coordinate refinement.

### LLM Transport & Prompting
- `_detective_llm.py` / `_detective_llm_io.py` — role-based provider routing, strict JSON extraction with one-shot repair, rate-limit cooldown tracking, cumulative token/cost ledger, and mid-run `switch_role`.
- `_detective_prompt.py` — procedural OSINT checklist, compact board/result serialization, untrusted-data framing for OCR/Lens outputs, and no-text physics gate reminders.

### Local ML Worker (`_aidet_worker.py` / `_aidet_client.py`)
- Persistent Unix-socket daemon running PyTorch models (`plonk`, `geoclip`, `streetclip`, `vpr`, `xfeat`, `lightglue`) in an isolated venv with a bounded 2-model LRU cache, RSS ceiling, and 5-minute idle exit.
- Drops cold StreetCLIP hierarchical inference from `>45s` to `~2.4s` warm while keeping the main runtime lightweight.

### Geospatial & OSINT Tools
- `_detective_tools_lookup.py` — `crop` (with `crops/` vs `ref_crops/` separation to prevent self-match), `ocr`, `nominatim`, `web_search` (clean-TLS Bing + Wikipedia fallback), `meta_lookup` (searchable street-furniture database), `reverse` (SerpAPI Lens + cache dedupe + direct engines + Chromium fallback), `plonk`, `geoclip`.
- `_detective_tools_visual.py` / `street_api.py` / `_street_walk.py` — direct-HTTP street imagery (Google Street View, Panoramax, KartaView), road-bearing walks, foreground person masking (`_match_mask.py`), and DINOv2/MegaLoc + LightGlue/XFeat matching (`match.py`, `match_lg.py`, `match_xfeat.py`).
- `_detective_tools_geo.py` / `_detective_tools_spatial.py` — `overpass_ring`, `overpass_intersect` (co-located OSM feature queries), `sat_grid` (4x4 aerial scouting), `sat_scan`, `skyline` (DEM horizon matching), `sun` (solar azimuth/shadow constraints), `pose`, and `triangulate`.
- `meta.py` / `data/furniture_meta.json` — 26-country hard-exclusion street-furniture rulebook and hierarchical StreetCLIP country -> city scoring.

## Engineering Invariants
- **File & complexity caps:** Every non-test Python file is `<=350` lines, every function `<=80` lines, and Ruff `C901` cyclomatic complexity `<=10`.
- **Anti-self-match:** Fetched street/satellite imagery and reference crops (`ref_crops/`) are strictly rejected as `match` queries.
- **Proof-gate authority:** Neither the LLM nor `_spot_snap.py` can directly set `CONFIRMED`; every confirmation passes through `_detective_gate.enforce_proof_gate`.
- **Offline test isolation:** `tests/conftest.py` disables worker spawns, isolates cooldown paths, and sets `GEO_AUTO_REVERSE=0` so unit tests never touch external paid APIs.
