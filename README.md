# geo-rails

An autonomous visual geolocation engine that pins raw photos to exact street coordinates with verified visual proof — no EXIF, no metadata.

> **Core design rule:** models propose, deterministic geometry confirms. A vision-language model can never self-grant `CONFIRMED`; every lock must pass LightGlue/XFeat geometric verification, multi-landmark pose resection, or an exact Nominatim match backed by verified street imagery.

## How It Works

```mermaid
flowchart LR
    A["Raw Photo / Video"] --> B["Turn-0 Intake (Parallel)"]
    B --> C["Hypothesis Board"]
    C --> D["Bounded Detective Loop"]
    D -->|"Unconfirmed at step N"| E["Mid-Run Role Escalation"]
    E --> D
    D --> F["Close-In Street VPR Spot-Snap"]
    F --> G["Deterministic Proof Gate"]
    G --> H["CONFIRMED / RING / ABSTAIN + proof.png"]
```

1. **Deterministic Turn-0 Intake (`_detective_intake.py`)** — runs in parallel before the first LLM turn:
   - OCR with lyric/UI-chrome overlay filtering
   - Automatic street-furniture cue probes (`cues_auto`)
   - **PLONK** diffusion geolocation + **GeoCLIP** global priors
   - **26-country hierarchical StreetCLIP** (`meta.py` -> `furniture_meta.json`) hosted in a warm Unix-socket PyTorch daemon (`_aidet_worker.py`, `~2.4s` warm)
   - Foreground person masking (`_match_mask.py`) so selfies/subjects don't poison visual matching
   - Conditional **Google Lens** reverse search (`_reverse_serpapi.py`) when OCR has weak/no text — injects only high-precision Knowledge Graph / `[exact]` hits into Turn 0 and caches results to prevent duplicate credits
2. **Bounded Detective Loop (`detective.py`)** — vision-LLM orchestrates 20+ specialized OSINT & geospatial tools (`crop`, `ocr`, `nominatim`, `web_search`, `meta_lookup`, `reverse`, `overpass_ring`, `overpass_intersect`, `sat_grid`, `sat_scan`, `skyline`, `sun`, `street`, `street_walk`, `match`, `pose`, `triangulate`, `exclude`).
   - Supports **hybrid escalation** (`--escalate-role vision-high --escalate-step 6`): fast cheap models resolve clear street scenes in 3–9 steps (`~$0.004/pin`), while hard/rural pins automatically escalate mid-run to a stronger vision model.
3. **Close-In VPR Spot-Snap (`_spot_snap.py`)** — when a run finishes on a neighbourhood-level `RING` candidate, probes a bounded 5-point `110m` street-view cross (Google Street View, Panoramax, KartaView) + `+/-45m` micro-step along the winning heading, snapping coordinates only on strict geometric/VPR agreement.
4. **Hard Proof Gate (`_detective_gate.py`)** — independently verifies the trace before emitting `CONFIRMED`, `RING`, or `ABSTAIN`, and renders a side-by-side `proof.png`.

## Benchmarks

Evaluated on a 50-pin global blind benchmark (`blind_50`: 10 urban Europe, 10 rural Baltics/Eastern Europe, 10 Americas, 10 Asia-Oceania, 10 night/offroad) and its 10-pin stratified slice (`slice_10`, 2 pins per stratum). No EXIF, no metadata, no ground-truth hints.

### Full 50-Pin Blind Benchmark (`blind_50`)

| Version / Mode | Located | `<50 m` | `<100 m` (Spot) | `<1 km` (Street) | `<25 km` (City) | `CONFIRMED` (Prec) | Cost / Pin |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v8` baseline (`glm-5.3-flash`) | 31/50 | — | 20.0% | 44.0% | 50.0% | 18.0% (77.8%) | $0.0045 |
| `v10` loop + gate fixes (`glm-5.3-flash`) | 43/50 | — | 22.0% | **54.0%** | 64.0% | **24.0%** (83.3%) | $0.0064 |
| `v11` all Turn-0 rails (`glm-5.3-flash`) | **50/50** | — | 14.0% | 50.0% | **70.0%** | 10.0% (60.0%) | $0.0084 |
| `v14b` **hybrid (Flash -> Gemini 3.8)** | **50/50** | **28.0%** | **30.0%** | 46.0% | 60.0% | 22.0% (**90.9%**) | $0.0398 |

#### `v14b` Hybrid Stratum Breakdown (`blind_50`, $1.99 total)

- **Urban (`n=31`):** `32.3%` `<100 m` · `58.1%` `<1 km` · `74.2%` `<25 km` · `29.0%` `CONFIRMED`
- **Rural (`n=15`):** `26.7%` `<100 m` · `26.7%` `<1 km` · `33.3%` `<25 km` · `13.3%` `CONFIRMED`
- **Offroad (`n=8`):** `25.0%` `<100 m` · `25.0%` `<1 km` · `50.0%` `<25 km` · `12.5%` `CONFIRMED`
- **Night (`n=5`):** `20.0%` `<100 m` · `20.0%` `<1 km` · `60.0%` `<25 km` · `20.0%` `CONFIRMED`
- **Precision-vs-recall tradeoff:** `v14b` hybrid more than doubles `<100 m` exact locks over `v11` (`14% -> 30%`, with `28%` within `50 m` and `90.9%` confirmed precision), while `v11` Flash scores higher `<25 km` (`70%` vs `60%`) because it falls back to regional Turn-0 PLONK/GeoCLIP centroids more often instead of committing to specific street hypotheses.

### 10-Pin Stratified Slice (`slice_10`, `v11 -> v14b`)

| Run | `<100 m` (Spot) | `<1 km` | `CONFIRMED` | Confirmed Precision | Cost / Pin |
|---|---:|---:|---:|---:|---:|
| `v11` (`glm-5.3-flash`) | 20.0% | 50.0% | 10.0% | 100.0% | $0.0081 |
| `v14` (`gemini-3.8-flash`) | **40.0%** | 50.0% | 20.0% | 100.0% | $0.0736 |
| `v14b` (**hybrid Flash -> Gemini 3.8**) | **40.0%** | 40.0% | **40.0%** | **100.0%** | **$0.0395** |

On `v14b` hybrid (`$0.395` total across 10 pins), all 4 confirmed pins landed within **0–29 m** (`b01` 0 m, `b03` 0 m, `b26` 29 m, `b38` 0 m).

## Quickstart

### Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
# Optional local ML priors + geometric matchers (PLONK, GeoCLIP, StreetCLIP, DINOv2, LightGlue/XFeat):
pip install -e ".[ml]"
```

### Configuration

Configure provider roles in `llm_roles.json` (point `GEO_LLM_ROLES_PATH` to your file) and export your API key:

```bash
export OPENROUTER_API_KEY="sk-or-..."
# Optional: enables Turn-0 high-precision Google Lens reverse lookup
export SERPAPI_API_KEY="..."
# Optional: set to 0 to disable Turn-0 Google Lens calls
export GEO_AUTO_REVERSE=1
```

### Run an Investigation

```bash
python -m geo_rails.pin investigate photo.jpg --out ./out_run --max-steps 16
```

### Run the Blind Evaluation Harness

```bash
# Offline manifest and metric validation
python scripts/eval_blind.py --dry-run

# Live run with mid-run hybrid escalation
python scripts/eval_blind.py --live --limit 10 --max-steps 16 \
  --model vision --escalate-role vision-high --escalate-step 6 \
  --workers 2 --out-root ./runs
```

## Development & Quality Gates

- **Architecture invariants:** see [ARCHITECTURE.md](ARCHITECTURE.md).
- **Strict module hygiene:** every non-test Python file is `<=350` lines, every function `<=80` lines, and Ruff cyclomatic complexity `C901 <= 10`.

```bash
ruff check geo_rails tests scripts
pytest -q
```
