# geo-rails

GeoRails investigates where a photo was taken. It can return a supported area (`RING`), a corroborated pin (`CONFIRMED`), or `ABSTAIN`. An abstention may retain a candidate for review. Never display that candidate as a located result.

A confirmation requires a visual match or landmark resection plus independent evidence. The current implementation checks high-confidence query OCR against a mapped name for the same location. A copy of the input, an unresolved competing lock or a blocking ledger verdict prevents confirmation. Ledger scores are heuristic and have no empirical probability calibration.

## How it works

1. **Initial pass (`_detective_intake.py` + `forensics.py`)** runs in parallel before the first LLM turn:
   - Zero-network EXIF/GPS/35mm-FOV, UTC-offset longitude band, embedded-thumbnail crop/edit mismatch, filename timestamp, and C2PA/AI provenance checks (`forensics.py`)
   - OCR with overlay/UI text filtering + QR/barcode/EMV/SEPA/Swiss-QR/UPI/GS1/Wi-Fi payload decoders (`indoor_clues.py`)
   - Offline 50+ country fixed-standards intersection (plugs, voltage, frequency, driving side, currency, emergency numbers)
   - Street-furniture clue probes (`cues_auto`), PLONK + GeoCLIP global priors, and 26-country hierarchical StreetCLIP (`meta.py` / `furniture_meta.json`) in a warm Unix-socket PyTorch worker (`_aidet_worker.py`, ~2.4s warm)
   - Foreground person masking (`_match_mask.py`) and COPY vs SAME_SCENE vs PARTIAL reverse-image provenance gating
   - Optional Google Lens reverse lookup (`_reverse_serpapi.py`) when OCR finds little or no text, keeping only exact/KG hits and caching results
2. **Search loop (`detective.py`)**: the vision model queries 30+ deterministic tools across 14 street-view networks (Google Street View, Mapillary Graph API v4 auto-tiled, Panoramax, KartaView, Apple Look Around, Streetside, Yandex, Baidu, Naver, Kakao, Mapy, Geograph, Wikimedia Commons, Já), Esri Wayback historical satellite timelines + change detection (`wayback.py`), roll-aware DEM skylines + terrain corridor scans (`skyline.py`), global ShadowFinder bands (`shadow_finder.py`), lunar/twilight celestial math (`celestial.py`), 2–12 vertical-alignment ray intersections with 80%/95% error ellipses (`ray_intersect.py`), evenly-spaced pier/pole camera resection + China WGS84/GCJ-02/BD-09 datum conversion (`photogrammetry.py`), Manhattan-world vanishing-point camera calibration (`camera_calib.py`), OSM road-bend/corridor matching (`osm_corridor.py`), GeoRanker distance-aware reranking + geodesic DBSCAN (`geo_ranker.py`), and Viterbi multi-frame trajectory solving (`trajectory.py`).
   - Supports mid-run escalation (`--escalate-role vision-high --escalate-step 6`): a cheap fast model handles easy street scenes in 3-9 steps (~$0.004/pin), and hard/rural scenes escalate to a stronger vision model.
3. **Close-in street snap (`_spot_snap.py`)**: if the loop ends on a neighborhood `RING` candidate, it checks a 5-point 110m cross of street imagery plus a +/-45m step along the best heading, snapping only on geometric/VPR spatial consensus (`_snap_consensus.py`).
4. **Proof gate & export (`_detective_gate.py`, `evidence_bayes.py`, `export.py`)**: enforces geometric confirmation plus status-capped Bayesian likelihood ratios, independent-lineage checks, and rival-control gating; writes `proof.png` and exports RFC 7946 GeoJSON, Google Earth KML, and standalone offline HTML reports.

## Agent Skill & Native MCP Server

- **Health check:** `geo-rails doctor [--network]`
- **Native stdio MCP server (15 deterministic OSINT/physics tools):** `geo-rails mcp` (zero extra MCP dependencies; works with Claude Code, Cursor, Codex, Gemini CLI, OpenCode, and Antigravity)
- **Standard Agent Skill:** [`skills/geo-rails/SKILL.md`](skills/geo-rails/SKILL.md)
- **Standalone CLI rails:** `forensics`, `standards`, `codes`, `shadow`, `celestial`, `rays`, `calib`, `wayback`, `rerank`, `trajectory`, `export`, `skyline`, `pose`, `street`, `investigate`

## Benchmarks

Tested on a 50-pin global blind set (`blind_50`: 10 urban Europe, 10 rural Baltics/Eastern Europe, 10 Americas, 10 Asia-Oceania, 10 night/offroad) and a 10-pin stratified slice (`slice_10`, 2 per group). No EXIF, no metadata, no hints.

`blind_50` and `slice_10` are **development sets** (used for v8–v14b iteration). The numbers below are an offline re-score with a fixed evaluator that excludes `ABSTAIN` fallback coordinates from usable coverage. The historical 80-image `holdout_v1` C2 run returned **1/80 usable results within 100 m**. Only 2/80 saved boards contained a candidate that close. This mixed-revision run is diagnostic. See [the scorecard](BENCHMARK_SCORECARD.md) for the audit and release criteria.

### 50-pin blind set (`blind_50`)

| Run | Located | `<50 m` | `<100 m` | `<1 km` | `<25 km` | `CONFIRMED` (Prec) | Cost / Pin |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v8` baseline (`glm-5.3-flash`) | 31/50 | - | 20.0% | 44.0% | 50.0% | 18.0% (77.8%) | $0.0045 |
| `v10` loop + gate fixes (`glm-5.3-flash`) | 43/50 | - | 22.0% | **54.0%** | 64.0% | **24.0%** (83.3%) | $0.0064 |
| `v11` all initial rails (`glm-5.3-flash`) | **50/50** | - | 14.0% | 50.0% | **70.0%** | 10.0% (60.0%) | $0.0084 |
| `v14b` **hybrid (Flash -> Gemini 3.8)** | **49/50** | **28.0%** | **30.0%** | 46.0% | 60.0% | 11/50 CONFIRMED, 10/11 within 250 m (90.9%) | $0.0398 |

`v14b` hybrid ($1.99 total across 50 pins):
- Urban (`n=31`): 32.3% `<100 m`, 58.1% `<1 km`, 74.2% `<25 km`, 29.0% `CONFIRMED`
- Rural (`n=15`): 26.7% `<100 m`, 26.7% `<1 km`, 33.3% `<25 km`, 13.3% `CONFIRMED`
- Offroad (`n=8`): 25.0% `<100 m`, 25.0% `<1 km`, 50.0% `<25 km`, 12.5% `CONFIRMED`
- Night (`n=5`): 20.0% `<100 m`, 20.0% `<1 km`, 60.0% `<25 km`, 20.0% `CONFIRMED`

`v14b` more than doubles `<100 m` locks vs `v11` (14% -> 30%, 28% within 50 m). Confirmed precision is 10/11 = 90.9% (95% Wilson CI 62.26%–98.38%; evaluator fields `confirmed_precision_ci95_low_pct`/`high_pct`, `sample_warning=true`) — small sample, so read it as `10/11`, not a headline percentage. `v11` Flash hits higher `<25 km` (70% vs 60%) because it falls back to regional PLONK/GeoCLIP centroids instead of committing to specific streets.

On a separate 20-image dev slice (`unseen_50`, also iterated on), `v24` produced 18/20 usable (2 abstained), 4/20 within 100 m, 3/3 CONFIRMED within 250 m, at $0.0439/pin. See the scorecard for full tables and caveats.

### 10-pin slice (`slice_10`)

| Run | `<100 m` | `<1 km` | `CONFIRMED` | Confirmed Precision | Cost / Pin |
|---|---:|---:|---:|---:|---:|
| `v11` (`glm-5.3-flash`) | 20.0% | 50.0% | 10.0% | 100.0% | $0.0081 |
| `v14` (`gemini-3.8-flash`) | **40.0%** | 50.0% | 20.0% | 100.0% | $0.0736 |
| `v14b` (**hybrid Flash -> Gemini 3.8**) | **40.0%** | 40.0% | **40.0%** | **100.0%** | **$0.0395** |

On `v14b` ($0.395 total across 10 pins), all 4 confirmed pins landed within 0-29 m (`b01` 0 m, `b03` 0 m, `b26` 29 m, `b38` 0 m).

## Replay gallery

Build a local, static gallery of three saved public-development replays — one CONFIRMED pin, one RING and one ABSTAIN — with evidence, ground truth and failure notes:

```bash
python3 scripts/build_replay_gallery.py --out demo-out
# open demo-out/index.html
```

See [`demo/README.md`](demo/README.md) for the selected cases, licences and limitations. The build is offline, deterministic, uses only curated fixtures, and outputs static HTML/CSS with in-page case links and no JavaScript.

## Quickstart

### Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
geo-rails --help
# For tests and optional media tools
pip install -e ".[dev]"
# Optional local ML priors + matchers (PLONK, GeoCLIP, StreetCLIP, DINOv2, LightGlue/XFeat):
pip install -e ".[ml]"
```

### Local reference search

With the ML dependencies and MegaLoc weights available, create a JSONL catalog of geotagged images you have permission to use. Resolve relative paths from the catalog directory. Keep all evaluation photos, derivatives and capture sequences out of this catalog.

```json
{"image":"photos/bridge.jpg","lat":51.5055,"lon":-0.0754,"source":"own capture"}
```

```bash
geo-rails-index catalog.jsonl references.db
export GEO_RAILS_REFERENCE_INDEX="$PWD/references.db"
```

Use a new filename for each build. The database stores absolute paths, attribution, file hashes and MegaLoc vectors. Keep the photos in place. The initial investigation pass checks for changed files and duplicate images, then stages up to five geographically distinct matches for visual verification. Search scans the catalog linearly. A similarity score alone cannot establish a location. No imagery catalog ships with the package.

Set `GEO_RAILS_WORKER_PYTHON` to the ML interpreter if it differs from the default local worker or active Python. The first ML run can download weights. Local search does not disable configured external investigation tools.

Set `GEO_RAILS_REFERENCE_HYBRID=1` to add GeoCLIP area suggestions during investigation. This requires the local GeoCLIP worker and weights. The first five results prioritize distinct areas at least 25 km apart when available. Below the visual threshold, suggestions carry a low prior and require separate verification. The default remains visual retrieval only.

To inspect retrieval on development images, save the rankings without providing labels, then score them separately from the repository root. Omit `--hybrid` to compare the default visual threshold with unfiltered visual retrieval.

```bash
python -m scripts.eval_retrieval blind_inputs.jsonl references.db --hybrid --save rankings.json
python -m scripts.eval_retrieval blind_inputs.jsonl references.db manifest.jsonl --replay rankings.json
```

Use a new output path per run. Replay checks the input list, query and index digests and resolves coordinates from the index. It cannot authenticate the ranking process. All local results remain **UNVERIFIED**.

### Config

Set up provider roles in `llm_roles.json` (point `GEO_LLM_ROLES_PATH` to it) and export your keys:

```bash
export OPENROUTER_API_KEY="sk-or-..."
# Optional: enables initial Google Lens reverse lookup
export SERPAPI_API_KEY="..."
# Optional: set to 0 to disable automatic Google Lens calls
export GEO_AUTO_REVERSE=1
```

### Run on an image

```bash
python -m geo_rails.pin investigate photo.jpg --out ./out_run --max-steps 16
```

### Run the blind eval

```bash
# Offline manifest and metric check
python scripts/eval_blind.py --dry-run

# Live run with mid-run escalation
python scripts/eval_blind.py --live --limit 10 --max-steps 16 \
  --model vision --escalate-role vision-high --escalate-step 6 \
  --workers 2 --out-root ./runs
```

### Replay a saved case or predictions (offline)

One command replays a saved case through the proof gate or rescores saved predictions, with no model calls, no network, and provider credentials stripped. It writes `scorecard.json` and `summary.md` into `--out` (default `./replay-out`); missing or corrupt inputs exit `2` without writing a partial summary.

```bash
# One saved case (investigate.json + board.json), scored against the manifest row
python scripts/replay_demo.py \
  --case /data/evals/blind_50/runs_50_v14b_hybrid/b02 \
  --out replay-out

# Saved holdout predictions + manifest
python scripts/replay_demo.py \
  --predictions /data/evals/holdout_v1_c0_c3/run/C1/predictions.json \
  --manifest /data/evals/holdout_v1/manifest.jsonl \
  --out replay-out
```

## Development

See [ARCHITECTURE.md](ARCHITECTURE.md) for the module layout.

```bash
ruff check geo_rails tests scripts
pytest -q
```
