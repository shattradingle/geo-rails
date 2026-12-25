# geo-rails

[![CI](https://github.com/shattradingle/geo-rails/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/shattradingle/geo-rails/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

`geo-rails` investigates where a raw photo was taken without EXIF metadata. It separates **proposal** (vision models + global/local retrieval) from **deterministic verification** (geometric matching, multi-landmark resection, and physics checks) and outputs one of three explicit tiers:

- **`CONFIRMED`**: corroborated pin that passed a geometric visual lock (`LightGlue`/`XFeat`) or `>=4`-landmark camera resection plus independent evidence and rival-control checks.
- **`RING`**: supported area or neighborhood candidate that did not clear the confirmation threshold.
- **`ABSTAIN`**: insufficient or conflicting evidence. An abstention may retain a candidate for human review, but abstentions are never scored as located results.

A re-uploaded copy of the query image, an unresolved competing visual lock, or a blocking ledger verdict prevents confirmation. The evidence ledger uses **uncalibrated heuristic weights** (`calibrated=False`) for structural discipline — never empirically calibrated probabilities.

![geo-rails architecture and evaluation overview](docs/media/eval_overview.png)

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# Verify CLI entry points
geo-rails --help
geo-rails-index --help
geo-rails doctor

# Optional: tests & media tools
pip install -e ".[dev]"

# Optional: local PyTorch priors & matchers (PLONK, GeoCLIP, StreetCLIP, DINOv2, MegaLoc, LightGlue/XFeat)
pip install -e ".[ml]"
```

### Run an investigation

Configure provider roles in `~/.config/geo_rails/llm_roles.json` (or set `GEO_LLM_ROLES_PATH`) and export your API key:

```bash
export OPENROUTER_API_KEY="sk-or-..."
# Optional: enables Google Lens reverse lookup when OCR finds little text
export SERPAPI_API_KEY="..."
export GEO_AUTO_REVERSE=0   # set to 1 to enable automatic Google Lens calls

geo-rails investigate photo.jpg --out-dir ./case_out --max-steps 16
```

### Native MCP Server & Agent Skill

Expose 15 deterministic OSINT and physics tools over stdio JSON-RPC 2.0 (zero extra MCP dependencies; compatible with Claude Code, Cursor, Codex, Gemini CLI, and OpenCode):

```bash
geo-rails mcp
```

- **Standalone CLI rails:** `forensics`, `standards`, `codes`, `shadow`, `celestial`, `rays`, `calib`, `wayback`, `rerank`, `trajectory`, `export`, `skyline`, `pose`, `street`, `investigate`
- **Agent Skill:** [`skills/geo-rails/SKILL.md`](skills/geo-rails/SKILL.md)

## How It Works

1. **Turn-0 parallel intake (`_detective_intake.py`, `forensics.py`)**: zero-network EXIF/GPS/35mm-FOV, UTC-offset longitude band, embedded-thumbnail crop check, C2PA provenance scan, OCR with UI-noise filtering, QR/EMV/SEPA/GS1/Wi-Fi decoders (`indoor_clues.py`), offline 50+ country infrastructure standards, foreground person masking (`_match_mask.py`), and optional warm PyTorch priors (PLONK, GeoCLIP, 26-country hierarchical StreetCLIP).
2. **Iterative search loop (`detective.py`)**: queries 30+ deterministic tools across 14 street-view networks (Google Street View, Mapillary v4, Panoramax, KartaView, Apple Look Around, Streetside, Yandex, Baidu, Naver, Kakao, Mapy, Geograph, Wikimedia Commons, Já), Esri Wayback satellite timelines (`wayback.py`), roll-aware DEM skylines (`skyline.py`), ShadowFinder bands (`shadow_finder.py`), lunar/twilight math (`celestial.py`), 2–12 alignment-ray intersection (`ray_intersect.py`), photogrammetry + China datum conversion (`photogrammetry.py`), Manhattan-world VP calibration (`camera_calib.py`), OSM corridor matching (`osm_corridor.py`), and Viterbi video trajectory solving (`trajectory.py`). Supports mid-run escalation (`--escalate-role vision-high --escalate-step 6`).
3. **Close-in street snap (`_spot_snap.py`)**: probes a 5-point 110 m cross plus a `±45 m` heading step around unconfirmed neighborhood candidates, snapping only on geometric/VPR consensus.
4. **Deterministic proof gate & export (`_detective_gate.py`, `evidence_bayes.py`, `export.py`)**: enforces geometric confirmation plus an uncalibrated heuristic evidence ledger (status caps, independent-lineage decay, rival-control checks, and duplicate-copy blocking); writes `proof.png` and exports GeoJSON, KML, and offline HTML reports.

## Evaluation & Benchmarks

All numbers below are **offline deterministic re-scores** (`scripts/eval_blind.py`) with strict **abstention accounting**: fallback coordinates attached to `ABSTAIN` (or `ERROR`) are excluded from `usable`, `median_m`, `<100 m`, `<1 km`, and `<25 km`, so `ABSTAIN` can never inflate coverage or precision. See [`docs/EVALUATION.md`](docs/EVALUATION.md) for full tables, SHA-256 provenance, and release-gate criteria.

### Iterated Development Set (`blind_50`, n=50) vs Frozen Holdout (`holdout_v1`, n=80)

> **`blind_50` and `slice_10` are development sets** used during `v8`–`v14b` iteration. **`holdout_v1`** is a frozen, source-separated diagnostic set (40 Wikimedia Commons independent captures + 40 Panoramax street captures, `>=5 km` spatial and perceptual separation, EXIF stripped).

| Benchmark / Run | Role | Usable (`RING`+`CONFIRMED`) | Usable `<100 m` | Usable `<1 km` | Usable `<25 km` | `CONFIRMED` (`<250 m`, 95% Wilson CI) | Model $/pin |
|---|---|---:|---:|---:|---:|---|---:|
| `blind_50` · `v8` (`glm-5.3-flash`) | Dev | 31/50 (62.0%) | 10/50 (20.0%) | 22/50 (44.0%) | 25/50 (50.0%) | 9/50 · 77.8% | $0.0045 |
| `blind_50` · `v10` (`glm-5.3-flash`) | Dev | 43/50 (86.0%) | 11/50 (22.0%) | 27/50 (54.0%) | 32/50 (64.0%) | 12/50 · 83.3% | $0.0064 |
| `blind_50` · `v11` (`glm-5.3-flash`) | Dev | 50/50 (100.0%) | 7/50 (14.0%) | 25/50 (50.0%) | 35/50 (70.0%) | 5/50 · 3/5 (60.0%, CI 23%–88%) | $0.0084 |
| `blind_50` · **`v14b` hybrid** | Dev | **49/50 (98.0%)** | **15/50 (30.0%)** | 23/50 (46.0%) | 30/50 (60.0%) | **11/50 · 10/11 (90.9%, CI 62%–98%)** | $0.0398 |
| `unseen_50` (20-pin slice) · `v24` | Dev | 18/20 (90.0%) | 4/20 (20.0%) | 7/20 (35.0%) | 11/20 (55.0%) | 3/20 · 3/3 (100.0%, CI 44%–100%) | $0.0439 |
| **`holdout_v1` · C2 diagnostic audit** | **Frozen holdout** | — | **1/80 (1.25%)** | **1/80 (1.25%)** | **7/80 (8.75%)** | 22/80 usable `<200 km` (2/80 boards had `<100 m` candidate) | — |

- Confirmed precision on `v14b` is **`10/11`** (`90.9%`, 95% Wilson CI **`62.3%–98.4%`**, `sample_warning=true` because `n < 30`). Read it as `10/11`, not a headline percentage.
- On the 10-pin dev slice (`slice_10`), `v14b` hybrid reached `4/10` `<100 m` and `4/4` confirmed within `0–29 m` at `$0.0395/pin`.

## Known Limitations

- **Large generalization gap on source-separated holdouts:** `30%` `<100 m` on the iterated `blind_50` dev set dropped to `1/80` (`1.25%`) usable `<100 m` on the frozen 80-image `holdout_v1` diagnostic audit.
- **Reference and API coverage bottlenecks:** geometric confirmation requires street-level or landmark reference imagery near the true camera pose; rural, indoor, off-road, and poorly covered regions frequently stall at `RING` or `ABSTAIN`, and public Overpass/street-view mirrors can rate-limit or time out.
- **Uncalibrated heuristic evidence ledger:** `BayesianLedger` applies status caps, lineage decay, and rival-control blockers for structural safety, but its priors and likelihood ratios are heuristic (`calibrated=False`), not empirically calibrated probabilities.
- **Incomplete cost and latency accounting in historical runs:** reported `$/pin` figures cover LLM token charges only and omit reverse-search fees, retries, cold-start time, and p95 wall-clock latency.

## Replay gallery

Build a deterministic, offline HTML gallery of three curated public-development replays — one `CONFIRMED` pin, one `RING`, and one `ABSTAIN` — with evidence, ground truth, and failure notes (no API keys or network required):

```bash
python3 scripts/build_replay_gallery.py --out demo-out
# open demo-out/index.html
```

See [`demo/README.md`](demo/README.md) for the selected cases, CC0 licenses, and limitations.

## Local Reference Retrieval & Offline Replay

Build a local MegaLoc SQLite index from a permissioned JSONL catalog (keep evaluation photos and derivatives out of the catalog):

```bash
geo-rails-index catalog.jsonl references.db
export GEO_RAILS_REFERENCE_INDEX="$PWD/references.db"
```

Replay a saved case or prediction file offline (credentials stripped, zero network):

```bash
export GEO_RAILS_DATA_DIR="./data"

python3 scripts/eval_blind.py --dry-run

python3 scripts/replay_demo.py \
  --case "$GEO_RAILS_DATA_DIR/evals/blind_50/runs_50_v14b_hybrid/b02" \
  --out ./replay-out

python3 scripts/replay_demo.py \
  --predictions "$GEO_RAILS_DATA_DIR/evals/holdout_v1_c0_c3/run/C1/predictions.json" \
  --manifest "$GEO_RAILS_DATA_DIR/evals/holdout_v1/manifest.jsonl" \
  --out ./replay-out
```

## Development

See [ARCHITECTURE.md](ARCHITECTURE.md) for the module map and [CHANGELOG.md](CHANGELOG.md) for release notes.

```bash
ruff check geo_rails tests scripts
GEO_DISABLE_AIDET_WORKER=1 GEO_AUTO_REVERSE=0 pytest -q
```
