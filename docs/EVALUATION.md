# Evaluation & Benchmarks

All numbers below come from **offline deterministic re-scores** of saved prediction files with `scripts/eval_blind.py` — zero live inference and zero external API calls.

## 1. Metric Definitions & Abstention Accounting

- **Usable output (`usable_count`, `located`)**: prediction with `tier in {"CONFIRMED", "RING"}` and finite `(lat, lon)`.
- **Raw-coordinate output (`raw_coord_count`)**: any prediction carrying finite `(lat, lon)`, regardless of tier.
- **Abstention (`abstain_count`, `abstain_with_coords_count`)**: `tier == "ABSTAIN"`. Fallback coordinates attached to `ABSTAIN` (or `ERROR`) are **never** counted in `usable_count`, `located`, `median_m`, `under_100m_pct`, `under_1km_pct`, or `under_25km_pct`. An abstention near ground truth can never inflate street-level hit rate or precision.
- **Street-level hit**: usable output within **100 m** of ground truth (`under_100m_count / n`).
- **Confirmed precision (`confirmed_precision_pct`)**: conditional precision of `tier == "CONFIRMED"` outputs within **250 m** of ground truth (`confirmed_within_250m_count / confirmed_count`). When `confirmed_count == 0`, both `confirmed_precision_pct` and `false_confirmed_pct` are `null`, never `0.0`.
- **Wilson 95% interval**: `scripts/eval_blind.py` reports `confirmed_precision_ci95_low_pct` and `confirmed_precision_ci95_high_pct` using `z = 1.959963984540054` (two decimal places). When `confirmed_count == 0`, both bounds are `null`.
- **Small-sample warning (`sample_warning`)**: `true` whenever `confirmed_count < 30` (including `0`). Below 30 confirmed pins, always report `k/m` alongside the 95% Wilson CI rather than a standalone headline percentage.

## 2. Dataset Roles

| Set | Manifest SHA-256 (`[:12]`) | Rows | Role |
|---|---|---:|---|
| `blind_50` | `81b3c8df7a5e` | 50 | **Iterated development set** (`v8`–`v14b`; do not cite as unseen) |
| `slice_10` | stratified slice of `blind_50` | 10 | **Iterated development slice** (2 per stratum) |
| `unseen_50` (20-pin slice) | `53f65e1da1c5` | 20 | **Iterated development set** (`v14b`–`v25`; do not cite as untouched) |
| `public_bench_25` | `1c18b5adbc0a` | 25 | **External public comparison** (GD-ML/MAPBench-V2) |
| `holdout_v1` *(frozen 2026-12-14)* | `4735ae493670` | 80 | **Frozen source-separated diagnostic holdout** (40 Wikimedia Commons `independent_capture` + 40 Panoramax `same_provider`) |
| `holdout_v2` *(frozen 2026-12-26)* | `53679da3431e` | 80 | **Frozen source-separated $0 C0–C3 ablation baseline** (40 Wikimedia Commons + 40 Panoramax, catalog-excluded) |
| `holdout_v3` *(frozen 2026-12-26, sealed)* | `51e89d72fc75` | 80 | **Sealed final blind proof set** (40 Wikimedia Commons + 40 Panoramax; `0` SHA-256, `0` dHash `<=8`, `0` global uploader/collection/pageid overlap vs `v1`+`v2` 24,397 rows & 335 prior evals; `blind_inputs` `99afb94a2440`, awaiting paid frontier run) |

## 3. Iterated Development Sets (`blind_50` & `unseen_50` slice)

Reproducible offline re-score commands (point `GEO_RAILS_DATA_DIR` to your local eval root, default `./data`):

```bash
python3 scripts/eval_blind.py \
  --manifest "$GEO_RAILS_DATA_DIR/evals/blind_50/manifest.jsonl" \
  --rescore "$GEO_RAILS_DATA_DIR/evals/blind_50/blind50_v14b_hybrid_report.json"

python3 scripts/eval_blind.py \
  --manifest "$GEO_RAILS_DATA_DIR/evals/unseen_50/manifest.jsonl" \
  --rescore "$GEO_RAILS_DATA_DIR/evals/unseen_50/unseen20_v24.json"
```

### Offline Re-scored Development Results

| Saved run | Set (n) | Report SHA-256 (`[:12]`) | Usable (`RING`+`CONFIRMED`) | `ABSTAIN` (w/ coords) | Usable `<=100 m` | Usable `<=1 km` | Usable `<=25 km` | Usable median (m) | `CONFIRMED` (`<=250 m`, 95% Wilson CI) | Reported model $/pin |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| `v8` baseline (`glm-5.3-flash`) | `blind_50` (50) | — | 31/50 (62.0%) | — | 10/50 (20.0%) | 22/50 (44.0%) | 25/50 (50.0%) | — | 9/50 · 77.8% | $0.0045 |
| `v10` loop + gate (`glm-5.3-flash`) | `blind_50` (50) | — | 43/50 (86.0%) | — | 11/50 (22.0%) | 27/50 (54.0%) | 32/50 (64.0%) | — | 12/50 · 83.3% | $0.0064 |
| `v11` initial rails (`glm-5.3-flash`) | `blind_50` (50) | `b4fa83715a89` | 50/50 (100.0%) | 0 (0) | 7/50 (14.0%) | 25/50 (50.0%) | 35/50 (70.0%) | 1,139.0 | 5/50 · 3/5 (60.0%, CI 23.1%–88.2%) | $0.0084 |
| `v14b` hybrid (`Flash -> Gemini 3.8`) | `blind_50` (50) | `9b9ae2b4ea45` | 49/50 (98.0%) | 1 (1: `b20`) | **15/50 (30.0%)** | 23/50 (46.0%) | 30/50 (60.0%) | 1,470.9 | **11/50 · 10/11 (90.9%, CI 62.3%–98.4%)** | $0.0398 |
| `v24` (separate 20-pin dev slice) | `unseen_50` (20) | `9314921a4421` | 18/20 (90.0%) | 2 (2: `u02`, `u20`) | 4/20 (20.0%) | 7/20 (35.0%) | 11/20 (55.0%) | 9,253.8 | 3/20 · 3/3 (100.0%, CI 43.9%–100.0%) | $0.0439 |

- **Abstention impact under the fixed evaluator:** `v14b` usable coverage dropped from raw-coordinate `50/50` to `49/50` (`b20` abstained with fallback coordinates 469.1 km away), and `v24` dropped from `20/20` to `18/20` (`u02` and `u20` abstained with fallback coordinates 831.2 km and 3,099.9 km away).
- **Cost caveat:** reported `$/pin` covers LLM token charges only and excludes reverse-image search fees, retries, cold-start time, and wall-clock latency.

### `v14b` Breakdown by Stratum (`blind_50`, n=50)

- **Urban (`n=31`):** `32.3%` `<100 m` · `58.1%` `<1 km` · `74.2%` `<25 km` · `29.0%` `CONFIRMED`
- **Rural (`n=15`):** `26.7%` `<100 m` · `26.7%` `<1 km` · `33.3%` `<25 km` · `13.3%` `CONFIRMED`
- **Offroad (`n=8`):** `25.0%` `<100 m` · `25.0%` `<1 km` · `50.0%` `<25 km` · `12.5%` `CONFIRMED`
- **Night (`n=5`):** `20.0%` `<100 m` · `20.0%` `<1 km` · `60.0%` `<25 km` · `20.0%` `CONFIRMED`

## 4. Frozen Source-Separated Holdout (`holdout_v1`, n=80)

`holdout_v1` was built with `scripts/build_holdout_v1.py` (`--independent 40 --same-provider 40 --seed 20261214`, frozen 2026-12-14) with strict anti-leakage guarantees:

- **Composition:** 40 independent captures from Wikimedia Commons + 40 street-level captures from Panoramax STAC, all open-licensed (`80/80` verified CC/PD/etalab-2.0).
- **Spatial & perceptual separation:** `>= 5,000 m` minimum distance from all 95 prior eval rows (actual min `8,676.9 m`) and pairwise within `holdout_v1` (actual min `5,594.8 m`); 64-bit dHash Hamming distance `>= 9` (actual min `12` vs prior, `10` pairwise); `0` EXIF/APP1/APP2/APP13/COM markers across all 80 opaque files (`h001.jpg`..`h080.jpg`).
- **Answer isolation:** model runners read only `blind_inputs.jsonl` (`{"id", "image"}`); `manifest.jsonl` and `provenance.jsonl` (`chmod 0600`) are scorer-only.

### Historical Diagnostic Audit (`holdout_v1` C2, n=80)

```bash
python3 scripts/eval_blind.py \
  --manifest "$GEO_RAILS_DATA_DIR/evals/holdout_v1/manifest.jsonl" \
  --audit-runs "$GEO_RAILS_DATA_DIR/evals/holdout_v1_c0_c3/run/C2/items"
```

| `holdout_v1` C2 audit (80 saved boards) | `<=100 m` | `<=1 km` | `<=25 km` | `<=200 km` |
|---|---:|---:|---:|---:|
| Any saved board candidate (including excluded) | 2/80 (2.5%) | 2/80 (2.5%) | 14/80 (17.5%) | 44/80 (55.0%) |
| **Saved usable result (`RING` + `CONFIRMED`)** | **1/80 (1.25%)** | **1/80 (1.25%)** | **7/80 (8.75%)** | **22/80 (27.5%)** |

This mixed-revision campaign illustrates the real generalization gap: strong development performance (`30%` `<100 m` on `blind_50`) does **not** automatically transfer to source-separated, open-world images (`1/80` `<100 m` usable on `holdout_v1`), largely due to proposal recall, street-view reference coverage gaps, and strict geometric proof thresholds.

## 5. Frozen Source-Separated `$0` Ablation (`holdout_v2`, n=80)

Matched `C0`–`C3` ablation on 80 untouched EXIF-stripped photos (40 Wikimedia Commons `independent_capture` + 40 Panoramax `same_provider`, `blind_inputs.jsonl` SHA-256 `f5802ea53bae`, `final_scorecard.json` SHA-256 `5e0c98829c2f`), run strictly at **$0.00 spend** on `freellmapi_local` (`agnes-2.5-flash` primary, `qwen3.8-27b` / `gemma-4-31b-it` escalation, `max_steps=6`, `GEO_AUTO_REVERSE=0`, non-hybrid `megaloc_v1`). Every failed or incomplete item is kept in the `n=80` denominator.

| Config | Completed (`denom=80`) | Usable (`RING`+`CONFIRMED`) | Usable `<=100 m` (95% Wilson CI) | Usable `<=1 km` | Usable `<=25 km` | Raw coords `<=1 km` / `<=25 km` / median | Board recall `<=1 km` / `<=25 km` | `CONFIRMED` | p50 / p95 latency | Trace errors |
|---|---:|---:|---|---:|---:|---|---|---:|---:|---:|
| `C0` (raw VLM) | 80/80 | 0/80 | 0/80 (`0.0%`, 0.0–4.6%) | 0/80 (`0.0%`) | 0/80 (`0.0%`) | `4` / `13` / `782.6 km` | `4` / `13` | 0 | `9.7s` / `27.6s` | `1.22%` |
| `C1` (+ priors/OCR) | 80/80 | 0/80 | 0/80 (`0.0%`, 0.0–4.6%) | 0/80 (`0.0%`) | 0/80 (`0.0%`) | `5` / `20` / `202.3 km` | `8` / `38` | 0 | `56.3s` / `75.3s` | `1.60%` |
| `C2` (+ tools/match) | 80/80 | 14/80 | **3/80** (`3.75%`, 1.3–10.5%) | **5/80** (`6.25%`) | **8/80** (`10.0%`) | `8` / `22` / `243.6 km` | `15` / `40` | 0 | `170.6s` / `308.9s` | `5.97%` |
| `C3` (+ escalation) | 62/80 *(18 ERROR)* | 13/80 | **5/80** (`6.25%`, 2.7–13.8%) | **7/80** (`8.75%`) | **10/80** (`12.5%`) | `8` / `19` / `252.5 km` | `13` / `31` | 0 | `199.1s` / `348.5s` | `5.61%` |

- **Root-cause fault funnel (`holdout_v2` C2 / C3):**
  - `proposal_miss (>1 km)`: `65` (C2) / `49` (C3) — dominant bottleneck under `$0` free-tier models with `max_steps=6`, `GEO_AUTO_REVERSE=0`, and non-hybrid `megaloc_v1`.
  - `incomplete_error`: `0` (C2) / `18` (C3) — `qwen3.8-27b` rejected 3-image 896px escalation turns with HTTP 413 (subsequently fixed with compact 512px retry).
  - `matcher_miss (<=1 km)`: `7` (C2) / `3` (C3); `ranking_miss (<=1 km)`: `4` (C2) / `3` (C3); `verifier_false_reject`: `1` (C2) / `2` (C3); `hit_ring_under_100m`: `3` (C2) / `5` (C3).
- **Honest `$0` ceiling:** Even without weakening proof gates, `C2`/`C3` doubled `C0` raw `<=1 km` (`4 -> 8/80`), cut raw median error `3.2x` (`782.6 km -> 243.6 km`), and placed `50%` (`40/80`) of images within `25 km` on the board. However, across `250` `$0` free-tier agent runs (`fresh_v1` C2, `holdout_v2` C2/C3, and dev pilots), `freellmapi_local` / OpenRouter `:free` vision rate limits and weaker free-tier tool calling produced `0` geometric `CONFIRMED` pins — demonstrating that paid frontier vision inference (`~$0.04/pin`, `~$3.50–$5.00` for an 80-image matched head-to-head) is required to clear the `>=10` real non-copy `CONFIRMED` bar.

## 6. Release-Gate Protocol

Before publishing any new headline performance claim on a fresh frozen holdout:

1. Run a matched 4-config ablation (`C0` vision-only, `C1` + cheap deterministic clues, `C2` + geometric proof gate, `C3` + mid-run escalation) on identical IDs, pinned git SHA, and shared budget.
2. Report full per-input cost (LLM tokens + paid search APIs + retries), cold-start time, and p50/p95 wall-clock runtime.
3. Require `>= 30` `CONFIRMED` outputs before stating a headline precision percentage; below 30, always publish `k/m` with its 95% Wilson CI.
4. Attribute every miss (`>100 m` or wrong `CONFIRMED`) to its earliest fault stage (`proposal_miss`, `ranking_miss`, `reference_gap`, `verifier_false_reject`, or `verifier_false_accept`).
