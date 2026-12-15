# Replay gallery

A static, offline gallery of three saved public-development replays: one confirmed pin, one honest ring and one abstention. It is built from curated fixtures in [`cases.json`](cases.json) and the CC0 query photos in [`assets/`](assets/); no API keys, network calls or private evaluation data are used.

## Build

From the repo root:

```bash
python3 scripts/build_replay_gallery.py --out demo-out
```

Open `demo-out/index.html`. Each build writes `index.html`, `gallery.json` and the three images under `assets/`. The builder is deterministic, renders in-page case links, and refuses private or holdout paths in fixtures or output.

## Cases

| Tier | Case | Saved run | Distance to ground truth | What the failure note says |
|---|---|---|---:|---|
| `CONFIRMED` | `b02` | `runs_50_v14b_hybrid` | 41.9 m | Correct pin inside the <50 m bucket, not <10 m; two earlier matches abstained before a 74-inlier match passed. |
| `RING` | `b10` | `runs_50_v14b_hybrid` | 25.6 m | Top candidate is close, but the final 11-inlier match and 32-view street snap stayed below proof threshold; RING is an area, not a confirmed pin. |
| `ABSTAIN` | `b30` | `runs_50_v9` | 82.7 m (rejected candidate) | Near-miss candidate never passed the proof gate; the run also hit two tool mistakes and emitted no usable coordinate. |

All three are from the `blind_50` public development set (manifest rows `b02`, `b10`, `b30`). Query photos are Panoramax CC0 1.0. Saved `proof.png` files are not redistributed because they contain third-party street-view imagery; the gallery uses the CC0 query photo plus an offline schematic generated from the coordinates.

## Notes

- The gallery replays saved `investigate.json` and `board.json` evidence; it does not run the model or tools.
- Output is static HTML/CSS with inline SVG schematics and in-page anchor links, no JavaScript and no external assets.
- To rebuild from a clean checkout, only this directory and `scripts/build_replay_gallery.py` are needed; the build command is also linked from the root [`README.md`](../README.md#replay-gallery).
