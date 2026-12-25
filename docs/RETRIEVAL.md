# Local reference retrieval

Set these variables in the shell that runs `geo-rails investigate`. Use a catalog of independently sourced, geotagged photos. Keep evaluation images and derivatives out of it.

```sh
geo-rails-index catalog.jsonl references.db
export GEO_RAILS_REFERENCE_INDEX="$PWD/references.db"
export GEO_RAILS_REFERENCE_HYBRID=1
```

Skip the build if you already have a MegaLoc index. Each JSONL record needs `image`, `lat`, `lon` and `source`. Paths are relative to the manifest. Keep the original files available for verification.

## What reaches the matcher

With hybrid retrieval enabled, Geo Rails checks up to 20 ranked references after excluding changed files and copies of the query. It picks five primary locations with geographic diversity. A reference within 1.5 km of a selected location can be tested against that pin. Up to five more distant references get their own low-weight pins. Each new pin can receive nearby views. A view beyond the binding radius of every pin after the budget fills is skipped.

The investigation report lists the primary IDs under `intake.retrieval.hits` and the extra IDs under `intake.retrieval.alternatives`. Match an ID using `candidate_images=[]` to use the staged files. GeoCLIP can also add up to five distinct gallery coordinates under `intake.geoclip.gallery_points`, even without a catalog. These points share the original GeoCLIP signal. Neither kind of proposal supplies geometric proof.

When coordinate scoring is unavailable, intake reuses the MegaLoc query vector and applies the visual threshold (default 0.10). Look for `hybrid=false` and `fallback=geoclip_unavailable`. Invalid coordinate scores still fail. The standalone hybrid benchmark requires a working scorer.

## Measure coverage

Capture rankings before reading labels, then score them separately.

```sh
python -m scripts.eval_retrieval blind_inputs.jsonl references.db --hybrid --save capture.json
python -m scripts.eval_retrieval blind_inputs.jsonl references.db manifest.jsonl --replay capture.json
```

Compare `hybrid.hits_at_20_1km` with `stageable.hits_within_1km`. The first counts images with a nearby top-20 result. The second counts images where the pin and radius limits also allow that view to be staged. The offline score uses catalog coordinates before any merging with existing board candidates. The standalone benchmark omits live PLONK hotspots. Neither metric measures how often a matcher was called or a final answer was correct.
