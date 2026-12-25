---
name: geo-rails
description: Pin raw photos to exact street coordinates without EXIF using deterministic geometric proof (LightGlue/XFeat, roll-aware DEM skylines, ShadowFinder, ray-ellipse resection, Overpass spatial intersections, 14 street-view networks, and uncalibrated heuristic evidence gating).
---

# geo-rails Agent Skill

Use `geo-rails` to geolocate photos, video frames, or indoor scenes with **verifiable geometric proof**. Vision models propose hypotheses; only geometry, physics, or independent reference matching confirms a pin.

## Quick Health Check

```bash
geo-rails doctor
geo-rails doctor --network
```

## Core Workflow

1. **Full autonomous investigation (multi-turn loop + proof gate + `proof.png`)**
   ```bash
   geo-rails investigate photo.jpg --out-dir ./case_out --max-steps 16
   ```
2. **Deterministic OSINT & Physics Rails**
   - **Zero-network forensics (EXIF, GPS, 35mm FOV, embedded thumbnail crop check, C2PA):** `geo-rails forensics photo.jpg`
   - **OCR & toponym resolution:** `geo-rails intake photo.jpg`
   - **QR / barcode / EMV / SEPA / GS1 / Wi-Fi clues:** `geo-rails codes --image photo.jpg`
   - **Offline country standards intersection:** `geo-rails standards --plug G --drive left --emergency 999`
   - **Global/regional ShadowFinder bands:** `geo-rails shadow --date 2026-06-21 --time 12:00 --height 2.0 --shadow-length 1.1 --shadow-bearing 355`
   - **Lunar position/phase, twilight & day-length latitude band:** `geo-rails celestial --date 2026-06-21 --time 22:00 --lat 51.5 --lon -0.1`
   - **Manhattan-world single-image VP camera calibration (focal/HFOV/roll/pitch):** `geo-rails calib photo.jpg`
   - **2–12 vertical-alignment ray intersection + 80%/95% error ellipse:** `geo-rails rays rays.json`
   - **Multi-landmark camera resection:** `geo-rails pose landmarks.json --width 1600 --height 1200`
   - **Roll-aware DEM skyline matching:** `geo-rails skyline --lat 46.0 --lon 7.0 --photo photo.jpg`
   - **Esri Wayback historical satellite timeline & change detection:** `geo-rails wayback --lat 51.5074 --lon -0.1278 --out-dir ./wb`
   - **Distance-aware cross-source reranking & geodesic DBSCAN:** `geo-rails rerank candidates.json`
   - **Viterbi kinematic trajectory solver for multi-frame video/reels:** `geo-rails trajectory frames.json`
   - **Street-view fetch across 14 sources (GSV, Mapillary, Panoramax, KartaView, LookAround, Yandex, Baidu, Naver, Kakao, Mapy, Streetside, Geograph, Commons, Ja):**
     `geo-rails street --lat 52.373 --lon 4.893 --sources auto --out-dir ./views`
   - **Export case to GeoJSON, KML, or offline HTML report:**
     `geo-rails export case.json --format geojson --out case.geojson`
     `geo-rails export case.json --format html --out report.html`

## Native MCP Server

Expose all deterministic `geo-rails` rails over stdio JSON-RPC 2.0 to Claude Code, Cursor, Codex, Gemini CLI, or Antigravity:

```bash
geo-rails mcp
```

## Proof Rules

- Never treat a re-upload or crop (`COPY` from `classify_image_pair`) as independent verification — it is provenance only.
- Never self-grant `CONFIRMED` without geometric `LOCK`, multi-landmark resection, or an exact verified reference match with rival control.
- Always report coordinates with an explicit error radius or confidence ellipse, and export reproducible evidence artifacts.
