#!/usr/bin/env python3
"""Build a static, offline replay gallery from curated public-dev fixtures."""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CASES = REPO_ROOT / "demo" / "cases.json"
DEFAULT_OUT = REPO_ROOT / "demo-out"
REQUIRED_TIERS = ("CONFIRMED", "RING", "ABSTAIN")
FORBIDDEN_MARKERS = (
    "/data/",
    "/home/",
    "/root/",
    "~/",
    ".secrets",
    "holdout_v1",
    "holdout_v2",
    "holdout_v3",
    "manifest.jsonl",
    "provenance.jsonl",
    "secrets/",
)
ABSOLUTE_PATH_RE = re.compile(r"(?<![\w])/(?:data|home|root)/")
SAFE_CASE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


class GalleryError(ValueError):
    """Raised when gallery inputs or outputs violate the public-fixture rules."""


def _iter_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        out: list[str] = []
        for key, item in value.items():
            out.extend(_iter_strings(str(key)))
            out.extend(_iter_strings(item))
        return out
    if isinstance(value, list):
        out = []
        for item in value:
            out.extend(_iter_strings(item))
        return out
    return []


def _validate_no_private_refs(value: Any, where: str) -> None:
    for text in _iter_strings(value):
        low = text.lower().replace("\\", "/")
        for marker in FORBIDDEN_MARKERS:
            if marker in low:
                raise GalleryError(
                    f"forbidden private/holdout reference {marker!r} in {where}"
                )
        if ABSOLUTE_PATH_RE.search(text):
            raise GalleryError(f"absolute private path is not allowed in {where}")


def _validate_out_dir(out_dir: Path, source_dir: Path) -> None:
    out_text = str(out_dir).lower().replace("\\", "/")
    if re.search(r"holdout_v\d+", out_text):
        raise GalleryError("output directory must not reference holdout data")
    if "/data/" in out_text or "/evals/" in out_text:
        raise GalleryError("output directory must not be inside an eval data tree")
    out_resolved = out_dir.resolve()
    source_resolved = source_dir.resolve()
    if out_resolved == source_resolved or source_resolved in out_resolved.parents:
        raise GalleryError("output directory must be outside the source fixture dir")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise GalleryError(f"output directory must be empty or absent: {out_dir}")


def _finite_number(value: Any, field: str, case_id: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise GalleryError(f"case {case_id}: {field} must be a number")
    num = float(value)
    if not math.isfinite(num):
        raise GalleryError(f"case {case_id}: {field} must be finite")
    return num


def _required_text(case: dict[str, Any], field: str, case_id: str) -> str:
    value = case.get(field)
    if not isinstance(value, str) or not value.strip():
        raise GalleryError(f"case {case_id}: missing {field}")
    return value


def _validate_coords(payload: Any, field: str, case_id: str) -> dict[str, float]:
    if not isinstance(payload, dict):
        raise GalleryError(f"case {case_id}: {field} must be an object")
    lat = _finite_number(payload.get("lat"), f"{field}.lat", case_id)
    lon = _finite_number(payload.get("lon"), f"{field}.lon", case_id)
    if not -90 <= lat <= 90 or not -180 <= lon <= 180:
        raise GalleryError(f"case {case_id}: {field} coordinates out of range")
    return {"lat": lat, "lon": lon}


def _validate_prediction(case: dict[str, Any], case_id: str, tier: str) -> None:
    prediction = case.get("prediction")
    if not isinstance(prediction, dict):
        raise GalleryError(f"case {case_id}: missing prediction object")
    _validate_coords(prediction, "prediction", case_id)
    if prediction.get("tier") != tier:
        raise GalleryError(f"case {case_id}: prediction tier must match case tier")
    usable = prediction.get("usable")
    if not isinstance(usable, bool):
        raise GalleryError(f"case {case_id}: prediction.usable must be boolean")
    if usable != (tier != "ABSTAIN"):
        raise GalleryError(f"case {case_id}: usable flag disagrees with tier")


def _validate_evidence(case: dict[str, Any], case_id: str) -> None:
    evidence = case.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        raise GalleryError(f"case {case_id}: evidence must be a non-empty list")
    if not all(isinstance(item, str) and item.strip() for item in evidence):
        raise GalleryError(f"case {case_id}: evidence entries must be non-empty text")
    board = case.get("board_summary")
    if not isinstance(board, dict):
        raise GalleryError(f"case {case_id}: board_summary must be an object")
    top = board.get("top_candidates")
    if not isinstance(top, list) or not top:
        raise GalleryError(f"case {case_id}: board_summary.top_candidates required")


def _validate_image(case: dict[str, Any], case_id: str, base_dir: Path) -> Path:
    image = case.get("image")
    if not isinstance(image, str) or not image.strip():
        raise GalleryError(f"case {case_id}: missing image path")
    rel = Path(image)
    if rel.is_absolute() or ".." in rel.parts:
        raise GalleryError(f"case {case_id}: image path must stay inside fixtures")
    src = (base_dir / rel).resolve()
    try:
        src.relative_to(base_dir.resolve())
    except ValueError as exc:
        raise GalleryError(f"case {case_id}: image escapes fixture directory") from exc
    if not src.is_file():
        raise GalleryError(f"case {case_id}: missing image fixture {image}")
    return src


def _validate_case(
    case: Any, index: int, base_dir: Path
) -> tuple[dict[str, Any], Path]:
    if not isinstance(case, dict):
        raise GalleryError(f"case[{index}] must be an object")
    case_id = case.get("id")
    if not isinstance(case_id, str) or not SAFE_CASE_ID_RE.match(case_id):
        raise GalleryError(f"case[{index}]: invalid id {case_id!r}")
    _validate_no_private_refs(case, f"case[{index}]")
    for field in (
        "label",
        "source_id",
        "dev_set",
        "source_run",
        "source",
        "license",
        "attribution",
        "summary",
        "failure_note",
        "distance_note",
    ):
        _required_text(case, field, case_id)
    tier = case.get("tier")
    if tier not in REQUIRED_TIERS:
        raise GalleryError(f"case {case_id}: invalid tier {tier!r}")
    _validate_coords(case.get("ground_truth"), "ground_truth", case_id)
    _validate_prediction(case, case_id, tier)
    distance = _finite_number(case.get("distance_m"), "distance_m", case_id)
    if distance < 0:
        raise GalleryError(f"case {case_id}: distance_m must be non-negative")
    _validate_evidence(case, case_id)
    _validate_optional_baseline(case, case_id)
    return case, _validate_image(case, case_id, base_dir)


def _validate_optional_baseline(case: dict[str, Any], case_id: str) -> None:
    baseline = case.get("c0_baseline")
    if baseline is None:
        return
    if not isinstance(baseline, dict):
        raise GalleryError(f"case {case_id}: c0_baseline must be an object")
    for field in ("label", "note"):
        val = baseline.get(field)
        if not isinstance(val, str) or not val.strip():
            raise GalleryError(f"case {case_id}: c0_baseline.{field} must be non-empty text")
    b_tier = baseline.get("tier")
    if b_tier not in REQUIRED_TIERS:
        raise GalleryError(f"case {case_id}: c0_baseline.tier invalid {b_tier!r}")
    dist = baseline.get("distance_m")
    if dist is not None:
        num = _finite_number(dist, "c0_baseline.distance_m", case_id)
        if num < 0:
            raise GalleryError(f"case {case_id}: c0_baseline.distance_m must be non-negative")
    steps = baseline.get("steps")
    if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int) or steps < 0):
        raise GalleryError(f"case {case_id}: c0_baseline.steps must be a non-negative integer")


def load_gallery(cases_path: Path) -> tuple[dict[str, Any], dict[str, Path]]:
    """Load and validate a gallery fixture without reading any private data."""
    cases_path = Path(cases_path)
    if not cases_path.is_file():
        raise GalleryError(f"cases file not found: {cases_path}")
    raw = json.loads(cases_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise GalleryError("cases file must contain a JSON object")
    _validate_no_private_refs(raw, "cases file")
    cases = raw.get("cases")
    if not isinstance(cases, list) or len(cases) != 3:
        raise GalleryError("gallery requires exactly three cases")
    validated: list[dict[str, Any]] = []
    images: dict[str, Path] = {}
    seen_ids: set[str] = set()
    output_names: set[str] = set()
    for index, case in enumerate(cases):
        clean, src = _validate_case(case, index, cases_path.parent)
        case_id = clean["id"]
        if case_id in seen_ids:
            raise GalleryError(f"duplicate case id: {case_id}")
        seen_ids.add(case_id)
        out_name = src.name
        if out_name in output_names:
            raise GalleryError(f"duplicate image filename: {out_name}")
        output_names.add(out_name)
        images[case_id] = src
        validated.append(clean)
    tiers = [case["tier"] for case in validated]
    if sorted(tiers) != sorted(REQUIRED_TIERS):
        raise GalleryError("gallery requires one CONFIRMED, one RING and one ABSTAIN")
    if not isinstance(raw.get("provenance"), dict):
        raise GalleryError("provenance object is required")
    if not isinstance(raw.get("title"), str) or not raw["title"].strip():
        raise GalleryError("title is required")
    clean_doc = dict(raw)
    clean_doc["cases"] = validated
    return clean_doc, images


def _schematic_svg(case: dict[str, Any]) -> str:
    gt = case["ground_truth"]
    pred = case["prediction"]
    tier = case["tier"]
    lat0, lon0 = float(gt["lat"]), float(gt["lon"])
    x_m = (float(pred["lon"]) - lon0) * 111_320.0 * math.cos(math.radians(lat0))
    y_m = (float(pred["lat"]) - lat0) * 110_540.0
    scale = 0.8
    center_x, center_y = 180.0, 118.0
    px = center_x + x_m * scale
    py = center_y - y_m * scale
    ring_r = 100.0 * scale
    if tier == "ABSTAIN":
        pred_fill, pred_stroke, dash = "none", "#9aa4b2", ' stroke-dasharray="4 3"'
        pred_label = "rejected candidate"
    elif tier == "RING":
        pred_fill, pred_stroke, dash = "#f4a261", "#f4a261", ' stroke-dasharray="3 2"'
        pred_label = "ring centre"
    else:
        pred_fill, pred_stroke, dash = "#f4a261", "#f4a261", ""
        pred_label = "output pin"
    gt_label = html.escape(f"GT {lat0:.4f}, {lon0:.4f}")
    pred_text = html.escape(
        f"{pred_label} {float(pred['lat']):.4f}, {float(pred['lon']):.4f}"
    )
    distance_text = html.escape(f"{case['distance_m']} m from GT")
    aria = html.escape(f"Offline schematic for case {case['id']}: {tier}")
    return (
        f'<svg class="schematic" viewBox="0 0 360 236" role="img" aria-label="{aria}">'
        '<rect x="0" y="0" width="360" height="236" rx="10" fill="#10151d"/>'
        '<path d="M20 118H340M180 14V214" stroke="#243044" stroke-width="1"/>'
        f'<circle cx="{center_x:.1f}" cy="{center_y:.1f}" r="{ring_r:.1f}" '
        'fill="none" stroke="#2f9e77" stroke-width="1.2" stroke-dasharray="5 5"/>'
        f'<line x1="{center_x:.1f}" y1="{center_y:.1f}" x2="{px:.1f}" y2="{py:.1f}" '
        'stroke="#8a96a8" stroke-width="1.4"/>'
        f'<circle cx="{center_x:.1f}" cy="{center_y:.1f}" r="6" fill="#2f9e77"/>'
        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6" fill="{pred_fill}" '
        f'stroke="{pred_stroke}" stroke-width="2"{dash}/>'
        f'<text x="14" y="22" fill="#dbe4f0" font-size="11" font-family="sans-serif">'
        f"{gt_label}</text>"
        f'<text x="346" y="22" fill="#dbe4f0" font-size="11" text-anchor="end" '
        f'font-family="sans-serif">{pred_text}</text>'
        f'<text x="180" y="224" fill="#9aa4b2" font-size="11" text-anchor="middle" '
        f'font-family="sans-serif">{distance_text} · dashed ring = 100 m</text>'
        "</svg>"
    )


def _render_candidate_list(case: dict[str, Any]) -> str:
    rows = []
    for cand in case["board_summary"]["top_candidates"]:
        cid = html.escape(str(cand.get("id", "")))
        label = html.escape(str(cand.get("label", "")))
        inliers = html.escape(str(cand.get("inliers", "?")))
        vpr = html.escape(str(cand.get("vpr_sim", "?")))
        decision = html.escape(str(cand.get("decision", "")))
        rows.append(
            f"<li><strong>{cid}</strong> {label} "
            f"<span class=\"muted\">· {inliers} inliers · VPR {vpr} · {decision}</span></li>"
        )
    return "<ul class=\"candidates\">" + "".join(rows) + "</ul>"


def _render_street_snap(case: dict[str, Any]) -> str:
    snap = case["board_summary"].get("street_snap")
    if not isinstance(snap, dict):
        return "Street snap: not run."
    ran = "ran" if snap.get("ran") else "not run"
    snapped = "snapped" if snap.get("snapped") else "did not snap"
    detail = (
        f"Street snap: {ran}, {snapped} ({snap.get('reason', 'unknown')})"
        f" · views {snap.get('views', '—')}"
        f" · best inliers {snap.get('best_inliers', '—')}"
        f" · best VPR {snap.get('best_vpr_sim', '—')}"
        f" · decision {snap.get('decision', '—')}"
    )
    return detail


def _render_fact_list(case: dict[str, Any]) -> str:
    gt = case["ground_truth"]
    pred = case["prediction"]
    usable = bool(pred["usable"])
    coord_label = "Output coordinates" if usable else "Candidate coordinates (not usable)"
    pred_label = "Output pin" if usable else "Rejected candidate"
    rows = [
        ("Ground truth", f"<code>{gt['lat']:.4f}, {gt['lon']:.4f}</code>"),
        (
            pred_label,
            f"<code>{pred['lat']:.5f}, {pred['lon']:.5f}</code> · "
            f"{html.escape(str(pred.get('label', '')))}",
        ),
        (coord_label, f"{case['distance_note']}: <strong>{case['distance_m']} m</strong>"),
        ("Saved run", f"{html.escape(case['dev_set'])} / {html.escape(case['source_run'])}"),
        ("Loop", f"{case['steps']} steps / {case['turns']} turns"),
        (
            "Saved model",
            f"{html.escape(str(case.get('model_used') or '—'))}"
            f" · role {html.escape(str(case.get('escalated_role') or 'none'))}",
        ),
        ("Saved cost", f"${float(case.get('saved_est_cost_usd') or 0):.6f}"),
    ]
    body = "".join(f"<dt>{label}</dt><dd>{value}</dd>" for label, value in rows)
    return f"<dl>{body}</dl>"


def _render_baseline_block(case: dict[str, Any]) -> str:
    baseline = case.get("c0_baseline")
    if not isinstance(baseline, dict):
        return ""
    b_label = html.escape(str(baseline["label"]))
    b_tier = html.escape(str(baseline["tier"]))
    b_tier_class = b_tier.lower()
    dist = baseline.get("distance_m")
    dist_txt = f"{dist} m" if dist is not None else "no coordinates"
    steps = baseline.get("steps")
    steps_txt = f" · {steps} steps" if steps is not None else ""
    note = html.escape(str(baseline["note"]))
    return (
        '<div class="baseline-compare">'
        "<h3>Baseline comparison</h3>"
        f'<p><strong>{b_label}</strong> '
        f'<span class="tier tier-{b_tier_class}">{b_tier}</span> '
        f'<span class="muted">· {html.escape(dist_txt)}{html.escape(steps_txt)}</span></p>'
        f"<p class=\"muted\">{note}</p>"
        "</div>"
    )


def _render_case(case: dict[str, Any], index: int, image_name: str) -> str:
    case_id = html.escape(case["id"])
    tier = html.escape(case["tier"])
    tier_class = tier.lower()
    label = html.escape(case["label"])
    summary = html.escape(case["summary"])
    failure = html.escape(case["failure_note"])
    image_href = html.escape(f"assets/{image_name}")
    image_alt = html.escape(case.get("image_alt") or f"Case {case['id']} query photo")
    license_text = html.escape(case["license"])
    attribution = html.escape(case["attribution"])
    source = html.escape(case["source"])
    evidence_items = "".join(
        f"<li>{html.escape(item)}</li>" for item in case["evidence"]
    )
    candidates = _render_candidate_list(case)
    snap = _render_street_snap(case)
    facts = _render_fact_list(case)
    baseline_html = _render_baseline_block(case)
    return f"""
    <article class="case" id="case-{case_id}" data-tier="{tier}" data-case-id="{case_id}" aria-labelledby="case-title-{case_id}">
      <header class="case-head">
        <div>
          <p class="kicker">Case {index} · {html.escape(case['dev_set'])} row {html.escape(case['source_id'])}</p>
          <h2 id="case-title-{case_id}">{label}</h2>
        </div>
        <span class="tier tier-{tier_class}">{tier}</span>
      </header>
      <p class="summary">{summary}</p>
      <div class="visuals">
        <figure class="photo">
          <img src="{image_href}" alt="{image_alt}">
          <figcaption>Query photo · {license_text} · saved {html.escape(case['source_run'])}</figcaption>
        </figure>
        <figure class="map">
          {_schematic_svg(case)}
          <figcaption>Offline schematic · not a map · ground truth in green</figcaption>
        </figure>
      </div>
      <div class="facts">
        <section>
          <h3>Evidence</h3>
          <ul class="evidence">{evidence_items}</ul>
          <h4>Board summary</h4>
          <p class="muted">{case['board_summary']['total_candidates']} candidates · {html.escape(snap)}</p>
          {candidates}
        </section>
        <section class="result">
          <h3>Result</h3>
          {facts}
          {baseline_html}
        </section>
      </div>
      <div class="notes">
        <section>
          <h3>Ground truth</h3>
          <p><code>{case['ground_truth']['lat']:.4f}, {case['ground_truth']['lon']:.4f}</code></p>
          <p class="muted">Public dev example; ground truth shown for evaluation, not used by the saved run at inference.</p>
        </section>
        <section class="failure">
          <h3>Failure note</h3>
          <p>{failure}</p>
        </section>
        <section>
          <h3>Licence / provenance</h3>
          <p>{license_text} · {attribution}<br>
          <span class="muted">Source: {source} · {html.escape(case['dev_set'])} / {html.escape(case['source_run'])} (saved dev replay)</span></p>
        </section>
      </div>
      <p class="back-link"><a href="#cases">↑ All cases</a></p>
    </article>"""


STYLE = """
:root { color-scheme: dark; --bg:#0b0f14; --panel:#131a23; --panel2:#0f151d;
  --text:#e6edf7; --muted:#9aa4b2; --line:#253040; --accent:#f4a261;
  --green:#2f9e77; --ring:#f4a261; --abstain:#9aa4b2; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--text);
  font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif;
  line-height:1.5; }
.wrap { max-width: 1180px; margin: 0 auto; padding: 32px 20px 56px; }
header.top h1 { margin:0 0 8px; font-size: clamp(28px, 4vw, 44px); letter-spacing:-0.02em; }
header.top p { margin: 6px 0; color: var(--muted); max-width: 820px; }
.pill-row { display:flex; flex-wrap:wrap; gap:8px; margin:18px 0 8px; }
.pill { border:1px solid var(--line); border-radius:999px; padding:4px 10px;
  font-size:12px; color:var(--muted); background:var(--panel2); }
.intro { border:1px solid var(--line); border-radius:12px; background:var(--panel);
  padding:14px 16px; margin:18px 0 26px; color:var(--muted); font-size:14px; }
.intro code { color:var(--text); }
.case-nav { display:flex; flex-wrap:wrap; gap:10px; margin:0 0 24px; }
.case-nav a { display:inline-flex; align-items:center; gap:8px; min-height:44px;
  padding:8px 14px; border:1px solid var(--line); border-radius:999px;
  background:var(--panel2); color:var(--text); text-decoration:none;
  font-size:14px; font-weight:600; }
.case-nav a:hover, .case-nav a:focus-visible { border-color:var(--accent); outline:2px solid transparent; }
.nav-tier { font-size:11px; letter-spacing:0.06em; color:var(--muted); }
.back-link { margin:18px 0 0; font-size:13px; }
.back-link a { display:inline-flex; align-items:center; min-height:34px; color:var(--muted);
  text-decoration:underline; text-underline-offset:3px; }
.back-link a:hover, .back-link a:focus-visible { color:var(--accent); }
.case { border:1px solid var(--line); border-radius:16px; background:var(--panel);
  padding:22px; margin:0 0 26px; }
.case-head { display:flex; align-items:flex-start; justify-content:space-between;
  gap:16px; }
.kicker { margin:0 0 4px; color:var(--muted); font-size:12px; text-transform:uppercase;
  letter-spacing:0.08em; }
h2 { margin:0; font-size:26px; }
h3 { margin:0 0 8px; font-size:15px; letter-spacing:0.01em; }
h4 { margin:16px 0 6px; font-size:13px; color:var(--muted); text-transform:uppercase;
  letter-spacing:0.07em; }
.tier { font-size:12px; font-weight:700; letter-spacing:0.08em; border-radius:999px;
  padding:5px 10px; white-space:nowrap; border:1px solid var(--line); }
.tier-confirmed { color:#8fe3c5; border-color:#2f9e77; background:#10251e; }
.tier-ring { color:#ffd0a3; border-color:#b46a35; background:#2a1d13; }
.tier-abstain { color:#cbd5e1; border-color:#64748b; background:#1a222d; }
.summary { margin:12px 0 18px; font-size:17px; }
.visuals { display:grid; grid-template-columns: minmax(0,1.35fr) minmax(0,1fr);
  gap:16px; align-items:start; }
figure { margin:0; }
.photo img { display:block; width:100%; height:auto; max-height:520px; object-fit:contain;
  object-position:left top; border-radius:10px; background:#05080c; border:1px solid var(--line); }
.schematic { display:block; width:100%; height:auto; border:1px solid var(--line);
  border-radius:10px; }
figcaption { margin-top:7px; color:var(--muted); font-size:12px; }
.facts { display:grid; grid-template-columns: minmax(0,1.45fr) minmax(0,1fr);
  gap:20px; margin-top:20px; }
section { min-width:0; }
.evidence { margin:0; padding-left:20px; }
.evidence li { margin:0 0 7px; font-size:14px; }
.candidates { margin:6px 0 0; padding-left:20px; font-size:13px; }
.candidates li { margin-bottom:4px; }
.muted { color:var(--muted); font-size:13px; }
dl { margin:0; display:grid; grid-template-columns: max-content minmax(0,1fr);
  gap:6px 12px; font-size:13px; }
dt { color:var(--muted); }
dd { margin:0; overflow-wrap:anywhere; }
.notes { display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:18px;
  margin-top:22px; padding-top:18px; border-top:1px solid var(--line); }
.failure { border-left:3px solid var(--accent); padding-left:12px; }
.baseline-compare { margin-top:16px; padding:12px; border:1px solid var(--line);
  border-radius:10px; background:var(--panel2); }
.baseline-compare p { margin:4px 0; font-size:13px; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:12px;
  background:var(--panel2); border:1px solid var(--line); border-radius:5px; padding:1px 4px; }
footer { color:var(--muted); font-size:12px; margin-top:24px; }
@media (max-width: 860px) {
  .visuals, .facts, .notes { grid-template-columns: 1fr; }
  .wrap { padding:22px 14px 40px; }
  .case { padding:16px; }
}
"""


def _render_case_nav(cases: list[dict[str, Any]]) -> str:
    links = "".join(
        f'<a href="#case-{html.escape(case["id"])}">'
        f'<span>{html.escape(case["label"])}</span>'
        f'<span class="nav-tier">{html.escape(case["tier"])}</span></a>'
        for case in cases
    )
    return f'<nav class="case-nav" id="cases" aria-label="Gallery cases">{links}</nav>'


def _render_html(data: dict[str, Any]) -> str:
    cases_html = "".join(
        _render_case(case, index, Path(case["image"]).name)
        for index, case in enumerate(data["cases"], start=1)
    )
    title = html.escape(data["title"])
    description = html.escape(data["description"])
    provenance = data["provenance"]
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="{description}">
  <title>{title}</title>
  <style>{STYLE}</style>
</head>
<body>
  <div class="wrap">
    <header class="top" id="top">
      <p class="kicker">Geo Rails · public development replays</p>
      <h1>{title}</h1>
      <p>{description}</p>
      <div class="pill-row">
        <span class="pill">3 cases</span>
        <span class="pill">1 CONFIRMED · 1 RING · 1 ABSTAIN</span>
        <span class="pill">Offline static HTML</span>
        <span class="pill">CC0 query photos</span>
      </div>
    </header>
    <div class="intro">
      <p><strong>What this is:</strong> a static evidence gallery built from saved public dev runs. Each panel shows the query photo, a schematic comparing output to ground truth, board evidence, ground truth and a failure note. No API keys or network calls are needed to build or view it.</p>
      <p><strong>Build:</strong> <code>python3 scripts/build_replay_gallery.py --out demo-out</code> then open <code>demo-out/index.html</code>.</p>
      <p><strong>Provenance:</strong> {html.escape(provenance.get('dev_dataset', ''))} · {html.escape(provenance.get('image_license', ''))} · {html.escape(provenance.get('saved_runs', ''))}</p>
    </div>
    {_render_case_nav(data['cases'])}
    <main>
{cases_html}
    </main>
    <footer>
      <p>{html.escape(provenance.get('proof_images', ''))}</p>
      <p>{html.escape(provenance.get('private_data', ''))}</p>
    </footer>
  </div>
</body>
</html>
"""


def _prepare_output_cases(
    data: dict[str, Any], images: dict[str, Path]
) -> list[dict[str, Any]]:
    out_cases: list[dict[str, Any]] = []
    for case in data["cases"]:
        item = json.loads(json.dumps(case))
        item["image"] = f"assets/{images[case['id']].name}"
        out_cases.append(item)
    return out_cases


def build_gallery(
    cases_path: Path = DEFAULT_CASES, out_dir: Path = DEFAULT_OUT
) -> Path:
    """Build the static gallery into an absent or empty output directory."""
    cases_path = Path(cases_path)
    out_dir = Path(out_dir)
    data, images = load_gallery(cases_path)
    _validate_out_dir(out_dir, cases_path.parent)
    out_cases = _prepare_output_cases(data, images)
    out_data = dict(data)
    out_data["cases"] = out_cases
    _validate_no_private_refs(out_data, "prepared output")
    html_text = _render_html(out_data)
    json_text = json.dumps(out_data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    _validate_no_private_refs(html_text, "rendered html")
    _validate_no_private_refs(json_text, "rendered gallery.json")
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    for case in out_cases:
        src = images[case["id"]]
        shutil.copyfile(src, assets_dir / src.name)
    (out_dir / "gallery.json").write_text(json_text, encoding="utf-8")
    (out_dir / "index.html").write_text(html_text, encoding="utf-8")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    try:
        out = build_gallery(args.cases, args.out)
    except (GalleryError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"built replay gallery: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
