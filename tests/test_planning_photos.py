"""TDD tests for geo_rails.planning_photos (UK PlanIt + council Idox photo harvester)."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from geo_rails import planning_photos


def _photo_image(width: int = 420, height: int = 320, seed: int = 3) -> Image.Image:
    rng = np.random.default_rng(seed)
    # Warm brick-like gradient + realistic colour texture
    x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    base = np.stack([
        140 + 45 * x + 25 * np.sin(y * 14),
        75 + 30 * y + 20 * np.cos(x * 10),
        60 + 25 * (1 - x) + 0 * y,
    ], axis=-1)
    noise = rng.normal(0, 18, size=base.shape)
    arr = np.clip(base + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _cad_drawing_image(width: int = 600, height: int = 420) -> Image.Image:
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for x in range(40, width - 40, 40):
        draw.line([(x, 40), (x, height - 40)], fill=(10, 10, 10), width=2)
    for y in range(40, height - 40, 40):
        draw.line([(40, y), (width - 40, y)], fill=(10, 10, 10), width=2)
    return img


def _image_bytes(img: Image.Image, fmt: str = "JPEG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@dataclass
class _FakeResponse:
    status_code: int = 200
    text: str = ""
    content: bytes = b""
    _json: Any = None

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self._json


class _FakeSession:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.urls: list[str] = []

    def get(self, url: str, params: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None, timeout: float | None = None):
        self.urls.append(url)
        return self._handler(url, params, headers)


def test_is_real_photograph_accepts_photo_and_rejects_cad_drawing() -> None:
    assert planning_photos.is_real_photograph(_photo_image()) is True
    assert planning_photos.is_real_photograph(_cad_drawing_image()) is False
    assert planning_photos.is_real_photograph(_photo_image(120, 90)) is False


def test_search_planit_applications_ranks_rear_courtyard_idox_first() -> None:
    payload = {
        "records": [
            {
                "uid": "APP-1", "area_name": "Westminster", "address": "10 Main St",
                "description": "Display of non-illuminated fascia sign",
                "url": "https://example.gov.uk/app/1",
                "location": {"type": "Point", "coordinates": [-0.1280, 51.5129]},
            },
            {
                "uid": "APP-2", "area_name": "Westminster", "address": "4 Rear Mews",
                "description": "Erection of rear extension and courtyard brick elevation alterations to Grade II listed building",
                "url": "https://idoxpa.westminster.gov.uk/online-applications/applicationDetails.do?keyVal=XYZ&activeTab=summary",
                "location": {"type": "Point", "coordinates": [-0.1281, 51.5130]},
            },
        ]
    }
    session = _FakeSession(lambda u, p, h: _FakeResponse(200, _json=payload))
    apps = planning_photos.search_planit_applications(51.5129, -0.1280, radius_m=300.0, session=session)
    assert len(apps) == 2
    assert apps[0]["uid"] == "APP-2"
    assert apps[0]["address"] == "4 Rear Mews"
    assert apps[0]["lat"] == pytest.approx(51.5130)
    assert apps[0]["lon"] == pytest.approx(-0.1281)


def test_discover_document_links_prioritizes_photos_and_skips_admin_docs() -> None:
    html = """
    <html><body><table>
      <tr><td>Delegated Report</td><td><a href="/online-applications/files/AAA/pdf/DELEGATED_REPORT.pdf">View</a></td></tr>
      <tr><td>Existing Site Photographs</td><td><a href="/online-applications/files/BBB/pdf/EXISTING_PHOTOGRAPHS.pdf">View</a></td></tr>
      <tr><td>Design and Access Statement</td><td><a href="/online-applications/files/CCC/pdf/DESIGN_AND_ACCESS.pdf">View</a></td></tr>
      <tr><td>Decision Notice</td><td><a href="/online-applications/files/DDD/pdf/DECISION_NOTICE.pdf">View</a></td></tr>
      <tr><td>Bad Link</td><td><a href="javascript:void(0)">View</a></td></tr>
    </table></body></html>
    """
    base = "https://idoxpa.westminster.gov.uk/online-applications/applicationDetails.do?keyVal=XYZ&activeTab=summary"
    session = _FakeSession(lambda u, p, h: _FakeResponse(200, text=html))
    docs = planning_photos.discover_document_links(base, session=session)
    titles = [d["title"] for d in docs]
    assert "Existing Site Photographs" in titles
    assert "Design and Access Statement" in titles
    assert "Delegated Report" not in titles
    assert "Decision Notice" not in titles
    assert docs[0]["title"] == "Existing Site Photographs"
    assert docs[0]["url"].startswith("https://idoxpa.westminster.gov.uk/")


def test_extract_pdf_photos_extracts_real_photo_and_drops_cad_and_dupes(tmp_path: Path) -> None:
    # Build a real multi-page PDF via Pillow containing: photo, exact duplicate photo, and CAD drawing
    p1 = _photo_image(420, 320, seed=5)
    p2 = p1.copy()
    cad = _cad_drawing_image(500, 360)
    pdf_path = tmp_path / "site_photos.pdf"
    p1.save(pdf_path, "PDF", save_all=True, append_images=[p2, cad])

    out_dir = tmp_path / "extracted"
    saved = planning_photos.extract_pdf_photos(pdf_path, out_dir, max_images=6)
    assert len(saved) == 1
    assert saved[0].is_file()


def test_fetch_planning_photos_end_to_end_stages_jpgs(tmp_path: Path) -> None:
    pdf_buf = io.BytesIO()
    _photo_image(420, 320, seed=9).save(pdf_buf, format="PDF")
    pdf_bytes = pdf_buf.getvalue()
    planit_json = {
        "records": [{
            "uid": "24/00123/FULL", "area_name": "Westminster", "address": "12 Courtyard Mews",
            "description": "Rear brick elevation and courtyard works",
            "url": "https://idoxpa.westminster.gov.uk/online-applications/applicationDetails.do?keyVal=K1&activeTab=summary",
            "location": {"type": "Point", "coordinates": [-0.1282, 51.5131]},
        }]
    }
    docs_html = (
        '<table><tr><td>Existing Courtyard Photographs</td>'
        '<td><a href="/online-applications/files/F1/pdf/EXISTING_PHOTOS.pdf">View</a></td></tr></table>'
    )

    def handler(url: str, params, headers):
        if "planit.org.uk" in url:
            return _FakeResponse(200, _json=planit_json)
        if "activeTab=documents" in url:
            return _FakeResponse(200, text=docs_html)
        if "activeTab=summary" in url:
            return _FakeResponse(200, text="<html>ok</html>")
        if url.endswith("EXISTING_PHOTOS.pdf"):
            return _FakeResponse(200, content=pdf_bytes)
        return _FakeResponse(404)

    res = planning_photos.fetch_planning_photos(
        51.5129, -0.1280, tmp_path, radius_m=250.0, max_apps=3, max_photos=5,
        session=_FakeSession(handler),
    )
    assert res["count"] == 1
    v = res["views"][0]
    assert v["source"] == "planning"
    assert v["address"] == "12 Courtyard Mews"
    assert v["app_uid"] == "24/00123/FULL"
    assert Path(v["path"]).is_file()
