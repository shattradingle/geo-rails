from contextlib import contextmanager

import cv2
import numpy as np
import pytest

from geo_rails import street_api, streetview


def paint(path, textured: bool, green: bool = False):
    img = np.full((120, 160, 3), 128, dtype=np.uint8)
    if textured:
        rng = np.random.default_rng(0)
        img = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    if green:
        img[30:90, 30:130] = (60, 175, 80)
    cv2.imwrite(str(path), img)


class Loc:
    def __init__(self, page, selector):
        self.page, self.selector = page, selector
        self.first = self

    def count(self):
        if self.selector == "body" or self.selector == "canvas":
            return 1
        return 0

    def is_visible(self):
        return False

    def inner_text(self, **_kw):
        return self.page.text


class FakePage:
    def __init__(self, text="", green=False):
        self.text = text
        self.green = green
        self.url = "https://www.google.com/maps/@?api=1&map_action=pano"
        self.thumb = False
        self.gotos = []

    def goto(self, url, **_kw):
        self.gotos.append(url)
        self.url = url
        self.thumb = self.thumb or "ggpht.com/cbk" in url

    def get_by_role(self, role, **_kw):
        return Loc(self, f"role:{role}")

    def locator(self, selector):
        return Loc(self, selector)

    def wait_for_selector(self, selector, **_kw):
        assert selector == "canvas"

    def wait_for_timeout(self, _ms):
        return None

    def screenshot(self, path=None, **_kw):
        paint(path, textured=self.thumb, green=self.green)

    def set_input_files(self, selector, files, **_kw):
        self.url = f"lens:{selector}:{files}"


def factory(page):
    @contextmanager
    def make():
        yield page

    return make


def test_image_stats_blank_and_textured(tmp_path):
    blank = tmp_path / "blank.png"
    paint(blank, textured=False)
    assert streetview.image_stats(blank).stddev == 0.0
    assert not streetview.image_stats(blank).ok

    noisy = tmp_path / "noise.png"
    paint(noisy, textured=True)
    stats = streetview.image_stats(noisy)
    assert stats.width == 160 and stats.height == 120
    assert stats.stddev > 10 and stats.ok


def test_image_stats_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        streetview.image_stats(tmp_path / "nope.png")


@pytest.mark.parametrize(
    "url,text,expected",
    [
        ("https://www.google.com/sorry/index", "", True),
        ("https://www.google.com/maps", "Please complete the CAPTCHA", True),
        ("https://www.google.com/maps", "No Street View imagery here", False),
        (
            "https://lens.google.com/upload",
            "our systems detected unusual traffic",
            True,
        ),
    ],
)
def test_is_captcha(url, text, expected):
    assert streetview.is_captcha(url, text) is expected


def test_no_pano():
    assert streetview.no_pano("No Street View Imagery available here.")
    assert not streetview.no_pano("Times Square")


def test_classify_mapillary():
    assert streetview.classify_mapillary("ok", 1, False)[0]
    assert streetview.classify_mapillary("ok", 0, False, 0.01)[0]
    assert streetview.classify_mapillary("ok", 0, True)[0]
    present, why = streetview.classify_mapillary(
        "Sorry, something went wrong.", 1, False
    )
    assert not present and "error" in why
    assert not streetview.classify_mapillary("no imagery", 1, True)[0]


def test_parse_lens_labels_dedupes_and_truncates():
    text = "\n".join(["hello", "hello", "x", "  a   b  ", "z" * 80])
    assert streetview.parse_lens_labels(text) == ("hello", "a b")


def test_streetview_blank_canvas_uses_thumbnail(tmp_path):
    page = FakePage("No Street View imagery available here.")
    result = streetview.capture_streetview(
        51.585, -0.070, out_path=tmp_path / "sv.png", page_factory=factory(page)
    )
    assert result.status == "ok"
    assert result.source == "ggpht_thumbnail"
    assert result.stddev > 10
    assert (tmp_path / "sv.png").is_file()
    assert any("ggpht.com/cbk" in url for url in page.gotos)


def test_streetview_blank_without_fallback(tmp_path):
    page = FakePage("No Street View imagery available here.")
    result = streetview.capture_streetview(
        51.585,
        -0.070,
        out_path=tmp_path / "sv.png",
        page_factory=factory(page),
        fallback=False,
    )
    assert result.status == "blank"
    assert result.stddev == 0.0


def test_streetview_captcha_never_falls_back(tmp_path):
    page = FakePage("Our systems detected unusual traffic. Complete the CAPTCHA.")
    result = streetview.capture_streetview(
        51.585, -0.070, out_path=tmp_path / "sv.png", page_factory=factory(page)
    )
    assert result.status == "blocked_captcha"
    assert not any("ggpht.com" in url for url in page.gotos)
    assert (tmp_path / "sv.png").is_file()


def test_streetview_rejects_bad_coords(tmp_path):
    with pytest.raises(ValueError):
        streetview.capture_streetview(91, 0, out_path=tmp_path / "x.png")


def test_mapillary_presence_from_coverage(tmp_path):
    page = FakePage("Log in | Mapillary", green=True)
    result = streetview.capture_mapillary(
        51.585, -0.070, out_path=tmp_path / "m.png", page_factory=factory(page)
    )
    assert result.status == "ok"
    assert result.imagery_present is True
    assert result.coverage_fraction and result.coverage_fraction > 0.0005


def test_mapillary_app_error_is_not_presence(tmp_path):
    page = FakePage("Sorry, something went wrong.")
    result = streetview.capture_mapillary(
        51.585, -0.070, out_path=tmp_path / "m.png", page_factory=factory(page)
    )
    assert result.status == "no_imagery"
    assert result.imagery_present is False


def test_lens_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        streetview.upload_lens(tmp_path / "missing.png")


def test_lens_upload_with_fake_page(tmp_path):
    src = tmp_path / "input.png"
    paint(src, textured=True)
    page = FakePage("Visual matches\nBarclays Bank\nLondon\n")
    page.thumb = True
    result = streetview.upload_lens(src, tmp_path, page_factory=factory(page))
    assert result.status == "ok"
    assert "Barclays Bank" in result.labels
    assert result.page_url.startswith("lens:")
    assert (tmp_path / "lens_input.png").is_file()

def test_streetview_http_primary_skips_browser(tmp_path, monkeypatch):
    image = tmp_path / "http.jpg"
    cv2.imwrite(str(image), np.random.default_rng(1).integers(0, 255, (120, 160, 3), dtype=np.uint8))
    monkeypatch.setattr(street_api, "fetch_street_views", lambda *a, **k: [{
        "source": "gsv", "path": str(image), "lat": 51.5, "lon": -0.1, "heading": 0,
        "panoid": "PANO", "date": "2024-01", "distance_m": 0.0, "status": "ok",
    }])
    result = streetview.capture_streetview(51.585, -0.070, out_path=tmp_path / "out.png")
    assert result.status == "ok" and result.source == "gsv_http"
    assert result.width == 160 and result.stddev > 10


def test_streetview_http_empty_falls_back_to_browser(tmp_path, monkeypatch):
    monkeypatch.setattr(street_api, "fetch_street_views", lambda *a, **k: [])
    page = FakePage()
    result = streetview.capture_streetview(
        51.585, -0.070, out_path=tmp_path / "sv.png", page_factory=factory(page), backend="http"
    )
    assert result.status == "ok" and result.source != "gsv_http"
    assert page.gotos and "heading=0" in page.gotos[0]

