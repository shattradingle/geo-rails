from contextlib import contextmanager

import cv2
import numpy as np
import pytest

from geo_rails import street_api, sweep


def paint(path):
    rng = np.random.default_rng(3)
    img = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    cv2.imwrite(str(path), img)


class Loc:
    def __init__(self, page, selector):
        self.page, self.selector = page, selector
        self.first = self

    def count(self):
        return 1 if self.selector in {"body", "canvas"} else 0

    def is_visible(self):
        return False

    def inner_text(self, **_kw):
        return self.page.text


class FakePage:
    def __init__(self, fail_heading=None):
        self.text = ""
        self.url = "about:blank"
        self.fail_heading = fail_heading
        self.gotos = []
        self.shots = 0

    def goto(self, url, **_kw):
        self.gotos.append(url)
        if self.fail_heading is not None and f"heading={self.fail_heading}" in url:
            raise TimeoutError("navigation timed out")
        self.url = url

    def get_by_role(self, role, **_kw):
        return Loc(self, f"role:{role}")

    def locator(self, selector):
        return Loc(self, selector)

    def wait_for_selector(self, selector, **_kw):
        assert selector == "canvas"

    def wait_for_timeout(self, _ms):
        return None

    def screenshot(self, path=None, **_kw):
        self.shots += 1
        paint(path)


def factory(page, opens):
    @contextmanager
    def make():
        opens.append(page)
        yield page

    return make


def test_capture_pins_sweep_reuses_one_context(tmp_path):
    page = FakePage()
    opens = []
    pins = sweep.capture_pins_sweep(
        [("c01_1", 51.58, -0.07), ("c02_2", 51.59, -0.06)],
        (0, 90),
        tmp_path,
        page_factory=factory(page, opens),
    )
    assert len(opens) == 1
    assert len(page.gotos) == 4 and page.shots == 4
    assert [p.label for p in pins] == ["c01_1", "c02_2"]
    assert all(shot.status == "ok" for pin in pins for shot in pin.shots)
    assert pins[0].shots[0].heading == 0 and pins[0].shots[1].heading == 90
    assert (tmp_path / "c01_1_51.580000_-0.070000_h090.png").is_file()


def test_capture_sweep_keeps_partial_failure(tmp_path):
    page = FakePage(fail_heading=180)
    shots = sweep.capture_sweep(
        51.58,
        -0.07,
        (0, 90, 180, 270),
        tmp_path,
        page_factory=factory(page, []),
    )
    assert [s.status for s in shots] == ["ok", "ok", "error", "ok"]
    assert "TimeoutError" in (shots[2].error or "")
    assert shots[0].path and shots[0].stddev and shots[0].stddev > 10


def test_capture_pins_sweep_best_uses_stddev(tmp_path):
    pin = sweep.SweepPin(
        "x",
        51.58,
        -0.07,
        (
            sweep.SweepShot(0, "ok", "a.png", 20.0),
            sweep.SweepShot(90, "ok", "b.png", 80.0),
            sweep.SweepShot(180, "blank", "c.png", 0.0),
        ),
    )
    assert pin.best and pin.best.path == "b.png"
    assert sweep.SweepPin("x", 1, 1, ()).best is None


def test_headings_are_normalised_and_deduped_order_kept(tmp_path):
    page = FakePage()
    shots = sweep.capture_sweep(
        51.58, -0.07, (360, 450, -90), tmp_path, page_factory=factory(page, [])
    )
    assert [s.heading for s in shots] == [0, 90, 270]


@pytest.mark.parametrize(
    "headings",
    [(), (0.5,), (True,)],
)
def test_bad_headings_rejected(tmp_path, headings):
    with pytest.raises((ValueError, TypeError)):
        sweep.capture_sweep(51.58, -0.07, headings, tmp_path)


def test_empty_points_and_bad_coords(tmp_path):
    with pytest.raises(ValueError):
        sweep.capture_pins_sweep([], (0,), tmp_path)
    with pytest.raises(ValueError):
        sweep.capture_pins_sweep([("x", 91, 0)], (0,), tmp_path)


def test_label_is_sanitised(tmp_path):
    page = FakePage()
    pins = sweep.capture_pins_sweep(
        [("../evil label", 51.58, -0.07)],
        (0,),
        tmp_path,
        page_factory=factory(page, []),
    )
    assert pins[0].label == "../evil label"
    assert "evil_label" in pins[0].shots[0].path
    assert (tmp_path / ".._evil_label_51.580000_-0.070000_h000.png").is_file()

def test_http_sweep_dedupes_by_snapped_panoid(tmp_path, monkeypatch):
    calls = []
    def fake_meta(_session, lat, lon, _radius):
        return street_api.GsvMeta("PANO" if lat < 51.585 else "OTHER", lat, lon, 0.0, "2024-01")
    def fake_views(_session, meta, out_dir, headings, **_kw):
        calls.append(meta.panoid)
        path = out_dir / f"{meta.panoid}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        paint(path)
        return [{"source": "gsv", "path": str(path), "lat": meta.lat, "lon": meta.lon,
                 "heading": float(h), "panoid": meta.panoid, "date": meta.date,
                 "distance_m": 1.0, "status": "ok"} for h in headings]
    monkeypatch.setattr(street_api, "resolve_gsv", fake_meta)
    monkeypatch.setattr(street_api, "fetch_gsv_pano_views", fake_views)
    pins = sweep.capture_pins_sweep(
        [("a", 51.58, -0.07), ("b", 51.584, -0.07), ("c", 51.59, -0.07)],
        (0, 90), tmp_path, backend="http",
    )
    assert calls == ["PANO", "OTHER"]
    assert len(pins) == 3
    assert pins[1].shots == ()
    assert pins[0].shots[0].source == "gsv" and pins[0].shots[0].stddev > 10

