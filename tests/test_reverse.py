import pytest

from geo_rails import reverse


def test_blocked_markers_text_and_url():
    assert "captcha" in reverse.blocked_markers("Please solve this CAPTCHA", "x")
    assert reverse.blocked_markers("normal page", "https://x.test/challenge/1")
    assert reverse.blocked_markers("normal page", "https://x.test/images") == ()


def test_parse_hits_dedupes_filters_and_limits():
    pairs = [("One", "https://a.test/1"), (" One ", "https://a.test/1")]
    pairs += [("", "https://b.test"), ("Two", "javascript:void(0)")]
    pairs += [(f"T{i}", f"https://c.test/{i}") for i in range(15)]
    hits = reverse.parse_hits(pairs, ["tower", "skyline"])
    assert [h.title for h in hits[:2]] == ["One", "T0"]
    assert len(hits) == reverse.MAX_HITS
    assert hits[0].label == "tower" and hits[1].label == "skyline"


def test_visual_labels_extracts_yandex_phrase():
    text = "Image appears to contain London skyline tower Similar images Sites"
    assert reverse.visual_labels(text) == ("London skyline tower",)
    assert reverse.visual_labels("nothing here") == ()


def test_parse_hits_without_labels():
    hits = reverse.parse_hits([("Title", "https://a.test")])
    assert hits[0].label is None


def test_search_rejects_unknown_engine_and_missing_file(tmp_path):
    with pytest.raises(ValueError):
        reverse.search("google", tmp_path / "x.png", tmp_path)
    with pytest.raises(FileNotFoundError):
        reverse.search("bing", tmp_path / "missing.png", tmp_path)


def test_search_all_records_engine_errors(tmp_path, monkeypatch):
    image = tmp_path / "x.png"
    image.write_bytes(b"x")

    def boom(name, *_a, **_k):
        raise reverse.ReverseError(f"{name} blocked")

    monkeypatch.setattr(reverse, "search", boom)
    payload = reverse.search_all(image, tmp_path, engines=("bing", "yandex"))
    assert [item["status"] for item in payload] == ["error", "error"]
    assert "bing blocked" in payload[0]["detail"]


def test_off_domain_redirect_catches_bing_marketing_page():
    reason = reverse.off_domain_redirect(
        reverse.ENGINES["bing"],
        "https://explore.microsoft.com/en-gb/bing/visual-search/?cs=1",
    )
    assert reason and "explore.microsoft.com" in reason
    assert reverse.off_domain_redirect(
        reverse.ENGINES["bing"], "https://www.bing.com/images/search?view=detailv2"
    ) is None
    assert reverse.off_domain_redirect(
        reverse.ENGINES["yandex"], "https://yandex.com/images/search?rpt=imageview"
    ) is None


def test_filter_external_anchors_drops_yandex_chrome():
    pairs = [
        ("Log in", "https://passport.yandex.com/auth"),
        ("1280×720", "https://i.ytimg.com/vi/abc/maxresdefault.jpg"),
        ("Flowerpower Musikkneipe", "https://2-pos.de/bar/1?utm_source=yandexsmartcamera"),
        ("Yandex Maps", "https://yandex.com/maps/"),
        ("Shutterstock bar", "https://www.shutterstock.com/image/123"),
    ]
    kept = reverse.filter_engine_anchors("yandex", pairs)
    assert [url for _, url in kept] == [
        "https://2-pos.de/bar/1?utm_source=yandexsmartcamera",
        "https://www.shutterstock.com/image/123",
    ]


def test_visual_labels_keeps_unicode_smart_camera_tags():
    text = "Image appears to contain\nресторан\nсовременный бар\nbar cocktail\nSimilar images\nSites"
    labels = reverse.visual_labels(text)
    assert labels and "ресторан" in labels[0] and "бар" in labels[0]


def test_wait_for_result_url_distinguishes_blocked_from_timeout():
    class _Page:
        def __init__(self, url: str) -> None:
            self.url = url

        def wait_for_timeout(self, _ms: int) -> None:
            pass

    assert reverse._wait_for_result_url(_Page("https://yandex.com/showcaptcha"), ("rpt=imageview",), max_ms=50) == "blocked"
    assert reverse._wait_for_result_url(_Page("https://yandex.com/images/search?rpt=imageview"), ("rpt=imageview",), max_ms=50) == "ok"
    assert reverse._wait_for_result_url(_Page("https://yandex.com/images/"), ("rpt=imageview",), max_ms=0) == "timeout"

