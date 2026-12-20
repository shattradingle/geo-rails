import json

import pytest
import requests

from geo_rails import _facade_osm, cluster, overpass, overpass_intersect

GOOD = json.dumps(
    {
        "elements": [
            {
                "type": "count",
                "id": 0,
                "tags": {
                    "nodes": "180",
                    "ways": "197",
                    "relations": "0",
                    "total": "377",
                },
            }
        ]
    }
).encode()


def test_parse_counts_good():
    counts = overpass.parse_counts(GOOD)
    assert counts == overpass.Counts(nodes=180, ways=197, relations=0, total=377)


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"not json",
        json.dumps({"elements": []}).encode(),
        json.dumps({"elements": [{"type": "node"}]}).encode(),
        json.dumps({"elements": [{"type": "count", "tags": {"nodes": "x"}}]}).encode(),
    ],
)
def test_parse_counts_rejects_malformed(payload):
    with pytest.raises(overpass.OverpassParseError):
        overpass.parse_counts(payload)


def test_partial_count_is_not_a_successful_probe():
    payload = json.dumps({**json.loads(GOOD), "remark": "runtime error: timeout"}).encode()
    with pytest.raises(overpass.OverpassParseError, match="remark"):
        overpass.parse_counts(payload)


def test_probe_endpoint_ok():
    def fetch(url, query, timeout):
        assert "[natural=tree]" in query
        return 200, GOOD, 1.25

    r = overpass.probe_endpoint("x", "http://x", overpass.build_query(), 5, fetch)
    assert r.ok and r.counts.total == 377 and r.http_status == 200


def test_probe_endpoint_http_error_keeps_body():
    def fetch(url, query, timeout):
        return 504, b"Gateway timeout", 32.0

    r = overpass.probe_endpoint("x", "http://x", overpass.build_query(), 5, fetch)
    assert not r.ok and r.http_status == 504 and "Gateway" in (r.error or "")


def test_probe_endpoint_timeout_and_connection_error():
    def timeout(url, query, timeout_s):
        raise requests.Timeout()

    def conn(url, query, timeout_s):
        raise requests.ConnectionError("refused")

    t = overpass.probe_endpoint("x", "http://x", "q", 5, timeout)
    c = overpass.probe_endpoint("x", "http://x", "q", 5, conn)
    assert not t.ok and "timeout" in (t.error or "")
    assert not c.ok and c.error == "ConnectionError"


def test_probe_endpoint_malformed_200():
    r = overpass.probe_endpoint(
        "x", "http://x", "q", 5, lambda *a: (200, b"<html/>", 1.0)
    )
    assert not r.ok and r.http_status == 200


def test_probe_all_partial_failure():
    def fetch(url, query, timeout):
        if "bad" in url:
            raise requests.Timeout()
        return 200, GOOD, 0.5

    results = overpass.probe_all(
        [("good", "http://good"), ("bad", "http://bad")], 5, fetch
    )
    assert len(results) == 2
    assert [r.ok for r in results] == [True, False]


CANDIDATES = json.dumps(
    {
        "elements": [
            {"type": "node", "id": 10, "lat": 51.5851, "lon": -0.0701},
            {
                "type": "way",
                "id": 20,
                "center": {"lat": 51.5859, "lon": -0.0709},
                "tags": {"name": "Bank", "amenity": "bank"},
            },
            {"type": "way", "id": 30, "tags": {"amenity": "bank"}},
            {"type": "count", "id": 0, "tags": {}},
            "junk",
        ]
    }
).encode()


def test_build_tag_query():
    q = overpass.build_tag_query(
        (51.58, -0.08, 51.59, -0.06), [("amenity", "bank"), ("shop", "bank")]
    )
    assert 'nwr["amenity"="bank"]' in q and 'nwr["shop"="bank"]' in q
    assert "out center" in q
    with pytest.raises(ValueError):
        overpass.build_tag_query((51.58, -0.08, 51.59, -0.06), [])
    with pytest.raises(ValueError):
        overpass.build_tag_query((51.59, -0.08, 51.58, -0.06), [("a", "b")])
    with pytest.raises(ValueError):
        overpass.build_tag_query((51.58, -0.08, 51.59, -0.06), [('a"b', "c")])


def test_parse_candidates_partial_and_malformed():
    got = overpass.parse_candidates(CANDIDATES)
    assert [c.osm_id for c in got] == [10, 20]
    assert got[1].label == "Bank"
    assert got[1].lat == 51.5859
    with pytest.raises(overpass.OverpassParseError):
        overpass.parse_candidates(b"not json")
    with pytest.raises(overpass.OverpassParseError):
        overpass.parse_candidates(b'{"elements": "x"}')
    assert overpass.parse_candidates(b'{"elements": []}') == ()


def test_rank_candidates_orders_by_bbox_center():
    got = overpass.parse_candidates(CANDIDATES)
    ranked = overpass.rank_candidates(got, (51.58, -0.08, 51.59, -0.06), 1)
    assert [c.osm_id for c in ranked] == [10]
    with pytest.raises(ValueError):
        overpass.rank_candidates(got, (51.58, -0.08, 51.59, -0.06), 0)


def test_fetch_candidates_ok_and_failures():
    def fetch(url, query, timeout):
        assert "amenity" in query
        return 200, CANDIDATES, 0.2

    got = overpass.fetch_candidates(
        (51.58, -0.08, 51.59, -0.06), [("amenity", "bank")], 1, fetch=fetch
    )
    assert len(got) == 1 and got[0].osm_id == 10

    def bad(url, query, timeout):
        return 504, b"gateway", 1.0

    with pytest.raises(RuntimeError):
        overpass.fetch_candidates(
            (51.58, -0.08, 51.59, -0.06), [("amenity", "bank")], 1, fetch=bad
        )

    def slow(url, query, timeout):
        raise requests.Timeout()

    with pytest.raises(TimeoutError):
        overpass.fetch_candidates(
            (51.58, -0.08, 51.59, -0.06), [("amenity", "bank")], 1, fetch=slow
        )


def test_fetch_candidates_network_error():
    def refused(url, query, timeout):
        raise requests.ConnectionError("nope")

    with pytest.raises(RuntimeError):
        overpass.fetch_candidates(
            (51.58, -0.08, 51.59, -0.06), [("amenity", "bank")], 1, fetch=refused
        )


def test_mirror_list_serves_data_and_skips_whitelist_gate():
    urls = [url for _, url in overpass.MIRRORS]
    assert urls[0] == overpass.OSM_DE
    assert urls[0].startswith("https://overpass-api.de/")
    assert len(set(urls)) == len(urls)
    assert all(url.startswith("https://") for url in urls)
    # overpass.openstreetmap.fr answers 500 "only available to white-listed
    # usages"; osm.ch only holds a Swiss extract (empty results elsewhere).
    assert not any("openstreetmap.fr" in url or "overpass.osm.ch" in url
                   for url in urls)


def test_mirror_lists_share_one_ordered_source():
    urls = tuple(url for _, url in overpass.MIRRORS)
    assert cluster.DEFAULT_ENDPOINTS == urls
    assert (cluster.PRIMARY, cluster.FALLBACK) == (urls[0], urls[1])
    assert tuple(overpass_intersect.MIRRORS) == urls
    assert _facade_osm.OVERPASS_MIRRORS == urls


def test_fetch_candidates_reports_every_mirror_failure():
    tried = []

    def fetch(url, query, timeout):
        tried.append(url)
        if "openstreetmap.fr" in url:
            raise AssertionError("whitelist-gated mirror must not be queried")
        return 500, b"This service is only available to white-listed usages", 0.1

    with pytest.raises(RuntimeError) as excinfo:
        overpass.fetch_candidates(
            (51.58, -0.08, 51.59, -0.06), [("amenity", "bank")], 1, fetch=fetch
        )
    message = str(excinfo.value)
    assert tried == [url for _, url in overpass.MIRRORS]
    assert message.count("HTTP 500") == len(tried)
    assert "maps.mail.ru" in message


def test_fetch_candidates_falls_through_to_working_mirror():
    def fetch(url, query, timeout):
        if "overpass-api.de" in url:
            return 500, b"whitelist", 0.1
        return 200, CANDIDATES, 0.2

    got = overpass.fetch_candidates(
        (51.58, -0.08, 51.59, -0.06), [("amenity", "bank")], 1, fetch=fetch
    )
    assert got and got[0].osm_id == 10
