import json

import pytest
import requests

from geo_rails import overpass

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
