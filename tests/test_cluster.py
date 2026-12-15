import json

import pytest
import requests

from geo_rails import cluster

BBOX = (51.575, -0.085, 51.595, -0.055)
ANCHOR = cluster.Tag("highway", "residential")
TREE = cluster.Nearby(cluster.Tag("natural", "tree"), 30)
PARK = cluster.Nearby(cluster.Tag("leisure"), 60)


def feature(payload):
    return cluster.parse_features(json.dumps({"elements": payload}).encode())


def road(osm_id=1, lat=51.58, lon=-0.07, step=0.0002):
    return {
        "type": "way",
        "id": osm_id,
        "tags": {"highway": "residential"},
        "geometry": [
            {"lat": lat, "lon": lon},
            {"lat": lat + step, "lon": lon},
        ],
    }


def point(osm_type, osm_id, lat, lon, tags):
    return {"type": osm_type, "id": osm_id, "lat": lat, "lon": lon, "tags": tags}


def test_build_query_uses_around_and_radii():
    query = cluster.build_cluster_query(BBOX, ANCHOR, [TREE, PARK])
    assert (
        'way["highway"="residential"](51.575,-0.085,51.595,-0.055)->.anchors' in query
    )
    assert "around.anchors:30" in query and "around.anchors:60" in query
    assert '["natural"="tree"]' in query and '["leisure"]' in query
    assert "out geom 3000" in query


@pytest.mark.parametrize(
    "anchor,near,radius",
    [
        (cluster.Tag("high way"), [TREE], 50),
        (cluster.Tag("highway", 'a"b'), [TREE], 50),
        (ANCHOR, [], 50),
        (ANCHOR, [TREE], 0),
        (ANCHOR, [TREE], 501),
    ],
)
def test_build_query_rejects_unsafe_or_empty(anchor, near, radius):
    with pytest.raises(ValueError):
        cluster.build_cluster_query(BBOX, anchor, near, radius)


def test_build_query_rejects_bad_bbox():
    with pytest.raises(ValueError):
        cluster.build_cluster_query((0, 0, 0, 1), ANCHOR, [TREE])


def test_parse_features_node_and_way():
    payload = [
        point("node", 2, 51.5801, -0.0701, {"natural": "tree"}),
        road(),
        {"type": "way", "id": 9, "tags": {"leisure": "park"}},
        {"type": "way", "id": True, "tags": {}},
        {"type": "node", "id": 3, "lat": True, "lon": 0},
        "junk",
    ]
    parsed = feature(payload)
    assert len(parsed) == 2
    assert parsed[0].osm_id == 2 and parsed[0].geometry == ((51.5801, -0.0701),)
    assert parsed[1].geometry[0] == (51.58, -0.07)
    assert parsed[1].lat == pytest.approx(51.5801)


@pytest.mark.parametrize("payload", [b"", b"no json", b"[]", b'{"elements": 3}'])
def test_parse_features_rejects_malformed(payload):
    with pytest.raises(cluster.ClusterParseError):
        cluster.parse_features(payload)


def test_build_clusters_keeps_required_and_sorts_by_tightness():
    feats = feature(
        [
            road(1, 51.58, -0.07),
            road(2, 51.585, -0.07),
            point("node", 10, 51.5801, -0.0701, {"natural": "tree"}),
            point("node", 11, 51.5854, -0.0701, {"natural": "tree"}),
            point("way", 12, 51.58015, -0.0702, {"leisure": "park"}),
            point("way", 13, 51.58545, -0.0702, {"leisure": "park"}),
        ]
    )
    pins = cluster.build_clusters(feats, ANCHOR, [TREE, PARK], 60, 20)
    assert [p.osm_id for p in pins] == [1, 2]
    assert pins[0].tightness_m < pins[1].tightness_m
    assert pins[0].bearing_deg == pytest.approx(0)
    assert pins[0].matched == ("natural", "leisure")
    assert 51.58 <= pins[0].lat <= 51.5802


def test_build_clusters_rejects_when_a_nearby_tag_is_missing():
    feats = feature([road(), point("node", 10, 51.5801, -0.0701, {"natural": "tree"})])
    assert cluster.build_clusters(feats, ANCHOR, [TREE, PARK], 60) == ()
    assert len(cluster.build_clusters(feats, ANCHOR, [TREE], 60)) == 1


def test_build_clusters_honours_limit():
    feats = feature(
        [
            road(1),
            road(2, 51.585, -0.07),
            point("node", 10, 51.5801, -0.0701, {"natural": "tree"}),
            point("node", 11, 51.5851, -0.0701, {"natural": "tree"}),
        ]
    )
    assert len(cluster.build_clusters(feats, ANCHOR, [TREE], 60, 1)) == 1


def test_fetch_cluster_falls_back_to_second_mirror():
    body = json.dumps(
        {
            "elements": [
                road(),
                point("node", 10, 51.5801, -0.0701, {"natural": "tree"}),
                point("way", 11, 51.5802, -0.0702, {"leisure": "park"}),
            ]
        }
    ).encode()
    calls = []

    def fetch(url, query, timeout):
        calls.append((url, timeout))
        if url == cluster.PRIMARY:
            return 500, b"upstream error", 0.5
        return 200, body, 0.8

    reply = cluster.fetch_cluster(
        BBOX, ANCHOR, [TREE, PARK], 60, 20, timeout=12, fetch=fetch
    )
    assert len(reply.pins) == 1
    assert reply.endpoint == cluster.FALLBACK
    assert [c[1] for c in calls] == [12, 12]


def test_fetch_cluster_reports_all_mirror_failures():
    def fetch(url, query, timeout):
        if "mail.ru" in url:
            raise requests.Timeout("slow")
        return 200, b"not json", 0.1

    with pytest.raises(RuntimeError) as err:
        cluster.fetch_cluster(BBOX, ANCHOR, [TREE], 50, fetch=fetch)
    message = str(err.value)
    assert cluster.PRIMARY in message and cluster.FALLBACK in message
    assert "timeout" in message and "not JSON" in message
