import json

import pytest

from geo_rails import streetclip


def test_build_prompts_normalises_and_rejects():
    got = streetclip.build_prompts(["  London,  United Kingdom ", "Riga, Latvia"])
    assert got == [
        "a street view photo of London, United Kingdom.",
        "a street view photo of Riga, Latvia.",
    ]
    with pytest.raises(ValueError):
        streetclip.build_prompts([])
    with pytest.raises(ValueError):
        streetclip.build_prompts(["a", "a"])
    with pytest.raises(ValueError):
        streetclip.build_prompts(["  "])


def test_result_to_dict_rounds():
    result = streetclip.StreetClipResult(
        "x.png",
        streetclip.MODEL,
        1.2345,
        (streetclip.RegionScore("London", 0.123456),),
    )
    doc = result.to_dict()
    assert doc["latency_s"] == 1.23
    assert doc["predictions"] == [{"label": "London", "score": 0.123456}]


def test_predict_missing_file():
    with pytest.raises(FileNotFoundError):
        streetclip.predict("/nonexistent/x.png")


def test_main_usage(capsys):
    assert streetclip.main(["prog"]) == 2
    assert "usage" in json.loads(capsys.readouterr().out)["error"]
