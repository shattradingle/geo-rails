import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _isolated_geo_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep warm-worker spawns and LLM cooldowns out of unit tests by default."""
    monkeypatch.setenv("GEO_DISABLE_AIDET_WORKER", "1")
    monkeypatch.setenv("GEO_LLM_COOLDOWN_PATH", str(tmp_path / "llm_cooldown.json"))
    monkeypatch.setenv("GEO_AUTO_REVERSE", "0")
