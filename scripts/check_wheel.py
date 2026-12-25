"""Build and test a wheel offline, outside the source tree, using local base deps."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOOT = """
import runpy, sys
from pathlib import Path
target = Path(sys.argv[1])
sys.path.insert(0, str(target))
for name in ('curl_cffi', 'playwright'):
    sys.modules[name] = None
import geo_rails
assert Path(geo_rails.__file__).is_relative_to(target)
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name='__main__')
"""


def main():
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        src, dest = work / "src", work / "installed"
        shutil.copytree(ROOT / "geo_rails", src / "geo_rails", ignore=shutil.ignore_patterns("__pycache__"))
        for name in ("pyproject.toml", "README.md", "LICENSE"):
            shutil.copy(ROOT / name, src)
        pip = [sys.executable, "-m", "pip", "--disable-pip-version-check"]
        subprocess.run([*pip, "wheel", "--no-index", "--no-deps", "--no-build-isolation", str(src)],
                       cwd=work, check=True)
        subprocess.run([*pip, "install", "--no-index", "--no-deps", "--target", str(dest),
                        str(next(work.glob("geo_rails*.whl")))], cwd=work, check=True)
        assets = list((src / "geo_rails/data").rglob("*.json"))
        assert assets
        for asset in assets:
            assert (dest / asset.relative_to(src)).read_bytes() == asset.read_bytes()
        for name in ("geo-rails", "geo-rails-index"):
            subprocess.run([sys.executable, "-I", "-c", BOOT, str(dest), str(dest / "bin" / name), "--help"],
                           cwd=work, check=True, stdout=subprocess.DEVNULL)
        print(f"Wheel verified with {len(assets)} JSON assets and both CLI entry points")


if __name__ == "__main__":
    main()
