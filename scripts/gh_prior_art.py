"""Query GitHub for open-source visual-geolocation prior art.

Search payloads are parsed at the boundary into typed structs; all network
calls carry a timeout. Results are written atomically so a partial run never
leaves a half-written report behind.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

import requests

API = "https://api.github.com/search/repositories"
RAW = "https://raw.githubusercontent.com/{repo}/HEAD/README.md"
UA = "geo-rails-prior-art/1.0"
STATE_DIR = Path(
    os.environ.get("GEO_RAILS_STATE_DIR", str(Path.home() / ".cache/geo_rails/prior_art"))
).expanduser()
QUERIES = (
    "geolocation image AI",
    "visual geolocation street view",
    "GeoCLIP",
    "OSV5M",
    "PIGEON geolocation",
    "GeoGuessr AI",
    "OSINT geolocation image",
    "StreetCLIP",
)


class GitHubError(RuntimeError):
    """GitHub returned a non-2xx response or an unparseable body."""


@dataclass(frozen=True)
class Repo:
    full_name: str
    stars: int
    pushed_at: str
    description: str
    url: str
    topics: tuple[str, ...] = ()
    archived: bool = False


@dataclass
class SearchState:
    seen: dict[str, Repo] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _get_json(url: str, timeout: float = 25.0) -> dict:
    try:
        response = requests.get(
            url,
            headers={"Accept": "application/vnd.github+json", "User-Agent": UA},
            timeout=timeout,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise GitHubError(f"fetch failed for {url}: {exc}") from exc
    try:
        return json.loads(response.text)
    except ValueError as exc:
        raise GitHubError(f"non-JSON body for {url}: {exc}") from exc


def repo_from_item(item: dict) -> Repo:
    """Parse one search item; missing required fields is a contract violation."""
    try:
        return Repo(
            full_name=str(item["full_name"]),
            stars=int(item["stargazers_count"]),
            pushed_at=str(item["pushed_at"]),
            description=str(item.get("description") or ""),
            url=str(item["html_url"]),
            topics=tuple(item.get("topics") or ()),
            archived=bool(item.get("archived", False)),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise GitHubError(f"malformed repo item: {exc}") from exc


def search(query: str) -> list[Repo]:
    params = urllib.parse.urlencode(
        {"q": query, "sort": "stars", "order": "desc", "per_page": 10}
    )
    payload = _get_json(f"{API}?{params}")
    items = payload.get("items")
    if not isinstance(items, list):
        raise GitHubError(f"no items list for query {query!r}")
    return [repo_from_item(item) for item in items]


def fetch_readme(repo: str, timeout: float = 20.0) -> str:
    url = RAW.format(repo=repo)
    try:
        response = requests.get(url, headers={"User-Agent": UA}, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise GitHubError(f"README fetch failed for {repo}: {exc}") from exc
    return response.text[:200_000]


def write_atomic(path: str, text: str) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".gh_prior_art.", text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def run(queries: tuple[str, ...], readme_dir: str | None) -> SearchState:
    state = SearchState()
    for i, query in enumerate(queries):
        if i:
            time.sleep(7)  # unauthenticated search is 10 req/min
        try:
            for repo in search(query):
                prev = state.seen.get(repo.full_name)
                if prev is None or repo.stars > prev.stars:
                    state.seen[repo.full_name] = repo
        except GitHubError as exc:
            state.errors.append(str(exc))
    if readme_dir:
        for repo in sorted(state.seen.values(), key=lambda r: -r.stars):
            try:
                text = fetch_readme(repo.full_name)
            except GitHubError as exc:
                state.errors.append(str(exc))
                continue
            safe = repo.full_name.replace("/", "__")
            write_atomic(os.path.join(readme_dir, f"{safe}.md"), text)
    return state


def to_json(state: SearchState) -> str:
    repos = [r.__dict__ for r in sorted(state.seen.values(), key=lambda r: -r.stars)]
    return json.dumps({"repos": repos, "errors": state.errors}, indent=2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(STATE_DIR / "gh_prior_art.json"))
    parser.add_argument("--readmes", default=str(STATE_DIR / "gh_prior_art_readmes"))
    args = parser.parse_args(argv)
    state = run(QUERIES, args.readmes)
    write_atomic(args.out, to_json(state))
    print(f"{len(state.seen)} repos, {len(state.errors)} errors -> {args.out}")
    for err in state.errors:
        print(f"error: {err}", file=sys.stderr)
    return 1 if state.errors and not state.seen else 0


if __name__ == "__main__":
    raise SystemExit(main())
