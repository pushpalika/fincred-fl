#!/usr/bin/env python3
"""Snapshot GitHub + PyPI usage metrics into CSV files for long-term evidence.

GitHub only keeps 14 days of traffic data (views, clones, referrers), so this
script is run daily by .github/workflows/usage-metrics.yml and merges each new
window into permanent CSVs on the `metrics` branch.

Usage:
  GH_TOKEN=... python scripts/collect_metrics.py --repo owner/fincred-fl \
      --pypi fincred-fl --out metrics-data --maintainers alice,bob

Traffic endpoints need a token with push/admin access to the repo (a
fine-grained PAT with "Administration: read" + "Contents: read"). Everything
else works with the default GITHUB_TOKEN. Uses only the standard library.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional

API = "https://api.github.com"
TODAY = dt.datetime.now(dt.timezone.utc).date().isoformat()


def http_json(url: str, token: Optional[str] = None, accept: str = "application/vnd.github+json"):
    req = urllib.request.Request(url, headers={"Accept": accept, "User-Agent": "fincred-fl-metrics"})
    if token and url.startswith(API):
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def paginate(path: str, token: Optional[str], accept: str = "application/vnd.github+json",
             params: str = "") -> List[dict]:
    items, page = [], 1
    while True:
        sep = "&" if params else ""
        batch = http_json(f"{API}{path}?per_page=100&page={page}{sep}{params}", token, accept)
        if not batch:
            return items
        items.extend(batch)
        if len(batch) < 100:
            return items
        page += 1


def safe(label: str, fn, default=None):
    try:
        return fn()
    except urllib.error.HTTPError as exc:
        print(f"  ! {label}: HTTP {exc.code} ({exc.reason}) - skipped", file=sys.stderr)
    except Exception as exc:  # network errors, JSON errors
        print(f"  ! {label}: {exc} - skipped", file=sys.stderr)
    return default


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: Iterable[dict], fields: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def merge_by_key(path: Path, new_rows: List[dict], key: str, fields: List[str]) -> List[dict]:
    """Merge rows keyed by `key`; numeric fields keep the max seen (windows overlap)."""
    merged = {r[key]: r for r in read_csv(path)}
    for r in new_rows:
        old = merged.get(str(r[key]))
        if old:
            for f in fields:
                if f == key:
                    continue
                try:
                    r[f] = max(int(old.get(f) or 0), int(r.get(f) or 0))
                except ValueError:
                    r[f] = r.get(f) or old.get(f)
        merged[str(r[key])] = {f: r.get(f, "") for f in fields}
    rows = sorted(merged.values(), key=lambda r: r[key])
    write_csv(path, rows, fields)
    return rows


def collect(repo: str, pypi: Optional[str], out: Path, maintainers: List[str],
            token: Optional[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    print(f"Collecting metrics for {repo} on {TODAY}")

    info = safe("repo", lambda: http_json(f"{API}/repos/{repo}", token), {}) or {}

    # Traffic (14-day windows) -> permanent daily history
    views = safe("traffic/views", lambda: http_json(f"{API}/repos/{repo}/traffic/views", token), {}) or {}
    clones = safe("traffic/clones", lambda: http_json(f"{API}/repos/{repo}/traffic/clones", token), {}) or {}
    tf = ["date", "count", "uniques"]
    views_rows = merge_by_key(out / "views.csv",
                              [{"date": v["timestamp"][:10], "count": v["count"], "uniques": v["uniques"]}
                               for v in views.get("views", [])], "date", tf)
    clones_rows = merge_by_key(out / "clones.csv",
                               [{"date": v["timestamp"][:10], "count": v["count"], "uniques": v["uniques"]}
                                for v in clones.get("clones", [])], "date", tf)

    referrers = safe("referrers", lambda: http_json(f"{API}/repos/{repo}/traffic/popular/referrers", token), [])
    paths = safe("paths", lambda: http_json(f"{API}/repos/{repo}/traffic/popular/paths", token), [])
    if referrers is not None or paths is not None:
        snap = out / "referrers" / f"{TODAY}.json"
        snap.parent.mkdir(parents=True, exist_ok=True)
        snap.write_text(json.dumps({"referrers": referrers, "paths": paths}, indent=2))

    # Who starred / forked, and when (public information)
    stars = safe("stargazers", lambda: paginate(f"/repos/{repo}/stargazers", token,
                                                 "application/vnd.github.star+json"), []) or []
    write_csv(out / "stargazers.csv",
              [{"starred_at": s.get("starred_at", ""), "login": s["user"]["login"],
                "profile": s["user"]["html_url"]} for s in stars if s.get("user")],
              ["starred_at", "login", "profile"])
    forks = safe("forks", lambda: paginate(f"/repos/{repo}/forks", token, params="sort=oldest"), []) or []
    write_csv(out / "forks.csv",
              [{"created_at": f["created_at"], "owner": f["owner"]["login"],
                "fork": f["html_url"], "stars": f["stargazers_count"]} for f in forks],
              ["created_at", "owner", "fork", "stars"])

    # Issues / PRs opened by people other than the maintainers = independent engagement
    issues = safe("issues", lambda: paginate(f"/repos/{repo}/issues", token, params="state=all"), []) or []
    maint = {m.lower() for m in maintainers}
    external = [i for i in issues if i["user"]["login"].lower() not in maint]
    write_csv(out / "external_issues_and_prs.csv",
              [{"created_at": i["created_at"], "author": i["user"]["login"],
                "type": "pr" if "pull_request" in i else "issue",
                "labels": ";".join(l["name"] for l in i.get("labels", [])),
                "title": i["title"], "url": i["html_url"]} for i in external],
              ["created_at", "author", "type", "labels", "title", "url"])

    releases = safe("releases", lambda: paginate(f"/repos/{repo}/releases", token), []) or []
    release_downloads = sum(a.get("download_count", 0) for r in releases for a in r.get("assets", []))

    # PyPI downloads (pypistats.org keeps ~180 days; we keep them forever)
    pypi_total = ""
    if pypi:
        data = safe("pypistats", lambda: http_json(
            f"https://pypistats.org/api/packages/{pypi}/overall?mirrors=false"), {}) or {}
        rows = [{"date": d["date"], "downloads": d["downloads"]}
                for d in data.get("data", []) if d.get("category") == "without_mirrors"]
        merged = merge_by_key(out / "pypi_downloads.csv", rows, "date", ["date", "downloads"])
        pypi_total = sum(int(r["downloads"] or 0) for r in merged)

    snapshot = {
        "date": TODAY,
        "stars": info.get("stargazers_count", ""),
        "forks": info.get("forks_count", ""),
        "watchers": info.get("subscribers_count", ""),
        "open_issues": info.get("open_issues_count", ""),
        "external_issues_prs_total": len(external),
        "views_total_recorded": sum(int(r["count"] or 0) for r in views_rows),
        "unique_visitors_14d": views.get("uniques", ""),
        "clones_total_recorded": sum(int(r["count"] or 0) for r in clones_rows),
        "unique_cloners_14d": clones.get("uniques", ""),
        "release_asset_downloads": release_downloads,
        "pypi_downloads_total_recorded": pypi_total,
    }
    fields = list(snapshot)
    daily = [r for r in read_csv(out / "daily_snapshot.csv") if r.get("date") != TODAY] + [snapshot]
    write_csv(out / "daily_snapshot.csv", daily, fields)
    write_report(out, repo, snapshot, stars, forks, external, referrers or [])
    print(json.dumps(snapshot, indent=2))


def write_report(out: Path, repo: str, snap: dict, stars, forks, external, referrers) -> None:
    lines = [
        f"# Usage evidence report: {repo}",
        "",
        f"_Auto-generated {TODAY} by scripts/collect_metrics.py. Raw data is in the CSV files next to this report._",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    lines += [f"| {k.replace('_', ' ')} | {v} |" for k, v in snap.items() if k != "date"]
    lines += ["", "## Top referrers (last 14 days)", ""]
    lines += [f"- {r['referrer']}: {r['count']} views, {r['uniques']} unique" for r in referrers[:10]] or ["- none yet"]
    lines += ["", "## Forks", ""]
    lines += [f"- {f['created_at'][:10]} {f['owner']['login']} ({f['html_url']})" for f in forks[-20:]] or ["- none yet"]
    lines += ["", "## Independent issues and pull requests (most recent 20)", ""]
    lines += [f"- {i['created_at'][:10]} @{i['user']['login']}: [{i['title']}]({i['html_url']})"
              for i in external[-20:]] or ["- none yet"]
    lines += ["", f"Total stargazers recorded: {len(stars)} (see stargazers.csv for dates)."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="owner/name")
    ap.add_argument("--pypi", help="PyPI package name")
    ap.add_argument("--out", default="metrics-data")
    ap.add_argument("--maintainers", default="", help="comma-separated GitHub logins to exclude")
    args = ap.parse_args()
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    maint = [m.strip() for m in args.maintainers.split(",") if m.strip()]
    collect(args.repo, args.pypi, Path(args.out), maint, token)
    return 0


if __name__ == "__main__":
    sys.exit(main())
