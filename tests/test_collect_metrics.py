import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("collect_metrics", ROOT / "scripts" / "collect_metrics.py")
cm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cm)


def fake_api(window):
    def http_json(url, token=None, accept=None):
        if url.endswith("/repos/o/r"):
            return {"stargazers_count": 3, "forks_count": 1, "subscribers_count": 2, "open_issues_count": 1}
        if "traffic/views" in url:
            return {"count": 0, "uniques": 9, "views": [
                {"timestamp": f"2026-01-{d:02d}T00:00:00Z", "count": c, "uniques": 1} for d, c in window]}
        if "traffic/clones" in url:
            return {"count": 0, "uniques": 1, "clones": []}
        if "popular/referrers" in url:
            return [{"referrer": "scholar.google.com", "count": 5, "uniques": 2}]
        if "popular/paths" in url:
            return []
        if "/stargazers" in url:
            return [] if "page=2" in url else [{"starred_at": "2026-01-02T00:00:00Z",
                                                 "user": {"login": "x", "html_url": "u"}}]
        if "/forks" in url:
            return [] if "page=2" in url else [{"created_at": "2026-01-03T00:00:00Z", "owner": {"login": "y"},
                                                 "html_url": "f", "stargazers_count": 0}]
        if "/issues" in url:
            return [] if "page=2" in url else [
                {"created_at": "2026-01-04T00:00:00Z", "user": {"login": "maint"}, "title": "a", "html_url": "1"},
                {"created_at": "2026-01-05T00:00:00Z", "user": {"login": "researcher"}, "title": "b",
                 "html_url": "2", "labels": [{"name": "adoption"}]},
            ]
        if "/releases" in url:
            return []
        if "pypistats" in url:
            return {"data": [{"date": "2026-01-01", "downloads": 7, "category": "without_mirrors"}]}
        raise AssertionError(url)
    return http_json


def test_collect_merges_overlapping_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(cm, "http_json", fake_api([(1, 4), (2, 5)]))
    cm.collect("o/r", "pkg", tmp_path, ["maint"], token="t")
    # Next day: window shifted, day 2 revised upward, day 3 new; day 1 must be kept
    monkeypatch.setattr(cm, "http_json", fake_api([(2, 6), (3, 1)]))
    cm.collect("o/r", "pkg", tmp_path, ["maint"], token="t")

    views = {r["date"]: int(r["count"]) for r in cm.read_csv(tmp_path / "views.csv")}
    assert views == {"2026-01-01": 4, "2026-01-02": 6, "2026-01-03": 1}
    ext = cm.read_csv(tmp_path / "external_issues_and_prs.csv")
    assert [r["author"] for r in ext] == ["researcher"]
    snap = cm.read_csv(tmp_path / "daily_snapshot.csv")
    assert len(snap) == 1 and snap[0]["views_total_recorded"] == "11"
    assert (tmp_path / "REPORT.md").read_text().count("scholar.google.com") == 1
