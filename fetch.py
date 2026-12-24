import json
import os
import random
import time
from pathlib import Path
from typing import Any
import requests

BASE_URL = "https://events.vex.com/api/v2"
ALLOWED_COUNTRIES = {
    "united states",
    "united states of america",
    "usa",
}

DATASETS = [
    ("Override", "V5RC", Path("./override")),
    ("Push Back", "V5RC", Path("./pushback")),
]


def load_dotenv_fallback(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class VexClient:
    def __init__(
        self,
        token: str,
        min_interval: float = 1.1,
        jitter: float = 0.25,
        max_retries: int = 16,
    ):
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        })
        self.min_interval = min_interval
        self.jitter = jitter
        self.max_retries = max_retries
        self._last_request = 0.0

    def get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{BASE_URL}{path}"
        for attempt in range(self.max_retries + 1):
            target_gap = self.min_interval + random.uniform(0.0, self.jitter)
            elapsed = time.monotonic() - self._last_request
            if elapsed < target_gap:
                time.sleep(target_gap - elapsed)

            resp = self.session.get(url, params=params, timeout=30)
            self._last_request = time.monotonic()

            if resp.status_code == 429:
                backoff = min(2.0 * (1.5 ** attempt), 90.0)
                raw_retry = resp.headers.get("Retry-After")
                try:
                    header_wait = float(raw_retry) if raw_retry is not None else 0.0
                except ValueError:
                    header_wait = 0.0
                wait = min(max(header_wait, backoff), 180.0)
                print(
                    f"[rate-limit] 429 on {path} (Retry-After={raw_retry!r}); "
                    f"sleeping {wait:.1f}s (attempt {attempt + 1}/{self.max_retries})"
                )
                time.sleep(wait)
                continue

            if resp.status_code >= 500 and attempt < self.max_retries:
                wait = min(2.0 * (2 ** attempt), 60.0)
                print(f"[retry] {resp.status_code} on {path}; sleeping {wait:.1f}s (attempt {attempt + 1})")
                time.sleep(wait)
                continue

            resp.raise_for_status()
            return resp.json()

        raise RuntimeError(f"Exhausted retries for {path}")

    def paginate(self, path: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        base_params = dict(params or {})
        base_params["per_page"] = 250
        page = 1
        items: list[dict[str, Any]] = []
        while True:
            base_params["page"] = page
            payload = self.get(path, base_params)
            data = payload.get("data", [])
            items.extend(data)
            meta = payload.get("meta", {})
            last_page = meta.get("last_page") or page
            if page >= last_page or not data:
                break
            page += 1
        return items


def match_us_country(event: dict[str, Any]) -> bool:
    loc = event.get("location") or {}
    country = (loc.get("country") or "").strip().lower()
    return country in ALLOWED_COUNTRIES


def is_high_school(team: dict[str, Any]) -> bool:
    grade = (team.get("grade") or "").strip().lower()
    return grade in {"high school", "high_school", "hs"}


def resolve_season_ids(
    seasons: list[dict[str, Any]],
    keyword: str,
    program_code: str | None = "V5RC",
) -> set[int]:
    needle = keyword.lower()
    matched: list[dict[str, Any]] = []
    for s in seasons:
        name = s.get("name") or ""
        if needle not in name.lower():
            continue
        code = ((s.get("program") or {}).get("code") or "").upper()
        if program_code and code != program_code.upper():
            continue
        matched.append(s)

    if not matched:
        raise ValueError(
            f"No seasons matched keyword {keyword!r} with program {program_code!r}."
        )

    for s in sorted(matched, key=lambda x: int(x["id"])):
        code = (s.get("program") or {}).get("code") or "?"
        print(f"  season {s['id']} | {code} | {s.get('name')}")

    return {int(s["id"]) for s in matched}


def extract_season_id(match: dict[str, Any], event_to_season: dict[int, int]) -> int | None:
    season = match.get("season")
    if isinstance(season, dict) and season.get("id") is not None:
        return int(season["id"])
    event = match.get("event")
    if isinstance(event, dict) and event.get("id") is not None:
        eid = int(event["id"])
        if eid in event_to_season:
            return event_to_season[eid]
    return None


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_season_events_cached(client: VexClient, cache_dir: Path, sid: int) -> list[dict[str, Any]]:
    cache_file = cache_dir / f"{sid}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    events = client.paginate("/events", {"season[]": [sid]})
    write_json_atomic(cache_file, events)
    return events


def load_event_teams_cached(client: VexClient, cache_dir: Path, eid: int) -> list[dict[str, Any]]:
    cache_file = cache_dir / f"{eid}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    teams = client.paginate(f"/events/{eid}/teams")
    write_json_atomic(cache_file, teams)
    return teams


def load_team_matches_cached(client: VexClient, cache_dir: Path, tid: int) -> list[dict[str, Any]]:
    cache_file = cache_dir / f"{tid}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    matches = client.paginate(f"/teams/{tid}/matches")
    write_json_atomic(cache_file, matches)
    return matches


def run_dataset(
    client: VexClient,
    seasons: list[dict[str, Any]],
    keyword: str,
    program_code: str | None,
    out_dir: Path,
) -> None:
    t0 = time.monotonic()
    print(f"[{keyword}] Matched seasons ({program_code or 'ALL'}) -> {out_dir}")
    season_ids = resolve_season_ids(seasons, keyword, program_code=program_code)

    season_cache = out_dir / "cache" / "season_events"
    roster_cache = out_dir / "cache" / "event_teams"
    match_cache = out_dir / "cache" / "team_matches"
    for d in (season_cache, roster_cache, match_cache):
        d.mkdir(parents=True, exist_ok=True)

    filtered_events: list[dict[str, Any]] = []
    seen_event_ids: set[int] = set()
    event_to_season: dict[int, int] = {}

    for sid in sorted(season_ids):
        events = load_season_events_cached(client, season_cache, sid)
        print(f"[{keyword}] Season {sid}: {len(events)} total events (cached/fetched)")
        for ev in events:
            eid = int(ev["id"])
            event_to_season[eid] = sid
            if eid in seen_event_ids:
                continue
            if match_us_country(ev):
                seen_event_ids.add(eid)
                filtered_events.append(ev)

    write_jsonl(out_dir / "events.jsonl", filtered_events)
    print(f"[{keyword}] Kept {len(filtered_events)} US events")

    hs_team_ids: set[int] = set()
    event_teams_rows: list[dict[str, Any]] = []

    for ev_idx, ev in enumerate(filtered_events, start=1):
        eid = int(ev["id"])
        teams = load_event_teams_cached(client, roster_cache, eid)
        hs_count = 0
        for t in teams:
            if not is_high_school(t):
                continue
            tid = int(t["id"])
            hs_team_ids.add(tid)
            hs_count += 1
            event_teams_rows.append({
                "event_id": eid,
                "event_sku": ev.get("sku"),
                "team_id": tid,
                "team_number": t.get("number"),
                "grade": t.get("grade"),
                "team": t,
            })
        if ev_idx % 25 == 0 or ev_idx == len(filtered_events):
            print(
                f"[{keyword}] Rosters {ev_idx}/{len(filtered_events)} events "
                f"(last {ev.get('sku')}: {hs_count} HS; {len(hs_team_ids)} unique HS teams)"
            )

    write_jsonl(out_dir / "hs_event_teams.jsonl", event_teams_rows)

    matches_path = out_dir / "hs_team_season_matches.jsonl"
    done_path = out_dir / "completed_teams.txt"

    completed_teams: set[int] = set()
    seen_match_keys: set[tuple[int, int]] = set()

    if done_path.exists():
        completed_teams = {
            int(line.strip())
            for line in done_path.read_text(encoding="utf-8").splitlines()
            if line.strip().isdigit()
        }

    if matches_path.exists():
        with matches_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                m = row.get("match") or {}
                if m.get("id") is not None:
                    seen_match_keys.add((int(row["queried_team_id"]), int(m["id"])))

    team_ids_sorted = sorted(hs_team_ids)
    total_teams = len(team_ids_sorted)
    skipped_teams = sum(1 for tid in team_ids_sorted if tid in completed_teams)
    saved_matches = 0
    print(f"[{keyword}] Fetching matches for {total_teams} HS teams ({skipped_teams} already completed)")

    with matches_path.open("a", encoding="utf-8") as matches_file, done_path.open("a", encoding="utf-8") as done_file:
        for idx, tid in enumerate(team_ids_sorted, start=1):
            if tid in completed_teams:
                continue

            matches = load_team_matches_cached(client, match_cache, tid)
            team_kept = 0
            for m in matches:
                msid = extract_season_id(m, event_to_season)
                if msid not in season_ids:
                    continue
                mid = m.get("id")
                if mid is not None:
                    key = (tid, int(mid))
                    if key in seen_match_keys:
                        continue
                    seen_match_keys.add(key)

                matches_file.write(json.dumps({
                    "queried_team_id": tid,
                    "season_filter_keyword": keyword,
                    "season_id": msid,
                    "match": m,
                }, ensure_ascii=False) + "\n")
                team_kept += 1
                saved_matches += 1

            matches_file.flush()
            done_file.write(f"{tid}\n")
            done_file.flush()

            if idx % 50 == 0 or idx == total_teams:
                elapsed = time.monotonic() - t0
                print(
                    f"[{keyword}] Matches {idx}/{total_teams} HS teams | "
                    f"saved {saved_matches} new rows (team {tid}: {team_kept} kept) | {elapsed:.1f}s"
                )

    print(f"[{keyword}] Done in {time.monotonic() - t0:.1f}s")


def main() -> None:
    load_dotenv_fallback(Path(__file__).with_name(".env"))
    token = os.environ.get("VEX_API_TOKEN") or os.environ.get("KEY")
    if not token:
        raise KeyError("Set VEX_API_TOKEN (or KEY) in your environment or .env")

    client = VexClient(token=token, min_interval=1.1, jitter=0.25, max_retries=16)
    print("Fetching /seasons...")
    seasons = client.paginate("/seasons")
    print(f"Loaded {len(seasons)} seasons.")

    for keyword, program_code, out_dir in DATASETS:
        run_dataset(client, seasons, keyword, program_code, out_dir)


if __name__ == "__main__":
    main()

