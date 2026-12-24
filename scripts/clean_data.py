#!/usr/bin/env python3
"""Deduplicate, clean, and normalize raw VEX JSONL datasets into CSVs.

Reads:
    pushback/{events.jsonl, hs_event_teams.jsonl, hs_team_season_matches.jsonl}
    override/{events.jsonl, hs_event_teams.jsonl, hs_team_season_matches.jsonl}

Writes per-season CSVs to data/clean/{pushback,override}/:
    events.csv   (key: event_id)
    teams.csv    (key: team_id)
    matches.csv  (key: match_id, strictly sorted chronologically)
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "clean"

DATASETS = [
    ("pushback", 0, 197, "VEX V5 Robotics Competition 2025-2026: Push Back"),
    ("override", 1, 204, "VEX V5 Robotics Competition 2026-2027: Override"),
]

EVENT_TIER_MAP = {
    "other": 1,
    "unknown": 1,
    "regional": 2,
    "state": 3,
    "spotlight": 3,
    "signature": 4,
    "national": 5,
    "world": 6,
}

ROUND_ORDER_MAP = {
    2: 1,  # Qualifier
    6: 2,  # Round of 16
    3: 3,  # Quarterfinal
    4: 4,  # Semifinal
    5: 5,  # Final
    7: 6,  # Round Robin / Finals tiebreaker
}

ELIM_ROUNDS = {3, 4, 5, 6, 7}


def parse_iso_to_utc(ts: str | None) -> tuple[str, float] | tuple[None, None]:
    if not ts:
        return None, None
    s = str(ts).strip()
    if not s:
        return None, None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None, None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt_utc = dt.astimezone(timezone.utc)
    return dt_utc.isoformat().replace("+00:00", "Z"), dt_utc.timestamp()


def event_tier(level: str | None) -> int:
    if not level:
        return 1
    return EVENT_TIER_MAP.get(level.strip().lower(), 1)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    events_by_id: dict[int, dict[str, Any]] = {}
    event_start_epoch: dict[int, float] = {}
    teams_by_id: dict[int, dict[str, Any]] = {}
    hs_team_ids: set[int] = set()
    matches_by_id: dict[int, tuple[int, str, int, dict[str, Any]]] = {}

    drop_reasons = Counter()
    raw_rows_total = 0

    for season_key, season_order, default_season_id, default_season_name in DATASETS:
        ds_dir = ROOT / season_key
        print(f"\n[{season_key}] Loading raw JSONL from {ds_dir} ...")

        ev_count = 0
        with (ds_dir / "events.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                ev = json.loads(line)
                eid = int(ev["id"])
                loc = ev.get("location") or {}
                season_obj = ev.get("season") or {}
                start_iso, start_ep = parse_iso_to_utc(ev.get("start"))
                end_iso, _ = parse_iso_to_utc(ev.get("end"))
                level = ev.get("level") or "Other"
                events_by_id[eid] = {
                    "event_id": eid,
                    "season_id": int(season_obj.get("id") or default_season_id),
                    "season_name": season_obj.get("name") or default_season_name,
                    "sku": ev.get("sku") or "",
                    "name": ev.get("name") or "",
                    "level": level,
                    "event_tier": event_tier(level),
                    "start_ts": start_iso or "",
                    "end_ts": end_iso or "",
                    "city": loc.get("city") or "",
                    "region": loc.get("region") or "",
                    "country": loc.get("country") or "",
                    "is_us_event": 1,
                }
                if start_ep is not None:
                    event_start_epoch[eid] = start_ep
                ev_count += 1
        print(f"  Loaded {ev_count} US events")

        hs_seen_season = set()
        with (ds_dir / "hs_event_teams.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                tid = int(row["team_id"])
                t = row.get("team") or {}
                loc = t.get("location") or {}
                hs_team_ids.add(tid)
                hs_seen_season.add(tid)

                existing = teams_by_id.get(tid)
                if existing is None:
                    teams_by_id[tid] = {
                        "team_id": tid,
                        "team_number": t.get("number") or row.get("team_number") or "",
                        "team_name": t.get("team_name") or "",
                        "organization": t.get("organization") or "",
                        "grade": t.get("grade") or row.get("grade") or "High School",
                        "city": loc.get("city") or "",
                        "region": loc.get("region") or "",
                        "country": loc.get("country") or "",
                        "is_hs": 1,
                        "in_pushback": 0,
                        "in_override": 0,
                    }
                else:
                    # Prefer fuller metadata if previously seen as non-HS placeholder
                    if not existing["is_hs"]:
                        existing.update({
                            "team_number": t.get("number") or row.get("team_number") or existing["team_number"],
                            "team_name": t.get("team_name") or existing["team_name"],
                            "organization": t.get("organization") or existing["organization"],
                            "grade": t.get("grade") or row.get("grade") or "High School",
                            "city": loc.get("city") or existing["city"],
                            "region": loc.get("region") or existing["region"],
                            "country": loc.get("country") or existing["country"],
                            "is_hs": 1,
                        })
                teams_by_id[tid][f"in_{season_key}"] = 1
        print(f"  Loaded {len(hs_seen_season)} unique HS teams from rosters")

        ds_raw = 0
        ds_dups = 0
        ds_unique = 0
        with (ds_dir / "hs_team_season_matches.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                ds_raw += 1
                raw_rows_total += 1
                row = json.loads(line)
                m = row.get("match") or {}
                mid = m.get("id")
                if mid is None:
                    drop_reasons["missing_match_id"] += 1
                    continue
                mid = int(mid)
                if mid in matches_by_id:
                    ds_dups += 1
                    continue
                sid = int(row.get("season_id") or default_season_id)
                matches_by_id[mid] = (season_order, season_key, sid, m)
                ds_unique += 1
        print(f"  Matches: {ds_raw} raw rows -> {ds_unique} unique ({ds_dups} duplicate rows skipped)")

    print(f"\nFiltering {len(matches_by_id)} unique matches across both seasons ...")
    inferred_event_min_ep: dict[int, tuple[float, str]] = {}
    inferred_event_meta: dict[int, dict[str, Any]] = {}
    cleaned_matches: list[dict[str, Any]] = []

    for mid, (season_order, season_key, sid, m) in matches_by_id.items():
        r = m.get("round")
        if r == 1:
            drop_reasons["practice_round"] += 1
            continue

        alliances = m.get("alliances") or []
        by_color = {
            (a.get("color") or "").strip().lower(): a
            for a in alliances
        }
        red_a = by_color.get("red")
        blue_a = by_color.get("blue")
        if red_a is None or blue_a is None:
            drop_reasons["missing_alliance"] += 1
            continue

        red_score = red_a.get("score")
        blue_score = blue_a.get("score")
        if red_score is None or blue_score is None:
            drop_reasons["null_score"] += 1
            continue
        red_score = int(red_score)
        blue_score = int(blue_score)
        if red_score == 0 and blue_score == 0:
            drop_reasons["unscored_0_0"] += 1
            continue

        red_teams_raw = red_a.get("teams") or []
        blue_teams_raw = blue_a.get("teams") or []
        if len(red_teams_raw) != 2 or len(blue_teams_raw) != 2:
            drop_reasons["non_2v2_alliance"] += 1
            continue

        def extract_team(entry: dict[str, Any]) -> tuple[int | None, str]:
            tobj = entry.get("team") or {}
            tid = tobj.get("id")
            if tid is None:
                return None, ""
            return int(tid), tobj.get("name") or ""

        r1_id, r1_num = extract_team(red_teams_raw[0])
        r2_id, r2_num = extract_team(red_teams_raw[1])
        b1_id, b1_num = extract_team(blue_teams_raw[0])
        b2_id, b2_num = extract_team(blue_teams_raw[1])
        if None in (r1_id, r2_id, b1_id, b2_id):
            drop_reasons["missing_team_id"] += 1
            continue

        for tid, tnum in ((r1_id, r1_num), (r2_id, r2_num), (b1_id, b1_num), (b2_id, b2_num)):
            trow = teams_by_id.get(tid)
            if trow is None:
                trow = {
                    "team_id": tid,
                    "team_number": tnum,
                    "team_name": "",
                    "organization": "",
                    "grade": "",
                    "city": "",
                    "region": "",
                    "country": "",
                    "is_hs": 0,
                    "in_pushback": 0,
                    "in_override": 0,
                }
                teams_by_id[tid] = trow
            elif not trow["team_number"] and tnum:
                trow["team_number"] = tnum
            trow[f"in_{season_key}"] = 1

        ev_obj = m.get("event") or {}
        eid = int(ev_obj["id"])
        div_obj = m.get("division") or {}
        div_id = int(div_obj.get("id") or 1)

        started_iso, started_ep = parse_iso_to_utc(m.get("started"))
        scheduled_iso, scheduled_ep = parse_iso_to_utc(m.get("scheduled"))

        best_ep = started_ep if started_ep is not None else scheduled_ep
        best_iso = started_iso if started_iso is not None else scheduled_iso
        if best_ep is not None and best_iso is not None:
            prev = inferred_event_min_ep.get(eid)
            if prev is None or best_ep < prev[0]:
                inferred_event_min_ep[eid] = (best_ep, best_iso)

        if eid not in events_by_id and eid not in inferred_event_meta:
            default_sname = next(dn for sk, _, _, dn in DATASETS if sk == season_key)
            inferred_event_meta[eid] = {
                "event_id": eid,
                "season_id": sid,
                "season_name": default_sname,
                "sku": ev_obj.get("code") or "",
                "name": ev_obj.get("name") or "",
                "level": "Unknown",
                "event_tier": 1,
                "start_ts": "",
                "end_ts": "",
                "city": "",
                "region": "",
                "country": "",
                "is_us_event": 0,
            }

        # Fallback sort timestamp: started -> scheduled -> event.start -> 0
        if started_ep is not None and started_iso is not None:
            sort_ep, sort_iso = started_ep, started_iso
        elif scheduled_ep is not None and scheduled_iso is not None:
            sort_ep, sort_iso = scheduled_ep, scheduled_iso
        elif eid in event_start_epoch:
            sort_ep = event_start_epoch[eid]
            sort_iso = events_by_id[eid]["start_ts"]
        else:
            sort_ep = 0.0
            sort_iso = ""

        r_int = int(r) if r is not None else -1
        round_order = ROUND_ORDER_MAP.get(r_int, 9)
        is_elim = 1 if r_int in ELIM_ROUNDS else 0
        margin = red_score - blue_score
        if margin > 0:
            winner = "red"
        elif margin < 0:
            winner = "blue"
        else:
            winner = "tie"

        all_hs = int(
            r1_id in hs_team_ids
            and r2_id in hs_team_ids
            and b1_id in hs_team_ids
            and b2_id in hs_team_ids
        )
        in_us = 1 if eid in events_by_id else 0

        cleaned_matches.append({
            "_season_order": season_order,
            "match_id": mid,
            "season_id": sid,
            "season_key": season_key,
            "event_id": eid,
            "division_id": div_id,
            "round": r_int,
            "round_order": round_order,
            "is_elim": is_elim,
            "instance": int(m.get("instance") or 1),
            "matchnum": int(m.get("matchnum") or 0),
            "match_name": m.get("name") or "",
            "started_ts": started_iso or "",
            "scheduled_ts": scheduled_iso or "",
            "sort_ts": sort_iso,
            "sort_epoch": f"{sort_ep:.0f}",
            "_sort_ep_num": sort_ep,
            "red_team_1": r1_id,
            "red_team_2": r2_id,
            "blue_team_1": b1_id,
            "blue_team_2": b2_id,
            "red_score": red_score,
            "blue_score": blue_score,
            "margin": margin,
            "winner": winner,
            "all_hs": all_hs,
            "in_us_event": in_us,
        })

    for eid, meta in inferred_event_meta.items():
        if eid in inferred_event_min_ep:
            min_ep, min_iso = inferred_event_min_ep[eid]
            meta["start_ts"] = min_iso
            event_start_epoch[eid] = min_ep
        events_by_id[eid] = meta

    fixed_ts = 0
    for row in cleaned_matches:
        if row["_sort_ep_num"] == 0.0 and row["event_id"] in event_start_epoch:
            ep = event_start_epoch[row["event_id"]]
            row["_sort_ep_num"] = ep
            row["sort_epoch"] = f"{ep:.0f}"
            row["sort_ts"] = events_by_id[row["event_id"]]["start_ts"]
            fixed_ts += 1

    cleaned_matches.sort(key=lambda row: (
        row["_season_order"],
        row["_sort_ep_num"],
        row["event_id"],
        row["division_id"],
        row["round_order"],
        row["matchnum"],
        row["instance"],
        row["match_id"],
    ))

    event_cols = [
        "event_id", "season_id", "season_name", "sku", "name", "level",
        "event_tier", "start_ts", "end_ts", "city", "region", "country", "is_us_event",
    ]
    team_cols = [
        "team_id", "team_number", "team_name", "organization", "grade",
        "city", "region", "country", "is_hs", "in_pushback", "in_override",
    ]
    match_cols = [
        "match_id", "season_id", "season_key", "event_id", "division_id",
        "round", "round_order", "is_elim", "instance", "matchnum", "match_name",
        "started_ts", "scheduled_ts", "sort_ts", "sort_epoch",
        "red_team_1", "red_team_2", "blue_team_1", "blue_team_2",
        "red_score", "blue_score", "margin", "winner", "all_hs", "in_us_event",
    ]

    sorted_events = sorted(events_by_id.values(), key=lambda e: (e["season_id"], e["start_ts"], e["event_id"]))
    sorted_teams = sorted(teams_by_id.values(), key=lambda t: t["team_id"])

    print("\nCleaning summary:")
    print(f"Raw match rows read:      {raw_rows_total}")
    print(f"Unique matches kept:      {len(cleaned_matches)}")
    print(f"Dropped by reason:        {dict(drop_reasons)}")
    print(f"Unknown event ts fixed:   {fixed_ts}")
    print(f"Matches missing sort_ts:  {sum(1 for r in cleaned_matches if not r['sort_ts'])}")

    for season_key, _, season_id, _ in DATASETS:
        season_dir = OUT_DIR / season_key
        season_dir.mkdir(parents=True, exist_ok=True)

        s_events = [e for e in sorted_events if e["season_id"] == season_id]
        s_teams = [t for t in sorted_teams if t[f"in_{season_key}"] == 1]
        s_matches = [m for m in cleaned_matches if m["season_key"] == season_key]

        with (season_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=event_cols)
            w.writeheader()
            w.writerows(s_events)

        with (season_dir / "teams.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=team_cols)
            w.writeheader()
            w.writerows(s_teams)

        with (season_dir / "matches.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=match_cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(s_matches)

        print(
            f"[{season_key}] -> {season_dir} | "
            f"events={len(s_events)} (US={sum(e['is_us_event'] for e in s_events)}), "
            f"teams={len(s_teams)} (HS={sum(t['is_hs'] for t in s_teams)}), "
            f"matches={len(s_matches)}"
        )


if __name__ == "__main__":
    main()
