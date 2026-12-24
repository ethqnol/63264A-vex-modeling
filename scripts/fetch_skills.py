#!/usr/bin/env python3
"""Resumable fetcher for VEX Robot Skills via /events/{eid}/skills.

Reads US events from {season}/events.jsonl, caches raw JSON per event under
{season}/cache/event_skills/{eid}.json, and appends normalized rows to
{season}/event_skills.jsonl.
"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parent.parent
BASE_URL = "https://events.vex.com/api/v2"
SEASONS = ["pushback", "override"]
MIN_INTERVAL = 1.25
LOG_PATH = ROOT / "fetch_skills.log"


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("fetch_skills")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(LOG_PATH, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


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
        logger: logging.Logger,
        min_interval: float = MIN_INTERVAL,
        jitter: float = 0.25,
        max_retries: int = 16,
    ):
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        })
        self.logger = logger
        self.min_interval = min_interval
        self.jitter = jitter
        self.max_retries = max_retries
        self._last_request = 0.0
        self.request_count = 0
        self.rate_limit_count = 0

    def get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{BASE_URL}{path}"
        for attempt in range(self.max_retries + 1):
            target_gap = self.min_interval + random.uniform(0.0, self.jitter)
            elapsed = time.monotonic() - self._last_request
            if elapsed < target_gap:
                time.sleep(target_gap - elapsed)

            resp = self.session.get(url, params=params, timeout=30)
            self._last_request = time.monotonic()
            self.request_count += 1

            if resp.status_code == 429:
                self.rate_limit_count += 1
                backoff = min(2.0 * (1.5 ** attempt), 90.0)
                raw_retry = resp.headers.get("Retry-After")
                try:
                    header_wait = float(raw_retry) if raw_retry is not None else 0.0
                except ValueError:
                    header_wait = 0.0
                wait = min(max(header_wait, backoff), 180.0)
                self.logger.warning(
                    "429 on %s (Retry-After=%r, total_429=%d); sleeping %.1fs (attempt %d/%d)",
                    path, raw_retry, self.rate_limit_count, wait, attempt + 1, self.max_retries,
                )
                time.sleep(wait)
                continue

            if resp.status_code >= 500 and attempt < self.max_retries:
                wait = min(2.0 * (2 ** attempt), 60.0)
                self.logger.warning(
                    "%d on %s; sleeping %.1fs (attempt %d/%d)",
                    resp.status_code, path, wait, attempt + 1, self.max_retries,
                )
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


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def fmt_duration(seconds: float) -> str:
    s = int(max(0.0, seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {sec:02d}s"
    return f"{m}m {sec:02d}s"


def fetch_season_skills(client: VexClient, season: str, logger: logging.Logger) -> tuple[int, int]:
    season_dir = ROOT / season
    events_path = season_dir / "events.jsonl"
    cache_dir = season_dir / "cache" / "event_skills"
    done_path = season_dir / "completed_skill_events.txt"
    out_path = season_dir / "event_skills.jsonl"
    cache_dir.mkdir(parents=True, exist_ok=True)

    events: list[dict[str, Any]] = []
    with events_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                events.append(json.loads(line))

    completed: set[int] = set()
    if done_path.exists():
        completed = {
            int(line.strip())
            for line in done_path.read_text(encoding="utf-8").splitlines()
            if line.strip().isdigit()
        }

    total_events = len(events)
    remaining = sum(1 for ev in events if int(ev["id"]) not in completed)
    logger.info("[%s] Starting: %d US events (%d done, %d remaining)", season, total_events, len(completed), remaining)

    t0 = time.monotonic()
    fetched_events = 0
    cached_hits = 0
    saved_rows = 0

    with out_path.open("a", encoding="utf-8") as fout, done_path.open("a", encoding="utf-8") as fdone:
        for idx, ev in enumerate(events, start=1):
            eid = int(ev["id"])
            if eid in completed:
                continue

            cache_file = cache_dir / f"{eid}.json"
            if cache_file.exists():
                skills = json.loads(cache_file.read_text(encoding="utf-8"))
                cached_hits += 1
            else:
                skills = client.paginate(f"/events/{eid}/skills")
                write_json_atomic(cache_file, skills)

            event_end = ev.get("end") or ev.get("start") or ""
            for s in skills:
                fout.write(json.dumps({
                    "event_id": eid,
                    "event_end": event_end,
                    "skill": s,
                }, ensure_ascii=False) + "\n")
                saved_rows += 1

            fout.flush()
            fdone.write(f"{eid}\n")
            fdone.flush()
            fetched_events += 1

            if fetched_events % 10 == 0 or fetched_events == remaining or idx == total_events:
                elapsed = time.monotonic() - t0
                rate = fetched_events / max(elapsed, 1e-6)
                eta = (remaining - fetched_events) / max(rate, 1e-6)
                logger.info(
                    "[%s] %d/%d events (+%d new, %d cached) | %d rows | 429s=%d | elapsed=%s | eta=%s",
                    season, len(completed) + fetched_events, total_events,
                    fetched_events, cached_hits, saved_rows,
                    client.rate_limit_count, fmt_duration(elapsed), fmt_duration(eta),
                )

    logger.info(
        "[%s] Finished: +%d events (%d cached), %d rows in %s -> %s",
        season, fetched_events, cached_hits, saved_rows, fmt_duration(time.monotonic() - t0), out_path,
    )
    return fetched_events, saved_rows


def main() -> None:
    logger = setup_logging()
    load_dotenv_fallback(ROOT / ".env")
    token = os.environ.get("VEX_API_TOKEN") or os.environ.get("KEY")
    if not token:
        raise KeyError("Set VEX_API_TOKEN (or KEY) in environment or .env")

    client = VexClient(token=token, logger=logger, min_interval=MIN_INTERVAL)
    t_all = time.monotonic()
    logger.info("Fetching Robot Skills for seasons: %s (log -> %s)", ", ".join(SEASONS), LOG_PATH)

    total_new = 0
    total_rows = 0
    for season in SEASONS:
        new_ev, rows = fetch_season_skills(client, season, logger)
        total_new += new_ev
        total_rows += rows

    logger.info(
        "All done: +%d events, %d rows, %d requests, %d 429s, total=%s",
        total_new, total_rows, client.request_count, client.rate_limit_count,
        fmt_duration(time.monotonic() - t_all),
    )


if __name__ == "__main__":
    main()
