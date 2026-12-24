#!/usr/bin/env python3
"""Build strictly causal ("as-of" pre-match) engineered feature CSVs.

Reads from data/clean/{pushback,override}/:
    events.csv, teams.csv, matches.csv

Writes to data/features/{pushback,override}/:
    team_match_features.csv  (key: match_id, team_id — 4 rows per match)
    match_features.csv       (key: match_id — 1 row per match, exact same order as matches.csv)
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "clean"
FEAT_DIR = ROOT / "data" / "features"

MU0 = 25.0
SIGMA0 = 25.0 / 3.0
BETA = 25.0 / 6.0
TAU_MATCH = 25.0 / 300.0
TAU_DAY = 0.09
DRAW_EPS = 0.15  # calibrated for ~0.8% ties in VEX

PREV_SEASON_WEIGHT = 0.55
PREV_SEASON_SIGMA_INFLATE = 5.0

OPR_HALF_LIFE_DAYS = 90.0
OPR_LAMBDA = 2.0
JOD_LAMBDA = 3.0
BASELINE_WINDOW_DAYS = 30

EMA_FAST_ALPHA = 2.0 / (6.0 + 1.0)
EMA_SLOW_ALPHA = 2.0 / (20.0 + 1.0)

IGNORED_ORGS = {"", "none", "n/a", "independent", "home school", "homeschool"}

SQRT2 = math.sqrt(2.0)
SQRT2PI = math.sqrt(2.0 * math.pi)
INV_SQRT2PI = 1.0 / SQRT2PI


def norm_pdf(x: float) -> float:
    return INV_SQRT2PI * math.exp(-0.5 * x * x)


def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / SQRT2)


def v_win(t: float, eps: float) -> float:
    x = t - eps
    if x < -6.0:
        # Asymptotic Mills ratio avoids 0/0 underflow
        return -x - 1.0 / x + 2.0 / (x * x * x)
    denom = norm_cdf(x)
    if denom < 1e-30:
        return -x
    return norm_pdf(x) / denom


def w_win(t: float, eps: float) -> float:
    x = t - eps
    v = v_win(t, eps)
    return max(0.0, min(1.0, v * (v + x)))


def v_draw(t: float, eps: float) -> float:
    a = eps - t
    b = -eps - t
    if abs(t) > 6.0:
        return -t
    num = norm_pdf(b) - norm_pdf(a)
    denom = norm_cdf(a) - norm_cdf(b)
    if denom < 1e-30:
        return -t
    return num / denom


def w_draw(t: float, eps: float) -> float:
    a = eps - t
    b = -eps - t
    if abs(t) > 6.0:
        return 1.0
    denom = norm_cdf(a) - norm_cdf(b)
    if denom < 1e-30:
        return 1.0
    v = v_draw(t, eps)
    term = (a * norm_pdf(a) - b * norm_pdf(b)) / denom
    return max(0.0, min(1.0, v * v + term))


def ts2_update_2v2(
    mu_r1: float, sig_r1: float,
    mu_r2: float, sig_r2: float,
    mu_b1: float, sig_b1: float,
    mu_b2: float, sig_b2: float,
    winner: str,
    step_scale: float = 1.0,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    var_r1, var_r2 = sig_r1 * sig_r1, sig_r2 * sig_r2
    var_b1, var_b2 = sig_b1 * sig_b1, sig_b2 * sig_b2
    c2 = 2.0 * BETA * BETA + var_r1 + var_r2 + var_b1 + var_b2
    c = math.sqrt(c2)

    mu_r = mu_r1 + mu_r2
    mu_b = mu_b1 + mu_b2

    if winner == "red":
        t = (mu_r - mu_b) / c
        v, w = v_win(t, DRAW_EPS), w_win(t, DRAW_EPS)
        sign_r, sign_b = 1.0, -1.0
    elif winner == "blue":
        t = (mu_b - mu_r) / c
        v, w = v_win(t, DRAW_EPS), w_win(t, DRAW_EPS)
        sign_r, sign_b = -1.0, 1.0
    else:
        t = (mu_r - mu_b) / c
        v, w = v_draw(t, DRAW_EPS), w_draw(t, DRAW_EPS)
        sign_r, sign_b = 1.0, -1.0

    def upd(mu: float, var: float, sgn: float, is_draw: bool) -> tuple[float, float]:
        if is_draw:
            new_mu = mu + sgn * (var / c) * v
        else:
            new_mu = mu + sgn * step_scale * (var / c) * v
        factor = max(0.05, 1.0 - (var / c2) * w)
        new_sig = max(0.5, min(SIGMA0, math.sqrt(var * factor)))
        return new_mu, new_sig

    is_d = winner == "tie"
    return (
        upd(mu_r1, var_r1, sign_r, is_d),
        upd(mu_r2, var_r2, sign_r, is_d),
        upd(mu_b1, var_b1, sign_b, is_d),
        upd(mu_b2, var_b2, sign_b, is_d),
    )


class RollingRidgeOPR:
    """Incremental exponentially-decayed Ridge OPR/DPR/CCWM solver using warm-started CG."""

    def __init__(self, half_life_days: float = OPR_HALF_LIFE_DAYS, lam: float = OPR_LAMBDA):
        self.half_life = half_life_days
        self.lam = lam
        self.team_to_idx: dict[int, int] = {}
        self.n_teams = 0
        self.current_day: int | None = None

        self.diag: list[float] = []
        self.rhs_score: list[float] = []
        self.rhs_opp: list[float] = []
        self.rhs_margin: list[float] = []
        self.sum_weight: list[float] = []
        self.pair_weights: dict[tuple[int, int], float] = {}

        self.opr_arr = np.zeros(0, dtype=np.float64)
        self.dpr_arr = np.zeros(0, dtype=np.float64)
        self.ccwm_arr = np.zeros(0, dtype=np.float64)
        self.opr_z_arr = np.zeros(0, dtype=np.float64)
        self.dpr_z_arr = np.zeros(0, dtype=np.float64)
        self.ccwm_z_arr = np.zeros(0, dtype=np.float64)
        self.x_prev = np.zeros((0, 3), dtype=np.float64)

        self.daily_scores: deque[tuple[int, list[float]]] = deque()
        self.all_score_count = 0
        self.all_score_sum = 0.0
        self.all_score_sumsq = 0.0
        self.baseline_mean = 30.0
        self.baseline_std = 20.0
        self.baseline_median = 25.0

    def _get_idx(self, tid: int) -> int:
        idx = self.team_to_idx.get(tid)
        if idx is None:
            idx = self.n_teams
            self.team_to_idx[tid] = idx
            self.n_teams += 1
            self.diag.append(0.0)
            self.rhs_score.append(0.0)
            self.rhs_opp.append(0.0)
            self.rhs_margin.append(0.0)
            self.sum_weight.append(0.0)
        return idx

    def advance_to_day(self, day_int: int) -> None:
        if self.current_day is None:
            self.current_day = day_int
            return
        if day_int <= self.current_day:
            return
        decay = 0.5 ** ((day_int - self.current_day) / self.half_life)
        for i in range(self.n_teams):
            self.diag[i] *= decay
            self.rhs_score[i] *= decay
            self.rhs_opp[i] *= decay
            self.rhs_margin[i] *= decay
            self.sum_weight[i] *= decay
        for k in list(self.pair_weights.keys()):
            w = self.pair_weights[k] * decay
            if w < 1e-9:
                del self.pair_weights[k]
            else:
                self.pair_weights[k] = w
        self.current_day = day_int
        self._update_baseline_stats(day_int)
        self._solve()

    def _update_baseline_stats(self, day_int: int) -> None:
        cutoff = day_int - BASELINE_WINDOW_DAYS
        while self.daily_scores and self.daily_scores[0][0] < cutoff:
            self.daily_scores.popleft()
        window_scores: list[float] = []
        for _, scs in self.daily_scores:
            window_scores.extend(scs)
        if len(window_scores) >= 20:
            arr = np.asarray(window_scores, dtype=np.float64)
            self.baseline_mean = float(arr.mean())
            self.baseline_std = max(5.0, float(arr.std()))
            self.baseline_median = max(4.0, float(np.median(arr)))
        elif self.all_score_count >= 2:
            m = self.all_score_sum / self.all_score_count
            var = max(25.0, self.all_score_sumsq / self.all_score_count - m * m)
            self.baseline_mean = m
            self.baseline_std = math.sqrt(var)
            self.baseline_median = max(4.0, m * 0.85)

    def _solve(self) -> None:
        n = self.n_teams
        if n == 0:
            return
        diag = np.asarray(self.diag, dtype=np.float64) + self.lam
        rhs_s = np.asarray(self.rhs_score, dtype=np.float64)
        rhs_o = np.asarray(self.rhs_opp, dtype=np.float64)
        rhs_m = np.asarray(self.rhs_margin, dtype=np.float64)
        sum_w = np.asarray(self.sum_weight, dtype=np.float64)

        # Center OPR and DPR around baseline_mean so low-sample teams shrink to average
        b = np.empty((n, 3), dtype=np.float64)
        b[:, 0] = rhs_s - self.baseline_mean * sum_w
        b[:, 1] = rhs_o - self.baseline_mean * sum_w
        b[:, 2] = rhs_m

        if self.pair_weights:
            keys = list(self.pair_weights.keys())
            edge_u = np.fromiter((k[0] for k in keys), dtype=np.int32, count=len(keys))
            edge_v = np.fromiter((k[1] for k in keys), dtype=np.int32, count=len(keys))
            edge_w = np.fromiter(self.pair_weights.values(), dtype=np.float64, count=len(keys))
        else:
            edge_u = edge_v = np.empty(0, dtype=np.int32)
            edge_w = np.empty(0, dtype=np.float64)

        def matvec(X: np.ndarray) -> np.ndarray:
            out = diag[:, None] * X
            if edge_u.size:
                for col in range(3):
                    out[:, col] += np.bincount(edge_u, weights=edge_w * X[edge_v, col], minlength=n)
                    out[:, col] += np.bincount(edge_v, weights=edge_w * X[edge_u, col], minlength=n)
            return out

        x = np.zeros((n, 3), dtype=np.float64)
        if self.x_prev.shape[0] > 0:
            k_copy = min(self.x_prev.shape[0], n)
            x[:k_copy, :] = self.x_prev[:k_copy, :]

        r = b - matvec(x)
        p = r.copy()
        rsold = np.sum(r * r, axis=0)
        tol2 = (1e-6) ** 2 * np.maximum(np.sum(b * b, axis=0), 1.0)
        for _ in range(80):
            if np.all(rsold <= tol2):
                break
            Ap = matvec(p)
            pAp = np.sum(p * Ap, axis=0)
            active = (rsold > tol2) & (pAp > 1e-18)
            if not np.any(active):
                break
            alpha = np.where(active, rsold / np.maximum(pAp, 1e-18), 0.0)
            x += p * alpha[None, :]
            r -= Ap * alpha[None, :]
            rsnew = np.sum(r * r, axis=0)
            beta = np.where(active, rsnew / np.maximum(rsold, 1e-18), 0.0)
            p = r + p * beta[None, :]
            rsold = rsnew

        self.x_prev = x
        half_base = 0.5 * self.baseline_mean
        self.opr_arr = x[:, 0] + half_base
        self.dpr_arr = x[:, 1] + half_base
        self.ccwm_arr = x[:, 2]

        def zscore(arr: np.ndarray) -> np.ndarray:
            std = float(arr.std())
            return np.zeros_like(arr) if std < 1e-6 else (arr - float(arr.mean())) / std

        self.opr_z_arr = zscore(self.opr_arr)
        self.dpr_z_arr = zscore(self.dpr_arr)
        self.ccwm_z_arr = zscore(self.ccwm_arr)

    def add_match(self, day_int: int, r1: int, r2: int, b1: int, b2: int, rs: float, bs: float) -> None:
        if not self.daily_scores or self.daily_scores[-1][0] != day_int:
            self.daily_scores.append((day_int, [rs, bs]))
        else:
            self.daily_scores[-1][1].extend((rs, bs))
        self.all_score_count += 2
        self.all_score_sum += rs + bs
        self.all_score_sumsq += rs * rs + bs * bs

        i_r1, i_r2, i_b1, i_b2 = (self._get_idx(t) for t in (r1, r2, b1, b2))
        mr, mb = rs - bs, bs - rs
        for idx, s, o, mg in ((i_r1, rs, bs, mr), (i_r2, rs, bs, mr), (i_b1, bs, rs, mb), (i_b2, bs, rs, mb)):
            self.diag[idx] += 1.0
            self.rhs_score[idx] += s
            self.rhs_opp[idx] += o
            self.rhs_margin[idx] += mg
            self.sum_weight[idx] += 1.0

        kr = (i_r1, i_r2) if i_r1 < i_r2 else (i_r2, i_r1)
        kb = (i_b1, i_b2) if i_b1 < i_b2 else (i_b2, i_b1)
        self.pair_weights[kr] = self.pair_weights.get(kr, 0.0) + 1.0
        self.pair_weights[kb] = self.pair_weights.get(kb, 0.0) + 1.0

    def query(self, tid: int) -> tuple[float, float, float, float, float, float]:
        idx = self.team_to_idx.get(tid)
        if idx is None or idx >= self.opr_arr.shape[0]:
            half_base = 0.5 * self.baseline_mean
            return half_base, half_base, 0.0, 0.0, 0.0, 0.0
        return (
            float(self.opr_arr[idx]),
            float(self.dpr_arr[idx]),
            float(self.ccwm_arr[idx]),
            float(self.opr_z_arr[idx]),
            float(self.dpr_z_arr[idx]),
            float(self.ccwm_z_arr[idx]),
        )


class JointOffDefSolver:
    """Opponent-adjusted joint offense-defense Ridge solver: s_R ≈ o_r1 + o_r2 + d_b1 + d_b2."""

    def __init__(self, half_life_days: float = OPR_HALF_LIFE_DAYS, lam: float = JOD_LAMBDA):
        self.half_life = half_life_days
        self.lam = lam
        self.team_to_idx: dict[int, int] = {}
        self.n_teams = 0
        self.current_day: int | None = None

        self.diag: list[float] = []
        self.sum_w: list[float] = []
        self.rhs_o: list[float] = []
        self.rhs_d: list[float] = []
        self.partner_w: dict[tuple[int, int], float] = {}
        self.opp_w: dict[tuple[int, int], float] = {}

        self.x_prev = np.zeros(0, dtype=np.float64)
        self.o_arr = np.zeros(0, dtype=np.float64)
        self.d_arr = np.zeros(0, dtype=np.float64)
        self.net_arr = np.zeros(0, dtype=np.float64)
        self.o_z = np.zeros(0, dtype=np.float64)
        self.d_z = np.zeros(0, dtype=np.float64)
        self.net_z = np.zeros(0, dtype=np.float64)
        self.baseline_mean = 30.0

    def _get_idx(self, tid: int) -> int:
        idx = self.team_to_idx.get(tid)
        if idx is None:
            idx = self.n_teams
            self.team_to_idx[tid] = idx
            self.n_teams += 1
            self.diag.append(0.0)
            self.sum_w.append(0.0)
            self.rhs_o.append(0.0)
            self.rhs_d.append(0.0)
        return idx

    def advance_to_day(self, day_int: int, baseline_mean: float) -> None:
        if self.current_day is None:
            self.current_day = day_int
            self.baseline_mean = baseline_mean
            return
        if day_int <= self.current_day:
            return
        decay = 0.5 ** ((day_int - self.current_day) / self.half_life)
        for i in range(self.n_teams):
            self.diag[i] *= decay
            self.sum_w[i] *= decay
            self.rhs_o[i] *= decay
            self.rhs_d[i] *= decay
        for k in list(self.partner_w.keys()):
            w = self.partner_w[k] * decay
            if w < 1e-9:
                del self.partner_w[k]
            else:
                self.partner_w[k] = w
        for k in list(self.opp_w.keys()):
            w = self.opp_w[k] * decay
            if w < 1e-9:
                del self.opp_w[k]
            else:
                self.opp_w[k] = w
        self.current_day = day_int
        self.baseline_mean = baseline_mean
        self._solve(baseline_mean)

    def _solve(self, mean_s: float) -> None:
        n = self.n_teams
        if n == 0:
            return
        dg = np.asarray(self.diag, dtype=np.float64) + self.lam
        sw = np.asarray(self.sum_w, dtype=np.float64)
        b = np.empty(2 * n, dtype=np.float64)
        b[:n] = np.asarray(self.rhs_o, dtype=np.float64) - mean_s * sw
        b[n:] = np.asarray(self.rhs_d, dtype=np.float64) - mean_s * sw

        if self.partner_w:
            pk = list(self.partner_w.keys())
            pu = np.fromiter((k[0] for k in pk), dtype=np.int32, count=len(pk))
            pv = np.fromiter((k[1] for k in pk), dtype=np.int32, count=len(pk))
            pw = np.fromiter(self.partner_w.values(), dtype=np.float64, count=len(pk))
        else:
            pu = pv = np.empty(0, dtype=np.int32)
            pw = np.empty(0, dtype=np.float64)

        if self.opp_w:
            ok = list(self.opp_w.keys())
            ou = np.fromiter((k[0] for k in ok), dtype=np.int32, count=len(ok))
            ov = np.fromiter((k[1] for k in ok), dtype=np.int32, count=len(ok))
            ow = np.fromiter(self.opp_w.values(), dtype=np.float64, count=len(ok))
        else:
            ou = ov = np.empty(0, dtype=np.int32)
            ow = np.empty(0, dtype=np.float64)

        def matvec(x: np.ndarray) -> np.ndarray:
            xo, xd = x[:n], x[n:]
            yo = dg * xo
            yd = dg * xd
            if pu.size:
                yo += np.bincount(pu, weights=pw * xo[pv], minlength=n)
                yo += np.bincount(pv, weights=pw * xo[pu], minlength=n)
                yd += np.bincount(pu, weights=pw * xd[pv], minlength=n)
                yd += np.bincount(pv, weights=pw * xd[pu], minlength=n)
            if ou.size:
                yo += np.bincount(ou, weights=ow * xd[ov], minlength=n)
                yo += np.bincount(ov, weights=ow * xd[ou], minlength=n)
                yd += np.bincount(ou, weights=ow * xo[ov], minlength=n)
                yd += np.bincount(ov, weights=ow * xo[ou], minlength=n)
            return np.concatenate((yo, yd))

        x = np.zeros(2 * n, dtype=np.float64)
        if self.x_prev.size > 0:
            k = self.x_prev.size // 2
            x[:k] = self.x_prev[:k]
            x[n:n + k] = self.x_prev[k:]

        r = b - matvec(x)
        p = r.copy()
        rsold = float(r @ r)
        tol2 = (1e-6) ** 2 * max(1.0, float(b @ b))
        for _ in range(80):
            if rsold <= tol2:
                break
            Ap = matvec(p)
            pAp = float(p @ Ap)
            if pAp <= 1e-18:
                break
            alpha = rsold / pAp
            x += alpha * p
            r -= alpha * Ap
            rsnew = float(r @ r)
            p = r + (rsnew / max(rsold, 1e-18)) * p
            rsold = rsnew

        self.x_prev = x
        half_m = 0.5 * mean_s
        self.o_arr = x[:n] + half_m
        self.d_arr = x[n:] + half_m
        self.net_arr = x[:n] - x[n:]

        def zscore(arr: np.ndarray) -> np.ndarray:
            std = float(arr.std())
            return np.zeros_like(arr) if std < 1e-6 else (arr - float(arr.mean())) / std

        self.o_z = zscore(self.o_arr)
        self.d_z = zscore(self.d_arr)
        self.net_z = zscore(self.net_arr)

    def add_match(self, r1: int, r2: int, b1: int, b2: int, rs: float, bs: float) -> None:
        i_r1, i_r2, i_b1, i_b2 = (self._get_idx(t) for t in (r1, r2, b1, b2))
        for i in (i_r1, i_r2):
            self.diag[i] += 1.0
            self.sum_w[i] += 1.0
            self.rhs_o[i] += rs
            self.rhs_d[i] += bs
        for i in (i_b1, i_b2):
            self.diag[i] += 1.0
            self.sum_w[i] += 1.0
            self.rhs_o[i] += bs
            self.rhs_d[i] += rs
        kr = (i_r1, i_r2) if i_r1 < i_r2 else (i_r2, i_r1)
        kb = (i_b1, i_b2) if i_b1 < i_b2 else (i_b2, i_b1)
        self.partner_w[kr] = self.partner_w.get(kr, 0.0) + 1.0
        self.partner_w[kb] = self.partner_w.get(kb, 0.0) + 1.0
        for u in (i_r1, i_r2):
            for v in (i_b1, i_b2):
                ko = (u, v) if u < v else (v, u)
                self.opp_w[ko] = self.opp_w.get(ko, 0.0) + 1.0

    def query(self, tid: int) -> tuple[float, float, float, float, float, float]:
        idx = self.team_to_idx.get(tid)
        if idx is None or idx >= self.o_arr.shape[0]:
            half_m = 0.5 * self.baseline_mean
            return half_m, half_m, 0.0, 0.0, 0.0, 0.0
        return (
            float(self.o_arr[idx]),
            float(self.d_arr[idx]),
            float(self.net_arr[idx]),
            float(self.o_z[idx]),
            float(self.d_z[idx]),
            float(self.net_z[idx]),
        )


class InEventState:
    """Strictly pre-match same-(event_id, division_id) tracker with Ridge OPR and recency."""

    def __init__(self, lam: float = OPR_LAMBDA):
        self.lam = lam
        self.team_to_idx: dict[int, int] = {}
        self.matches_played: list[int] = []
        self.wins: list[float] = []
        self.margin_sum: list[float] = []
        self.ema_margin: list[float] = []
        self.last3_w: list[deque[float]] = []
        self.last3_low: list[deque[float]] = []
        self.score_count = 0
        self.score_sum = 0.0
        self.edges: list[tuple[int, int, int, int, float, float]] = []
        self.opr = np.zeros(0, dtype=np.float64)
        self.dpr = np.zeros(0, dtype=np.float64)
        self.ccwm = np.zeros(0, dtype=np.float64)
        self.dirty = False

    def _get_idx(self, tid: int) -> int:
        idx = self.team_to_idx.get(tid)
        if idx is None:
            idx = len(self.matches_played)
            self.team_to_idx[tid] = idx
            self.matches_played.append(0)
            self.wins.append(0.0)
            self.margin_sum.append(0.0)
            self.ema_margin.append(0.0)
            self.last3_w.append(deque(maxlen=3))
            self.last3_low.append(deque(maxlen=3))
        return idx

    def _ensure_solved(self) -> None:
        if not self.dirty:
            return
        self.dirty = False
        n = len(self.matches_played)
        if n == 0 or not self.edges:
            return
        mean_s = self.score_sum / max(1, self.score_count)
        ATA = np.eye(n, dtype=np.float64) * self.lam
        B = np.zeros((n, 3), dtype=np.float64)

        for i_r1, i_r2, i_b1, i_b2, rs, bs in self.edges:
            ATA[i_r1, i_r1] += 1.0
            ATA[i_r2, i_r2] += 1.0
            ATA[i_r1, i_r2] += 1.0
            ATA[i_r2, i_r1] += 1.0
            ATA[i_b1, i_b1] += 1.0
            ATA[i_b2, i_b2] += 1.0
            ATA[i_b1, i_b2] += 1.0
            ATA[i_b2, i_b1] += 1.0

            sr_c, sb_c = rs - mean_s, bs - mean_s
            mr, mb = rs - bs, bs - rs
            for i in (i_r1, i_r2):
                B[i, 0] += sr_c
                B[i, 1] += sb_c
                B[i, 2] += mr
            for i in (i_b1, i_b2):
                B[i, 0] += sb_c
                B[i, 1] += sr_c
                B[i, 2] += mb

        X = np.linalg.solve(ATA, B)
        half_m = 0.5 * mean_s
        self.opr = X[:, 0] + half_m
        self.dpr = X[:, 1] + half_m
        self.ccwm = X[:, 2]

    def query(self, tid: int) -> tuple[int, float, float, float, float, float, float, float, float]:
        idx = self.team_to_idx.get(tid)
        if idx is None or self.matches_played[idx] == 0:
            return 0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0
        self._ensure_solved()
        mp = self.matches_played[idx]
        wr = self.wins[idx] / mp
        mm = self.margin_sum[idx] / mp
        l3w = sum(self.last3_w[idx]) / len(self.last3_w[idx])
        l3l = sum(self.last3_low[idx]) / len(self.last3_low[idx])
        return (
            mp, wr, mm,
            float(self.opr[idx]), float(self.dpr[idx]), float(self.ccwm[idx]),
            self.ema_margin[idx], l3w, l3l,
        )

    def add_match(
        self, r1: int, r2: int, b1: int, b2: int,
        rs: float, bs: float, winner: str, low_thresh: float,
    ) -> None:
        i_r1, i_r2, i_b1, i_b2 = (self._get_idx(t) for t in (r1, r2, b1, b2))
        self.score_count += 2
        self.score_sum += rs + bs

        rw = 1.0 if winner == "red" else (0.5 if winner == "tie" else 0.0)
        bw = 1.0 if winner == "blue" else (0.5 if winner == "tie" else 0.0)
        mr, mb = rs - bs, bs - rs
        r_low = 1.0 if rs < low_thresh else 0.0
        b_low = 1.0 if bs < low_thresh else 0.0

        for i in (i_r1, i_r2):
            self.ema_margin[i] = mr if self.matches_played[i] == 0 else 0.5 * mr + 0.5 * self.ema_margin[i]
            self.matches_played[i] += 1
            self.wins[i] += rw
            self.margin_sum[i] += mr
            self.last3_w[i].append(rw)
            self.last3_low[i].append(r_low)
        for i in (i_b1, i_b2):
            self.ema_margin[i] = mb if self.matches_played[i] == 0 else 0.5 * mb + 0.5 * self.ema_margin[i]
            self.matches_played[i] += 1
            self.wins[i] += bw
            self.margin_sum[i] += mb
            self.last3_w[i].append(bw)
            self.last3_low[i].append(b_low)

        self.edges.append((i_r1, i_r2, i_b1, i_b2, rs, bs))
        self.dirty = True


def iso_to_day_int(sort_ts: str) -> int:
    dt = datetime(int(sort_ts[0:4]), int(sort_ts[5:7]), int(sort_ts[8:10]), tzinfo=timezone.utc)
    return dt.toordinal()


def norm_org(raw: str | None) -> str:
    if not raw:
        return ""
    s = raw.strip().lower()
    return "" if s in IGNORED_ORGS else s


def parse_iso_epoch(ts: str | None) -> float:
    if not ts:
        return 0.0
    s = str(ts).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return 0.0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).timestamp()


def load_skills_events(season_key: str) -> list[tuple[float, int, dict[int, tuple[float, float]]]]:
    """Load event_skills.jsonl grouped by event completion epoch for strict causal release."""
    path = ROOT / season_key / "event_skills.jsonl"
    if not path.exists():
        return []
    by_event: dict[int, tuple[float, dict[int, list[float]]]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            eid = int(row.get("event_id") or 0)
            ep = parse_iso_epoch(row.get("event_end"))
            sk = row.get("skill") or {}
            tid = (sk.get("team") or {}).get("id")
            stype = (sk.get("type") or "").strip().lower()
            score = sk.get("score")
            if tid is None or score is None or stype not in ("driver", "programming"):
                continue
            tid_i = int(tid)
            sc = float(score)
            entry = by_event.get(eid)
            if entry is None:
                entry = (ep, {})
                by_event[eid] = entry
            dp = entry[1].get(tid_i)
            if dp is None:
                dp = [0.0, 0.0]
                entry[1][tid_i] = dp
            if stype == "driver":
                if sc > dp[0]:
                    dp[0] = sc
            elif sc > dp[1]:
                dp[1] = sc

    events_list: list[tuple[float, int, dict[int, tuple[float, float]]]] = []
    for eid, (ep, tmap) in by_event.items():
        events_list.append((ep, eid, {tid: (v[0], v[1]) for tid, v in tmap.items()}))
    events_list.sort(key=lambda x: (x[0], x[1]))
    return events_list


def fmt(val: float, digits: int = 5) -> str:
    return f"{val:.{digits}f}"


TEAM_FEAT_COLS = [
    "match_id", "season_id", "event_id", "team_id", "alliance", "slot",
    "ts2_mu", "ts2_sigma", "ts2_cons", "ts2_has_prev_season", "ts2_prev_season_mu",
    "ts2_mov_mu", "ts2_mov_sigma",
    "opr_val", "dpr_val", "ccwm_val", "opr_z", "dpr_z", "ccwm_z",
    "joff_val", "jdef_val", "jnet_val", "joff_z", "jdef_z", "jnet_z",
    "delta_mu_30d", "delta_mu_last_event", "delta_opr_z_30d", "delta_ccwm_z_ema",
    "days_since_last_event", "days_since_last_match",
    "form_matches_played", "form_events_played", "form_win_rate", "form_win_rate_last10",
    "form_margin_z_mean", "form_margin_z_std", "form_low_score_rate",
    "sos_avg_opp_mu", "sos_max_event_tier",
    "org_avg_ts2_mu", "org_team_count", "pair_matches_together",
    "skills_best_driver", "skills_best_prog", "skills_best_total",
    "skills_driver_z", "skills_prog_z", "skills_total_z",
    "skills_total_norm", "skills_has_skills", "skills_has_prog", "skills_prog_ratio",
    "skills_events_count", "skills_delta_z_last_event", "skills_delta_z_30d", "skills_progress_rate",
    "skills_prev_season_total_z",
    "inevent_matches_played", "inevent_win_rate", "inevent_margin_mean",
    "inevent_opr", "inevent_dpr", "inevent_ccwm",
    "inevent_ema_margin", "inevent_last3_wr", "inevent_last3_low_rate",
]

SUM_FEATURES = [
    "ts2_mu", "ts2_cons", "ts2_mov_mu", "ts2_prev_season_mu",
    "opr_val", "opr_z", "dpr_z", "ccwm_val", "ccwm_z",
    "joff_val", "jdef_val", "jnet_val", "joff_z", "jdef_z", "jnet_z",
    "delta_mu_30d", "delta_mu_last_event", "delta_opr_z_30d", "delta_ccwm_z_ema",
    "form_win_rate", "form_win_rate_last10", "form_margin_z_mean", "form_margin_z_std",
    "form_low_score_rate", "form_matches_played",
    "sos_avg_opp_mu", "sos_max_event_tier",
    "org_avg_ts2_mu", "org_team_count",
    "skills_best_driver", "skills_best_prog", "skills_best_total",
    "skills_driver_z", "skills_prog_z", "skills_total_z",
    "skills_total_norm", "skills_has_skills", "skills_has_prog", "skills_prog_ratio",
    "skills_events_count", "skills_delta_z_last_event", "skills_delta_z_30d", "skills_progress_rate",
    "skills_prev_season_total_z",
    "inevent_win_rate", "inevent_margin_mean", "inevent_ccwm", "inevent_matches_played",
    "inevent_ema_margin", "inevent_last3_wr", "inevent_last3_low_rate",
]

MINMAX_FEATURES = [
    "ts2_mu", "ts2_cons", "opr_z", "ccwm_z", "jnet_z",
    "skills_total_z", "skills_prog_z", "skills_progress_rate",
    "inevent_ccwm", "inevent_ema_margin",
]


def build_match_feat_header() -> list[str]:
    cols = [
        "match_id", "season_id", "event_id", "is_elim", "round_order",
        "event_tier", "season_day", "ts2_red_win_prob", "ts2_mov_red_win_prob",
    ]
    for f in SUM_FEATURES:
        cols.extend([f"red_{f}_sum", f"blue_{f}_sum", f"diff_{f}_sum"])
    for f in MINMAX_FEATURES:
        cols.extend([
            f"red_{f}_max", f"red_{f}_min",
            f"blue_{f}_max", f"blue_{f}_min",
            f"diff_{f}_max", f"diff_{f}_min",
        ])
    cols.extend([
        "red_pair_matches_together", "blue_pair_matches_together", "diff_pair_matches_together",
        "red_ts2_sigma_rms", "blue_ts2_sigma_rms", "total_ts2_sigma_rms",
    ])
    return cols


SEASONS = ["pushback", "override"]


def main() -> None:
    t0 = time.monotonic()
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    match_cols = build_match_feat_header()

    prev_season_ratings: dict[int, tuple[float, float, float, float]] = {}
    prev_season_skills_z: dict[int, float] = {}
    org_team_mu_global: dict[str, dict[int, float]] = {}

    total_matches = 0
    for season_key in SEASONS:
        clean_season_dir = CLEAN_DIR / season_key
        feat_season_dir = FEAT_DIR / season_key
        feat_season_dir.mkdir(parents=True, exist_ok=True)

        event_tier_by_id: dict[int, int] = {}
        with (clean_season_dir / "events.csv").open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                event_tier_by_id[int(row["event_id"])] = int(row["event_tier"])

        team_org: dict[int, str] = {}
        with (clean_season_dir / "teams.csv").open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                org = norm_org(row.get("organization"))
                if org:
                    team_org[int(row["team_id"])] = org

        # Seed org ratings with regressed end-of-previous-season team mus
        org_team_mu: dict[str, dict[int, float]] = {}
        if season_key == "override":
            for org, tmap in org_team_mu_global.items():
                org_team_mu[org] = {
                    tid: PREV_SEASON_WEIGHT * mu + (1.0 - PREV_SEASON_WEIGHT) * MU0
                    for tid, mu in tmap.items()
                }

        team_out_path = feat_season_dir / "team_match_features.csv"
        match_out_path = feat_season_dir / "match_features.csv"

        season_start_day: int | None = None
        ts_state: dict[int, list[float]] = {}
        opr_solver = RollingRidgeOPR()
        jod_solver = JointOffDefSolver()
        in_events: dict[tuple[int, int], InEventState] = {}
        snapshots: dict[int, deque[tuple[float, float, float]]] = {}
        event_start_mu: dict[int, tuple[int, float]] = {}
        prev_event_start_mu: dict[int, float] = {}
        last_diff_event_epoch: dict[int, float] = {}
        team_form: dict[int, dict] = {}
        pair_counts: dict[tuple[int, int], int] = {}

        def init_team(tid: int) -> None:
            if tid in ts_state:
                return
            if season_key == "override" and tid in prev_season_ratings:
                pmu, psig, pmmu, pmsig = prev_season_ratings[tid]
                mu = PREV_SEASON_WEIGHT * pmu + (1.0 - PREV_SEASON_WEIGHT) * MU0
                sig = min(SIGMA0, math.sqrt(psig * psig + PREV_SEASON_SIGMA_INFLATE * PREV_SEASON_SIGMA_INFLATE))
                mmu = PREV_SEASON_WEIGHT * pmmu + (1.0 - PREV_SEASON_WEIGHT) * MU0
                msig = min(SIGMA0, math.sqrt(pmsig * pmsig + PREV_SEASON_SIGMA_INFLATE * PREV_SEASON_SIGMA_INFLATE))
                ts_state[tid] = [mu, sig, mmu, msig, 1.0, pmu, -1.0, -1.0]
            else:
                ts_state[tid] = [MU0, SIGMA0, MU0, SIGMA0, 0.0, MU0, -1.0, -1.0]
            snapshots[tid] = deque()
            team_form[tid] = {
                "matches": 0,
                "events": set(),
                "wins": 0.0,
                "last10": deque(maxlen=10),
                "mz_sum": 0.0,
                "mz_sumsq": 0.0,
                "low_scores": 0,
                "opp_mu_sum": 0.0,
                "max_tier": 0,
                "ema_fast": 0.0,
                "ema_slow": 0.0,
                "ema_init": False,
            }

        def query_org_prior(tid: int) -> tuple[float, int]:
            org = team_org.get(tid)
            if not org:
                return MU0, 0
            tmap = org_team_mu.get(org)
            if not tmap:
                return MU0, 0
            s = 0.0
            c = 0
            for other_tid, other_mu in tmap.items():
                if other_tid != tid:
                    s += other_mu
                    c += 1
            if c == 0:
                return MU0, 0
            return s / c, c

        skills_events = load_skills_events(season_key)
        skills_ptr = 0
        # team_id -> [best_driver, best_prog]
        skills_best: dict[int, list[float]] = {}
        # team_id -> list of (event_end_epoch, event_total, event_total_z_at_release)
        skills_hist: dict[int, list[tuple[float, float, float]]] = {}
        skills_mean_d = skills_mean_p = skills_mean_t = 0.0
        skills_std_d = skills_std_p = skills_std_t = 1.0
        skills_max_t = 1.0

        def advance_skills(cur_epoch: float) -> None:
            nonlocal skills_ptr
            nonlocal skills_mean_d, skills_mean_p, skills_mean_t
            nonlocal skills_std_d, skills_std_p, skills_std_t, skills_max_t
            while skills_ptr < len(skills_events) and skills_events[skills_ptr][0] < cur_epoch:
                ev_ep, _, tmap = skills_events[skills_ptr]
                for stid, (drv, prg) in tmap.items():
                    cur = skills_best.get(stid)
                    if cur is None:
                        skills_best[stid] = [drv, prg]
                    else:
                        if drv > cur[0]:
                            cur[0] = drv
                        if prg > cur[1]:
                            cur[1] = prg
                if len(skills_best) >= 2:
                    arr_d = np.fromiter((v[0] for v in skills_best.values()), dtype=np.float64, count=len(skills_best))
                    arr_p = np.fromiter((v[1] for v in skills_best.values()), dtype=np.float64, count=len(skills_best))
                    arr_t = arr_d + arr_p
                    skills_mean_d, skills_std_d = float(arr_d.mean()), max(1.0, float(arr_d.std()))
                    skills_mean_p, skills_std_p = float(arr_p.mean()), max(1.0, float(arr_p.std()))
                    skills_mean_t, skills_std_t = float(arr_t.mean()), max(1.0, float(arr_t.std()))
                    skills_max_t = max(1.0, float(arr_t.max()))
                for stid, (drv, prg) in tmap.items():
                    ev_tot = drv + prg
                    ev_tz = (ev_tot - skills_mean_t) / skills_std_t if len(skills_best) >= 2 else 0.0
                    hist = skills_hist.get(stid)
                    if hist is None:
                        skills_hist[stid] = [(ev_ep, ev_tot, ev_tz)]
                    else:
                        hist.append((ev_ep, ev_tot, ev_tz))
                skills_ptr += 1

        def query_skills(tid: int, cur_epoch: float) -> tuple[float, float, float, float, float, float, float, int, int, float, int, float, float, float, float]:
            prev_z = prev_season_skills_z.get(tid, 0.0) if season_key == "override" else 0.0
            cur = skills_best.get(tid)
            if cur is None:
                return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0, 0.0, 0.0, 0.0, prev_z
            drv, prg = cur[0], cur[1]
            tot = drv + prg
            dz = (drv - skills_mean_d) / skills_std_d if len(skills_best) >= 2 else 0.0
            pz = (prg - skills_mean_p) / skills_std_p if len(skills_best) >= 2 else 0.0
            tz = (tot - skills_mean_t) / skills_std_t if len(skills_best) >= 2 else 0.0
            t_norm = tot / skills_max_t
            prog_ratio = prg / max(1.0, tot)

            hist = skills_hist.get(tid) or []
            ev_cnt = len(hist)
            if ev_cnt >= 2:
                delta_last = (hist[-1][1] - hist[-2][1]) / skills_std_t
                prog_rate = (tot - hist[0][1]) / skills_std_t
                target_ep = cur_epoch - 30.0 * 86400.0
                ref_tz = hist[0][2]
                for h_ep, _, h_tz in hist:
                    if h_ep <= target_ep:
                        ref_tz = h_tz
                    else:
                        break
                delta_30d = tz - ref_tz
            else:
                delta_last = 0.0
                prog_rate = 0.0
                delta_30d = 0.0
            return drv, prg, tot, dz, pz, tz, t_norm, 1, 1 if prg > 0.0 else 0, prog_ratio, ev_cnt, delta_last, delta_30d, prog_rate, prev_z

        print(f"Starting season '{season_key}' (skills events loaded: {len(skills_events)}) ...")
        season_matches = 0
        with (
            (clean_season_dir / "matches.csv").open("r", encoding="utf-8") as fin,
            team_out_path.open("w", newline="", encoding="utf-8") as f_team,
            match_out_path.open("w", newline="", encoding="utf-8") as f_match,
        ):
            reader = csv.DictReader(fin)
            tw = csv.writer(f_team)
            mw = csv.writer(f_match)
            tw.writerow(TEAM_FEAT_COLS)
            mw.writerow(match_cols)

            for row in reader:
                day_int = iso_to_day_int(row["sort_ts"])
                if season_start_day is None:
                    season_start_day = day_int

                opr_solver.advance_to_day(day_int)
                jod_solver.advance_to_day(day_int, opr_solver.baseline_mean)
                season_day = day_int - season_start_day

                mid = int(row["match_id"])
                sid = int(row["season_id"])
                eid = int(row["event_id"])
                div_id = int(row["division_id"])
                round_order = int(row["round_order"])
                is_elim = int(row["is_elim"])
                epoch = float(row["sort_epoch"])
                advance_skills(epoch)
                tier = event_tier_by_id.get(eid, 1)

                r1 = int(row["red_team_1"])
                r2 = int(row["red_team_2"])
                b1 = int(row["blue_team_1"])
                b2 = int(row["blue_team_2"])
                rs = float(row["red_score"])
                bs = float(row["blue_score"])
                winner = row["winner"]

                r_pair_key = (r1, r2) if r1 < r2 else (r2, r1)
                b_pair_key = (b1, b2) if b1 < b2 else (b2, b1)
                r_pair_cnt = pair_counts.get(r_pair_key, 0)
                b_pair_cnt = pair_counts.get(b_pair_key, 0)

                teams_4 = ((r1, "red", 1, r_pair_cnt), (r2, "red", 2, r_pair_cnt), (b1, "blue", 1, b_pair_cnt), (b2, "blue", 2, b_pair_cnt))
                for tid, _, _, _ in teams_4:
                    init_team(tid)

                # Inactivity variance inflation before recording pre-match state (last_epoch < 0 skips first match)
                for tid, _, _, _ in teams_4:
                    st = ts_state[tid]
                    if st[6] >= 0.0:
                        delta_days = max(0.0, (epoch - st[6]) / 86400.0)
                        inc = (TAU_DAY * TAU_DAY) * delta_days + (TAU_MATCH * TAU_MATCH)
                        st[1] = min(SIGMA0, math.sqrt(st[1] * st[1] + inc))
                        st[3] = min(SIGMA0, math.sqrt(st[3] * st[3] + inc))

                ev_key = (eid, div_id)
                ie = in_events.get(ev_key)
                if ie is None:
                    ie = InEventState()
                    in_events[ev_key] = ie

                per_team_vals: list[dict[str, float]] = []
                for tid, alliance, slot, p_cnt in teams_4:
                    st = ts_state[tid]
                    mu, sig, mmu, msig, has_prev, prev_mu, last_ep, last_eid = st
                    cons = mu - 3.0 * sig

                    if last_eid >= 0.0 and int(last_eid) != eid:
                        if tid in event_start_mu:
                            prev_event_start_mu[tid] = event_start_mu[tid][1]
                        last_diff_event_epoch[tid] = last_ep
                        event_start_mu[tid] = (eid, mu)
                    elif tid not in event_start_mu:
                        event_start_mu[tid] = (eid, mu)

                    opr_val, dpr_val, ccwm_val, opr_z, dpr_z, ccwm_z = opr_solver.query(tid)
                    joff_val, jdef_val, jnet_val, joff_z, jdef_z, jnet_z = jod_solver.query(tid)
                    org_avg_mu, org_cnt = query_org_prior(tid)
                    sk_d, sk_p, sk_t, sk_dz, sk_pz, sk_tz, sk_norm, sk_hs, sk_hp, sk_pr, sk_ec, sk_dl, sk_d30, sk_prog_rate, sk_prev_z = query_skills(tid, epoch)

                    snaps = snapshots[tid]
                    if len(snaps) < 2:
                        delta_mu_30d = 0.0
                        delta_opr_z_30d = 0.0
                    else:
                        target_ep = epoch - 30.0 * 86400.0
                        ref_mu = snaps[0][1]
                        ref_opr_z = snaps[0][2]
                        for s_ep, s_mu, s_oz in snaps:
                            if s_ep <= target_ep:
                                ref_mu = s_mu
                                ref_opr_z = s_oz
                            else:
                                break
                        delta_mu_30d = mu - ref_mu
                        delta_opr_z_30d = opr_z - ref_opr_z

                    delta_mu_last_event = (mu - prev_event_start_mu[tid]) if tid in prev_event_start_mu else 0.0
                    fm = team_form[tid]
                    delta_ccwm_z_ema = (fm["ema_fast"] - fm["ema_slow"]) if fm["ema_init"] else 0.0

                    d_last_match_str = fmt(max(0.0, (epoch - last_ep) / 86400.0), 3) if last_ep >= 0.0 else ""
                    d_last_event_str = fmt(max(0.0, (epoch - last_diff_event_epoch[tid]) / 86400.0), 3) if tid in last_diff_event_epoch else ""

                    mp = fm["matches"]
                    ep_cnt = len(fm["events"])
                    if mp > 0:
                        wr = fm["wins"] / mp
                        wr10 = sum(fm["last10"]) / len(fm["last10"])
                        mz_mean = fm["mz_sum"] / mp
                        mz_std = math.sqrt(max(0.0, fm["mz_sumsq"] / mp - mz_mean * mz_mean))
                        low_rate = fm["low_scores"] / mp
                        avg_opp_mu = fm["opp_mu_sum"] / mp
                    else:
                        wr, wr10, mz_mean, mz_std, low_rate, avg_opp_mu = 0.5, 0.5, 0.0, 0.0, 0.0, MU0
                    max_tier = fm["max_tier"]

                    ie_mp, ie_wr, ie_mm, ie_opr, ie_dpr, ie_ccwm, ie_ema_m, ie_l3w, ie_l3l = ie.query(tid)

                    tw.writerow([
                        mid, sid, eid, tid, alliance, slot,
                        fmt(mu), fmt(sig), fmt(cons), int(has_prev), fmt(prev_mu),
                        fmt(mmu), fmt(msig),
                        fmt(opr_val, 4), fmt(dpr_val, 4), fmt(ccwm_val, 4),
                        fmt(opr_z), fmt(dpr_z), fmt(ccwm_z),
                        fmt(joff_val, 4), fmt(jdef_val, 4), fmt(jnet_val, 4),
                        fmt(joff_z), fmt(jdef_z), fmt(jnet_z),
                        fmt(delta_mu_30d), fmt(delta_mu_last_event),
                        fmt(delta_opr_z_30d), fmt(delta_ccwm_z_ema),
                        d_last_event_str, d_last_match_str,
                        mp, ep_cnt, fmt(wr), fmt(wr10),
                        fmt(mz_mean), fmt(mz_std), fmt(low_rate),
                        fmt(avg_opp_mu), max_tier,
                        fmt(org_avg_mu), org_cnt, p_cnt,
                        fmt(sk_d, 2), fmt(sk_p, 2), fmt(sk_t, 2),
                        fmt(sk_dz), fmt(sk_pz), fmt(sk_tz),
                        fmt(sk_norm), sk_hs, sk_hp, fmt(sk_pr),
                        sk_ec, fmt(sk_dl), fmt(sk_d30), fmt(sk_prog_rate),
                        fmt(sk_prev_z),
                        ie_mp, fmt(ie_wr), fmt(ie_mm, 4),
                        fmt(ie_opr, 4), fmt(ie_dpr, 4), fmt(ie_ccwm, 4),
                        fmt(ie_ema_m, 4), fmt(ie_l3w), fmt(ie_l3l),
                    ])

                    per_team_vals.append({
                        "ts2_mu": mu,
                        "ts2_sigma": sig,
                        "ts2_cons": cons,
                        "ts2_mov_mu": mmu,
                        "ts2_mov_sigma": msig,
                        "ts2_prev_season_mu": prev_mu,
                        "opr_val": opr_val,
                        "opr_z": opr_z,
                        "dpr_z": dpr_z,
                        "ccwm_val": ccwm_val,
                        "ccwm_z": ccwm_z,
                        "joff_val": joff_val,
                        "jdef_val": jdef_val,
                        "jnet_val": jnet_val,
                        "joff_z": joff_z,
                        "jdef_z": jdef_z,
                        "jnet_z": jnet_z,
                        "delta_mu_30d": delta_mu_30d,
                        "delta_mu_last_event": delta_mu_last_event,
                        "delta_opr_z_30d": delta_opr_z_30d,
                        "delta_ccwm_z_ema": delta_ccwm_z_ema,
                        "form_win_rate": wr,
                        "form_win_rate_last10": wr10,
                        "form_margin_z_mean": mz_mean,
                        "form_margin_z_std": mz_std,
                        "form_low_score_rate": low_rate,
                        "form_matches_played": float(mp),
                        "sos_avg_opp_mu": avg_opp_mu,
                        "sos_max_event_tier": float(max_tier),
                        "org_avg_ts2_mu": org_avg_mu,
                        "org_team_count": float(org_cnt),
                        "skills_best_driver": sk_d,
                        "skills_best_prog": sk_p,
                        "skills_best_total": sk_t,
                        "skills_driver_z": sk_dz,
                        "skills_prog_z": sk_pz,
                        "skills_total_z": sk_tz,
                        "skills_total_norm": sk_norm,
                        "skills_has_skills": float(sk_hs),
                        "skills_has_prog": float(sk_hp),
                        "skills_prog_ratio": sk_pr,
                        "skills_events_count": float(sk_ec),
                        "skills_delta_z_last_event": sk_dl,
                        "skills_delta_z_30d": sk_d30,
                        "skills_progress_rate": sk_prog_rate,
                        "skills_prev_season_total_z": sk_prev_z,
                        "inevent_win_rate": ie_wr,
                        "inevent_margin_mean": ie_mm,
                        "inevent_ccwm": ie_ccwm,
                        "inevent_matches_played": float(ie_mp),
                        "inevent_ema_margin": ie_ema_m,
                        "inevent_last3_wr": ie_l3w,
                        "inevent_last3_low_rate": ie_l3l,
                    })

                r1v, r2v, b1v, b2v = per_team_vals
                c_ts = math.sqrt(
                    2.0 * BETA * BETA
                    + r1v["ts2_sigma"] ** 2 + r2v["ts2_sigma"] ** 2
                    + b1v["ts2_sigma"] ** 2 + b2v["ts2_sigma"] ** 2
                )
                red_win_prob = norm_cdf(((r1v["ts2_mu"] + r2v["ts2_mu"]) - (b1v["ts2_mu"] + b2v["ts2_mu"])) / c_ts)

                c_mov = math.sqrt(
                    2.0 * BETA * BETA
                    + r1v["ts2_mov_sigma"] ** 2 + r2v["ts2_mov_sigma"] ** 2
                    + b1v["ts2_mov_sigma"] ** 2 + b2v["ts2_mov_sigma"] ** 2
                )
                mov_win_prob = norm_cdf(
                    ((r1v["ts2_mov_mu"] + r2v["ts2_mov_mu"]) - (b1v["ts2_mov_mu"] + b2v["ts2_mov_mu"])) / c_mov
                )

                m_row: list[object] = [
                    mid, sid, eid, is_elim, round_order, tier, season_day,
                    fmt(red_win_prob, 6), fmt(mov_win_prob, 6),
                ]
                for f in SUM_FEATURES:
                    rsum = r1v[f] + r2v[f]
                    bsum = b1v[f] + b2v[f]
                    m_row.extend([fmt(rsum), fmt(bsum), fmt(rsum - bsum)])
                for f in MINMAX_FEATURES:
                    rmax = max(r1v[f], r2v[f])
                    rmin = min(r1v[f], r2v[f])
                    bmax = max(b1v[f], b2v[f])
                    bmin = min(b1v[f], b2v[f])
                    m_row.extend([fmt(rmax), fmt(rmin), fmt(bmax), fmt(bmin), fmt(rmax - bmax), fmt(rmin - bmin)])
                r_sig2 = r1v["ts2_sigma"] ** 2 + r2v["ts2_sigma"] ** 2
                b_sig2 = b1v["ts2_sigma"] ** 2 + b2v["ts2_sigma"] ** 2
                m_row.extend([
                    r_pair_cnt, b_pair_cnt, r_pair_cnt - b_pair_cnt,
                    fmt(math.sqrt(r_sig2)), fmt(math.sqrt(b_sig2)), fmt(math.sqrt(r_sig2 + b_sig2)),
                ])
                mw.writerow(m_row)

                # Post-match state updates (strictly after writing pre-match features)
                for (tid, _, _, _), pv in zip(teams_4, per_team_vals):
                    snapshots[tid].append((epoch, pv["ts2_mu"], pv["opr_z"]))

                (nr1m, nr1s), (nr2m, nr2s), (nb1m, nb1s), (nb2m, nb2s) = ts2_update_2v2(
                    r1v["ts2_mu"], r1v["ts2_sigma"],
                    r2v["ts2_mu"], r2v["ts2_sigma"],
                    b1v["ts2_mu"], b1v["ts2_sigma"],
                    b2v["ts2_mu"], b2v["ts2_sigma"],
                    winner,
                    step_scale=1.0,
                )

                margin_z = (rs - bs) / max(5.0, opr_solver.baseline_std)
                mov_scale = 1.0 + 0.5 * math.tanh(abs(margin_z))
                (mr1m, mr1s), (mr2m, mr2s), (mb1m, mb1s), (mb2m, mb2s) = ts2_update_2v2(
                    r1v["ts2_mov_mu"], r1v["ts2_mov_sigma"],
                    r2v["ts2_mov_mu"], r2v["ts2_mov_sigma"],
                    b1v["ts2_mov_mu"], b1v["ts2_mov_sigma"],
                    b2v["ts2_mov_mu"], b2v["ts2_mov_sigma"],
                    winner,
                    step_scale=mov_scale,
                )

                for tid, nmu, nsig, mmu, msig in (
                    (r1, nr1m, nr1s, mr1m, mr1s),
                    (r2, nr2m, nr2s, mr2m, mr2s),
                    (b1, nb1m, nb1s, mb1m, mb1s),
                    (b2, nb2m, nb2s, mb2m, mb2s),
                ):
                    st = ts_state[tid]
                    st[0], st[1], st[2], st[3], st[6], st[7] = nmu, nsig, mmu, msig, epoch, float(eid)
                    org = team_org.get(tid)
                    if org:
                        if org not in org_team_mu:
                            org_team_mu[org] = {}
                        org_team_mu[org][tid] = nmu

                opr_solver.add_match(day_int, r1, r2, b1, b2, rs, bs)
                jod_solver.add_match(r1, r2, b1, b2, rs, bs)
                low_thresh = 0.25 * opr_solver.baseline_median
                ie.add_match(r1, r2, b1, b2, rs, bs, winner, low_thresh)
                pair_counts[r_pair_key] = r_pair_cnt + 1
                pair_counts[b_pair_key] = b_pair_cnt + 1

                r_win = 1.0 if winner == "red" else (0.5 if winner == "tie" else 0.0)
                b_win = 1.0 if winner == "blue" else (0.5 if winner == "tie" else 0.0)
                r_opp_mu = 0.5 * (b1v["ts2_mu"] + b2v["ts2_mu"])
                b_opp_mu = 0.5 * (r1v["ts2_mu"] + r2v["ts2_mu"])

                for tid, w_val, sc, mz, opp_mu in (
                    (r1, r_win, rs, margin_z, r_opp_mu),
                    (r2, r_win, rs, margin_z, r_opp_mu),
                    (b1, b_win, bs, -margin_z, b_opp_mu),
                    (b2, b_win, bs, -margin_z, b_opp_mu),
                ):
                    fm = team_form[tid]
                    fm["matches"] += 1
                    fm["events"].add(eid)
                    fm["wins"] += w_val
                    fm["last10"].append(w_val)
                    fm["mz_sum"] += mz
                    fm["mz_sumsq"] += mz * mz
                    if sc < low_thresh:
                        fm["low_scores"] += 1
                    fm["opp_mu_sum"] += opp_mu
                    if tier > fm["max_tier"]:
                        fm["max_tier"] = tier
                    if not fm["ema_init"]:
                        fm["ema_fast"] = mz
                        fm["ema_slow"] = mz
                        fm["ema_init"] = True
                    else:
                        fm["ema_fast"] = EMA_FAST_ALPHA * mz + (1.0 - EMA_FAST_ALPHA) * fm["ema_fast"]
                        fm["ema_slow"] = EMA_SLOW_ALPHA * mz + (1.0 - EMA_SLOW_ALPHA) * fm["ema_slow"]

                season_matches += 1
                total_matches += 1
                if season_matches % 20000 == 0:
                    print(
                        f"  [{season_key}] Processed {season_matches} matches (day={season_day}, "
                        f"teams={len(ts_state)}) | {time.monotonic() - t0:.1f}s"
                    )

        prev_season_ratings = {tid: (st[0], st[1], st[2], st[3]) for tid, st in ts_state.items()}
        if len(skills_best) >= 2:
            arr_t_end = np.fromiter((v[0] + v[1] for v in skills_best.values()), dtype=np.float64, count=len(skills_best))
            m_t, s_t = float(arr_t_end.mean()), max(1.0, float(arr_t_end.std()))
            prev_season_skills_z = {tid: ((v[0] + v[1]) - m_t) / s_t for tid, v in skills_best.items()}
        else:
            prev_season_skills_z = {}
        for org, tmap in org_team_mu.items():
            org_team_mu_global[org] = dict(tmap)
        print(
            f"Finished '{season_key}': {season_matches} matches "
            f"({season_matches * 4} team rows, {len(prev_season_ratings)} teams saved as priors) "
            f"-> {feat_season_dir} | {time.monotonic() - t0:.1f}s"
        )

    print(
        f"\nFeature build summary:\n"
        f"Total matches processed:  {total_matches}\n"
        f"Team feature columns:     {len(TEAM_FEAT_COLS)}\n"
        f"Match feature columns:    {len(match_cols)}\n"
        f"Elapsed:                  {time.monotonic() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
