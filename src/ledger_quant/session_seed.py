#!/usr/bin/env python3
"""Session seed statistics from your own 1-minute bars.

Computes, from completed trading days only:
  * Over/under session probabilities (true / false / broken, four-state
    split, false/broken timing mode + median) for four fixed ET
    sessions (Asia, London, NY1, NY2).
  * P(high-of-day / low-of-day falls in window) for four seed windows.
  * Mode-to-median distribution of the daily candle (18:00-17:00 ET):
    range mean/median/mode, P10/P30/P50/P70/P90 ladder, excursion from
    the daily open, directional MAE/MFE, HOD/LOD timing.
  * Weekday slices (developing n, labeled).
  * A projection from today's open: projected HOD/LOD/EQ at mode and
    median excursion, a favorable-excursion target ladder, and range
    spent/remaining.
  * Comparison against externally supplied seed probabilities.

Honesty rules: own bars only; every rate carries n, an n-label
(thin <10, developing <40, established >=40) and a Wilson 95%
interval; no look-ahead (as_of_trading_day uses strictly earlier
days, and a close-edge gate keeps a forming day out). Bars use
ET-epoch timestamps (ET wall-clock fields stored as Unix time);
decode is UTC fields = ET wall clock. Output is plain dict/JSON.
Nothing here trades or sizes positions.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import statistics
from collections import Counter
from pathlib import Path

SCHEMA_VERSION = "session-seed/1.0.0"
SYMBOLS = ("MNQ", "MES", "MYM", "MGC", "MCL")
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri")

# Over/under sessions: name, day offset of constant start vs trading
# day, constant start/end and variable end in minutes from trading-day
# midnight (ASIA variable end 02:30 next day = 26:30). Same as
# calibrate_dp_odds.py / ou_decision_tree.py.
OU_SESSIONS = (
    ("ASIA", -1, 18 * 60, 19 * 60 + 30, 26 * 60 + 30),
    ("LONDON", 0, 2 * 60 + 30, 3 * 60 + 30, 8 * 60 + 30),
    ("NY1", 0, 7 * 60 + 30, 8 * 60 + 30, 11 * 60 + 30),
    ("NY2", 0, 11 * 60 + 30, 12 * 60 + 30, 16 * 60),
)
# HOD/LOD seed windows:
# name, start/end in minutes from trading-day midnight; ASN starts the
# prior evening (18:00 = -360). End is exclusive.
SEED_WINDOWS = (
    ("ASN", -6 * 60, 2 * 60),
    ("LDN", 2 * 60, 5 * 60),
    ("NY1", 8 * 60, 10 * 60),
    ("NY2", 13 * 60, 16 * 60),
)
# Optional externally supplied reference priors, comparison only.
# Empty by default: this package ships no third-party statistics.
REFERENCE_PRIORS = {}
LADDER = (("p10_bank", 10), ("p30_cashflow", 30),
          ("p50_extended", 50), ("p70_runner", 70))
COVERAGE_MIN = 0.80          # OU constant/variable windows
DAILY_COVERAGE_MIN = 0.85    # daily candle 18:00-17:00 (1380 minutes)
DAILY_MINUTES = 23 * 60
# A forming daily candle crosses 85% coverage at ~13:33 ET, so coverage
# alone would seed a NY2 refresh from today's incomplete candle. The
# close-edge gate requires the last bar within 11 minutes of 17:00
# (same tolerance as the OU variable end edge) — completed days only,
# with or without as_of_trading_day.
DAILY_CLOSE_EDGE_MAX_SEC = 660


# ---------------------------------------------------------------- stats
def n_label(n: int) -> str:
    return "thin" if n < 10 else "developing" if n < 40 else "established"


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, centre - half), min(1.0, centre + half)]


def rate_block(k: int, n: int) -> dict:
    return {"k": k, "n": n, "n_label": n_label(n),
            "rate": (k / n) if n else None, "wilson95": wilson(k, n)}


def percentile(values, pct: float):
    """Linear-interpolation percentile (pct 0..100); None if empty."""
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    rank = (pct / 100.0) * (len(xs) - 1)
    lo = int(math.floor(rank))
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (rank - lo)


def mode_bin(values, bins: int | None = None):
    """Histogram mode: (bin_low, bin_high, centre, count, share).

    Freedman-Diaconis bin width (2*IQR*n^-1/3, bins clamped 5..50) so
    outlier crash-day ranges do not coarsen the mode; explicit `bins`
    overrides. Ties resolve to the lowest bin (conservative for range
    planning). Degenerate input -> the value.
    """
    if not values:
        return None
    lo, hi = min(values), max(values)
    if hi <= lo:
        return {"bin_low": lo, "bin_high": hi, "centre": lo,
                "count": len(values), "share": 1.0, "bins": 1}
    if bins is None:
        iqr = percentile(values, 75) - percentile(values, 25)
        if iqr > 0:
            width_fd = 2 * iqr * len(values) ** (-1 / 3)
            bins = max(5, min(50, math.ceil((hi - lo) / width_fd)))
        else:
            bins = 20
    width = (hi - lo) / bins
    counts = Counter(min(int((v - lo) / width), bins - 1) for v in values)
    best = min(counts, key=lambda b: (-counts[b], b))
    return {"bin_low": lo + best * width, "bin_high": lo + (best + 1) * width,
            "centre": lo + (best + 0.5) * width, "count": counts[best],
            "share": counts[best] / len(values), "bins": bins}


def distribution(values) -> dict:
    """Mean/median/mode + percentile ladder for a sample of distances."""
    vals = [float(v) for v in values]
    if not vals:
        return {"n": 0, "n_label": "thin", "mean": None, "median": None,
                "mode": None, "percentiles": {}}
    return {
        "n": len(vals), "n_label": n_label(len(vals)),
        "mean": statistics.fmean(vals), "median": statistics.median(vals),
        "mode": mode_bin(vals),
        "percentiles": {f"p{p}": percentile(vals, p)
                        for p in (10, 30, 50, 70, 90)},
        "min": min(vals), "max": max(vals),
    }


def _clock(dt: datetime.datetime) -> str:
    return dt.strftime("%H:%M")


def timing_block(dts) -> dict:
    """Mode 15m bin + median clock for event datetimes (ET wall)."""
    if not dts:
        return {"n_events": 0, "n_label": "thin",
                "mode_15m": None, "median_clock": None}
    # Minutes since 18:00 trading-day start keeps overnight order sane.
    mins = sorted(((dt.hour * 60 + dt.minute - 18 * 60) % (24 * 60))
                  for dt in dts)
    bins = Counter(int(m // 15) * 15 for m in mins)
    mode_min, mode_n = min(bins.items(), key=lambda kv: (-kv[1], kv[0]))

    def label(m):
        t = int(round((18 * 60 + m) % (24 * 60)))
        return f"{t // 60:02d}:{t % 60:02d}"

    return {"n_events": len(dts), "n_label": n_label(len(dts)),
            "mode_15m": f"{label(mode_min)}-{label(mode_min + 15)}",
            "mode_share": mode_n / len(dts),
            "median_clock": label(statistics.median(mins))}


# ------------------------------------------------------------------ bars
def wall_dt(t) -> datetime.datetime:
    """ET-epoch -> naive ET wall-clock datetime."""
    return datetime.datetime.fromtimestamp(
        int(t), datetime.timezone.utc).replace(tzinfo=None)


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return out


def index_bars(bars) -> dict:
    """Validate raw 1m bars -> {wall_dt: bar}. Duplicate minutes with
    conflicting OHLC raise; identical duplicates collapse."""
    if bars is None or isinstance(bars, (str, dict)):
        raise ValueError("bars must be a list of 1m bar dicts")
    idx = {}
    for i, b in enumerate(bars):
        if not isinstance(b, dict):
            raise ValueError(f"bar[{i}] must be a dict, got {b!r}")
        for key in ("time", "open", "high", "low", "close"):
            if key not in b:
                raise ValueError(f"bar[{i}] missing {key!r}")
        o = _finite(b["open"], f"bar[{i}] open")
        h = _finite(b["high"], f"bar[{i}] high")
        lo = _finite(b["low"], f"bar[{i}] low")
        c = _finite(b["close"], f"bar[{i}] close")
        if h < lo or not (lo <= o <= h and lo <= c <= h):
            raise ValueError(f"bar[{i}] OHLC inconsistent: {b!r}")
        dt = wall_dt(b["time"])
        norm = {"open": o, "high": h, "low": lo, "close": c}
        if dt in idx and idx[dt] != norm:
            raise ValueError(f"conflicting duplicate bar at {dt.isoformat()}")
        idx[dt] = norm
    if not idx:
        raise ValueError("no bars supplied")
    return idx


def _window(idx, base: datetime.datetime, start_min: int, end_min: int):
    out = []
    for m in range(start_min, end_min):
        dt = base + datetime.timedelta(minutes=m)
        b = idx.get(dt)
        if b is not None:
            out.append((dt, b))
    return out


def _trading_days(idx, as_of):
    """Weekday trading days present, strictly before as_of if given."""
    days = sorted({dt.date() for dt in idx if dt.date().weekday() < 5})
    if as_of is not None:
        if isinstance(as_of, str):
            as_of = datetime.date.fromisoformat(as_of)
        days = [d for d in days if d < as_of]
    return days


# -------------------------------------------------------------- OU rows
def ou_session_rows(idx, as_of=None):
    """One row per (trading day, OU session) passing the coverage gate.
    Definitions identical to calibrate_dp_odds.session_rows."""
    rows, excluded = [], Counter()
    for d in _trading_days(idx, as_of):
        base = datetime.datetime(d.year, d.month, d.day)
        for name, off, cs, ce, ve in OU_SESSIONS:
            sbase = base + datetime.timedelta(days=off)
            const = _window(idx, sbase, cs, ce)
            var = _window(idx, sbase, ce, ve)
            if not const and not var:
                continue
            if len(const) < COVERAGE_MIN * (ce - cs) or \
                    len(var) < COVERAGE_MIN * (ve - ce):
                excluded[f"{name}_coverage"] += 1
                continue
            c_start = sbase + datetime.timedelta(minutes=cs)
            c_end = sbase + datetime.timedelta(minutes=ce)
            v_end = sbase + datetime.timedelta(minutes=ve)
            if (const[0][0] - c_start).total_seconds() > 300 or \
                    (c_end - const[-1][0]).total_seconds() > 360 or \
                    (var[0][0] - c_end).total_seconds() > 600 or \
                    (v_end - var[-1][0]).total_seconds() > 660:
                excluded[f"{name}_edges"] += 1
                continue
            o = const[0][1]["open"]
            hi = max(b["high"] for _, b in const)
            lo = min(b["low"] for _, b in const)
            c = const[-1][1]["close"]
            if hi <= lo:
                excluded[f"{name}_flat_constant"] += 1
                continue
            ou = (hi + lo) / 2
            if c > o:
                direction = "long"
            elif c < o:
                direction = "short"
            elif c > ou:
                direction = "long"
            elif c < ou:
                direction = "short"
            else:
                direction = "neutral"
            false_at = broken_at = None
            if direction != "neutral":
                for dt, b in var:
                    if direction == "long":
                        if broken_at is None and b["low"] < ou:
                            broken_at = dt
                        if false_at is None and b["low"] < o:
                            false_at = dt
                    else:
                        if broken_at is None and b["high"] > ou:
                            broken_at = dt
                        if false_at is None and b["high"] > o:
                            false_at = dt
                    if false_at is not None and broken_at is not None:
                        break
            rows.append({
                "trading_day": d.isoformat(), "weekday": WEEKDAYS[d.weekday()],
                "session": name, "direction": direction,
                "true": direction != "neutral" and false_at is None,
                "false": false_at is not None, "broken": broken_at is not None,
                "false_at": false_at, "broken_at": broken_at,
                "const_range": hi - lo,
                "var_range": max(b["high"] for _, b in var)
                             - min(b["low"] for _, b in var),
            })
    return rows, dict(excluded)


def ou_probability(rows, session: str) -> dict:
    """True/false/broken probabilities + timing for one OU session."""
    cell = [r for r in rows if r["session"] == session]
    neutral = sum(1 for r in cell if r["direction"] == "neutral")
    dir_rows = [r for r in cell if r["direction"] != "neutral"]
    n = len(dir_rows)
    out = {"n": n, "n_label": n_label(n), "n_neutral_excluded": neutral,
           "long_share": rate_block(
               sum(1 for r in dir_rows if r["direction"] == "long"), n)}
    for kind in ("true", "false", "broken"):
        block = rate_block(sum(1 for r in dir_rows if r[kind]), n)
        prior = REFERENCE_PRIORS.get(kind, {}).get(session)
        block["reference_prior"] = prior
        block["diff_vs_reference_prior_pp"] = (
            (block["rate"] - prior) * 100
            if block["rate"] is not None and prior is not None else None)
        out[kind] = block
    states = Counter(
        ("true" if r["true"] else "false")
        + ("_broken" if r["broken"] else "_unbroken") for r in dir_rows)
    out["states"] = {s: rate_block(states.get(s, 0), n) for s in
                     ("true_unbroken", "true_broken",
                      "false_broken", "false_unbroken")}
    out["false_timing"] = timing_block(
        [r["false_at"] for r in dir_rows if r["false_at"]])
    out["broken_timing"] = timing_block(
        [r["broken_at"] for r in dir_rows if r["broken_at"]])
    for direction in ("long", "short"):
        sub = [r for r in dir_rows if r["direction"] == direction]
        out[f"true_rate_{direction}"] = rate_block(
            sum(1 for r in sub if r["true"]), len(sub))
    out["const_range"] = distribution([r["const_range"] for r in dir_rows])
    out["var_range"] = distribution([r["var_range"] for r in dir_rows])
    return out


# ------------------------------------------------------------- daily rows
def daily_rows(idx, as_of=None):
    """Daily candle 18:00 (prior evening) -> 17:00 ET per trading day."""
    rows, excluded = 0, Counter()
    out = []
    for d in _trading_days(idx, as_of):
        base = datetime.datetime(d.year, d.month, d.day)
        start = base - datetime.timedelta(hours=6)
        bars = _window(idx, start, 0, DAILY_MINUTES)
        if len(bars) < DAILY_COVERAGE_MIN * DAILY_MINUTES:
            if bars:
                excluded["daily_coverage"] += 1
            continue
        if (bars[0][0] - start).total_seconds() > 300:
            excluded["daily_open_edge"] += 1
            continue
        end = start + datetime.timedelta(minutes=DAILY_MINUTES)
        if (end - bars[-1][0]).total_seconds() > DAILY_CLOSE_EDGE_MAX_SEC:
            excluded["daily_close_edge"] += 1
            continue
        o = bars[0][1]["open"]
        c = bars[-1][1]["close"]
        hi_dt, hi_b = max(bars, key=lambda x: (x[1]["high"], -x[0].timestamp()))
        lo_dt, lo_b = min(bars, key=lambda x: (x[1]["low"], x[0].timestamp()))
        # Earliest attainment wins ties (max/min above already prefer it
        # via the timestamp tiebreaks; recompute plainly to be certain).
        hi = hi_b["high"]; lo = lo_b["low"]
        hi_dt = next(dt for dt, b in bars if b["high"] == hi)
        lo_dt = next(dt for dt, b in bars if b["low"] == lo)
        out.append({
            "trading_day": d.isoformat(), "weekday": WEEKDAYS[d.weekday()],
            "open": o, "high": hi, "low": lo, "close": c,
            "range": hi - lo, "upside": hi - o, "downside": o - lo,
            "green": c > o, "red": c < o,
            "mae": (o - lo) if c > o else (hi - o) if c < o else None,
            "mfe": (hi - o) if c > o else (o - lo) if c < o else None,
            "hod_at": hi_dt, "lod_at": lo_dt, "_base": base,
        })
        rows += 1
    return out, dict(excluded)


def daily_distribution(rows) -> dict:
    n = len(rows)
    mae = [r["mae"] for r in rows if r["mae"] is not None]
    mfe = [r["mfe"] for r in rows if r["mfe"] is not None]
    return {
        "n": n, "n_label": n_label(n),
        "anchor": "18:00-17:00 ET trading-day candle",
        "range": distribution([r["range"] for r in rows]),
        "upside_excursion": distribution([r["upside"] for r in rows]),
        "downside_excursion": distribution([r["downside"] for r in rows]),
        "directional_mae": distribution(mae),
        "directional_mfe": distribution(mfe),
        "green_share": rate_block(sum(1 for r in rows if r["green"]), n),
        "hod_timing": timing_block([r["hod_at"] for r in rows]),
        "lod_timing": timing_block([r["lod_at"] for r in rows]),
        "mae_before_mfe": rate_block(sum(
            1 for r in rows
            if (r["green"] and r["lod_at"] < r["hod_at"])
            or (r["red"] and r["hod_at"] < r["lod_at"])),
            sum(1 for r in rows if r["green"] or r["red"])),
    }


def hod_lod_probability(rows) -> dict:
    """The eight seed inputs from own bars: P(HOD in window),
    P(LOD in window) for the ASN/LDN/NY1/NY2 seed windows."""
    out = {}
    n = len(rows)
    for name, start_min, end_min in SEED_WINDOWS:
        hod_k = lod_k = 0
        for r in rows:
            base = r["_base"]
            start = base + datetime.timedelta(minutes=start_min)
            end = base + datetime.timedelta(minutes=end_min)
            if start <= r["hod_at"] < end:
                hod_k += 1
            if start <= r["lod_at"] < end:
                lod_k += 1
        out[name] = {
            "window_et": f"{(start_min % 1440) // 60:02d}:{(start_min % 1440) % 60:02d}"
                         f"-{(end_min % 1440) // 60:02d}:{(end_min % 1440) % 60:02d}",
            "hod_probability": rate_block(hod_k, n),
            "lod_probability": rate_block(lod_k, n),
        }
    return out


# ------------------------------------------------------------------ seed
def build_seed(bars, symbol: str = "MNQ", as_of_trading_day=None) -> dict:
    """Full own-bars seed for one symbol. Pure over the supplied bars."""
    idx = index_bars(bars)
    dts = sorted(idx)
    ou_rows, ou_excluded = ou_session_rows(idx, as_of_trading_day)
    day_rows, day_excluded = daily_rows(idx, as_of_trading_day)
    seed = {
        "schema": SCHEMA_VERSION,
        "symbol": str(symbol).upper(),
        "source": "own_bars",
        "as_of_trading_day": (str(as_of_trading_day)
                              if as_of_trading_day is not None else None),
        "coverage": {"bars": len(idx),
                     "first_et_wall": dts[0].isoformat(),
                     "last_et_wall": dts[-1].isoformat(),
                     "daily_candles": len(day_rows),
                     "excluded": {**ou_excluded, **day_excluded}},
        "ou_probability": {name: ou_probability(ou_rows, name)
                           for name, *_ in OU_SESSIONS},
        "hod_lod_seed_inputs": hod_lod_probability(day_rows),
        "daily_distribution": daily_distribution(day_rows),
        "by_weekday": {},
        "notes": [
            "Own-bars rates only; reference_prior is comparison, never blended.",
            "Weekday cells are developing n: hints, not sizing odds.",
            "Excursion ladder percentiles are unconditional from the "
            "daily open, not conditional on direction or MAE-first.",
            "Daily candles are completed days only (close-edge gate); "
            "a forming day never seeds.",
            "No tables/visuals: brain/war-game data only (user rule).",
        ],
    }
    for wd in WEEKDAYS:
        wd_ou = [r for r in ou_rows if r["weekday"] == wd]
        wd_day = [r for r in day_rows if r["weekday"] == wd]
        seed["by_weekday"][wd] = {
            "ou_true_rate": {name: ou_probability(wd_ou, name)["true"]
                             for name, *_ in OU_SESSIONS},
            "ou_broken_rate": {name: ou_probability(wd_ou, name)["broken"]
                               for name, *_ in OU_SESSIONS},
            "daily_range": distribution([r["range"] for r in wd_day]),
            "hod_lod_seed_inputs": hod_lod_probability(wd_day),
        }
    return seed


def seed_input_fields(seed: dict) -> dict:
    """The eight seed probability inputs
    (percent 0-100), with the own-bars probability and n behind each."""
    fields = {}
    for name, *_ in SEED_WINDOWS:
        cell = seed["hod_lod_seed_inputs"][name]
        for side in ("hod", "lod"):
            block = cell[f"{side}_probability"]
            fields[f"{name}_{side.upper()}_probability"] = {
                "probability": block["rate"],
                "percent_0_100": (block["rate"] * 100
                                  if block["rate"] is not None else None),
                "n": block["n"], "n_label": block["n_label"],
                "wilson95": block["wilson95"],
                "window_et": cell["window_et"],
            }
    return fields


# ------------------------------------------------------------- projection
def project_daily(seed: dict, daily_open, price=None, current_high=None,
                  current_low=None) -> dict:
    """Project today's daily candle distribution from its 18:00 open.

    Mode and median excursion frames (projected HOD/LOD/EQ), the
    favorable-excursion ladder both directions, and range spent when
    the forming candle's high/low are supplied. Distances are points
    of the seed symbol; no position sizing is implied anywhere
    in this module.
    """
    o = _finite(daily_open, "daily_open")
    dd = seed["daily_distribution"]
    up, down, rng = dd["upside_excursion"], dd["downside_excursion"], dd["range"]
    if not dd["n"]:
        raise ValueError("seed has no daily candles; cannot project")
    frames = {}
    for kind in ("mode", "median"):
        up_d = up["mode"]["centre"] if kind == "mode" else up["median"]
        down_d = down["mode"]["centre"] if kind == "mode" else down["median"]
        hod, lod = o + up_d, o - down_d
        frames[kind] = {"projected_hod": hod, "projected_lod": lod,
                        "eq": (hod + lod) / 2, "span": hod - lod,
                        "upside_distance": up_d, "downside_distance": down_d}
    ladder = {}
    for direction, dist in (("long", up), ("short", down)):
        ladder[direction] = {}
        for label, pct in LADDER:
            d = dist["percentiles"][f"p{pct}"]
            ladder[direction][label] = {
                "distance": d,
                "level": (o + d) if direction == "long" else (o - d),
                "percentile": pct,
            }
    out = {"daily_open": o, "n": dd["n"], "n_label": dd["n_label"],
           "frames": frames, "ladder_from_open": ladder,
           "ladder_note": "unconditional excursion from daily open, "
                          "not conditional on direction/MAE-first",
           "range_distribution": {"mode_centre": rng["mode"]["centre"],
                                  "median": rng["median"],
                                  "mean": rng["mean"]}}
    if price is not None:
        p = _finite(price, "price")
        med = frames["median"]
        out["price"] = p
        out["position_vs_median_frame"] = (
            "below_projected_lod" if p < med["projected_lod"] else
            "lod_to_eq" if p < med["eq"] else
            "eq_to_hod" if p <= med["projected_hod"]
            else "above_projected_hod")
        out["remaining_up_to_median_hod"] = max(0.0, med["projected_hod"] - p)
        out["remaining_down_to_median_lod"] = max(0.0, p - med["projected_lod"])
    if current_high is not None and current_low is not None:
        hi = _finite(current_high, "current_high")
        lo = _finite(current_low, "current_low")
        if hi < lo:
            raise ValueError("current_high < current_low")
        spent = hi - lo
        out["range_spent"] = spent
        out["range_spent_vs_median"] = (spent / rng["median"]
                                        if rng["median"] else None)
        out["range_remaining_to_median"] = max(0.0, rng["median"] - spent)
        out["range_remaining_to_mode"] = max(
            0.0, rng["mode"]["centre"] - spent)
    return out


# ------------------------------------------------- external comparison
def compare_external(seed: dict, external_probabilities=None,
                     external_projection=None, daily_open=None, price=None,
                     external_probability_unit: str = "percent") -> dict:
    """Compare own seed against externally supplied probabilities.

    external_probabilities: {field: value or None}; None/blank means
    no external value is exposed, so no numeric comparison is made.
    external_probability_unit is EXPLICIT, never inferred from
    magnitude: "percent" reads 1 as 1%; "probability" reads 0.01 as
    1%. Out-of-range values raise instead of being rescaled.
    external_projection: {"hod": x, "lod": y}, compared against the
    own median frame (needs daily_open).
    """
    if external_probability_unit not in ("percent", "probability"):
        raise ValueError(
            f"external_probability_unit must be 'percent' or 'probability', "
            f"got {external_probability_unit!r}")
    own = seed_input_fields(seed)
    fields = {}
    for field, block in own.items():
        raw = (external_probabilities or {}).get(field)
        if raw is None or raw == "":
            fields[field] = {
                "own_probability": block["probability"], "n": block["n"],
                "external": None,
                "verdict": "external_blank_own_seed_only"}
            continue
        ext_raw = _finite(raw, field)
        if external_probability_unit == "percent":
            if not (0.0 <= ext_raw <= 100.0):
                raise ValueError(
                    f"{field} percent out of range 0-100: {raw!r}")
            ext_p = ext_raw / 100.0
        else:
            if not (0.0 <= ext_raw <= 1.0):
                raise ValueError(
                    f"{field} probability out of range 0-1: {raw!r}")
            ext_p = ext_raw
        lo, hi = block["wilson95"]
        fields[field] = {
            "own_probability": block["probability"], "n": block["n"],
            "external_probability": ext_p, "external_percent": ext_p * 100,
            "external_probability_unit": external_probability_unit,
            "diff_pp_own_minus_external": (block["probability"] - ext_p) * 100
            if block["probability"] is not None else None,
            "external_inside_own_wilson95": (lo <= ext_p <= hi)
            if lo is not None else None,
            "verdict": "compared"}
    out = {"seed_fields": fields,
           "sizing_note": "Seed data only; this package does not size "
                          "positions."}
    if external_projection is not None:
        if daily_open is None:
            raise ValueError("external_projection comparison needs daily_open")
        proj = project_daily(seed, daily_open, price=price)
        med, mode = proj["frames"]["median"], proj["frames"]["mode"]
        comp = {"own_median_frame": med, "own_mode_frame": mode}
        for side, key in (("hod", "projected_hod"), ("lod", "projected_lod")):
            if external_projection.get(side) is not None:
                ext_v = _finite(external_projection[side], f"external {side}")
                comp[side] = {
                    "external": ext_v,
                    "own_median": med[key],
                    "diff_points_own_median_minus_external": med[key] - ext_v,
                    "own_mode": mode[key],
                    "diff_points_own_mode_minus_external": mode[key] - ext_v}
        out["projection"] = comp
    return out


def summary_lines(seed: dict, projection: dict | None = None) -> list:
    """Plain war-game lines. Deliberately no table markup."""
    def pct(x):
        return "n/a" if x is None else f"{x * 100:.1f}%"

    lines = [f"DP seed {seed['symbol']} own bars, daily n="
             f"{seed['daily_distribution']['n']} "
             f"({seed['daily_distribution']['n_label']})"]
    for name, *_ in OU_SESSIONS:
        cell = seed["ou_probability"][name]
        lines.append(
            f"{name} OU true {pct(cell['true']['rate'])} / false "
            f"{pct(cell['false']['rate'])} / broken "
            f"{pct(cell['broken']['rate'])} (n={cell['n']}, "
            f"{cell['n_label']}); false mode "
            f"{cell['false_timing']['mode_15m']} median "
            f"{cell['false_timing']['median_clock']}")
    for name, *_ in SEED_WINDOWS:
        cell = seed["hod_lod_seed_inputs"][name]
        lines.append(
            f"Seed {name} {cell['window_et']} HOD "
            f"{pct(cell['hod_probability']['rate'])} LOD "
            f"{pct(cell['lod_probability']['rate'])} "
            f"(n={cell['hod_probability']['n']})")
    dd = seed["daily_distribution"]
    if not dd["n"] or dd["range"]["mode"] is None:
        lines.append(
            "Daily range n/a (thin: no completed daily candles in seed; "
            "stand down on daily-distribution odds until bars accumulate)")
    else:
        lines.append(
            f"Daily range mode {dd['range']['mode']['centre']:.2f} median "
            f"{dd['range']['median']:.2f} mean {dd['range']['mean']:.2f}; "
            f"HOD mode {dd['hod_timing']['mode_15m']} median "
            f"{dd['hod_timing']['median_clock']}; LOD mode "
            f"{dd['lod_timing']['mode_15m']} median "
            f"{dd['lod_timing']['median_clock']}")
    if projection:
        med = projection["frames"]["median"]
        mode = projection["frames"]["mode"]
        lines.append(
            f"Projection open {projection['daily_open']}: median HOD "
            f"{med['projected_hod']:.2f} LOD {med['projected_lod']:.2f} "
            f"EQ {med['eq']:.2f}; mode HOD {mode['projected_hod']:.2f} "
            f"LOD {mode['projected_lod']:.2f}")
    return lines


# -------------------------------------------------------------------- CLI
def load_bars_file(path) -> list:
    with open(path) as f:
        return json.load(f)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bars-dir", default=".",
                    help="directory holding bars_<SYMBOL>_1m.json files")
    ap.add_argument("--symbols", default=",".join(SYMBOLS))
    ap.add_argument("--as-of", default=None,
                    help="trading day YYYY-MM-DD; seed uses earlier days only")
    ap.add_argument("--out", default=None, help="write combined JSON here")
    ap.add_argument("--daily-open", type=float, default=None)
    ap.add_argument("--price", type=float, default=None)
    ap.add_argument("--external-hod", type=float, default=None)
    ap.add_argument("--external-lod", type=float, default=None)
    args = ap.parse_args(argv)

    combined = {}
    for sym in [s.strip().upper() for s in args.symbols.split(",") if s.strip()]:
        bars = load_bars_file(Path(args.bars_dir) / f"bars_{sym}_1m.json")
        seed = build_seed(bars, sym, as_of_trading_day=args.as_of)
        entry = {"seed": seed, "seed_input_fields": seed_input_fields(seed)}
        proj = None
        if args.daily_open is not None:
            proj = project_daily(seed, args.daily_open, price=args.price)
            entry["projection"] = proj
        ext_proj = None
        if args.external_hod is not None or args.external_lod is not None:
            ext_proj = {"hod": args.external_hod, "lod": args.external_lod}
        entry["external_comparison"] = compare_external(
            seed, external_projection=ext_proj, daily_open=args.daily_open,
            price=args.price)
        entry["summary_lines"] = summary_lines(seed, proj)
        combined[sym] = entry
        print("\n".join(entry["summary_lines"]))
        print()
    if args.out:
        Path(args.out).write_text(json.dumps(
            {"schema": SCHEMA_VERSION, "symbols": combined}, indent=1))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
